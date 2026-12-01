// SPDX-License-Identifier: AGPL-3.0-only
#include "core/hot_promoter.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <set>
#include <stdexcept>

namespace vegajet::promo {
bool enabled(std::optional<std::string> flag, std::optional<std::string> file,
             const std::function<const char*(const char*)>& env) {
    auto e = env ? env("VEGAJET_PROMOTER") : std::getenv("VEGAJET_PROMOTER");
    const auto value = flag ? *flag : e ? std::string(e) : file.value_or("off");
    if (value == "off") return false;
    if (value == "auto") return true;
    throw std::invalid_argument("promoter: expected auto or off");
}
HotPromoter::HotPromoter(Options o, std::vector<Expert> inventory)
    : options_(o), inventory_(std::move(inventory)), counters_(inventory_.size()),
      stage_(o.layers, o.slots_per_layer, o.budget_bytes), admitted_step_(o.layers, UINT64_MAX) {
    if (!o.window || !o.max_admits || !std::isfinite(o.decay) || o.decay <= 0 || o.decay >= 1 ||
        !std::isfinite(o.hysteresis) || o.hysteresis <= 1 || !std::isfinite(o.min_score) || o.min_score < 0)
        throw std::invalid_argument("promoter: invalid policy");
    std::set<std::pair<uint32_t, uint32_t>> ids;
    uint64_t initial_bytes = 0;
    std::vector<uint32_t> initial_slots(o.layers);
    for (const auto& e : inventory_) {
        if (e.layer >= o.layers || e.expert > uint32_t(INT32_MAX) || !e.bytes || !std::isfinite(e.prior) ||
            e.prior < 0 || (e.pinned && !e.initial) || !ids.emplace(e.layer, e.expert).second)
            throw std::invalid_argument("promoter: invalid inventory");
        if (e.initial) {
            if (e.bytes > o.budget_bytes - initial_bytes || ++initial_slots[e.layer] > o.slots_per_layer)
                throw std::invalid_argument("promoter: initial placement exceeds budget/slots");
            initial_bytes += e.bytes;
        }
    }
}
size_t HotPromoter::index(uint32_t layer, uint32_t expert) const {
    for (size_t i = 0; i < inventory_.size(); ++i)
        if (inventory_[i].layer == layer && inventory_[i].expert == expert) return i;
    throw std::invalid_argument("promoter: unknown semantic expert ID");
}
void HotPromoter::load_prior(const std::vector<double>& priors) {
    if (stats_.routes || priors.size() != inventory_.size()) throw std::invalid_argument("promoter: prior size/state");
    for (double p : priors)
        if (!std::isfinite(p) || p < 0) throw std::invalid_argument("promoter: invalid prior");
    for (size_t i = 0; i < priors.size(); ++i)
        inventory_[i].prior = priors[i];
}
void HotPromoter::seed(const Fill& fill) {
    if (!options_.active) return;
    if (stage_.bytes()) throw std::logic_error("promoter: already seeded");
    for (const auto& e : inventory_)
        if (e.initial) {
            auto view = stage_.view();
            auto slot = std::find_if(view.begin(), view.end(),
                                     [&](const auto& s) { return s.layer == e.layer && s.expert < 0; });
            if (slot == view.end()) throw std::logic_error("promoter: initial slot missing");
            PromotionBatch p;
            p.layer = e.layer;
            p.expert = e.expert;
            p.slot = slot->slot;
            p.bytes = e.bytes;
            p.generation = slot->generation;
            auto ticket = stage_.enqueue(p);
            if (!ticket) throw std::logic_error("promoter: seed refused");
            try {
                if (!stage_.complete(ticket, fill(p))) throw std::runtime_error("promoter: seed payload");
            } catch (...) {
                stage_.complete(ticket, {}, false);
                throw;
            }
        }
}
double HotPromoter::score(size_t i, uint64_t step) const {
    const auto& c = counters_[i];
    if (step < c.step) throw std::invalid_argument("promoter: backwards clock");
    const double observed = c.count * std::pow(options_.decay, double(step - c.step));
    // Prior influence fades with time; observed counts have an effective 1/(1-d) window.
    return observed + inventory_[i].prior * std::pow(options_.decay, double(step)) / (1 - options_.decay);
}
double HotPromoter::frequency(uint32_t layer, uint32_t expert, uint64_t step) const {
    return score(index(layer, expert), step) * (1 - options_.decay);
}
void HotPromoter::observe(uint32_t layer, const std::vector<uint32_t>& experts, uint64_t step) {
    if (!options_.active) return;
    if (step < step_) throw std::invalid_argument("promoter: backwards clock");
    // Validate atomically before counting even the first route.
    std::vector<size_t> indices;
    for (auto e : experts)
        indices.push_back(index(layer, e));
    step_ = step;
    auto lease = stage_.acquire(layer, experts);
    for (size_t r = 0; r < indices.size(); ++r) {
        auto& c = counters_[indices[r]];
        c.count = c.count * std::pow(options_.decay, double(step - c.step)) + 1;
        c.step = step;
        ++stats_.routes;
        if (lease.slots()[r] >= 0) ++stats_.hits;
    }
}
std::optional<PromotionBatch> HotPromoter::plan(uint64_t step, uint64_t end) {
    if (!options_.active) return {};
    if (step < step_) throw std::invalid_argument("promoter: backwards clock");
    if (!step || step % options_.window) return {};
    auto view = stage_.view();
    uint64_t resident_bytes = 0;
    for (const auto& s : view)
        resident_bytes += s.bytes;
    // Layer generation snapshots must not span pending changes.
    auto stable = [&](uint32_t l) {
        return std::none_of(view.begin(), view.end(), [&](const auto& s) { return s.layer == l && s.pending; });
    };
    auto value = [&](const SlotView& s) {
        return s.expert < 0 ? 0.0 : score(index(s.layer, uint32_t(s.expert)), step);
    };
    auto movable = [&](const SlotView& s) {
        if (s.expert < 0) return true;
        size_t i = index(s.layer, uint32_t(s.expert));
        return !inventory_[i].pinned && step >= counters_[i].born && step - counters_[i].born >= options_.min_residency;
    };
    auto last_use = [&](const SlotView& s) {
        return s.expert < 0 ? uint64_t(0) : counters_[index(s.layer, uint32_t(s.expert))].step;
    };
    const bool new_window = last_window_ != step;
    if (new_window) last_window_ = step;
    std::optional<PromotionBatch> best;
    for (size_t i = 0; i < inventory_.size(); ++i) {
        const auto& e = inventory_[i];
        auto& c = counters_[i];
        if (std::any_of(view.begin(), view.end(),
                        [&](const auto& s) { return s.layer == e.layer && s.expert == int32_t(e.expert); })) {
            if (new_window) c.streak = 0;
            continue;
        }
        if (!stable(e.layer) || admitted_step_[e.layer] == step || e.bytes > options_.budget_bytes) continue;
        const double candidate = score(i, step);
        std::optional<SlotView> target;
        for (const auto& s : view)
            if (s.layer == e.layer && movable(s) &&
                (!target || (s.expert < 0 && target->expert >= 0) ||
                 (s.expert >= 0 && target->expert >= 0 &&
                  (value(s) < value(*target) ||
                   (value(s) == value(*target) && (last_use(s) < last_use(*target) ||
                                                   (last_use(s) == last_use(*target) && s.slot < target->slot)))))))
                target = s;
        if (!target) continue;
        PromotionBatch p;
        p.layer = e.layer;
        p.expert = e.expert;
        p.slot = target->slot;
        p.bytes = e.bytes;
        p.generation = target->generation;
        uint64_t retained = resident_bytes - target->bytes;
        double lost = value(*target);
        auto victims = view;
        std::stable_sort(victims.begin(), victims.end(), [&](const auto& a, const auto& b) {
            const double av = value(a) / double(std::max(uint64_t(1), a.bytes));
            const double bv = value(b) / double(std::max(uint64_t(1), b.bytes));
            return av < bv || (av == bv && last_use(a) < last_use(b));
        });
        for (const auto& s : victims) {
            if (e.bytes <= options_.budget_bytes - retained) break;
            if (s.expert < 0 || (s.layer == p.layer && s.slot == p.slot) || !stable(s.layer) || !movable(s)) continue;
            p.demotions.push_back(s);
            retained -= s.bytes;
            lost += value(s);
        }
        const bool worthwhile = e.bytes <= options_.budget_bytes - retained && candidate >= options_.min_score &&
                                candidate > options_.hysteresis * lost;
        if (new_window) c.streak = worthwhile ? std::min(c.streak + 1, 2u) : 0;
        if (!worthwhile || c.streak < 2) continue;
        const auto interval = uint64_t(std::ceil(1 / std::max(1e-12, candidate * (1 - options_.decay))));
        if (interval > UINT64_MAX - step) continue;
        p.deadline_step = step + interval;
        p.priority = (candidate - lost) / double(e.bytes);
        if (p.deadline_step > end) continue;
        if (!best || p.priority > best->priority) best = std::move(p);
    }
    return best;
}
void HotPromoter::rebalance(uint64_t step, const Fill& fill, uint64_t end) {
    if (spent_step_ != step) {
        spent_step_ = step;
        spent_ = 0;
        admits_ = 0;
    }
    // One admission per layer/step, including repeated calls. No waiting or I/O
    // is performed by plan(); only this CPU convenience adapter calls Fill.
    while (admits_ < options_.max_admits) {
        auto p = plan(step, end);
        if (!p) break;
        if (p->bytes > options_.bytes_per_step - spent_) break;
        uint64_t demoted = p->demotions.size();
        for (const auto& v : stage_.view())
            if (v.layer == p->layer && v.slot == p->slot && v.expert >= 0) ++demoted;
        auto ticket = stage_.enqueue(*p);
        if (!ticket) {
            ++stats_.deferred;
            break;
        }
        spent_ += p->bytes;
        ++admits_;
        admitted_step_[p->layer] = step;
        stats_.demotions += demoted;
        bool done = false;
        try {
            done = stage_.complete(ticket, fill(*p));
        } catch (...) {
            stage_.complete(ticket, {}, false);
            throw;
        }
        if (done) {
            auto i = index(p->layer, p->expert);
            counters_[i].born = step;
            counters_[i].streak = 0;
            ++stats_.promotions;
            // Only completed payload publication counts as a promotion.
        }
    }
}
} // namespace vegajet::promo
