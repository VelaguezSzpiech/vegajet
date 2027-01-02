// SPDX-License-Identifier: AGPL-3.0-only
// Host-side HY41 row ownership and scheduler. All calls are made by a single
// owner. A transport sends cancellation to that owner, never mutates KV itself.
#pragma once
#include "capacity.hpp"
#include "core/request_scheduler.hpp"

#include <cmath>
#include <exception>
#include <limits>
#include <span>

namespace vegajet::hy41::slots {

struct Demand {
    uint64_t request;
    uint32_t max_rows = far::kRowsMax;
    // Cumulative prefix acceptance and marginal cost for the next three
    // proposals. Values must come from earlier, fully committed passes.
    std::array<double, 3> probability{1, 1, 1};
    std::array<double, 3> incremental_ms{1, 1, 1};
};
enum class Allocation { raw, equal, adaptive };

inline std::map<uint64_t, uint32_t> assign(std::span<const Demand> active, uint32_t budget,
                                           Allocation policy, size_t rotation = 0) {
    if (active.size() > 8 || active.size() > budget || !budget || budget > 32)
        throw std::invalid_argument("insufficient target rows");
    std::map<uint64_t, uint32_t> rows;
    for (const auto& a : active) {
        if (!a.request || !a.max_rows || a.max_rows > far::kRowsMax || !rows.emplace(a.request, 1).second)
            throw std::invalid_argument("invalid slot demand");
        double last = 1.;
        for (size_t i = 0; i + 1 < a.max_rows; ++i) {
            const auto p = a.probability[i], t = a.incremental_ms[i];
            if (!std::isfinite(p) || p < 0 || p > last || !std::isfinite(t) || t <= 0 ||
                !std::isfinite(p / t)) throw std::invalid_argument("bad policy estimate");
            last = p;
        }
    }
    if (policy == Allocation::raw || active.empty()) return rows;
    rotation %= active.size();
    for (size_t remaining = budget - active.size(); remaining; --remaining) {
        double best = -1.;
        uint64_t winner = 0;
        for (size_t j = 0; j < active.size(); ++j) {
            const auto& a = active[(j + rotation) % active.size()];
            const auto width = rows.at(a.request);
            if (width >= a.max_rows) continue;
            const double score = policy == Allocation::equal ? 1. / width :
                                 a.probability[width - 1] / a.incremental_ms[width - 1];
            if (score > best && score > 0) { winner = a.request; best = score; }
        }
        if (!winner) break;
        ++rows.at(winner);
    }
    return rows;
}

struct Waiting {
    uint64_t request, since;
    uint32_t usable_prefix;
};
// Only pass authenticated prefix lengths, never an identity from request text.
inline size_t choose(std::span<const Waiting> queue, uint64_t now, uint64_t age_limit) {
    if (queue.empty()) throw std::invalid_argument("empty queue");
    size_t oldest = 0, warmest = 0;
    for (size_t i = 0; i < queue.size(); ++i) {
        if (queue[i].since > now) throw std::invalid_argument("nonmonotonic arrival time");
        if (queue[i].since < queue[oldest].since) oldest = i;
        if (queue[i].usable_prefix > queue[warmest].usable_prefix ||
            (queue[i].usable_prefix == queue[warmest].usable_prefix &&
             queue[i].since < queue[warmest].since)) warmest = i;
    }
    return now - queue[oldest].since >= age_limit ? oldest : warmest;
}

struct Verified {
    uint64_t request;
    uint32_t sequence, pos;
    std::vector<int32_t> tokens;  // committed prefix followed by exactly one target result
};

class Driver {
    using Out = std::vector<sched::Delivery>;
    const uint32_t rows_, capacity_;
    evict::EvictController ctl_{{kLayers - 1, kExperts, 3, 3}, {}};
    sched::RequestScheduler scheduler_;
    std::map<uint64_t, Demand> demands_;
    std::set<uint64_t> cancelled_, live_;
    sched::StepPlan plan_;
    uint64_t generation_ = 0;
    static sched::SchedulerConfig config(uint32_t n, uint32_t c, uint32_t rows, uint32_t chunk) {
        if (!n || n > 8 || !c || c > kMaxContext || c % 128 || rows < n || rows > 32 ||
            (chunk != 128 && chunk != 256 && chunk != 512))
            throw std::invalid_argument("unsupported slot policy");
        sched::SchedulerConfig cfg;
        cfg.max_slots = n;
        cfg.sequence_context = c;
        cfg.block_tokens = 128;
        cfg.kv_blocks = n * (c / 128);
        cfg.admit_reserve_blocks = 0;
        cfg.step_token_budget = n * chunk + rows;
        cfg.prefill_chunk = chunk;
        cfg.prefix_reuse = false;
        cfg.speculative = true;
        return cfg;
    }
    static bool valid(int32_t id) { return id >= 0 && uint32_t(id) < kVocab; }
    void route(Out& deliveries, Out& out) {
        for (auto& d : deliveries) {
            if (!live_.contains(d.req)) continue;
            if (cancelled_.contains(d.req)) {
                if (d.end == sched::EndReason::None) continue;
                d.end = sched::EndReason::Cancelled;
                d.tokens.clear();
                d.error.clear();
            }
            if (d.end != sched::EndReason::None) {
                demands_.erase(d.req);
                live_.erase(d.req);
                cancelled_.erase(d.req);
            } else if (!d.tokens.empty()) demands_.try_emplace(d.req, Demand{d.req});
            out.push_back(std::move(d));
        }
    }

public:
    Driver(uint32_t slots, uint32_t context, uint32_t rows, uint32_t chunk = 128):
        rows_(rows), capacity_(context), scheduler_(config(slots, context, rows, chunk), &ctl_) {}
    uint64_t submit(std::vector<int32_t> prompt, uint32_t output, int32_t eos = -1) {
        if (prompt.size() > capacity_ || !valid_length(uint32_t(prompt.size()), output, capacity_) ||
            !std::ranges::all_of(prompt, valid) || (eos != -1 && !valid(eos)))
            throw std::invalid_argument("invalid prompt or generation limit");
        const auto id = scheduler_.submit(std::move(prompt), output, eos);
        live_.insert(id);
        return id;
    }
    bool cancel(uint64_t request) {
        if (!live_.contains(request) || !cancelled_.insert(request).second) return false;
        scheduler_.cancel(request);
        return true;
    }
    void update(Demand d) {
        if (!demands_.contains(d.request)) throw std::invalid_argument("unknown decode slot");
        assign(std::span<const Demand>(&d, 1), 4, Allocation::adaptive);
        demands_[d.request] = d;
    }
    bool idle() const { return scheduler_.idle(); }
    const sched::RequestScheduler& scheduler() const { return scheduler_; }
    uint64_t generation() const { return generation_; }
    bool current(uint64_t ticket, uint64_t request) const {
        return generation_ == ticket && !cancelled_.contains(request) &&
               std::ranges::any_of(plan_.items, [&](const auto& item) { return item.req == request; });
    }
    const sched::StepPlan& begin(Allocation policy, const sched::Drafter& draft, Out& out) {
        if (!plan_.items.empty() || generation_ == UINT64_MAX)
            throw std::logic_error("undrained epoch");
        std::vector<Demand> active;
        for (const auto& [id, demand] : demands_)
            if (!cancelled_.contains(id)) active.push_back(demand);
        const auto widths = assign(active, rows_, policy, generation_);
        ++generation_;
        Out deliveries;
        std::exception_ptr fault;
        plan_ = scheduler_.schedule([&](uint64_t id, const std::vector<int32_t>& history, uint32_t max) {
            const auto ask = std::min(max, widths.at(id) - 1);
            if (fault || !draft || !ask) return std::vector<int32_t>{};
            std::vector<int32_t> proposals;
            try { proposals = draft(id, history, ask); }
            catch (...) { fault = std::current_exception(); return proposals; }
            // Invalid speculative work is discarded before reservation.
            if (proposals.size() > ask || !std::ranges::all_of(proposals, valid)) proposals.clear();
            return proposals;
        }, deliveries);
        route(deliveries, out);
        if (fault) {
            fail(generation_, "draft callback failed", out);
            std::rethrow_exception(fault);
        }
        return plan_;
    }

    // One callback for the complete epoch. Validate all IDs, slots, positions
    // and proposal prefixes before the common scheduler mutates any history.
    bool commit(uint64_t ticket, std::span<const Verified> results, Out& out) {
        if (plan_.items.empty() || ticket != generation_) return false;
        std::map<uint64_t, const Verified*> by_id;
        for (const auto& r : results)
            if (!by_id.emplace(r.request, &r).second) return false;
        std::vector<sched::StepOutput> accepted;
        for (const auto& w : plan_.items) {
            if (!w.sample) continue;
            const auto found = by_id.find(w.req);
            if (found == by_id.end()) {
                if (cancelled_.contains(w.req)) continue;
                return false;
            }
            const auto& v = *found->second;
            if (v.sequence != w.seq || v.pos != w.pos0 || v.tokens.empty() ||
                v.tokens.size() > 1 + w.n_draft || !std::ranges::all_of(v.tokens, valid) ||
                !std::equal(v.tokens.begin(), v.tokens.end() - 1, w.tokens.begin() + 1)) return false;
            accepted.push_back({w.req, v.tokens});
            by_id.erase(found);
        }
        if (!by_id.empty()) return false;
        Out deliveries;
        scheduler_.commit(plan_, accepted, deliveries);
        route(deliveries, out);
        plan_ = {};
        return true;
    }
    void fail(uint64_t ticket, const std::string& reason, Out& out) {
        if (plan_.items.empty() || ticket != generation_) throw std::invalid_argument("stale epoch");
        Out deliveries;
        scheduler_.fail(plan_, reason, deliveries);
        route(deliveries, out);
        plan_ = {};
    }
};
}  // namespace vegajet::hy41::slots
