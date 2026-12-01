// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/hot_refill.hpp"
#include "core/moe_lru_sealed.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <utility>

namespace vegajet::promo {

struct HotRefillBridge::Lease::State {
    mutable std::mutex mutex;
    moeslot::sealed::SlotLedger ledger;
    std::vector<uint64_t> readers;
    std::vector<std::vector<uint64_t>> slot_ticket;
    uint64_t used_bytes = 0;
    uint64_t budget_bytes = 0;
    uint64_t slot_bytes = 0;

    State(uint32_t layers, uint32_t slots, uint64_t sbytes, uint64_t bbytes)
        : ledger(layers, slots), readers(layers, 0u),
          slot_ticket(layers, std::vector<uint64_t>(slots, 0u)),
          budget_bytes(bbytes), slot_bytes(sbytes) {}
};

HotRefillBridge::Lease::~Lease() {
    release();
}

HotRefillBridge::Lease::Lease(Lease&& other) noexcept {
    *this = std::move(other);
}

HotRefillBridge::Lease& HotRefillBridge::Lease::operator=(Lease&& other) noexcept {
    if (this != &other) {
        release();
        state_ = std::move(other.state_);
        layer_ = other.layer_;
        generation_ = other.generation_;
        ready_slots_ = std::move(other.ready_slots_);
        slots_ = std::move(other.slots_);
        other.layer_ = 0;
        other.generation_ = 0;
    }
    return *this;
}

void HotRefillBridge::Lease::release() {
    if (!state_) return;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (layer_ < state_->readers.size() && state_->readers[layer_] > 0u) {
            --state_->readers[layer_];
        }
    }
    state_.reset();
    ready_slots_.clear();
    slots_.clear();
}

bool HotRefillBridge::Lease::valid() const {
    if (!state_) return false;
    std::lock_guard<std::mutex> lock(state_->mutex);
    moeslot::sealed::SlotLedger::Snapshot snap{layer_, generation_, ready_slots_};
    return state_->ledger.validate_snapshot(snap);
}

namespace {

struct Counter {
    double count = 0.0;
    uint64_t step = 0;
    uint64_t born = 0;
    uint32_t streak = 0;
    bool pinned = false;
};

} // namespace

struct HotRefillBridge::Impl {
    HotRefillConfig cfg;
    RepackFn repack_fn;
    DmaCopyFn dma_fn;
    std::shared_ptr<Lease::State> state;
    std::vector<Counter> counters;
    uint64_t last_step = 0;
    uint64_t last_window = UINT64_MAX;
    uint64_t spent_step = UINT64_MAX;
    uint64_t spent_bytes = 0;
    uint32_t swaps_step = 0;
    std::vector<uint32_t> swaps_layer;
    RefillStats stats;

    Impl(HotRefillConfig c, RepackFn r, DmaCopyFn d)
        : cfg(c), repack_fn(std::move(r)), dma_fn(std::move(d)),
          state(std::make_shared<Lease::State>(c.n_layers, c.slots_per_layer, c.slot_bytes, c.budget_bytes)),
          counters(static_cast<size_t>(c.n_layers) * c.n_experts),
          swaps_layer(c.n_layers, 0u) {}

    size_t idx(uint32_t layer, uint32_t expert) const {
        return static_cast<size_t>(layer) * cfg.n_experts + expert;
    }

    double decayed_score(uint32_t layer, uint32_t expert, uint64_t step) const {
        const auto& c = counters[idx(layer, expert)];
        if (step < c.step) {
            throw std::invalid_argument("hot_refill: backwards step clock");
        }
        return c.count * std::pow(cfg.decay, static_cast<double>(step - c.step));
    }
};

HotRefillBridge::HotRefillBridge(HotRefillConfig cfg, RepackFn repack_fn, DmaCopyFn dma_fn) {
    if (!cfg.n_layers || !cfg.n_experts || !cfg.slots_per_layer || !cfg.slot_bytes ||
        !cfg.window || !cfg.max_swaps_per_step || !cfg.max_swaps_per_layer ||
        !std::isfinite(cfg.decay) || cfg.decay <= 0.0 || cfg.decay >= 1.0 ||
        !std::isfinite(cfg.hysteresis) || cfg.hysteresis <= 1.0 ||
        !std::isfinite(cfg.min_score) || cfg.min_score < 0.0) {
        throw std::invalid_argument("hot_refill: invalid config");
    }
    if (cfg.n_experts > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument("hot_refill: n_experts exceeds int32 range");
    }
    if (cfg.budget_bytes == 0u) {
        const uint64_t total_slots = static_cast<uint64_t>(cfg.n_layers) * cfg.slots_per_layer;
        if (cfg.slot_bytes > std::numeric_limits<uint64_t>::max() / total_slots) {
            throw std::invalid_argument("hot_refill: budget_bytes overflow");
        }
        cfg.budget_bytes = total_slots * cfg.slot_bytes;
    }
    if (cfg.active && (!repack_fn || !dma_fn)) {
        throw std::invalid_argument("hot_refill: RepackFn and DmaCopyFn must be non-null when active");
    }
    impl_ = std::make_unique<Impl>(cfg, std::move(repack_fn), std::move(dma_fn));
}

HotRefillBridge::~HotRefillBridge() = default;
HotRefillBridge::HotRefillBridge(HotRefillBridge&&) noexcept = default;
HotRefillBridge& HotRefillBridge::operator=(HotRefillBridge&&) noexcept = default;

bool HotRefillBridge::seed(uint32_t layer, uint32_t slot, uint32_t expert) {
    if (layer >= impl_->cfg.n_layers || slot >= impl_->cfg.slots_per_layer ||
        expert >= impl_->cfg.n_experts) {
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->state->mutex);
    auto& s = *impl_->state;
    if (s.readers[layer] != 0u || s.ledger.pending(layer, slot)) return false;
    if (s.ledger.expert(layer, slot) >= 0) return false;
    for (uint32_t i = 0; i < impl_->cfg.slots_per_layer; ++i) {
        if (s.ledger.expert(layer, i) == static_cast<int32_t>(expert)) return false;
    }
    if (s.slot_bytes > s.budget_bytes - s.used_bytes) return false;

    const uint64_t ticket = s.ledger.begin_refill(layer, expert, slot);
    if (!ticket) return false;
    if (!s.ledger.complete_refill(ticket)) {
        s.ledger.evict(layer, slot);
        return false;
    }
    s.slot_ticket[layer][slot] = ticket;
    s.used_bytes += s.slot_bytes;
    impl_->counters[impl_->idx(layer, expert)].born = impl_->last_step;
    impl_->counters[impl_->idx(layer, expert)].streak = 0;
    return true;
}

void HotRefillBridge::pin(uint32_t layer, uint32_t expert) {
    if (layer >= impl_->cfg.n_layers || expert >= impl_->cfg.n_experts) {
        throw std::out_of_range("hot_refill: pin out of range");
    }
    impl_->counters[impl_->idx(layer, expert)].pinned = true;
}

void HotRefillBridge::unpin(uint32_t layer, uint32_t expert) {
    if (layer >= impl_->cfg.n_layers || expert >= impl_->cfg.n_experts) {
        throw std::out_of_range("hot_refill: unpin out of range");
    }
    impl_->counters[impl_->idx(layer, expert)].pinned = false;
}

void HotRefillBridge::observe(uint32_t layer, const std::vector<uint32_t>& experts, uint64_t step) {
    if (layer >= impl_->cfg.n_layers) {
        throw std::out_of_range("hot_refill: layer out of range");
    }
    if (step < impl_->last_step) {
        throw std::invalid_argument("hot_refill: backwards step clock");
    }
    for (uint32_t e : experts) {
        if (e >= impl_->cfg.n_experts) {
            throw std::out_of_range("hot_refill: expert out of range");
        }
    }
    impl_->last_step = step;

    std::lock_guard<std::mutex> lock(impl_->state->mutex);
    const auto& ledger = impl_->state->ledger;
    for (uint32_t e : experts) {
        auto& c = impl_->counters[impl_->idx(layer, e)];
        c.count = c.count * std::pow(impl_->cfg.decay, static_cast<double>(step - c.step)) + 1.0;
        c.step = step;
        ++impl_->stats.observations;

        bool hit = false;
        for (uint32_t s = 0; s < impl_->cfg.slots_per_layer; ++s) {
            if (ledger.ready(layer, s) && ledger.expert(layer, s) == static_cast<int32_t>(e)) {
                hit = true;
                break;
            }
        }
        if (hit) {
            ++impl_->stats.hits;
        } else {
            ++impl_->stats.misses;
        }
    }
}

HotRefillBridge::Lease HotRefillBridge::acquire_lease(uint32_t layer, const std::vector<uint32_t>& experts) const {
    if (layer >= impl_->cfg.n_layers) {
        throw std::out_of_range("hot_refill: layer out of range");
    }
    std::lock_guard<std::mutex> lock(impl_->state->mutex);
    auto& st = *impl_->state;
    Lease out;
    out.slots_.assign(experts.size(), -1);
    for (uint32_t s = 0; s < impl_->cfg.slots_per_layer; ++s) {
        if (st.ledger.pending(layer, s)) return out;
    }
    std::vector<uint32_t> ready;
    for (size_t r = 0; r < experts.size(); ++r) {
        for (uint32_t s = 0; s < impl_->cfg.slots_per_layer; ++s) {
            if (st.ledger.ready(layer, s) && st.ledger.expert(layer, s) == static_cast<int32_t>(experts[r])) {
                out.slots_[r] = static_cast<int32_t>(s);
                ready.push_back(s);
                break;
            }
        }
    }
    moeslot::sealed::SlotLedger::Snapshot snap;
    if (!st.ledger.snapshot(layer, ready, &snap)) {
        throw std::logic_error("hot_refill: snapshot failed");
    }
    ++st.readers[layer];
    out.state_ = impl_->state;
    out.layer_ = snap.layer;
    out.generation_ = snap.generation;
    out.ready_slots_ = std::move(snap.slots);
    return out;
}

std::vector<RefillSwapEvent> HotRefillBridge::plan_and_refill(uint64_t step) {
    std::vector<RefillSwapEvent> events;
    if (!impl_->cfg.active) return events;
    if (step < impl_->last_step) {
        throw std::invalid_argument("hot_refill: backwards step clock");
    }
    impl_->last_step = step;

    if (step == 0u || (step % impl_->cfg.window) != 0u) return events;

    if (impl_->spent_step != step) {
        impl_->spent_step = step;
        impl_->spent_bytes = 0;
        impl_->swaps_step = 0;
        std::fill(impl_->swaps_layer.begin(), impl_->swaps_layer.end(), 0u);
    }

    const bool new_window = (impl_->last_window != step);
    if (new_window) {
        impl_->last_window = step;
    }

    bool updated_streaks = !new_window;
    while (impl_->swaps_step < impl_->cfg.max_swaps_per_step &&
           impl_->cfg.slot_bytes <= impl_->cfg.bytes_per_step - impl_->spent_bytes) {
        struct Candidate {
            uint32_t layer = 0;
            uint32_t expert = 0;
            uint32_t slot = 0;
            int32_t evicted = -1;
            double priority = 0.0;
        };
        bool found = false;
        Candidate best;

        {
            std::lock_guard<std::mutex> lock(impl_->state->mutex);
            const auto& st = *impl_->state;
            for (uint32_t l = 0; l < impl_->cfg.n_layers; ++l) {
                const bool layer_locked = (st.readers[l] != 0u);
                bool layer_pending = false;
                for (uint32_t s = 0; s < impl_->cfg.slots_per_layer; ++s) {
                    if (st.ledger.pending(l, s)) {
                        layer_pending = true;
                        break;
                    }
                }
                const bool can_mutate_layer =
                    !layer_locked && !layer_pending && impl_->swaps_layer[l] < impl_->cfg.max_swaps_per_layer;

                // Pick best target slot in layer `l`: empty first (if within budget), else coldest movable resident.
                int32_t target_slot = -1;
                int32_t target_expert = -1;
                double target_score = 0.0;
                uint64_t target_last_use = 0;

                for (uint32_t s = 0; s < impl_->cfg.slots_per_layer; ++s) {
                    const int32_t cur_e = st.ledger.expert(l, s);
                    if (cur_e < 0) {
                        if (st.slot_bytes <= st.budget_bytes - st.used_bytes) {
                            target_slot = static_cast<int32_t>(s);
                            target_expert = -1;
                            target_score = 0.0;
                            break;
                        }
                        continue;
                    }
                    const auto& vc = impl_->counters[impl_->idx(l, static_cast<uint32_t>(cur_e))];
                    if (vc.pinned || step < vc.born || (step - vc.born) < impl_->cfg.min_residency) {
                        continue;
                    }
                    const double vscore = impl_->decayed_score(l, static_cast<uint32_t>(cur_e), step);
                    if (target_slot < 0 || vscore < target_score ||
                        (vscore == target_score && (vc.step < target_last_use ||
                                                    (vc.step == target_last_use && s < static_cast<uint32_t>(target_slot))))) {
                        target_slot = static_cast<int32_t>(s);
                        target_expert = cur_e;
                        target_score = vscore;
                        target_last_use = vc.step;
                    }
                }

                for (uint32_t e = 0; e < impl_->cfg.n_experts; ++e) {
                    auto& c = impl_->counters[impl_->idx(l, e)];
                    bool resident = false;
                    for (uint32_t s = 0; s < impl_->cfg.slots_per_layer; ++s) {
                        if (st.ledger.expert(l, s) == static_cast<int32_t>(e)) {
                            resident = true;
                            break;
                        }
                    }
                    if (resident) {
                        if (!updated_streaks) c.streak = 0;
                        continue;
                    }
                    if (target_slot < 0) {
                        if (!updated_streaks) c.streak = 0;
                        continue;
                    }
                    const double cand_score = impl_->decayed_score(l, e, step);
                    const bool worthwhile =
                        (cand_score >= impl_->cfg.min_score) &&
                        (cand_score > impl_->cfg.hysteresis * target_score);
                    if (!updated_streaks) {
                        c.streak = worthwhile ? std::min(c.streak + 1u, std::max(1u, impl_->cfg.min_streak)) : 0u;
                    }
                    if (!worthwhile || c.streak < impl_->cfg.min_streak) continue;
                    if (!can_mutate_layer) {
                        if (layer_locked) ++impl_->stats.deferred_by_lease;
                        continue;
                    }
                    const double prio = cand_score - target_score;
                    if (!found || prio > best.priority) {
                        found = true;
                        best = Candidate{l, e, static_cast<uint32_t>(target_slot), target_expert, prio};
                    }
                }
            }
        }
        updated_streaks = true;

        if (!found) break;

        uint64_t ticket = 0;
        uint64_t gen = 0;
        int32_t evicted_expert = -1;
        bool reserved_new_slot = false;
        {
            std::lock_guard<std::mutex> lock(impl_->state->mutex);
            auto& st = *impl_->state;
            if (st.readers[best.layer] != 0u || st.ledger.pending(best.layer, best.slot)) {
                ++impl_->stats.deferred_by_lease;
                break;
            }
            evicted_expert = st.ledger.expert(best.layer, best.slot);
            if (evicted_expert < 0 && st.slot_bytes > st.budget_bytes - st.used_bytes) {
                break;
            }
            ticket = st.ledger.begin_refill(best.layer, best.expert, best.slot);
            if (!ticket) break;
            gen = st.ledger.generation(best.layer);
            st.slot_ticket[best.layer][best.slot] = ticket;
            if (evicted_expert < 0) {
                st.used_bytes += st.slot_bytes;
                reserved_new_slot = true;
            }
        }

        ++impl_->stats.swaps_attempted;
        RefillSwapEvent ev;
        ev.layer = best.layer;
        ev.expert = best.expert;
        ev.slot = best.slot;
        ev.evicted_expert = evicted_expert;
        ev.generation = gen;
        ev.ticket = ticket;
        ev.bytes = impl_->cfg.slot_bytes;

        RepackResult rres;
        bool repack_threw = false;
        try {
            RefillOpRequest req{best.layer, best.expert, best.slot, evicted_expert, gen, ticket, impl_->cfg.slot_bytes};
            rres = impl_->repack_fn(req);
        } catch (const std::exception& ex) {
            repack_threw = true;
            ev.reason = ex.what();
        } catch (...) {
            repack_threw = true;
            ev.reason = "repack threw";
        }

        if (repack_threw || !rres.ok || rres.bytes != impl_->cfg.slot_bytes) {
            std::lock_guard<std::mutex> lock(impl_->state->mutex);
            auto& st = *impl_->state;
            if (st.slot_ticket[best.layer][best.slot] == ticket && st.ledger.pending(best.layer, best.slot)) {
                if (st.ledger.evict(best.layer, best.slot)) {
                    st.used_bytes = (st.used_bytes >= st.slot_bytes) ? (st.used_bytes - st.slot_bytes) : 0u;
                }
                st.slot_ticket[best.layer][best.slot] = 0u;
            }
            ++impl_->stats.swaps_failed;
            if (ev.reason.empty()) {
                ev.reason = rres.error.empty() ? "repack failed or size mismatch" : rres.error;
            }
            events.push_back(std::move(ev));
            break;
        }

        DmaCopyResult dres;
        bool dma_threw = false;
        try {
            DmaCopyRequest dreq{best.layer, best.expert, best.slot, gen, ticket, rres.dst_addr, impl_->cfg.slot_bytes};
            dres = impl_->dma_fn(dreq);
        } catch (const std::exception& ex) {
            dma_threw = true;
            ev.reason = ex.what();
        } catch (...) {
            dma_threw = true;
            ev.reason = "dma copy threw";
        }

        bool committed = false;
        bool stale = false;
        {
            std::lock_guard<std::mutex> lock(impl_->state->mutex);
            auto& st = *impl_->state;
            const bool gen_match = !dma_threw && dres.ok && (dres.generation == gen) &&
                                   (st.ledger.generation(best.layer) == gen);
            if (gen_match && st.ledger.complete_refill(ticket)) {
                committed = true;
                auto& nc = impl_->counters[impl_->idx(best.layer, best.expert)];
                nc.born = step;
                nc.streak = 0;
                ++impl_->stats.swaps_committed;
                impl_->stats.bytes_copied += impl_->cfg.slot_bytes;
                if (evicted_expert >= 0) ++impl_->stats.evictions;
                impl_->spent_bytes += impl_->cfg.slot_bytes;
                ++impl_->swaps_step;
                ++impl_->swaps_layer[best.layer];
            } else {
                stale = !dma_threw && dres.ok && ((dres.generation != gen) || (st.ledger.generation(best.layer) != gen));
                if (!dma_threw && !dres.ok && dres.generation != 0u && dres.generation != gen) stale = true;
                if (st.slot_ticket[best.layer][best.slot] == ticket && st.ledger.pending(best.layer, best.slot)) {
                    if (st.ledger.evict(best.layer, best.slot)) {
                        st.used_bytes = (st.used_bytes >= st.slot_bytes) ? (st.used_bytes - st.slot_bytes) : 0u;
                    }
                    st.slot_ticket[best.layer][best.slot] = 0u;
                } else if (!reserved_new_slot) {
                    // Slot was already evicted externally while DMA was in flight; stale rejection.
                    stale = true;
                }
                if (stale) ++impl_->stats.stale_rejections;
                ++impl_->stats.swaps_failed;
                if (ev.reason.empty()) {
                    ev.reason = stale ? "stale generation rejected" : (dres.error.empty() ? "dma failed" : dres.error);
                }
            }
        }
        ev.committed = committed;
        ev.stale_rejected = stale;
        events.push_back(std::move(ev));
        if (!committed) break;
    }

    return events;
}

bool HotRefillBridge::invalidate_slot(uint32_t layer, uint32_t slot) {
    if (layer >= impl_->cfg.n_layers || slot >= impl_->cfg.slots_per_layer) return false;
    std::lock_guard<std::mutex> lock(impl_->state->mutex);
    auto& st = *impl_->state;
    const bool had_binding = (st.ledger.expert(layer, slot) >= 0) || st.ledger.pending(layer, slot);
    if (!st.ledger.evict(layer, slot)) return false;
    st.slot_ticket[layer][slot] = 0u;
    if (had_binding && st.used_bytes >= st.slot_bytes) {
        st.used_bytes -= st.slot_bytes;
    }
    return true;
}

uint64_t HotRefillBridge::generation(uint32_t layer) const {
    std::lock_guard<std::mutex> lock(impl_->state->mutex);
    return impl_->state->ledger.generation(layer);
}

int32_t HotRefillBridge::slot_of(uint32_t layer, uint32_t expert) const {
    if (layer >= impl_->cfg.n_layers || expert >= impl_->cfg.n_experts) return -1;
    std::lock_guard<std::mutex> lock(impl_->state->mutex);
    for (uint32_t s = 0; s < impl_->cfg.slots_per_layer; ++s) {
        if (impl_->state->ledger.ready(layer, s) &&
            impl_->state->ledger.expert(layer, s) == static_cast<int32_t>(expert)) {
            return static_cast<int32_t>(s);
        }
    }
    return -1;
}

int32_t HotRefillBridge::expert_at(uint32_t layer, uint32_t slot) const {
    std::lock_guard<std::mutex> lock(impl_->state->mutex);
    return impl_->state->ledger.expert(layer, slot);
}

std::vector<int32_t> HotRefillBridge::slot_table(uint32_t layer) const {
    if (layer >= impl_->cfg.n_layers) {
        throw std::out_of_range("hot_refill: layer out of range");
    }
    std::lock_guard<std::mutex> lock(impl_->state->mutex);
    std::vector<int32_t> out(impl_->cfg.slots_per_layer, -1);
    for (uint32_t s = 0; s < impl_->cfg.slots_per_layer; ++s) {
        if (impl_->state->ledger.ready(layer, s)) {
            out[s] = impl_->state->ledger.expert(layer, s);
        }
    }
    return out;
}

double HotRefillBridge::score(uint32_t layer, uint32_t expert, uint64_t step) const {
    if (layer >= impl_->cfg.n_layers || expert >= impl_->cfg.n_experts) {
        throw std::out_of_range("hot_refill: score index out of range");
    }
    return impl_->decayed_score(layer, expert, step);
}

const HotRefillConfig& HotRefillBridge::config() const {
    return impl_->cfg;
}

const RefillStats& HotRefillBridge::stats() const {
    return impl_->stats;
}

uint64_t HotRefillBridge::resident_bytes() const {
    std::lock_guard<std::mutex> lock(impl_->state->mutex);
    return impl_->state->used_bytes;
}

bool HotRefillBridge::check_invariants() const {
    std::lock_guard<std::mutex> lock(impl_->state->mutex);
    const auto& st = *impl_->state;
    uint64_t accounted = 0;
    for (uint32_t l = 0; l < impl_->cfg.n_layers; ++l) {
        std::set<int32_t> seen;
        for (uint32_t s = 0; s < impl_->cfg.slots_per_layer; ++s) {
            const int32_t e = st.ledger.expert(l, s);
            const bool pend = st.ledger.pending(l, s);
            const bool rdy = st.ledger.ready(l, s);
            if (pend && rdy) return false;
            if (e < 0) {
                if (pend || rdy) return false;
                continue;
            }
            if (!pend && !rdy) return false;
            if (!seen.insert(e).second) return false;
            accounted += st.slot_bytes;
        }
    }
    return accounted == st.used_bytes && st.used_bytes <= st.budget_bytes;
}

} // namespace vegajet::promo
