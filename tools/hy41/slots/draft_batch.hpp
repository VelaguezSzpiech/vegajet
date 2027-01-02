// SPDX-License-Identifier: AGPL-3.0-only
// One-shot prepared DFly2.1 launch batches. No generation can borrow a prior
// request's program. Issuing launches and hardware fencing remain the engine's job.
#pragma once
#include "pages.hpp"
#include "core/hy41_draft_engine.hpp"

#include <cmath>
#include <set>

namespace vegajet::hy41::slots {
struct DraftSlot {
    Handle handle;
    draft::EngineDraft* engine;
    uint32_t position, row, bonus;
};

class DraftBatch {
    struct Entry {
        Handle handle;
        draft::EngineDraft snapshot;
        draft::EngineDraft::Ready ready;
    };
    std::vector<Entry> prepared_;

    static bool equal(const draft::DraftAlloc& a, const draft::DraftAlloc& b) {
        return a.lo == b.lo && a.hi == b.hi && a.name == b.name;
    }
    static bool unchanged(const draft::EngineDraft& a, const draft::EngineDraft& b) {
        // Including padding is conservative. A false miss is safe.
        static_assert(std::is_trivially_copyable_v<draft::ArmSw>);
        if (!a.started || !b.started || a.arm != b.arm || std::memcmp(&a.sw, &b.sw, sizeof(a.sw)) ||
            a.context != b.context || a.positions != b.positions || a.tag != b.tag || a.filled != b.filled ||
            a.pool_list != b.pool_list || !std::isfinite(b.limit) || b.limit < 0 || b.limit > 1) return false;
        for (size_t r = 0; r < kCards; ++r) {
            const auto& x = a.c[r];
            const auto& y = b.c[r];
            if (x.weights8 != y.weights8 || x.head_q != y.head_q || x.weights != y.weights ||
                x.output != y.output || x.scratch != y.scratch || x.emb_init != y.emb_init ||
                x.emb_work != y.emb_work || x.embd != y.embd || x.rope != y.rope ||
                x.pools != y.pools || x.picked != y.picked || x.status != y.status ||
                x.stamp != y.stamp || x.inbox != y.inbox || x.cache_bytes != y.cache_bytes ||
                x.out_bytes != y.out_bytes || !std::ranges::equal(x.hidden, y.hidden) ||
                !std::ranges::equal(x.cache, y.cache) || std::memcmp(x.region, y.region, sizeof(x.region)) ||
                !equal(x.box, y.box) || !std::ranges::equal(x.allocs, y.allocs, equal)) return false;
        }
        return true;
    }
    static bool disjoint(const draft::EngineDraft& a, const draft::EngineDraft& b) {
        for (size_t r = 0; r < kCards; ++r) {
            for (const auto& x : a.c[r].allocs) {
                for (const auto& y : b.c[r].allocs) {
                    if (x.lo >= y.hi || y.lo >= x.hi) continue;
                    // Identical immutable weights may be resident just once.
                    if (equal(x, y) && (x.name == "weights" || x.name == "weights Q8_0" ||
                        x.name == "output" || x.name == "output int8" || x.name == "token_embd")) continue;
                    return false;
                }
            }
        }
        return true;
    }

public:
    using Plans = std::vector<draft::LaunchPlan>;
    // No repeated use of cell tags, status or inbox storage across active slots.
    // The owner supplies a generation probe for its active-request table.
    template<typename Live>
    bool prepare(std::span<const DraftSlot> slots, Live live) {
        prepared_.clear();
        if (slots.empty() || slots.size() > 8) return false;
        std::set<uint32_t> distinct;
        std::vector<Entry> pending;
        pending.reserve(slots.size());
        for (const auto& s : slots) {
            if (!s.engine || !live(s.handle) || !distinct.insert(s.handle.slot).second ||
                !s.engine->started || s.position >= kMaxContext || s.engine->positions > kMaxContext ||
                s.row >= far::kRowsMax || !s.engine->can(s.position) ||
                !std::isfinite(s.engine->limit) || s.engine->limit < 0 || s.engine->limit > 1) return false;
            for (const auto& prev : pending)
                if (!disjoint(prev.snapshot, *s.engine)) return false;
            Entry e{s.handle, *s.engine, {}};
            if (!e.snapshot.prepare(s.position, s.row, e.ready)) return false;
            pending.push_back(std::move(e));
        }
        prepared_ = std::move(pending);
        return true;
    }

    template<typename Live>
    std::optional<Plans> take(std::span<const DraftSlot> slots, Live live) {
        std::vector<Entry> pending;
        pending.swap(prepared_);  // discard the entire batch after any failed check
        if (slots.empty() || slots.size() != pending.size()) return {};
        Plans result;
        result.reserve(slots.size());
        for (size_t i = 0; i < slots.size(); ++i) {
            const auto& s = slots[i];
            auto& e = pending[i];
            if (!s.engine || e.handle != s.handle || !live(s.handle) || !unchanged(e.snapshot, *s.engine))
                return {};
            e.snapshot.limit = s.engine->limit;
            if (!e.snapshot.take(e.ready, s.position, s.bonus, s.row)) return {};
            result.push_back(std::move(e.ready.plan));
        }
        for (size_t i = 0; i < slots.size(); ++i) {
            auto& destination = *slots[i].engine;
            const auto& e = pending[i].snapshot;
            destination.tag = e.tag;
            destination.conf_at = e.conf_at;
            destination.hidden_at = e.hidden_at;
            destination.checked = e.checked;
        }
        return result;
    }
};

// Rank-ordered low-rank correction across independent slots. No cross-slot
// reduction, early rejection stops only that slot, next embedding reads the
// preceding winner. A backend can batch the projection of all rows in a wave.
struct Correction {
    uint32_t bonus, max_proposals;
    float threshold;
};
struct Pick {
    uint32_t token;
    float confidence;
};
struct CorrectionRow {
    uint32_t slot, predecessor;
    std::array<float, draft::kLcRank> values;
};
struct Partials {
    std::array<std::array<float, draft::kLcRank>, kCards> rank;
    float scale;
};

template<typename MakePartials, typename Project>
inline std::vector<std::vector<Pick>> correct(std::span<const Correction> slots,
                                             MakePartials partials, Project project) {
    if (slots.empty() || slots.size() > 8) throw std::invalid_argument("invalid active slots");
    std::vector<std::vector<Pick>> accepted(slots.size());
    std::vector<float> p(slots.size(), 1);
    for (const auto& c : slots)
        if (c.bonus >= kVocab || !c.max_proposals || c.max_proposals >= far::kRowsMax ||
            !std::isfinite(c.threshold) || c.threshold < 0 || c.threshold > 1)
            throw std::invalid_argument("invalid correction shape");
    for (uint32_t j = 0; j + 1 < far::kRowsMax; ++j) {
        std::vector<CorrectionRow> active;
        for (uint32_t i = 0; i < slots.size(); ++i) {
            if (j >= slots[i].max_proposals || p[i] < slots[i].threshold) continue;
            const auto prev = j ? accepted[i].back().token : slots[i].bonus;
            const Partials sums = partials(i, j, prev);
            CorrectionRow row{i, prev, {}};
            for (size_t k = 0; k < row.values.size(); ++k) {
                const auto x = (sums.rank[0][k] + sums.rank[1][k]) + sums.rank[2][k];
                row.values[k] = x * sums.scale;
                if (!std::isfinite(row.values[k])) throw std::invalid_argument("nonfinite correction");
            }
            active.push_back(row);
        }
        if (active.empty()) break;
        const auto picks = project(j, std::span<const CorrectionRow>(active));
        if (picks.size() != active.size()) throw std::invalid_argument("partial projection");
        for (size_t r = 0; r < active.size(); ++r) {
            const auto i = active[r].slot;
            const Pick& pick = picks[r];
            if (pick.token >= kVocab || !std::isfinite(pick.confidence) ||
                pick.confidence < 0 || pick.confidence > 1) throw std::invalid_argument("invalid projection");
            p[i] *= pick.confidence;
            if (p[i] >= slots[i].threshold) accepted[i].push_back(pick);
        }
    }
    return accepted;
}
}  // namespace vegajet::hy41::slots
