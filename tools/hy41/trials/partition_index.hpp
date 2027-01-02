// SPDX-License-Identifier: AGPL-3.0-only
// D09: partition index search per rank then stable global merge vs current search.
//
// Exact ordering: score descending, ties by position ascending. Partitioning may be
// arbitrary and uneven (contiguous, striped or skewed); candidate output must equal
// the global reference item for item. Scratch and scan metrics are counted, and the
// candidate reports occupancy evidence; the wrapper refuses partitioned search when
// occupancy is not demonstrated.
#pragma once
#include "common.hpp"
#include "trial_config.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::hy41::trials {

struct IndexItem {
    float score = 0.0f;
    uint32_t pos = 0;
    bool operator==(const IndexItem& o) const { return pos == o.pos && fbits(score) == fbits(o.score); }
};

struct D09Config {
    uint32_t ranks = kCards;
    uint64_t min_rank_items = 1;
    double max_imbalance = 4.0;
    bool require_occupancy = true; // disable only for direct offline algorithm tests
    bool measured_occupancy_ok = false; // balance alone is not device evidence
};

struct OccupancyEvidence {
    uint32_t ranks = 0;
    uint32_t active_ranks = 0;
    uint32_t min_partition = 0;
    uint32_t max_partition = 0;
    double imbalance = 0.0;
    bool ranks_all_active = false;
    bool balanced = false;
    bool ok = false;
    uint32_t compare_count = 0;
};

struct IndexSearchResult {
    std::vector<IndexItem> top;
    bool valid = true;
    bool partitioned = false;
    bool used_occupancy_fallback = false;
    std::string err;
    uint64_t scanned = 0;
    uint64_t comparisons = 0;
    uint64_t scratch_bytes = 0;
    uint64_t local_kept = 0;
    OccupancyEvidence occupancy;
    std::vector<uint32_t> local_counts;
};

struct PartitionPlan {
    // Each rank owns a list of global positions. Must partition [0, n) exactly once.
    std::vector<std::vector<uint32_t>> ranks;
    static PartitionPlan contiguous(uint32_t n, uint32_t ranks, uint32_t skew_rank = UINT32_MAX, uint32_t skew_pct = 0) {
        PartitionPlan p;
        p.ranks.resize(ranks);
        if (ranks == 0 || skew_pct>100 || (skew_rank!=UINT32_MAX && skew_rank>=ranks)) return {};
        if (skew_rank == UINT32_MAX || skew_pct == 0) {
            for (uint32_t r = 0; r < ranks; ++r) {
                const uint32_t a = uint32_t((uint64_t(n) * r) / ranks);
                const uint32_t b = uint32_t((uint64_t(n) * (r + 1)) / ranks);
                for (uint32_t i = a; i < b; ++i) p.ranks[r].push_back(i);
            }
        } else {
            // Give skew_rank skew_pct percent of the whole range; split the rest evenly.
            const uint32_t big = uint32_t((uint64_t(n) * skew_pct) / 100u);
            const uint32_t rest = n - big;
            uint32_t cur = 0;
            for (uint32_t r = 0; r < ranks; ++r) {
                uint32_t take = 0;
                if (r == skew_rank) take = big;
                else {
                    const uint32_t remaining_non_skew = ranks - 1u;
                    const uint32_t idx = r < skew_rank ? r : r - 1u;
                    const uint32_t a = uint32_t((uint64_t(rest) * idx) / std::max<uint32_t>(1, remaining_non_skew));
                    const uint32_t b = uint32_t((uint64_t(rest) * (idx + 1u)) / std::max<uint32_t>(1, remaining_non_skew));
                    for (uint32_t i = 0; i < b - a; ++i) p.ranks[r].push_back(cur++);
                    continue;
                }
                for (uint32_t i = 0; i < take; ++i) p.ranks[r].push_back(cur++);
            }
            // Any tail due to rounding goes to the last rank.
            while (cur < n) p.ranks[ranks - 1u].push_back(cur++);
        }
        return p;
    }
    static PartitionPlan striped(uint32_t n, uint32_t ranks) {
        PartitionPlan p;
        if (!ranks) return p;
        p.ranks.resize(ranks);
        for (uint32_t i = 0; i < n; ++i) p.ranks[i % p.ranks.size()].push_back(i);
        return p;
    }
};

inline bool item_better(const IndexItem& a, const IndexItem& b) {
    // Native vj_hy41_best.hiph::ordered distinguishes +0 from -0.
    const auto key=[](float x) {
        const uint32_t bits=fbits(x);
        return bits ^ ((bits>>31) ? UINT32_MAX : 0x80000000u);
    };
    const auto x=key(a.score), y=key(b.score);
    return x==y ? a.pos<b.pos : x>y;
}
inline bool validate_scores(const std::vector<float>& scores, std::string& err) {
    for (size_t i = 0; i < scores.size(); ++i) {
        if (!std::isfinite(scores[i])) { err = "non-finite score at position " + std::to_string(i); return false; }
    }
    return true;
}

inline IndexSearchResult index_search_reference(const std::vector<float>& scores, uint32_t k) {
    IndexSearchResult r;
    if (!validate_scores(scores, r.err)) { r.valid = false; return r; }
    const uint32_t n = uint32_t(scores.size());
    const uint32_t kk = std::min(k, n);
    std::vector<IndexItem> items(n);
    for (uint32_t i = 0; i < n; ++i) items[i] = {scores[i], i};
    uint64_t cmp = 0;
    auto better = [&](const IndexItem& a, const IndexItem& b) { ++cmp; return item_better(a, b); };
    if (kk > 0 && kk < n) std::partial_sort(items.begin(), items.begin() + kk, items.end(), better);
    else if (kk > 1 && kk == n) std::sort(items.begin(), items.end(), better);
    r.top.assign(items.begin(), items.begin() + kk);
    r.scanned = n;
    r.comparisons = cmp;
    r.scratch_bytes = uint64_t(kk) * sizeof(IndexItem) + uint64_t(n) * sizeof(IndexItem);
    return r;
}

inline OccupancyEvidence occupancy_evidence(const PartitionPlan& plan, const D09Config& cfg, uint64_t* scratch_bytes) {
    OccupancyEvidence e;
    e.ranks = cfg.ranks;
    e.min_partition = UINT32_MAX;
    e.max_partition = 0;
    for (const auto& v : plan.ranks) {
        const uint32_t sz = uint32_t(v.size());
        e.max_partition = std::max(e.max_partition, sz);
        e.min_partition = std::min(e.min_partition, sz);
        if (sz > 0) ++e.active_ranks;
    }
    if (plan.ranks.empty()) e.min_partition = 0;
    if (e.min_partition == UINT32_MAX) e.min_partition = 0;
    e.ranks_all_active = plan.ranks.size()==cfg.ranks && e.active_ranks == cfg.ranks && cfg.ranks > 0;
    e.imbalance = e.min_partition > 0 ? double(e.max_partition) / double(e.min_partition) : 1e9;
    e.balanced = e.imbalance <= cfg.max_imbalance;
    e.ok = cfg.measured_occupancy_ok && e.ranks_all_active && e.balanced && e.min_partition >= cfg.min_rank_items;
    if (scratch_bytes) *scratch_bytes = 0;
    return e;
}

// Direct partitioned search (always exact if plan is a valid partition). Reports
// occupancy evidence but does not itself fall back; d09_search() enforces the gate.
inline IndexSearchResult index_search_partitioned(const std::vector<float>& scores, uint32_t k,
                                                  const PartitionPlan& plan, const D09Config& cfg) {
    IndexSearchResult r;
    if (!cfg.ranks || plan.ranks.size()!=cfg.ranks) { r.valid=false; r.err="rank count"; return r; }
    r.partitioned = true;
    if (!validate_scores(scores, r.err)) { r.valid = false; return r; }
    const uint32_t n = uint32_t(scores.size());
    const uint32_t kk = std::min(k, n);
    std::vector<uint8_t> seen(n, 0);
    uint64_t cmp = 0;
    auto better = [&](const IndexItem& a, const IndexItem& b) { ++cmp; return item_better(a, b); };
    std::vector<std::vector<IndexItem>> local(plan.ranks.size());
    uint64_t scratch = seen.capacity() + local.capacity()*sizeof(std::vector<IndexItem>);
    uint64_t scanned = 0;
    for (size_t rank = 0; rank < plan.ranks.size(); ++rank) {
        const auto& idxs = plan.ranks[rank];
        std::vector<IndexItem> items;
        items.reserve(idxs.size());
        for (uint32_t pos : idxs) {
            if (pos >= n) { r.valid = false; r.err = "partition position out of range"; return r; }
            if (seen[pos]) { r.valid = false; r.err = "overlapping partition position"; return r; }
            seen[pos] = 1;
            items.push_back({scores[pos], pos});
            ++scanned;
        }
        const uint32_t keep = std::min<uint32_t>(kk, uint32_t(items.size()));
        if (keep > 0 && keep < items.size()) std::partial_sort(items.begin(), items.begin() + keep, items.end(), better);
        else if (keep > 1 && keep == items.size()) std::sort(items.begin(), items.end(), better);
        items.resize(keep);
        scratch += items.capacity() * sizeof(IndexItem); // resize does not free capacity
        local[rank] = std::move(items);
    }
    for (uint32_t i = 0; i < n; ++i) if (!seen[i]) { r.valid = false; r.err = "partition misses position"; return r; }
    // Stable k-way merge in rank order with the exact comparator.
    std::vector<IndexItem> merged;
    merged.reserve(kk);
    std::vector<size_t> heads(local.size(), 0);
    while (merged.size() < kk) {
        size_t best = local.size();
        for (size_t rank = 0; rank < local.size(); ++rank) {
            if (heads[rank] >= local[rank].size()) continue;
            if (best == local.size() || better(local[rank][heads[rank]], local[best][heads[best]])) best = rank;
        }
        if (best == local.size()) break;
        merged.push_back(local[best][heads[best]++]);
    }
    scratch += merged.capacity()*sizeof(IndexItem) + heads.capacity()*sizeof(size_t) + local.size()*sizeof(uint32_t);
    r.top = std::move(merged);
    r.scanned = scanned;
    r.comparisons = cmp;
    r.scratch_bytes = scratch;
    r.local_counts.resize(local.size());
    for (size_t i = 0; i < local.size(); ++i) { r.local_counts[i] = uint32_t(local[i].size()); r.local_kept += local[i].size(); }
    r.occupancy = occupancy_evidence(plan, cfg, nullptr);
    r.occupancy.compare_count = uint32_t(cmp);
    return r;
}

inline IndexSearchResult d09_search(const TrialFlags& flags, const std::vector<float>& scores, uint32_t k,
                                    const PartitionPlan& plan, const D09Config& cfg = {}) {
    if (!flags.d09) return index_search_reference(scores, k);
    auto evidence = occupancy_evidence(plan,cfg,nullptr);
    if (cfg.require_occupancy && !evidence.ok) {
        // Occupancy evidence is insufficient: do not use partitioned search.
        IndexSearchResult ref = index_search_reference(scores, k);
        ref.used_occupancy_fallback = true;
        ref.occupancy = evidence;
        return ref;
    }
    return index_search_partitioned(scores,k,plan,cfg);
}

}  // namespace vegajet::hy41::trials
