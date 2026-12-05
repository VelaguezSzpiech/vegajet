// SPDX-License-Identifier: AGPL-3.0-only
// Bandwidth-proportional tensor-parallel planning on top of core/sharder: measured per-card bandwidth becomes
// normalized weights, the row plan chooses between output-row and split-K sharding, and the head splits keep
// whole (GQA-integral) attention heads per rank.
//
// Why weights: on this rig (3x MI50) the cards stream 34.61 / 30.71 / 34.68 % of the aggregate HBM2 bandwidth
// (the card on bus 45 sits in an x8 slot), so an even 1/3 split leaves the faster cards starved. Rows are
// apportioned in 32-row quant-block units by largest remainder (shard::apportion), which is the granularity the
// b=32 weight layout needs; the legal MoE FF split at TP=3 is 352 / 320 / 352 rows out of 1024. Passing unit=64
// gives 64-aligned slices for the 64-tile kernels (320 / 320 / 384 rows out of 1024) at a coarser balance.
//
// Why split-K: a projection's output rows are the workgroups of the tiled kernel, so a rank that owns fewer than
// min_rows_per_rank of them cannot fill the GPU (60 CUs x 4 resident workgroups = 240). When the row budget is
// small no apportionment can fix that -- 512 FF rows are only 16 units of 32, i.e. 5 / 5 / 6 units, so some rank
// always ends up at 160 rows. Those layers shard the reduction dimension instead: every rank keeps all output
// rows and a contiguous slice of K in 32-column units, and one partial-sum all-reduce in rank order finishes the
// dot product. Same bytes streamed, every CU busy, summation order still deterministic.
#pragma once

#include "core/sharder.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::hw {
struct Profile;  // core/hw_profile.hpp: only the loader that reads measured bandwidth needs the definition
}  // namespace vegajet::hw

namespace vegajet::tpshare {

// Smallest output-row count that fills an MI50: 60 CUs x 4 resident workgroups.
constexpr uint32_t kMinRowsPerRank = 240;

// Normalized measured bandwidth per rank (sum == 1), in the order of `gpus`. A card that is missing from the
// profile, has no usable bw_gbs (<= 0 or non-finite), or a zero total falls back to equal weights 1/n each and
// writes the reason into `why`; `why` is cleared and left empty on the measured path.
std::vector<double> bandwidth_weights(const hw::Profile& profile, const std::vector<uint32_t>& gpus,
                                      std::string* why = nullptr);

// Row plan for one projection. rows = output rows, cols = reduction length of the underlying tensor.
struct RowPlan {
    // split_k == false: contiguous output-row ranges in `unit` multiples (32-row quant blocks), last one
    //                  truncated at `rows`.
    // split_k == true:  contiguous reduction (column) ranges in `unit` multiples, truncated at `cols`; every
    //                  rank computes all `rows` output rows, so the caller replicates the row axis.
    std::vector<shard::Range> ranges;
    bool split_k = false;
    uint32_t k_parts = 1;  // ranks taking part in the reduction split; 1 when not split
};

// Bandwidth-proportional rows, falling back to split-K when the per-rank output would be below
// min_rows_per_rank. Every rank gets at least one `unit` when the dimension has at least that many units; when
// neither dimension can give one unit per rank the row split is kept as-is (some rank owns nothing) instead of
// inventing a split that is not there. A zero weight can still be handed one unit: the contract is "no idle rank
// while there is work to spread", and a rank with a slice can be corrected by the caller.
RowPlan plan_rows(uint64_t rows, uint64_t cols, const std::vector<double>& w, uint32_t unit = shard::kRowUnit,
                  uint32_t min_rows_per_rank = kMinRowsPerRank);

// Whole heads per rank, proportional to w (largest remainder, ties to the lower rank). The sum is exactly
// `heads`, and every rank gets at least one head whenever heads >= ranks.
std::vector<uint32_t> split_heads_weighted(uint32_t heads, const std::vector<double>& w);

// Per-rank query / KV head counts for a GQA geometry. q heads per KV group is q_heads / kv_heads, so a rank's
// query count always stays an integral multiple of its KV count.
struct QkvSplit {
    std::vector<uint32_t> q;   // query heads per rank
    std::vector<uint32_t> kv;  // KV heads per rank
    uint32_t group = 0;        // q_heads / kv_heads
};

// Splits KV heads by bandwidth and lets the query heads follow (q[i] = kv[i] * group), so GQA stays exact and
// the KV cache is never duplicated: sum(kv) == kv_heads and sum(q) == q_heads. Infeasible geometries return
// false with a reason instead of a silent replication -- a KV head owned by two ranks doubles that head's cache
// on both and makes the plan's byte accounting wrong. 16Q/2KV over 3 ranks is the canonical case: two KV heads
// cannot cover three ranks, so the caller either drops to 2 ranks or uses shard::plan_attention, which owns the
// GQA boundary replication and reports it in AttnGpuShard::replicated_kv. Also refused: q_heads not a multiple
// of kv_heads (no integral q/kv group), zero heads, and a null output.
bool split_q_kv(uint32_t q_heads, uint32_t kv_heads, const std::vector<double>& w, QkvSplit* out,
                std::string* why = nullptr);

}  // namespace vegajet::tpshare
