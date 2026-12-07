// SPDX-License-Identifier: AGPL-3.0-only
// Bandwidth-proportional asymmetric tensor parallelism. Work is apportioned in b=32-row units so faster GPUs get
// proportionally more rows, experts or heads. Two exact allocators are offered: the largest-remainder (Hamilton)
// method, which balances the sum of the remainders and is the historical default of the head / group / expert
// splits, and minimax (water-filling), which balances the slowest rank's load and is what the TP planner uses.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::shard {

constexpr uint32_t kRowUnit = 32;  // b = 32 quant-block aligned row granularity

// Largest-remainder apportionment of `units` across weights (ties -> lower rank). Sum is exact.
std::vector<uint64_t> apportion(uint64_t units, const std::vector<double>& weights);

// Exact minimax (water-filling) apportionment of `tiles` across ranks, minimising the slowest rank's load
// max_r t_r / R_r. Largest-remainder above minimises the sum of the remainders, not the maximum per-rank load, so
// on an asymmetric rig it hands the extra tile to a fast card that is not the bottleneck. This one does not:
//   t_r = floor(T * R_r / sum R), rem = T - sum t_r
//   repeat rem times: r* = argmin_r ((t_r + 1) / R_r)   (ties -> largest R_r, then smallest rank index), t_{r*}++
// Sum is exact and the result is permutation-stable apart from the documented tie-break: every floor loses
// strictly less than one tile, so the floors are at most P - 1 tiles short and rem < P. That bound is what the
// implementation relies on -- only the rank that was just bumped has a changed key and it can only grow, so a heap
// gives the next winner in log P and the whole apportionment is O(P log P) after the O(P) floors, never O(T).
// A rank measured at zero bandwidth never receives a tile while any rank with R > 0 can still take one (its
// candidate (t + 1) / 0 is +inf); a negative or non-finite weight is treated as zero. tiles == 0 and P == 0
// return an all-zero / empty vector.
std::vector<uint64_t> minimax_tiles(uint64_t tiles, const std::vector<double>& bw);

struct Range { uint64_t begin = 0, end = 0; uint64_t size() const { return end - begin; } };

// minimax_tiles in element units: `rows` elements cut into tiles of `quantum` (the alignment lcm(q_tile, q_quant));
// the returned ranges are contiguous, non-overlapping, cover [0, rows) in rank order, and every boundary is a
// multiple of `quantum` except the last, which is clamped to `rows` when rows is not a whole number of quanta.
std::vector<Range> minimax_rows(uint64_t rows, uint64_t quantum, const std::vector<double>& bw);

// Which exact allocator a discrete bandwidth-proportional split (heads, GDN groups, whole experts) uses. Both give
// the requested unit count exactly and both are order-stable; they differ only in who receives the leftover units:
// Hamilton balances the remainders, Minimax balances the slowest rank's load.
enum class Alloc : uint8_t { Hamilton = 0, Minimax = 1 };

// Splits `rows` into contiguous per-GPU ranges, multiples of `row_unit` (default kRowUnit=32; pass 16 for
// TP=3 expert_ff=512 balance) except the last non-empty one.
std::vector<Range> split_rows(uint64_t rows, const std::vector<double>& bw, uint32_t row_unit = kRowUnit);
// Splits whole experts (MoE expert parallel) across GPUs.
std::vector<Range> split_experts(uint64_t n_experts, const std::vector<double>& bw);

// Explicit head split: contiguous per-rank head ranges proportional to bw with one head per unit, for any head
// count and any rank count (a rank may end up with zero heads). Sum == n_heads, no gaps, no overlaps. This is the
// whole rule: no model-shape special cases, no minimum heads per rank.
std::vector<Range> split_heads(uint64_t n_heads, const std::vector<double>& bw);
// The same split with equal weights: what a persistent projection with a hard per-rank head bound needs.
std::vector<Range> split_heads_even(uint64_t n_heads, size_t n_ranks);

enum class AttnShardMode : uint32_t {
    HeadParallel = 0,     // q heads split, each GPU holds the KV heads its q heads need
    SequenceSharded = 1,  // MLA / single latent KV: KV sequence split across GPUs (split-KV decoding)
};

struct AttnGpuShard {
    Range q_heads;           // [begin, end) query heads
    Range kv_heads;          // [begin, end) KV heads needed by those query heads
    uint32_t replicated_kv = 0;  // KV heads also held by another GPU (GQA group straddles a boundary)
    double seq_fraction = 0.0;   // SequenceSharded: fraction of the KV sequence owned
};

struct AttnShardPlan {
    AttnShardMode mode = AttnShardMode::HeadParallel;
    uint32_t n_q_heads = 0, n_kv_heads = 0, group = 0;
    std::vector<AttnGpuShard> gpus;
    uint32_t total_kv_heads_stored() const;
};

// Ornith's persistent O projection stages at most 16 query heads per rank, so its 32Q/2KV geometry is split evenly
// instead of by bandwidth. That is a property of one model family, not of head sharding: Auto applies it only when
// the geometry is exactly 32 query / 2 KV heads on more than one rank, Off never applies it. A 16Q/2KV QSA model
// takes the generic bandwidth-proportional path under either setting.
enum class OrnithPolicy : uint8_t { Auto = 0, Off = 1 };

// GQA: split by bandwidth (OrnithPolicy::Auto: multi-rank 32Q/2KV evenly, for the persistent projection).
// Replicate a KV head wherever its query group crosses a boundary. MLA (or one KV head with
// multiple GPUs) selects sequence sharding.
AttnShardPlan plan_attention(uint32_t n_q_heads, uint32_t n_kv_heads, const std::vector<double>& bw,
                             bool is_mla = false, OrnithPolicy policy = OrnithPolicy::Auto);
// The same plan with an explicit allocator for the query-head split: Minimax is what the TP planner uses, because
// the head count each rank stores (and the bytes it streams) should follow the slowest rank's load. Mode
// selection, KV-boundary replication and the Ornith bounded even split are identical either way.
AttnShardPlan plan_attention(uint32_t n_q_heads, uint32_t n_kv_heads, const std::vector<double>& bw, bool is_mla,
                             OrnithPolicy policy, Alloc alloc);

// Gated-delta-net heads: K groups are the unit (each owns n_v_heads / n_k_groups value heads).
struct GdnShard { Range k_groups; Range v_heads; };

// Explicit GDN split for arbitrary (n_k_groups, n_v_heads). K groups are apportioned by bw and each owns exactly
// n_v_heads / n_k_groups value heads. Strict: an inexact division is refused (false + why) instead of being
// truncated, so a loader can fail instead of dropping value heads. order_largest_last is the Ornith rig-verified
// 5/5/6 layout and stays opt-in: a Qwen4 16 K / 48 V split must not inherit it.
bool split_gdn_heads(uint32_t n_k_groups, uint32_t n_v_heads, const std::vector<double>& bw,
                     std::vector<GdnShard>* out, std::string* why = nullptr, bool order_largest_last = false);

// plan_gdn(): split_gdn_heads plus the Ornith 16 K / 64 V policy (even split when a rank would own no group or
// more than 8, extra group last). A geometry whose value heads are not a multiple of the K groups (no exact
// division exists) keeps the historical partition, with the leftover heads on the first ranks.
std::vector<GdnShard> plan_gdn(uint32_t n_k_groups, uint32_t n_v_heads, const std::vector<double>& bw);
// The same plan with an explicit allocator for the K-group split (Minimax: the TP planner's choice).
std::vector<GdnShard> plan_gdn(uint32_t n_k_groups, uint32_t n_v_heads, const std::vector<double>& bw, Alloc alloc);

} // namespace vegajet::shard
