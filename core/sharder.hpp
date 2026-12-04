// SPDX-License-Identifier: AGPL-3.0-only
// Bandwidth-proportional asymmetric tensor parallelism. Work is apportioned in b=32-row units by the
// largest-remainder (Hamilton) method so faster GPUs get proportionally more rows, experts or heads.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::shard {

constexpr uint32_t kRowUnit = 32;  // b = 32 quant-block aligned row granularity

// Largest-remainder apportionment of `units` across weights (ties -> lower rank). Sum is exact.
std::vector<uint64_t> apportion(uint64_t units, const std::vector<double>& weights);

struct Range { uint64_t begin = 0, end = 0; uint64_t size() const { return end - begin; } };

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

} // namespace vegajet::shard
