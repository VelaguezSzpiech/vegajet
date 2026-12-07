// SPDX-License-Identifier: AGPL-3.0-only
// Equation 2 EVICT expert-union deduplication + cache-hint planner (CPU, plain C++17).
//
// One deduced expert batch is M * top_k routed (token, slot) pairs. This module turns that routing into the
// single union pass described by ops/kernels/vj_moe_eq2_desc.hpp:
//   * dedup of the M * top_k ids into U unique experts in O(M * top_k): one token-major counting pass through
//     a 2 * kMaxSlots probe table whose entries are compared by full expert id (an id can never be counted
//     twice, and two ids can never be merged, whatever the probe index collision), then a counting sort by
//     hit_count and an insertion pass by expert id inside each hit tier;
//   * heaviest-first expert order (hit_count descending, ascending expert id inside a tier) and (token, slot)
//     order inside each expert, which is exactly what eq2::plan_violation() enforces;
//   * the L2 / streaming cache hint from eq2::use_l2_cache_for(hit_count, is_shared);
//   * the TP expert shard (expert_id % tp_world) plus a rank-local packer that keeps the full slot list of the
//     experts this rank owns;
//   * fail-closed refusal of malformed routing (bad M / top_k / E / ids / mask / TP shape) with a static reason
//     and no partial plan.
//
// No allocation, no exceptions, no I/O, no global state: the plan is a POD the caller owns and every helper is
// a pure function of its arguments, so the same routing always produces a byte-identical plan.
//
// Scope note: this header does NOT redefine the TP=3 column-shard geometry. It calls the frozen helpers
// (tp3_shard_cols / tp3_shard_begin / tp3_shard_quanta) through the thin, tp_world-aware wrappers below.
#pragma once

#include "ops/kernels/vj_moe_eq2_desc.hpp"

#include <cstdint>

namespace vegajet::eq2 {

// ---------------------------------------------------------------------------------------------------
// Routing input
// ---------------------------------------------------------------------------------------------------
// `top_ids` is token-major (t * top_k + k), packed like a normal MoE gate output. `shared_expert_mask` is an
// optional array of n_experts_local flags (0 / 1); a null mask means "no expert is shared". A mask byte other
// than 0 or 1 is malformed and is refused rather than truncated to a bool.
struct Eq2RoutingInput {
    uint32_t M = 0;                  // tokens in this union batch, 1 .. kMaxM
    uint32_t top_k = 0;              // experts per token, 1 .. kMaxTopK
    uint32_t n_experts_local = 0;    // expert-id domain of this rank, 1 .. kMaxExpertId
    uint32_t tp_rank = 0;            // 0 .. tp_world-1
    uint32_t tp_world = 1;           // 1 (replicated) or 3 (expert-parallel)
    const int32_t* top_ids = nullptr;            // M * top_k entries
    const uint8_t* shared_expert_mask = nullptr; // n_experts_local entries, or null
};

// ---------------------------------------------------------------------------------------------------
// Results: the plan is always zeroed on failure, so a refused build never exposes a partial plan.
// ---------------------------------------------------------------------------------------------------
struct Eq2UnionBuildResult {
    Eq2ExpertUnionPlan plan{};
    bool ok = false;
    const char* why = nullptr; // static string when !ok, nullptr when ok
};

struct Eq2PackResult {
    Eq2ExpertUnionPlan plan{};
    bool ok = false;
    const char* why = nullptr; // static string when !ok, nullptr when ok
};

// Builds the union plan. A null shared_expert_mask means "all experts non-shared".
Eq2UnionBuildResult build_union_plan(const Eq2RoutingInput& in) noexcept;

// Same planner, but a null shared_expert_mask is refused instead of being read as all-zero.
Eq2UnionBuildResult build_union_plan_strict(const Eq2RoutingInput& in) noexcept;

// Packs `full` down to the experts owned by `rank` (expert_id % tp_world == rank), preserving the
// heaviest-first expert order and every slot of each kept expert. tp_world == 1 is a byte-identical
// pass-through of the whole plan. A rank that owns no routed expert yields ok == true with n_union == 0 and
// n_slots == 0: it genuinely has no work in this batch, which is not an error.
//
// Caveat a consumer must respect: the packed plan is a rank-local *view*, so its n_slots is the number of kept
// slots (< M * top_k) and the frozen eq2::plan_violation() would report "a (token, slot) pair is missing or
// duplicated". Use packed_plan_violation() on packed views; it enforces every structural clause of the frozen
// contract plus full coverage whenever n_slots == M * top_k (which is always the case for a full plan).
Eq2PackResult pack_plan_for_rank(const Eq2ExpertUnionPlan& full, uint32_t rank) noexcept;

// Structural validator for unions and for rank-local packed views (see the caveat above).
const char* packed_plan_violation(const Eq2ExpertUnionPlan& p) noexcept;

// ---------------------------------------------------------------------------------------------------
// TP helpers. These only forward to the frozen geometry, they never restate it.
// ---------------------------------------------------------------------------------------------------
// Expert-parallel owner of an expert id: 0 for tp_world == 1, id % 3 for tp_world == 3.
inline uint32_t expert_shard(uint32_t expert_id, uint32_t tp_world) noexcept {
    return tp_world == 3u ? (expert_id % 3u) : 0u;
}

// First column of `rank`'s FFN column shard; tp_world == 1 is the whole plane.
inline uint32_t expert_col_begin(uint32_t rank, uint32_t tp_world) noexcept {
    return tp_world == 1u ? 0u : tp3_shard_begin(rank);
}

// Width in columns of `rank`'s column shard (0 for a rank that cannot be served, never a clamped width).
inline uint32_t expert_col_count(uint32_t rank, uint32_t tp_world) noexcept {
    if (tp_world == 1u) return rank == 0u ? kTp3TotalCols : 0u;
    return tp3_shard_cols(rank);
}

// Number of 16-column quanta owned by `rank`'s column shard.
inline uint32_t expert_col_quanta(uint32_t rank, uint32_t tp_world) noexcept {
    if (tp_world == 1u) return rank == 0u ? kTp3TotalQuanta : 0u;
    return tp3_shard_quanta(rank);
}

// How many of the n_experts_local expert ids belong to `rank` under the expert-parallel split.
inline uint32_t n_experts_owned_by_rank(uint32_t n_experts_local, uint32_t rank, uint32_t tp_world) noexcept {
    if (tp_world == 1u) return rank == 0u ? n_experts_local : 0u;
    if (tp_world != 3u || rank >= 3u) return 0u;
    return rank < n_experts_local ? (n_experts_local - rank + 2u) / 3u : 0u;
}

} // namespace vegajet::eq2
