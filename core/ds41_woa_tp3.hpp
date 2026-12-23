// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_WOA_TP3: TP row-sharding of the grouped output projection attn_o_a (wo_a) paired with the K-sharding of attn_o_b (wo_b).
//
// wo_a is block-diagonal over `groups` (8): rank-local output o_a[g][r] = sum_k W_a[g][r][k] * o[g][k], R = o_lora_rank (1024) rows
// per group. wo_b is [d_model, groups * R] and reads o_a flat, K index = g * R + r. Cutting the R rows of EVERY group at the same
// 32-aligned boundaries gives each rank an exact, padding-free slice of both:
//   wo_a rows  : strips [g * R + lo, g * R + hi) for g = 0..groups-1   (one native FP8 + UE8M0 image, strips concatenated)
//   wo_b K cols: the SAME strips as K columns                          (partial sums -> one 5120-wide ArTile AllReduce)
// 32 divides every boundary, so the 32x32 UE8M0 scale grid, the Q8 / W4 32-element activation blocks and the VJ_Q4_DOT8 K unit
// all stay aligned. R = 1024 = 32 units over 3 ranks: 11 / 11 / 10 units = 352 / 352 / 320 rows.
#pragma once

#include "core/sharder.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace vegajet::woa_tp3 {

inline constexpr uint32_t kUnit = 32;  // scale block / activation block / K unit

// VJ_DS41_WOA_TP3: opt-in ("1" / "on" / "true" / "yes"), default off.
inline bool env_on(const char* (*getenv_fn)(const char*) = nullptr) {
    const char* v = getenv_fn ? getenv_fn("VJ_DS41_WOA_TP3") : std::getenv("VJ_DS41_WOA_TP3");
    return v && *v && (!std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true") || !std::strcmp(v, "yes"));
}

struct Span { uint64_t begin = 0, end = 0; uint64_t size() const { return end - begin; } };

// Rank `rank`'s [lo, hi) slice of the R rows of one group: whole 32-units. With empty / non-matching
// weights the units are apportioned evenly (the historical layout: 11 / 11 / 10 for R=1024, tp=3).
// Explicit per-rank shares use the exact minimax (water-filling) allocator, so a slower card gets fewer
// units while every boundary stays a whole 32-row scale block. Empty when R is not 32-aligned, tp < 2,
// weights are malformed, or a rank would get no unit.
inline Span r_slice_weighted(uint64_t R, uint32_t tp, uint32_t rank, const std::vector<double>& weights) {
    if (tp < 2 || rank >= tp || !R || (R % kUnit)) return {};
    const uint64_t units = R / kUnit;
    if (units < tp) return {};
    if (!weights.empty() && weights.size() != tp) return {};
    if (weights.empty()) {
        const uint64_t base = units / tp, extra = units % tp;
        if (!base) return {};
        const uint64_t lo = (uint64_t(rank) * base + (rank < extra ? rank : extra)) * kUnit;
        return {lo, lo + (base + (rank < extra ? 1 : 0)) * kUnit};
    }
    double total = 0.0;
    for (double w : weights) {
        if (!(w > 0.0)) return {};  // strict: every rank must carry a positive share
        total += w;
    }
    if (!(total > 0.0)) return {};
    const std::vector<uint64_t> sizes = shard::minimax_tiles(units, weights);
    if (sizes.size() != tp || sizes[rank] == 0) return {};
    uint64_t lo = 0;
    for (uint32_t r = 0; r < rank; ++r) lo += sizes[r] * kUnit;
    return {lo, lo + sizes[rank] * kUnit};
}

inline Span r_slice(uint64_t R, uint32_t tp, uint32_t rank) {
    return r_slice_weighted(R, tp, rank, {});
}

// The per-group strips of rank `rank` along an axis of length groups * R (wo_a rows == wo_b K columns), in tensor order.
inline std::vector<Span> strips_weighted(uint64_t groups, uint64_t R, uint32_t tp, uint32_t rank,
                                         const std::vector<double>& weights) {
    std::vector<Span> out;
    const Span s = r_slice_weighted(R, tp, rank, weights);
    if (!s.size() || !groups) return out;
    for (uint64_t g = 0; g < groups; ++g) out.push_back({g * R + s.begin, g * R + s.end});
    return out;
}

inline std::vector<Span> strips(uint64_t groups, uint64_t R, uint32_t tp, uint32_t rank) {
    return strips_weighted(groups, R, tp, rank, {});
}

// Eligible: every rank gets >= 1 unit of every group.
inline bool eligible(uint64_t groups, uint64_t R, uint32_t tp, const std::vector<double>& weights = {}) {
    if (!groups || tp < 2) return false;
    for (uint32_t r = 0; r < tp; ++r)
        if (!r_slice_weighted(R, tp, r, weights).size()) return false;
    return true;
}

}  // namespace vegajet::woa_tp3
