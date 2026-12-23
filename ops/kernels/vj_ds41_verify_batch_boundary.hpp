// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ops/kernels/vj_ds41_hc_mega.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"

namespace vjds41batch {
inline constexpr uint32_t kMinM = 1, kMaxM = 6;
inline constexpr uint32_t kDim = vjhcmega::kDim, kTp = vjhcmega::kTp, kThreads = vjhcmega::kThreads;
inline constexpr uint32_t kTile = 128, kTiles = kDim / kTile, kExperts = 136;
inline constexpr uint32_t kRxBytes = 2 * kTp * kMaxM * kDim * sizeof(uint16_t);
static_assert(kDim % kTile == 0 && kTiles <= 64 && kTiles > vjhcmega::kMix);

// One local H-publish barrier per launch, and a distinct mix gather per token.
// Only the counters need zero initialization (including at sequence reset).
struct alignas(128) RowScratch {
    float dot[vjhcmega::kMix];
    float x2;
    uint32_t arrived;
};
struct Scratch {
    alignas(64) uint32_t writers;
    alignas(64) uint32_t ready;
    RowScratch row[kMaxM];
};
static_assert(sizeof(RowScratch) == 128 && sizeof(Scratch) == 128 * (1 + kMaxM));

struct HcBoundaryMArgs {
    vjds41spec::HcBoundaryArgs hc;
    uint32_t M;
};
struct RouterLogitsMArgs {
    vjds41spec::RouterLogitsArgs logits;
    uint32_t logits_stride; // floats, not bytes
    uint32_t M;
};
struct alignas(8) RouterTop6Args {
    uint64_t logits, bias, ids, weights;
    int32_t M, slot_stride;
    float gate_temp, route_scale;
    uint32_t logits_stride; // floats, not bytes
    uint32_t pad;
};
#if defined(__HIP__) || defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
vjds41spec::RouterLogitsArgs logits_row(const RouterLogitsMArgs& a, uint32_t m) {
    auto row = a.logits;
    row.x += uint64_t(m) * row.dim * sizeof(float);
    row.y += uint64_t(m) * a.logits_stride * sizeof(float);
    return row;
}

inline constexpr uint32_t kBoundaryKernargBytes = 272, kLogitsKernargBytes = 64, kTop6KernargBytes = 56;
static_assert(sizeof(HcBoundaryMArgs) == kBoundaryKernargBytes && offsetof(HcBoundaryMArgs, M) == 256);
static_assert(sizeof(RouterLogitsMArgs) == kLogitsKernargBytes && offsetof(RouterLogitsMArgs, logits_stride) == 48);
static_assert(sizeof(RouterTop6Args) == kTop6KernargBytes && offsetof(RouterTop6Args, logits_stride) == 48);

inline constexpr const char* kBoundary = "vj_ds41_verify_hc_boundary_m";
inline constexpr const char* kLogits = "vj_ds41_verify_router_logits";
inline constexpr const char* kTop6 = "vj_ds41_verify_router_top6_136";
inline constexpr const char* kObjects[] = {"vj_ds41_verify_hc_boundary_m.hsaco",
    "vj_ds41_verify_router_logits.hsaco", "vj_ds41_verify_router_top6_136.hsaco"};
} // namespace vjds41batch
