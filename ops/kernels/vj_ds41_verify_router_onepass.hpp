// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace vjds41verifyonepass {
#ifdef VJ_VERIFY_M12
inline constexpr uint32_t kMinM = 1u, kMaxM = 12u;
#else
inline constexpr uint32_t kMinM = 1u, kMaxM = 6u;
#endif
inline constexpr uint32_t kMaxRows = 384u, kTopK = 6u;
inline constexpr uint32_t kWave = 64u, kWavesPerWg = 4u, kThreads = 256u, kRowsPerWg = 1u;

// One-launch M=2..6 BF16 router logits + Wave64 DPP Top-6
// (ops/kernels/vj_ds41_verify_router_onepass.hip, VJ_DS41_VERIFY_ROUTER_ONEPASS=1).
// `count` is a rank-local, initially-zero, self-resetting arrival word.
struct alignas(16) Args {
    uint64_t x, w, logits;
    uint64_t bias, ids, weights, k_eff, count;
    uint32_t M, n_experts, dim, logits_stride;
    uint32_t slot_stride, pad;
    float gate_temp, route_scale;
};
static_assert(sizeof(Args) == 96 && offsetof(Args, bias) == 24 && offsetof(Args, count) == 56 &&
              offsetof(Args, M) == 64 && offsetof(Args, n_experts) == 68 && offsetof(Args, dim) == 72 &&
              offsetof(Args, logits_stride) == 76 && offsetof(Args, slot_stride) == 80 &&
              offsetof(Args, gate_temp) == 88 && offsetof(Args, route_scale) == 92,
              "Verify router onepass ABI");

// Standalone M12 only. Narrow and macro routers retain the 96-byte prefix.
struct WideArgs {
    Args route;
    uint64_t groups_out, reserved;
};
static_assert(sizeof(WideArgs) == 112 && offsetof(WideArgs, groups_out) == 96);

inline constexpr const char* kObject = "vj_ds41_verify_router_onepass.hsaco";
inline constexpr const char* kSymbol = "vj_ds41_verify_router_onepass";
inline constexpr uint32_t kKernargBytes = 96;
static_assert(sizeof(Args) == kKernargBytes, "Verify router onepass kernarg size");

// Four independent rows per 256-thread work-group (one Wave64 per row), matching the
// vj_ds41_verify_router_logits_v2 per-row 64-lane arithmetic order.
inline constexpr uint32_t grid_wgs(uint32_t n_experts) {
    return n_experts ? (n_experts + kRowsPerWg - 1u) / kRowsPerWg : 0u;
}

// Macro-router (VJ_MACRO_ROUTER) tile: one Wave64 per expert row, four rows
// per work-group over a token pair, with the two-token x slices staged once in
// LDS and shared by all four waves.  Keep host and device on this single grid.
inline constexpr uint32_t kMacroRowsPerWg = 4u, kMacroTokPerWg = 2u;
inline constexpr uint32_t kMacroSlices = 2u, kMacroTokFloats = kMacroSlices * 512u;
inline constexpr uint32_t macro_grid_wgs(uint32_t n_experts, uint32_t M) {
    return ((n_experts + kMacroRowsPerWg - 1u) / kMacroRowsPerWg) *
           ((M + kMacroTokPerWg - 1u) / kMacroTokPerWg);
}
} // namespace vjds41verifyonepass
