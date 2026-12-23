// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in M=12 dense-trunk fusion ABI/contract (VJ_DS41_DENSE_TRUNK_FUSED=1).
//
// One new code object adds two entries; every stock W33/RC1 object is untouched:
//   vj_verify_dense_v5_m12_w4a8_trunk  : W4A8 dual QKV dense + spin-free last-arrival
//                                         vj_ds41_micro_rms tail (vjshort::Args, 272 B)
//   vj_woa_w4_verify_v3_q_m12          : 32-row WoA + wo_b activation quant (96 B)
// The host pass in core/ds41_verify_dense_trunk_fused.hpp rewrites the adjacent
// barriered packets only when this env flag is exactly "1" and every rank binds the
// candidate object; with the flag off no packet/object/behavior changes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"

namespace vjdt {
#if defined(__HIPCC__) && !defined(VJ_DT_CPU_EMU)
#define VJDT_HD __host__ __device__ __forceinline__
#define VJDT_KEEP_DEVICE 1
#else
#define VJDT_HD inline
#endif

inline constexpr const char* kObject = "vj_ds41_verify_dense_trunk_fused.hsaco";
inline constexpr const char* kDenseSymbol = "vj_verify_dense_v5_m12_w4a8_trunk";
inline constexpr const char* kWoAQuantSymbol = "vj_woa_w4_verify_v3_q_m12";

// Dense fused geometry: 512 threads = 8 waves; 4 token panels x 2 row-waves.
inline constexpr uint32_t kDenseThreads = 512u, kDenseRows = 16u;
inline constexpr uint32_t kDensePanels = 4u, kDenseTokens = 3u;
static_assert(kDensePanels * kDenseTokens == 12u &&
              kDenseThreads == kDensePanels * (kDenseRows / 8u) * 64u,
              "dense trunk fused thread geometry");

// WoA fused geometry: 512 threads = 8 waves x 2 v3 virtual slots = 32 rows / WG.
inline constexpr uint32_t kWoAThreads = 1024u, kWoARows = 32u, kWoASlots = 1u;
inline constexpr uint32_t kWoATokens = 12u, kWoAPanel = 4u, kWoABlocks = 128u;

// Same 40-byte layout as vjsol::Quant (vj_ds41_verify_sol_v2.hpp); kept local so
// the WoA body/CPU test do not depend on the SOL headers.
struct alignas(8) QuantArgs {
    uint64_t src, q, scale;
    uint32_t stride, cols, format, M;
};
static_assert(sizeof(QuantArgs) == 40 && offsetof(QuantArgs, q) == 8 && offsetof(QuantArgs, scale) == 16 &&
              offsetof(QuantArgs, format) == 32 && offsetof(QuantArgs, M) == 36);

// Byte-identical to vjmega::Args (56 B WoAArgs + 40 B Quant) and 96 B inline packet ABI.
struct alignas(8) WoAQuantArgs {
    vjverify::v3::WoAArgs woa;
    QuantArgs q;
};
static_assert(sizeof(WoAQuantArgs) == 96 && offsetof(WoAQuantArgs, woa) == 0 &&
              offsetof(WoAQuantArgs, q) == 56 && sizeof(WoAQuantArgs) <= 288);

#if defined(__HIPCC__) || defined(VJ_DT_CPU_EMU) || defined(VJ_DS41_TRUNK_GEMV_B_CPU_EMU)
// Empty register barrier: keeps raw weight vectors live and prevents LLVM from
// hoisting nibble extraction out of the per-token loop (which doubled VGPR use).
VJDT_HD uint4 vjdt_keep_u4(uint4 v) {
#if defined(VJDT_KEEP_DEVICE) && defined(__HIPCC__)
    asm volatile("" : "+v"(v.x), "+v"(v.y), "+v"(v.z), "+v"(v.w));
#endif
    return v;
}
#endif

inline bool env_on() {
    const char* v = std::getenv("VJ_DS41_DENSE_TRUNK_FUSED");
    return v && !std::strcmp(v, "1");
}

VJDT_HD bool four(const QuantArgs& q) { return q.format == 0u; /* vjdensev3::kW4A4 */ }
VJDT_HD uint64_t q_bytes(const QuantArgs& q) {
    return uint64_t(q.M) * (four(q) ? q.cols / 2u : q.cols);
}
VJDT_HD uint64_t scale_bytes(const QuantArgs& q) {
    return uint64_t(q.M) * (q.cols / (four(q) ? 4u : 8u));
}
VJDT_HD uint64_t woa_x_bytes(const vjverify::v3::WoAArgs& a, uint32_t groups) {
    return uint64_t(groups) * a.base.m * (a.base.dg / 32u) * sizeof(vjverify::v3::Q8Block);
}

// Uniform kernarg-only predicate shared by host pass and device entry.
VJDT_HD bool woa_supported(const WoAQuantArgs& a, uint32_t groups) {
    const auto& g = a.woa.base;
    const auto& q = a.q;
    return a.woa.scratch && g.o && g.weights && g.out && g.m == 12u && g.rows && !(g.rows % kWoARows) &&
           g.dg == 4096u && (g.flags & 2u) && groups >= 1u && q.M == 12u && q.src == g.out &&
           q.stride == g.out_stride * 4u && q.cols == groups * g.rows && q.cols && !(q.cols % 32u) &&
           q.format <= 2u && q.q && q.scale && !(q.q & 15u) && !(q.scale & 3u) &&
           uint64_t(groups) * g.rows <= g.out_stride;
}
VJDT_HD uint32_t woa_grid_x(const vjverify::v3::WoAArgs& a) { return a.base.rows / kWoARows; }

// Uniform dense fused launch predicate (grants the 16-row tile and full 512-column slices).
VJDT_HD bool dense_shape_ok(uint32_t rows_a, uint32_t rows_b, uint32_t cols, uint32_t M, uint32_t format,
                            uint32_t flags, uint32_t blocks) {
    return M == 12u && format == 2u /* kW4A8 */ && flags == 0u && rows_a && rows_b &&
           !(rows_a % kDenseRows) && !(rows_b % kDenseRows) && cols && !(blocks % 16u);
}
VJDT_HD uint32_t dense_grid_x(uint32_t rows_a, uint32_t rows_b) {
    return (rows_a + kDenseRows - 1u) / kDenseRows + (rows_b + kDenseRows - 1u) / kDenseRows;
}

#undef VJDT_HD
#ifdef VJDT_KEEP_DEVICE
#undef VJDT_KEEP_DEVICE
#endif
}  // namespace vjdt
