// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// VJ_DS41_VERIFY_DENSE_V6 (default on, =0 reverts to v5): barrier-once M<=6 trunk GEMV.
//
// v5 restages a 1024-column activation slice per K step behind two
// __syncthreads. On gfx906 every s_barrier is preceded by
// s_waitcnt vmcnt(0) lgkmcnt(0) (no back-off barrier), so each K step drains
// the weight pipeline and every lane holds at most two 16-byte weight blocks
// in flight. v6 stages the whole K activation image for all six tokens into
// LDS once, takes exactly one barrier, then streams the row with a rolling
// Geo::depth-block (5 for W4A8, 4 for W4A4) weight prefetch and no further barrier.
//
// Bit-exactness: lane l of a row's 8-lane group still owns blocks l, l+8, ...
// in ascending order, each block is consumed with the identical v3 consume
// arithmetic (same integer dot, same fmaf(float(d), f16(scale) * sc, acc)),
// and the same xor-4/2/1 swizzle tree and lane-0 store follow. W4A8 splits the
// six tokens of a lane across two threads (Split = 2): a token's chain is
// independent of the other tokens, so this changes no rounding.
#include "vj_ds41_verify_dense_v3.hpp"

namespace vjdv6 {
using vjdensev3::DualArgs;
inline constexpr const char* kObject = "vj_ds41_verify_dense_v6.hsaco";
inline constexpr const char* kW4A8Symbol = "vj_verify_dense_v6_m6_w4a8";
inline constexpr const char* kW4A4Symbol = "vj_verify_dense_v6_m6_w4a4";
inline constexpr uint32_t kKernargBytes = 104; // vjdensev3::DualArgs, unchanged
static_assert(sizeof(DualArgs) == kKernargBytes);

#ifndef VJ_DV6_DEPTH_A8
#define VJ_DV6_DEPTH_A8 5
#endif
#ifndef VJ_DV6_DEPTH_A4
#define VJ_DV6_DEPTH_A4 4
#endif
inline constexpr uint32_t kMaxM = 6, kLanes = 8;
// Per format: tokens per thread split, threads per WG, max K blocks staged.
template <uint32_t F> struct Geo;
template <> struct Geo<vjdensev3::kW4A8> {
    static constexpr uint32_t split = 2, threads = 512, max_blocks = 160; // 34,560 B LDS, 1 WG/CU
    static constexpr uint32_t depth = VJ_DV6_DEPTH_A8; // weight blocks in flight per lane
};
template <> struct Geo<vjdensev3::kW4A4> {
    static constexpr uint32_t split = 1, threads = 256, max_blocks = 128; // 15,360 B LDS, 4 WGs/CU
    static constexpr uint32_t depth = VJ_DV6_DEPTH_A4;
};
template <uint32_t F> inline constexpr uint32_t rows_per_wg = Geo<F>::threads / (kLanes * Geo<F>::split);
static_assert(rows_per_wg<vjdensev3::kW4A8> == 32 && rows_per_wg<vjdensev3::kW4A4> == 32);

constexpr uint32_t threads(uint32_t format) {
    return format == vjdensev3::kW4A8 ? Geo<vjdensev3::kW4A8>::threads : Geo<vjdensev3::kW4A4>::threads;
}
constexpr uint32_t rows_per(uint32_t format) {
    return format == vjdensev3::kW4A8 ? rows_per_wg<vjdensev3::kW4A8> : rows_per_wg<vjdensev3::kW4A4>;
}
constexpr uint32_t depth(uint32_t format) {
    return format == vjdensev3::kW4A8 ? Geo<vjdensev3::kW4A8>::depth : Geo<vjdensev3::kW4A4>::depth;
}
constexpr uint32_t max_blocks(uint32_t format) {
    return format == vjdensev3::kW4A8 ? Geo<vjdensev3::kW4A8>::max_blocks : Geo<vjdensev3::kW4A4>::max_blocks;
}
// Rows of A and B share one row space; each wave owns whole rows of one matrix.
constexpr uint32_t grid(const DualArgs& a) {
    return (a.rows_a + a.rows_b + rows_per(a.format) - 1) / rows_per(a.format);
}
constexpr const char* symbol(uint32_t format) {
    return format == vjdensev3::kW4A8 ? kW4A8Symbol : format == vjdensev3::kW4A4 ? kW4A4Symbol : nullptr;
}
// Kernel contract (the host promotes only M 5..6; anything else stays on v5): M 2..6, pre-quantized
// activations, K a multiple of 8 lanes x depth prefetch blocks within the LDS
// image, and the A/B split on a wave boundary (buffer descriptors are wave-uniform).
constexpr bool supported(const DualArgs& a) {
    if (a.M < 2 || a.M > kMaxM || a.flags || !symbol(a.format)) return false;
    const uint32_t blocks = a.cols / 32u;
    const uint32_t step = kLanes * depth(a.format);
    if (a.cols % 32u || blocks < 2u * step || blocks % step || blocks > max_blocks(a.format)) return false;
    if (!a.rows_a || (a.rows_b && (!a.w_b || !a.ws_b || !a.y_b))) return false;
    const uint32_t wave_rows = 64u / (kLanes * (a.format == vjdensev3::kW4A8 ? 2u : 1u));
    if (a.rows_b && a.rows_a % wave_rows) return false;
    // 32-bit MUBUF offsets: weights, scales and token planes.
    const uint64_t row_bytes = a.format == vjdensev3::kW4A4 || a.format == vjdensev3::kW4A8 ? a.cols / 2u : a.cols;
    const uint32_t rows = a.rows_a > a.rows_b ? a.rows_a : a.rows_b;
    return uint64_t(rows) * row_bytes < (1ull << 31) && uint64_t(a.M) * a.x_tok_bytes < (1ull << 31);
}
} // namespace vjdv6
