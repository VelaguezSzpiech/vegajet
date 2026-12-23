// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ops/kernels/vj_ds41_verify_batch_boundary.hpp"
#include <math.h>

namespace vjds41split {
namespace b = vjds41batch;
inline constexpr uint32_t kArThreads = b::kTile, kHcThreads = b::kThreads;
inline constexpr uint32_t kArV2Tile = 80, kArV2Tiles = b::kDim / kArV2Tile;
inline constexpr uint32_t kArV3Threads = 256, kArV3Tile = 128, kArV3Tiles = b::kDim / kArV3Tile;
static_assert(b::kDim % kArV3Tile == 0 && kArV3Tiles == b::kTiles && kArV3Tiles <= 64 && kArV3Threads == 2 * kArV3Tile);
// VJ_DS41_VERIFY_AR_V4=1: 60 workgroups (one per MI50 CU), 40 tiles of 88 cols + 20 tiles of 80 cols.
// Every tile width is a multiple of four so the body owns whole 16-byte U4 quads across all M tokens.
inline constexpr uint32_t kArV4Tiles = 60, kArV4Threads = 256;
inline constexpr uint32_t kArV4BigTiles = 40, kArV4BigQuads = 22, kArV4SmallQuads = 20;
// V5 widens the payload and HC transactions, not the flag ring.
inline constexpr uint32_t kArV5Threads = 256, kArV5MaxM = 12;
static_assert(b::kTiles == 40 && b::kTile == 128 && b::kTp == 3);
inline constexpr uint32_t kMixArV2 = 1u << 31;
inline constexpr uint32_t kMixArV4 = 1u << 30;
static_assert(b::kDim % kArV2Tile == 0 && kArV2Tile % 2 == 0 && kArV2Tiles <= 64);
inline constexpr uint32_t kMixRows = vjhcmega::kMix, kMixBlocks = kMixRows + 1;
inline constexpr uint32_t kOutBlocks = b::kDim / kHcThreads + 1; // Sinkhorn + spatial tiles
static_assert(b::kDim % kHcThreads == 0 && b::kTiles <= 64);

struct alignas(128) RowScratch {
    float dot[kMixRows], x2, inv_rms;
};
// No initialization or reset: A overwrites every tile verdict, B overwrites
// every live row statistic and (when requested) every raw collapse element.
template<unsigned Rows> struct alignas(128) ScratchRows {
    uint32_t failed[kArV2Tiles];
    RowScratch row[Rows];
    alignas(128) float raw[Rows][b::kDim];
};
using Scratch = ScratchRows<b::kMaxM>;

static_assert(offsetof(Scratch, row) == 256); // V2 verdicts occupy former alignment padding.

struct ArArgs {
    uint64_t partial, hc, post, comb, rx, flag, status;
    union { uint64_t scratch; uint64_t out; }; // Mega tile verdicts, or MoE's reduced FP32 output
    uint64_t peer_rx[b::kTp], peer_flag[b::kTp];
    uint32_t M, me, epoch, write_out;
};
inline bool ar_v5_supported(const ArArgs& a) {
    if (a.M < b::kMinM || a.M > kArV5MaxM || !a.partial || !a.rx || (a.write_out && !a.out)) return false;
    uint64_t vectors = a.partial | a.rx | a.hc | (a.write_out ? a.out : 0);
    for (auto peer : a.peer_rx) {
        if (!peer) return false;
        vectors |= peer;
    }
    return (vectors & 15u) == 0;
}
struct HcArgs {
    uint64_t hc, hc_fn, hc_scale, hc_base, pre_in, norm_w;
    uint64_t pre, post, comb, y, ybf16, yq8, yq8s, yq1, status, scratch;
    float hc_eps, norm_eps;
    uint32_t M, flags;
};
struct CombinedArgs { HcArgs hc; uint64_t arrivals; };
static_assert(sizeof(CombinedArgs) == 152 && offsetof(CombinedArgs, arrivals) == 144);
inline constexpr const char* kCombined = "vj_ds41_verify_hc_mix_collapse_m";
inline constexpr const char* kPreStream = "vj_ds41_verify_hc_pre_stream";
inline constexpr const char* kSuperCombined = "vj_ds41_verify_hc_mix_super";
inline constexpr const char* kSuperPre = "vj_ds41_verify_hc_pre_super";
inline constexpr uint32_t kSuperMixGroups = kMixRows / 2, kSuperBlocks = kSuperMixGroups + 1;
static_assert(kMixRows % 2 == 0);
// PMC M<=6 geometry: work-groups tile the 24 HC rows x T tokens; one extra
// block computes the token x2 statistics and one collapse block per token
// emits the normed/quantized row.  Every launched block is active.
//   dot blocks  = ceil(24/R) * ceil(M/T)
//   x2 blocks   = ceil(M/T)
//   collapse    = M
// Per token the dot row-groups plus the x2 block are the Sinkhorn arrivals.
inline constexpr uint32_t kPmcRows = 3u, kPmcToks = 1u, kPmcBatch = 1u, kPmcX2Batch = 5u;
inline constexpr uint32_t kPmcRowGroups = (kMixRows + kPmcRows - 1u) / kPmcRows;
inline constexpr uint32_t kPmcBlocks = kPmcRowGroups + 1u + kPmcToks;
inline constexpr uint32_t kPmcArrivals = kPmcRowGroups + 1u;
inline constexpr uint32_t pmc_grid_y(uint32_t M) { return (M + kPmcToks - 1u) / kPmcToks; }
inline constexpr const char* kArKernel = "vj_ds41_verify_ar_post_m";
inline constexpr const char* kArV2Kernel = "vj_ds41_verify_ar_post_m_v2";
inline constexpr const char* kArV2Object = "vj_ds41_verify_ar_post_m_v2.hsaco";
inline constexpr const char* kArV3Kernel = "vj_ds41_verify_ar_post_m_v3";
inline constexpr const char* kArV3Object = "vj_ds41_verify_ar_post_m_v3.hsaco";
inline constexpr const char* kArV4Kernel = "vj_ds41_verify_ar_post_m_v4";
inline constexpr const char* kArV4Object = "vj_ds41_verify_ar_post_m_v4.hsaco";
inline constexpr const char* kArV5Kernel = "vj_ds41_verify_ar_post_v5";
inline constexpr const char* kArV5OptKernel = "vj_ds41_verify_ar_post_v5_opt";
inline constexpr const char* kArV5Object = "vj_ds41_verify_ar_post_v5.hsaco";
// Opt-in VJ_DS41_VERIFY_BAR0_INT8=1: symmetric per-128-column FP16-scaled INT8 BAR0 wire.
inline constexpr const char* kArV5I8Kernel = "vj_ds41_verify_ar_post_v5_i8";
inline constexpr const char* kCombineV5I8Kernel = "vj_ds41_verify_combine_v5_i8";
inline constexpr const char* kArV5I8Object = "vj_ds41_verify_ar_post_v5_i8.hsaco";
inline constexpr uint32_t kI8BlockBytes = 144u; // 128 B int8 payload + 4 B scale header + 12 B pad (9x uint4)
inline constexpr uint32_t kI8BlockU4 = 9u;
inline constexpr uint32_t kI8BlockU32 = 36u;
inline constexpr uint32_t kI8ScaleOff = 128u;
inline constexpr uint32_t kI8ScaleU32 = 32u;
inline constexpr uint64_t ar_v5_i8_rx_bytes(uint32_t M, uint32_t tp = b::kTp) {
    return 2ull * tp * M * b::kTiles * kI8BlockBytes;
}
inline constexpr uint32_t kArV5KernargBytes = 128;
inline constexpr const char* kMixKernel = "vj_ds41_verify_hc_mix_m";
inline constexpr const char* kCollapseKernel = "vj_ds41_verify_hc_collapse_m";
inline constexpr const char* kObjects[] = {"vj_ds41_verify_ar_post_m.hsaco", "vj_ds41_verify_hc_mix_m.hsaco",
                                          "vj_ds41_verify_hc_collapse_m.hsaco"};
inline constexpr uint32_t kArKernargBytes = 128, kArV2KernargBytes = 128, kArV3KernargBytes = 128, kArV4KernargBytes = 128, kMixKernargBytes = 144, kCollapseKernargBytes = 144;
static_assert(sizeof(ArArgs) == kArV5KernargBytes && alignof(ArArgs) == 8);
static_assert(sizeof(ArArgs) == kArKernargBytes && offsetof(ArArgs, epoch) == 120 && offsetof(ArArgs, write_out) == 124);
static_assert(sizeof(HcArgs) == kMixKernargBytes && sizeof(HcArgs) == kCollapseKernargBytes);

// Spell out the gfx906 scalar Mega contraction order so the CPU replay
// and both compilers (host/device) use the same rounding points.
#if defined(__HIP__) || defined(__HIPCC__)
#define VJ_SPLIT_HD __host__ __device__ __forceinline__
#else
#define VJ_SPLIT_HD inline
#endif
VJ_SPLIT_HD float post_update(float f, float p, float c0, float c1, float c2, float c3,
                              float h0, float h1, float h2, float h3) {
    float a = fmaf(c0, h0, 0.0f);
    a = fmaf(c1, h1, a);
    a = fmaf(c2, h2, a);
    a = fmaf(c3, h3, a);
    return fmaf(p, f, a);
}
// v1's gfx906 MoE epilogue rounds c1*h1 before fusing c0*h0.
VJ_SPLIT_HD float post_update_moe(float f, float p, float c0, float c1, float c2, float c3,
                                  float h0, float h1, float h2, float h3) {
    float a = fmaf(c0, h0, c1 * h1);
    a = fmaf(c2, h2, a);
    a = fmaf(c3, h3, a);
    return fmaf(p, f, a);
}
VJ_SPLIT_HD float collapse(float p0, float p1, float p2, float p3, float h0, float h1, float h2, float h3) {
    return fmaf(p0, h0, p1 * h1) + fmaf(p2, h2, p3 * h3);
}
// V4 60-WG geometry: 40 tiles own 22 quads (88 cols), 20 own 20 quads (80 cols); 4-col quads cover D exactly.
VJ_SPLIT_HD uint32_t ar_v4_quads(uint32_t tile) {
    return tile < kArV4BigTiles ? kArV4BigQuads : kArV4SmallQuads;
}
VJ_SPLIT_HD uint32_t ar_v4_quad0(uint32_t tile) {
    return tile < kArV4BigTiles ? tile * kArV4BigQuads :
           kArV4BigTiles * kArV4BigQuads + (tile - kArV4BigTiles) * kArV4SmallQuads;
}
VJ_SPLIT_HD uint32_t ar_v4_col0(uint32_t tile) { return 4u * ar_v4_quad0(tile); }
static_assert(kArV4BigTiles * kArV4BigQuads + (kArV4Tiles - kArV4BigTiles) * kArV4SmallQuads == b::kDim / 4u &&
              kArV4Tiles <= 64u, "ar v4 geometry");
#undef VJ_SPLIT_HD
} // namespace vjds41split
