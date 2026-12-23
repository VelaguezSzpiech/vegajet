// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>

// VJ_DS41_HC_MEGA_V2=1 (opt-in, default OFF): tile-resident Attn->FFN boundary schedule.
// Same 256 B HcBoundaryArgs ABI and BAR0 FP16-pair tile geometry as vj_ds41_hc_boundary_mega
// (kDim=5120, kTile=256, TP=3 -> 20 BAR0 tiles).  Each of the 20 spatial tile workgroups owns
// 256 columns x 4 streams: after the BAR0 AllReduce and Attn hc_post update it computes the FFN
// hc_pre mix dot partials and raw collapse row while H is still in registers/LDS, so the 80 KB H
// tensor is never re-read and the 49-WG grid barrier disappears.
namespace vjhcmegav2 {
inline constexpr uint32_t kDim = 5120, kHc = 4, kTile = 256, kTp = 3, kIters = 20;
inline constexpr uint32_t kMix = 24, kThreads = 256;
inline constexpr uint32_t kTiles = kDim / kTile;   // 20
inline constexpr uint32_t kBlocks = kTiles;        // 20 tile workgroups
inline constexpr uint32_t kDotWords = kMix * kTiles;  // 480 floats: [row][tile]

// Scratch layout (24576 B, zero-initialised by the host, self-resetting single arrival counter):
//   [    0 .. 1920)  float mix dot partials [24][20]
//   [ 1920 .. 2000)  float HcNorm x^2 partials [20]
//   [ 2048 .. 2052)  u32   tile arrival counter (self-reset by the winner)
//   [ 4096 ..24576)  float raw collapse row y[dim] (written by the tile groups, read by the winner)
inline constexpr uint64_t kDotOff = 0ull;
inline constexpr uint64_t kDotBytes = uint64_t(kDotWords) * 4ull;
inline constexpr uint64_t kX2Off = kDotBytes;  // 1920
inline constexpr uint64_t kX2Bytes = uint64_t(kTiles) * 4ull;  // 80
inline constexpr uint64_t kCounterOff = 2048ull;
inline constexpr uint64_t kCounterBytes = 4ull;
inline constexpr uint64_t kYOff = 4096ull;
inline constexpr uint64_t kYBytes = uint64_t(kDim) * 4ull;  // 20480
inline constexpr uint64_t kScratchBytes = kYOff + kYBytes;  // 24576

static_assert(kDim % kTile == 0u && kDim / kTile == 20u, "tile geometry");
static_assert(kDotBytes == 1920ull && kX2Off == 1920ull && kX2Off + kX2Bytes == 2000ull, "dot/x2 regions");
static_assert(kX2Off + kX2Bytes <= kCounterOff && kCounterOff + kCounterBytes <= kYOff, "counter disjoint");
static_assert(kYOff + kYBytes <= kScratchBytes && kScratchBytes <= 24576ull, "scratch <= host allocation");

inline constexpr bool supports(uint32_t dim, uint32_t tile, uint32_t tp, uint32_t iters, uint32_t wire) {
    return dim == kDim && tile == kTile && tp == kTp && iters == kIters && wire == 0u;
}

#if defined(__HIPCC__) || defined(__HIP__)
#define VJ_HCM2_HD __host__ __device__ __forceinline__
#else
#define VJ_HCM2_HD inline
#endif
VJ_HCM2_HD constexpr uint32_t dot_word(uint32_t row, uint32_t tile) { return row * kTiles + tile; }
VJ_HCM2_HD constexpr uint32_t x2_word(uint32_t tile) { return tile; }
#undef VJ_HCM2_HD

}  // namespace vjhcmegav2
