// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>

namespace vjhcmega {
inline constexpr uint32_t kDim = 5120, kHc = 4, kTile = 256, kTp = 3, kIters = 20;
inline constexpr uint32_t kMix = 24, kThreads = 256, kHalfThreads = 128;
inline constexpr uint32_t kMixWgs = 2 * kMix, kBlocks = kMixWgs + 1;
// Leave the original barrier/counter lines alone. Each row has 8 logical half-wave partials,
// followed by the 8 HcNorm partials produced only by row 0. No partials need clearing.
inline constexpr uint32_t kDotWord = 64, kX2Word = kDotWord + 8 * kMix;
inline constexpr uint32_t kScratchBytes = (kX2Word + 8) * sizeof(float);

inline constexpr bool supports(uint32_t dim, uint32_t tile, uint32_t tp, uint32_t iters, uint32_t wire) {
    return dim == kDim && tile == kTile && tp == kTp && iters == kIters && wire == 0;
}

#if defined(__HIPCC__) || defined(__HIP__)
#define VJ_HCM_HD __host__ __device__ __forceinline__
#else
#define VJ_HCM_HD inline
#endif
VJ_HCM_HD constexpr uint32_t logical_tid(uint32_t half, uint32_t tid) { return half * kHalfThreads + tid; }
VJ_HCM_HD constexpr uint32_t dot_word(uint32_t row, uint32_t logical_warp) {
    return kDotWord + row * 8 + logical_warp;
}

// Deliberate left fold over the original half-waves, never sum the two halves independently.
VJ_HCM_HD float ordered8(float a, float b, float c, float d, float e, float f, float g, float h) {
    float r = a + b;
    r += c; r += d; r += e; r += f; r += g; r += h;
    return r;
}

// ds_swizzle bitmask mode (AND, OR, XOR=0), confined to each wave32 half.
// Row k gathers (idx & ~3) | j; column k gathers (idx & ~12) | (j << 2).
template <bool Row, uint32_t J>
inline constexpr uint32_t kGather = Row ? (0x1cu | (J << 5u)) : (0x13u | (J << 7u));
#undef VJ_HCM_HD
}  // namespace vjhcmega
