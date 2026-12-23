// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vj_ds41_hc_mega.hpp"

namespace vjhcboundaryv3 {
inline constexpr char kSymbol[] = "vj_ds41_hc_boundary_v3";
inline constexpr char kObject[] = "vj_ds41_hc_boundary_v3.hsaco";
inline constexpr uint32_t kCollapseOff = (vjhcmega::kScratchBytes + 63u) & ~63u;
inline constexpr uint32_t kScratchBytes = kCollapseOff + sizeof(float) * vjhcmega::kDim;
static_assert(kScratchBytes <= 24576);

template <uint32_t J>
inline constexpr uint32_t kRowBroadcast = J * 0x55u;  // quad_perm:[J,J,J,J]

#if defined(__HIP__) || defined(__HIPCC__)
#define VJ_HCB3_HD __host__ __device__ __forceinline__
#else
#define VJ_HCB3_HD inline
#endif
inline constexpr uint32_t kMixThreads = 64;
VJ_HCB3_HD constexpr uint32_t first_row(uint32_t wg) { return (wg >> 2u) * 2u; }
VJ_HCB3_HD constexpr uint32_t logical_tid(uint32_t wg, uint32_t tid) { return (wg & 3u) * kMixThreads + tid; }

VJ_HCB3_HD float collapse(float p0, float p1, float p2, float p3, float h0, float h1, float h2, float h3) {
    return (p0 * h0 + p1 * h1) + (p2 * h2 + p3 * h3);
}
#undef VJ_HCB3_HD
}
