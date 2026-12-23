// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#endif
#include "vj_ds41_hc_boundary_v3.hpp"
#include "vj_mla_attn_abi.hpp"

namespace vjsol {
constexpr unsigned kProjection = 5120 / 16, kTiles = 5120 / 128;
constexpr unsigned kMegaMix = 24, kRoute = 136 / 4;
constexpr unsigned kMegaGrid = kMegaMix + kRoute;
constexpr unsigned kMegaBytes = vjhcboundaryv3::kScratchBytes;
static_assert(kTiles <= kMegaGrid && kMegaGrid <= 60);
constexpr unsigned kMix = 48, kDualThreads = 512, kDualRows = 32;
constexpr unsigned kChainHelpers = 1024;
constexpr unsigned kDualGrid = kMix + (1280 + 512) / kDualRows;
// The long-context baseline may write all of its split workspace. Never
// place short-context arrival words inside that span, even across a reset.
constexpr unsigned kPlanes = 4, kPlaneWords = 520;
constexpr unsigned kCsaCount = vjmla_abi::kSplitWsBytes;
constexpr unsigned kCsaBytes = kCsaCount + 64 * 64;
static_assert(kPlanes * 64 * kPlaneWords * 4 <= kCsaCount && kMegaBytes <= 24576);
#ifdef __HIP_DEVICE_COMPILE__
#define VJ_SOL_HD __device__ __forceinline__
struct Drain {
    __device__ __forceinline__ ~Drain() { __builtin_amdgcn_s_waitcnt(0); }
};
#else
#define VJ_SOL_HD inline
#endif
VJ_SOL_HD constexpr unsigned dual_row(unsigned group, unsigned tid, unsigned pass) {
    return group * kDualRows + pass * (kDualThreads / 32) + tid / 32;
}
VJ_SOL_HD constexpr unsigned plane_start(unsigned lo, unsigned plane) { return lo + ((plane - lo) & 3); }
VJ_SOL_HD constexpr unsigned chain_row(unsigned wg, unsigned half, unsigned i) {
    return wg * 16 + half * 2 + i;
}
#undef VJ_SOL_HD
}
