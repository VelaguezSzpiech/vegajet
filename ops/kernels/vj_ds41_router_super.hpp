// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vj_ds41_router_onepass.hpp"

namespace vjds41super {
using vjds41onepass::Args;
using vjds41onepass::kDim;
using vjds41onepass::kRows;
using vjds41onepass::kTopK;
inline constexpr char kSymbol[] = "vj_ds41_router_super";
inline constexpr char kObject[] = "vj_ds41_router_super.hsaco";
using vjds41onepass::kWave;
using vjds41onepass::kKernargBytes;
inline constexpr uint32_t kRowsPerGroup = 2, kChunk = 2 * kWave;
inline constexpr uint32_t kThreads = kRowsPerGroup * kWave, kGroups = kRows / kRowsPerGroup;
static_assert(kRows % kRowsPerGroup == 0 && kDim % (8u * kChunk) == 0 && sizeof(Args) == 64);
#if defined(__HIP__) || defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr uint32_t row_for(uint32_t group, uint32_t wave) {
    return group * kRowsPerGroup + wave;
}
}
