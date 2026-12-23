// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <stdint.h>

namespace vjtrunkv2 {
inline constexpr char kObject[] = "vj_ds41_trunk_gemv_b_v2.hsaco";
inline constexpr const char* kSymbol = "vj_ds41_trunk_gemv_b_v2";
inline constexpr uint32_t kKernargBytes = 64;  // unchanged TrunkGemvBArgs ABI
inline constexpr uint32_t kThreads = 256, kLanesPerRow = 32, kRowsPerWg = kThreads / kLanesPerRow;
inline constexpr uint32_t kStageBlocks = 192;  // 3840 B of packed activations + scales
inline constexpr uint32_t kMaxCols = 8192;

constexpr uint32_t grid(uint32_t rows) {
    return rows / kRowsPerWg + (rows % kRowsPerWg != 0u);
}
}  // namespace vjtrunkv2
