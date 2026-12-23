// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <stdint.h>
#include "ops/kernels/vj_bar0_direct_push.hiph"

namespace vjds41k7v3 {
inline constexpr char kObject[] = "vj_ds41_k7_v3.hsaco";
inline constexpr char kRawObject[] = "vj_ds41_raw_k7.hsaco";
inline constexpr const char* kRawGuSymbol = "vj_ds41_raw_gu";
inline constexpr const char* kRawDownSymbol = "vj_ds41_raw_down";
inline constexpr const char* kRawComputeSymbol = "vj_ds41_raw_down_compute";
constexpr uint32_t kRawGuKernargBytes = 112;
constexpr uint32_t kRawDownKernargBytes = 256;
constexpr uint32_t kRawComputeKernargBytes = 256;
constexpr uint32_t kRawScratch = 256 + 5120 * 4;
inline constexpr char kV2Object[] = "vj_ds41_k7_v2.hsaco";
inline constexpr const char* kGuV2Symbol = "vj_ds41_k7_gu_v2";
inline constexpr const char* kDownV2Symbol = "vj_ds41_k7_down_v2";
constexpr uint32_t kGuV2KernargBytes = 112;
constexpr uint32_t kDownV2KernargBytes = 256;
inline constexpr const char* kDownComputeSymbol = "vj_ds41_k7_down_compute";
inline constexpr const char* kDownV2ComputeSymbol = "vj_ds41_k7_down_v2_compute";
constexpr uint32_t kDownComputeKernargBytes = 256;
constexpr uint32_t kDownV2ComputeKernargBytes = 256;
constexpr uint32_t kV2MaxInter = 1024;
constexpr uint32_t kV2TargetTiles = 60;  // gfx906 MI50 compute units
VJ_AR_HD uint32_t v2_tile_rows(uint32_t rows) {
    constexpr uint32_t step = 2u * kV2TargetTiles;
    return 2u * (rows / step + (rows % step != 0u));
}
inline constexpr const char* kGuSymbol = "vj_ds41_k7_gu_v3";
inline constexpr const char* kDownSymbol = "vj_ds41_k7_down_v3";
constexpr uint32_t kGuKernargBytes = 112;
constexpr uint32_t kDownKernargBytes = 256;
constexpr uint32_t kThreads = 512;
constexpr uint32_t kSlots = 7;
constexpr uint32_t kKStepDown = 8, kKStepGu = 32;
constexpr uint32_t kRowsPerWave = 16;
constexpr uint32_t kMaxRows = 5120;
constexpr uint32_t kMaxTileRows = kMaxRows / vegajet::bar0::kFlagTiles;
constexpr uint32_t kV2MaxTileRows = 2u * ((kMaxRows + 2u * kV2TargetTiles - 1u) / (2u * kV2TargetTiles));
constexpr uint32_t kMaxInter = 4096;

// Even row tiles keep FP16 wire pairs intact and need at most one flag slot each.
VJ_AR_HD uint32_t tile_rows(uint32_t rows) {
    constexpr uint32_t rows_per_ring = 2u * vegajet::bar0::kFlagTiles;
    return 2u * (rows / rows_per_ring + (rows % rows_per_ring != 0u));
}
VJ_AR_HD uint32_t row_pair(uint32_t stripe, uint32_t lane64) {
    return stripe * kRowsPerWave + 2u * (lane64 / kKStepDown);
}
}  // namespace vjds41k7v3
