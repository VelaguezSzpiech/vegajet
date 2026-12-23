// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>

namespace vjfastdense {
constexpr uint32_t kThreads = 256u;
constexpr uint32_t kRowsPerWave = 16u;
constexpr uint32_t kRowsPerWg = 4u * kRowsPerWave;
constexpr uint32_t dense_tile_grid(uint32_t rows) {
    return rows ? 1u + (rows - 1u) / kRowsPerWg : 1u;
}
}  // namespace vjfastdense
