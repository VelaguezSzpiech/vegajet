// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/quant_repacker.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>
namespace vegajet::vmrouter {
// F32 and BF16 only: both are expanded to dense F32 rows, preserving BF16 range.
// Other disk types are rejected; callers must retain their existing path.
bool supported(quant::DiskQuantType type);
size_t image_bytes(quant::DiskQuantType type, uint32_t rows, uint32_t cols);
std::vector<float> build_image(quant::DiskQuantType type, const uint8_t* src, size_t src_bytes,
                               uint32_t rows, uint32_t cols);
}
