// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdint>
#include <vector>
namespace fitq_t3 {
// Lower Cholesky triangles of independent 16-column input blocks.
void encode(const std::vector<float>& src, int rows, int cols, const std::vector<float>* factors,
            std::vector<uint8_t>& image, std::vector<float>* decoded, bool gpu = false);
#ifdef VJ_FITQ_GPU
// Initialize the first N visible gfx906 devices once, before starting pack workers.
void init_gpu(int max_devices);
#endif
}
