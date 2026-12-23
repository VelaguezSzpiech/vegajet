// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

namespace fitq_t3::gpu {
using U = uint32_t;
struct alignas(16) Target { U even, odd, cell, cut; };
struct Stats { double before, prior, num, den, loss; };
struct Request {
    int rows, cols;
    const Target* targets;          // 64 per tile, in trellis order
    const std::vector<U>& products; // immutable CPU shortlist, 128 products per cell
    U* streams;
    const float* x;
    const double* h;                // optional, cols x 128 diagonal blocks
    float* scales;
    Stats* stats;
    // Host RNE conversions stay in the same TU as the reference encoder.
    std::function<void()> seed, refit;
};
void run(const Request& request);
}
