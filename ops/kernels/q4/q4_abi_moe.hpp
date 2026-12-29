// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/q4/q4_abi.hpp"
namespace vegajet::q4 {
struct MoeTailKA {
    uint64_t top_idx, top_w, masked_idx;
    uint32_t M;
    float threshold;
    uint32_t keep, pad;  // most experts per row, 1 to 8
};
} // namespace vegajet::q4
