// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>

#include "ops/gemv_q8_fused.hpp"
#include "ops/kernels/m5n/vj_m5n_glue_abi.hpp"

namespace vegajet::m5n {
inline constexpr uint32_t kSetGemvs = 4, kSetFmvs = 2;
// Workgroups [end[p-1], end[p]) run gemv p (m = 1, no ids; accumulate = kGemvCrelu2 applies the activation); unused
// parts repeat the previous end. Then f[0] up to fend0 and f[1] to the end of the grid.
struct GemvSetKA {
    ops::GemvQ8FusedKA g[kSetGemvs];
    FmvKA f[kSetFmvs];
    uint32_t end[kSetGemvs], fend0, bf16[kSetFmvs];
    uint32_t m;  // rows of the fmv products (the gemvs carry their own)
};
}  // namespace vegajet::m5n
