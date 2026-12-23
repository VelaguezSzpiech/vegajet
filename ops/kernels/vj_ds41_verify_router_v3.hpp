// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ops/kernels/vj_ds41_verify_router_v2.hpp"

namespace vjds41routerv3 {
using vjds41routerv2::LogitsArgs;
using vjds41routerv2::kDim;
using vjds41routerv2::kRows;
using vjds41routerv2::kLogitsStride;
inline constexpr uint32_t kMinM = 1;
using vjds41routerv2::kMaxM;
using vjds41routerv2::kWave;
using vjds41routerv2::kF32Threads;
inline constexpr uint32_t kTopK = 6;
inline constexpr uint32_t logits_threads(uint32_t M, uint32_t fmt) {
    return fmt == 1u ? ((M + 1u) / 2u) * kWave : kF32Threads;
}

struct alignas(8) Top6Args {
    uint64_t logits, bias, ids, weights, k_eff;
    uint32_t M, top_k;
    float gate_temp, route_scale, top_p;
    int32_t min_k, renorm_after_top_p;
    uint32_t pad;
};
inline constexpr uint32_t kLogitsKernargBytes = 40, kTop6KernargBytes = 72;
static_assert(sizeof(LogitsArgs) == kLogitsKernargBytes && sizeof(Top6Args) == kTop6KernargBytes);
inline constexpr const char* kLogitsSymbol = "vj_ds41_verify_router_logits_v3";
inline constexpr const char* kTop6Symbol = "vj_ds41_verify_router_top6_v3";
inline constexpr const char* kObjects[] = {"vj_ds41_verify_router_logits_v3.hsaco", "vj_ds41_verify_router_top6_v3.hsaco"};

inline constexpr bool supports_logits(uint32_t M, uint32_t rows, uint32_t dim, uint32_t stride,
                                      uint32_t fmt, uint32_t fast) {
    // Serial FP32 must retain its ascending-column FMA chain; leave it to the old path.
    return M >= kMinM && M <= kMaxM && rows == kRows && dim == kDim && stride == kLogitsStride &&
           fmt <= 1u && fast <= 1u && (fmt == 1u || fast == 1u);
}
} // namespace vjds41routerv3
