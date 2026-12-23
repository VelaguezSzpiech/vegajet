// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <stdint.h>

namespace vjds41routerv2 {
inline constexpr uint32_t kRows = 136, kDim = 5120, kLogitsStride = 384;
inline constexpr uint32_t kMinM = 2, kMaxM = 6, kWave = 64, kF32Threads = 256;

struct alignas(8) LogitsArgs {
    uint64_t x, w, logits;
    uint32_t M, w_fmt, fast, logits_stride; // stride in floats
};
struct alignas(8) Top6Args {
    uint64_t logits, bias, ids, weights, k_eff;
    uint32_t M, slot_stride, logits_stride;
    float gate_temp, route_scale;
    uint32_t pad;
};
inline constexpr uint32_t kLogitsKernargBytes = 40, kTop6KernargBytes = 64;
static_assert(sizeof(LogitsArgs) == kLogitsKernargBytes && sizeof(Top6Args) == kTop6KernargBytes);
inline constexpr const char* kLogitsSymbol = "vj_ds41_verify_router_logits_v2";
inline constexpr const char* kTop6Symbol = "vj_ds41_verify_router_top6_v2";
inline constexpr const char* kObjects[] = {"vj_ds41_verify_router_logits_v2.hsaco", "vj_ds41_verify_router_top6_v2.hsaco"};
} // namespace vjds41routerv2
