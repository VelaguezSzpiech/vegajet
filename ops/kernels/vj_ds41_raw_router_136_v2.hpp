// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace vjrawrouter {
inline constexpr char kObject[] = "vj_ds41_raw_router_136_v2.hsaco";
inline constexpr const char* kSymbol = "vj_ds41_raw_router_top6_136";
inline constexpr uint32_t kThreads = 64, kExperts = 136, kTopK = 6;
inline constexpr uint32_t kKernargBytes = 64;

struct Args {
    uint64_t logits, bias, ids, weights, k_eff_out;
    uint32_t logits_stride, slot_stride;  // elements, not bytes; bias is a single FP32 vector
    float gate_temp, route_scale;
    uint32_t n_tokens, reserved;
};
static_assert(sizeof(Args) == kKernargBytes && offsetof(Args, k_eff_out) == 32 &&
              offsetof(Args, logits_stride) == 40 && offsetof(Args, gate_temp) == 48);
}  // namespace vjrawrouter
