// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace vjds41onepass {
inline constexpr char kObject[] = "vj_ds41_router_onepass.hsaco";
inline constexpr const char* kSymbol = "vj_ds41_router_onepass";
inline constexpr uint32_t kRows = 136, kDim = 5120, kTopK = 6;
inline constexpr uint32_t kWave = 64, kThreads = kWave, kGroups = kRows;
inline constexpr uint32_t kKernargBytes = 64;

struct Args {
    uint64_t x, w, logits, bias, ids, weights, count;
    // Offset 56 is gate_temp for router_onepass. router_super requires a unit
    // gate temperature, so the same 4-byte word carries its optional
    // max_experts cap (1..5; 0 / gate_temp bits = full top_k) without growing
    // the 64-byte kernarg ABI.
    union {
        float gate_temp;
        uint32_t max_experts;
    };
    float route_scale;
};
static_assert(sizeof(Args) == kKernargBytes && offsetof(Args, count) == 48 &&
              offsetof(Args, gate_temp) == 56 && offsetof(Args, max_experts) == 56 &&
              offsetof(Args, route_scale) == 60);
}  // namespace vjds41onepass
