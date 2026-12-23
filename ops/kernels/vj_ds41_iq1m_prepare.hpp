// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
namespace vjiqprep {
// Two 256-thread groups, one per normalization. Separate output or in place;
// neither group reads the other's row. cs is 32 FP32 (cos,sin) pairs.
struct Args {
    uint64_t raw, qa_weight, kv_weight, cs, out;
    float eps;
    uint32_t reserved;
};
static_assert(sizeof(Args)==48);
struct Packed { float qa[1280]; uint8_t window[528]; };
static_assert(sizeof(Packed)==5648);
} // namespace vjiqprep
