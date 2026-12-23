// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ops/kernels/vj_vm_ar.hpp"

namespace vegajet::engram_gather {

// Split in whole FP8 scale rows, independently of the TP bandwidth weights. The
// middle rank gets the smaller slice when there are two remainder blocks.
inline constexpr uint32_t kRanks = 3, kRowUnit = 32, kTile = 256, kThreads = 256, kMaxTiles = 64;
VJ_AR_HD uint32_t cut(uint32_t rows, uint32_t rank) {
    return ((rows / kRowUnit * rank + 1u) / kRanks) * kRowUnit;
}
VJ_AR_HD uint32_t stride(uint32_t rows) { return ((rows / kRowUnit + 2u) / kRanks) * kRowUnit; }
VJ_AR_HD bool eligible(uint64_t rows, uint32_t tp) {
    return tp == kRanks && rows >= kRanks * kRowUnit && rows <= kRanks * kMaxTiles * kTile && rows % kRowUnit == 0;
}
VJ_AR_HD uint64_t rx_bytes(uint32_t rows) { return 2ull * kRanks * stride(rows) * sizeof(uint32_t); }
VJ_AR_HD uint64_t rx_offset(uint32_t rows, uint32_t epoch, uint32_t src) {
    return uint64_t((epoch & 1u) * kRanks + src) * stride(rows) * sizeof(uint32_t);
}

// Embed the standard BAR0 descriptor so token/prefill epoch mirrors, preflight
// and the flag ordering helpers see exactly the same ABI as other collectives.
// ar.rows is the uniform per-rank wire stride, not the length of the result.
struct alignas(16) Args {
    vmar::ArTileDesc ar;
    uint64_t status;
    uint32_t full_rows;
    uint32_t reserved;
};
static_assert(sizeof(Args) == 144);

} // namespace vegajet::engram_gather
