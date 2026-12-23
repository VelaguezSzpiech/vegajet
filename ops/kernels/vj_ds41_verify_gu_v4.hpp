// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"

namespace vjverify::v4 {
using v3::GuArgs;

inline constexpr const char* kGuM4Symbol = "vj_verify_gu_m4_v4";
inline constexpr const char* kGuM6Symbol = "vj_verify_gu_m6_v4";
inline constexpr const char* kGuPrepM4Symbol = "vj_verify_gu_prep_m4_v4";
inline constexpr const char* kGuPrepM6Symbol = "vj_verify_gu_prep_m6_v4";
inline constexpr uint32_t kGuM4KernargBytes = 192;
inline constexpr uint32_t kGuM6KernargBytes = 192;
inline constexpr uint32_t kGuPrepM4KernargBytes = 192;
inline constexpr uint32_t kGuPrepM6KernargBytes = 192;
static_assert(sizeof(GuArgs) == kGuM4KernargBytes && sizeof(GuArgs) == kGuM6KernargBytes &&
              sizeof(GuArgs) == kGuPrepM4KernargBytes && sizeof(GuArgs) == kGuPrepM6KernargBytes);

inline constexpr uint32_t kHighLanes = 8, kSlabs = 4, kRounds = v3::kGuBlocks / 32u;
inline constexpr uint32_t kSlabBlocks = kHighLanes * kRounds;
static_assert(kSlabs * kSlabBlocks == v3::kGuBlocks && v3::kMaxM * kSlabBlocks <= v3::kThreads);

// A slab fixes the low two bits of V3's K lane. The eight contiguous
// device lanes differ in bits 4,3,2 of the V3 lane, in that order.
VJ_V_HD uint32_t block_in_k(uint32_t slab, uint32_t i) {
    return (i / kHighLanes) * 32u + (i % kHighLanes) * kSlabs + slab;
}

// Use two dwords by value. Indexing Slot::pairs with a variable token
// in the entry compactor can materialize the slot in private memory.
VJ_V_HD uint32_t owner_mask(uint32_t lo, uint32_t hi, uint32_t token) {
    return ((token < 3u ? lo : hi) >> (6u * (token < 3u ? token : token - 3u))) & 63u;
}

template <uint32_t MAXM>
VJ_V_HD uint32_t collect_owners(uint32_t lo, uint32_t hi, bool shared, uint32_t M, uint8_t (&owners)[MAXM]) {
    uint32_t n = 0;
    for (uint32_t m = 0; m < M && m < MAXM; ++m)
        if (shared || owner_mask(lo, hi, m)) owners[n++] = static_cast<uint8_t>(m);
    return n;
}
} // namespace vjverify::v4
