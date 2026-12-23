// SPDX-License-Identifier: AGPL-3.0-only
// ABI for 6-wave MUBUF grouped MXFP4 MoE prefill (kPItemTok=8, nchunk=1, compact slot_base, 32-row x 8-lane).
// Partitions items into 3 branch-free occupancy-optimal buckets:
//   bucket 0 (items[off0 .. off0+n0-1]) : ntok == 1    (~53% of experts, <=32 VGPR, 6-wave, 3-deep prefetch)
//   bucket 1 (items[off1 .. off1+n1-1]) : ntok in 2..4 (~34% of experts, <=40 VGPR, 6-wave, 2-deep prefetch)
//   bucket 2 (items[off2 .. off2+n2-1]) : ntok in 5..8 (~13% of experts, <=48 VGPR, 5-wave, 2-deep prefetch)
#pragma once
#include <stdint.h>

#include "ops/kernels/m5n/m5n_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_ar_prefill_abi.hpp"

namespace vegajet::m5n {

inline constexpr uint32_t kPItemTok = 8u;

struct PrefillItem {
    uint32_t expert;
    uint32_t ntok;
    uint32_t tok[kPItemTok];
    uint32_t slot_base;
    uint32_t pad;
};

inline uint32_t prefill_item_capacity(uint32_t M) {
    const uint32_t a = ::m5n::kTopK * M;
    const uint32_t b = ::m5n::kExperts + (::m5n::kTopK * M + kPItemTok - 1u) / kPItemTok;
    return a < b ? a : b;
}

// meta[0..2] = {n_b0 (ntok=1), n_b1 (ntok=2..4), n_b2 (ntok=5..8)}
// meta[3..5] = {off_b0 (=0),   off_b1 (=n_b0),   off_b2 (=n_b0+n_b1)}
struct PlanPrefillKA {
    const int32_t* ids;    // [M][10]
    PrefillItem* items;    // [prefill_item_capacity(M)]
    uint32_t* tokref;      // [M][10] -> exact compact slot in [0, 10*M)
    uint32_t* meta;        // [8]
    uint32_t M;
    uint32_t pad;
};

struct MoeUpPrefillKA {
    const uint8_t* w1;
    uint64_t w1_stride;
    const PrefillItem* items;
    const uint32_t* meta;   // [8]
    const int8_t* z;        // [M][768] split order
    const float* zs;        // [M][24]
    int8_t* h;              // [10*M][hs] split order
    float* hsc;             // [10*M][hs/32]
    uint32_t hs;
    uint32_t pad;
};

struct MoeDownPrefillKA {
    const uint8_t* w2;
    uint64_t w2_stride;
    const PrefillItem* items;
    const uint32_t* meta;   // [8]
    const int8_t* h;        // [10*M][hs] split order
    const float* hsc;       // [10*M][hs/32]
    float* part;            // [10*M][768] (nchunk = 1!)
    uint32_t hs;
    uint32_t pad;
};

struct MoeReducePushKA {
    ArPrefillKA ar;
    const float* part;      // [10*M][768]
    const uint32_t* tokref; // [M][10]
    const float* rw;        // [M][10]
    uint32_t M;
    uint32_t pad;
};

struct MoeUpPushKA {
    MoeUpPrefillKA up;
    ArPrefillKA ar;
    uint32_t M;
    uint32_t push_tiles;    // 0 = pure moe_up_p; >0 = first push_tiles WGs overlap BAR0 push of u_mix
};

}  // namespace vegajet::m5n
