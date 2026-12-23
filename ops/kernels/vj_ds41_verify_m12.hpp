// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#endif

namespace vjburst {
inline constexpr unsigned width = 12, routed = 6, pairs = width * routed;
inline constexpr const char *gu = "vj_verify_gu_m12_compact", *prep = "vj_verify_gu_prep_m12_compact",
    *down = "vj_verify_down_v5_m12", *hc = "vj_verify_hc_collapse_v2_m12", *pre = "vj_verify_hc_pre_v2_m12",
    *woa = "vj_woa_w4_verify_v3_m12", *woa_prep = "vj_woa_w4_verify_prep_v3_m12",
    *router = "vj_ds41_verify_router_onepass_m12", *head = "vj_ds41_head_batch_m12";
inline constexpr const char* dense[] = {"vj_verify_dense_v5_m12_w4a4", "vj_verify_dense_v5_m12_q8", "vj_verify_dense_v5_m12_w4a8"};
inline constexpr const char* objects[] = {"vj_ds41_verify_dense_v5_m12.hsaco", "vj_ds41_verify_gu_m12_compact.hsaco",
    "vj_ds41_verify_down_v5_m12.hsaco", "vj_ds41_verify_hc_collapse_v2_m12.hsaco", "vj_ds41_verify_woa_v3_m12.hsaco",
    "vj_ds41_verify_router_onepass_m12.hsaco", "vj_ds41_head_batch_m12.hsaco"};
#if defined(__HIPCC__)
#define VJ_BURST_HD __host__ __device__ __forceinline__
#else
#define VJ_BURST_HD inline
#endif
// PMC down: stage successive owner groups at opposite ends of one LDS
// arena. The intervening publication barrier retires all earlier groups.
struct DownStage {
    unsigned first;
    bool retire;
};
// Through M4 two complete banks fit without reducing the 6-WG/CU
// register ceiling. M6 and M12 use opposite ends of one bank instead.
VJ_BURST_HD constexpr unsigned down_capacity(unsigned max_m) {
    return max_m <= 4 ? 2 * max_m : max_m;
}
VJ_BURST_HD DownStage down_stage(unsigned previous, unsigned n, bool high, unsigned max_m = width) {
    if (down_capacity(max_m) == 2 * max_m) return {high ? max_m : 0, false};
    return {high ? max_m - n : 0, previous + n > max_m};
}
VJ_BURST_HD uint8_t down_plane(unsigned tid, unsigned M) {
    // 43/256 = 1/6 + 1/768: exact floor for tid < 128. Narrow the
    // transposed plane to expose the u24 vector-offset multiply.
    static_assert(routed == 6 && pairs <= 128);
    const unsigned m = (tid * 43u) >> 8;
    return (tid - m * routed) * M + m;
}
// A single 64-bit ballot loses the last eight routes. Use one byte per token,
// retaining duplicates and the original slot order for the ordered reduction.
struct Group {
    int32_t expert;
    uint16_t owners;
    uint8_t masks[width];
};
// One thread per candidate. Candidate np is the shared expert, whose masks
// name inactive slots to zero. Only the first occurrence of an ID survives.
VJ_BURST_HD void collect(const int32_t* ids, unsigned np, unsigned i, Group& g) {
    g.expert = i == np ? 0 : ids[i];
    g.owners = 0;
    if (g.expert < 0) return;
    unsigned owners = 0;
    for (unsigned m = 0; m < np / routed; ++m) {
        unsigned mask = 0;
        for (unsigned j = 0; j < routed; ++j) {
            unsigned p = m * routed + j;
            if (i == np ? ids[p] < 0 : ids[p] == g.expert) {
                if (i != np && p < i) return;
                mask |= 1u << j;
            }
        }
        g.masks[m] = mask;
        if (mask || i == np) owners |= 1u << m;
    }
    g.owners = owners;
}
// Stable heavy-first order. The shared candidate counts all live groups.
VJ_BURST_HD unsigned rank(const Group* groups, unsigned np, unsigned i) {
    unsigned dst = 1, n = __builtin_popcount(groups[i].owners);
    for (unsigned j = 0; j < np; ++j) {
        unsigned other = __builtin_popcount(groups[j].owners);
        dst += other && (i == np || other > n || (other == n && j < i));
    }
    return dst;
}
#undef VJ_BURST_HD
} // namespace vjburst
