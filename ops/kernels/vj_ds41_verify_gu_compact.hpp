// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"

namespace vjverify::compact {
using v3::GuArgs;
using v3::Slot;
constexpr uint32_t kGrid = 240;
constexpr uint32_t kGuBytes = 192;
static_assert(sizeof(GuArgs) == kGuBytes);
inline constexpr const char* prep(uint32_t m) {
    return m <= 4 ? "vj_verify_gu_prep_m4_compact" : "vj_verify_gu_prep_m6_compact";
}
inline constexpr const char* gu(uint32_t m, bool q2) {
    if (q2) return m <= 4 ? "vj_verify_gu_m4_q2" : "vj_verify_gu_m6_q2";
    return m <= 4 ? "vj_verify_gu_m4_compact" : "vj_verify_gu_m6_compact";
}
inline constexpr const char* down(uint32_t m) {
    return m <= 4 ? "vj_verify_down_m4_q2" : "vj_verify_down_m6_q2";
}
// Routed pad = token set. Shared pad = number of initialized slots, including
// itself. Its pair masks name *dropped* slots, not the shared owners.
VJ_V_HD uint32_t owners(uint32_t lo, uint32_t hi) {
    uint32_t bits = 0;
    for (unsigned i = 0; i < 3; ++i) {
        if (lo & (63u << (6*i))) bits |= 1u << i;
        if (hi & (63u << (6*i))) bits |= 8u << i;
    }
    return bits;
}
#ifndef __HIP_DEVICE_COMPILE__
inline uint32_t schedule(const int32_t* ids, unsigned m, Slot* out) {
    const unsigned np = m * kVerifyRouted;
    unsigned n = 1;
    out[0] = v3::make_slot(ids, np, np);
    for (unsigned i = 0; i < np; ++i) {
        auto s = v3::make_slot(ids, np, i);
        if (s.expert < 0) continue;
        s.pad = owners(s.pairs[0], s.pairs[1]);
        unsigned j = n++;
        while (j > 1 && __builtin_popcount(s.pad) > __builtin_popcount(out[j-1].pad)) {
            out[j] = out[j-1];
            --j;
        }
        out[j] = s;
    }
    return out[0].pad = n;
}
#endif
} // namespace vjverify::compact
