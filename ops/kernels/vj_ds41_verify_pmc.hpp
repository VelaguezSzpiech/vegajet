// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>

namespace vjpmc {
inline constexpr const char* objects[] = {"vj_ds41_verify_pmc_gu4.hsaco",   "vj_ds41_verify_pmc_gu6.hsaco",
                                          "vj_ds41_verify_pmc_down4.hsaco", "vj_ds41_verify_pmc_down6.hsaco",
                                          "vj_ds41_verify_pmc_hc6.hsaco",   "vj_ds41_verify_pmc_gu12.hsaco",
                                          "vj_ds41_verify_pmc_down12.hsaco", "vj_ds41_verify_pmc_hc12.hsaco",
                                          "vj_ds41_verify_pmc_gu2.hsaco",   "vj_ds41_verify_pmc_down2.hsaco"};
inline constexpr const char* prep = "vj_verify_pmc_prep12";
// Lean M=2 (MaxM=2) twins, selected only under VJ_DS41_VERIFY_LEAN_M2=1.
inline constexpr const char* gu2 = "vj_verify_pmc_gu2";
inline constexpr const char* down2 = "vj_verify_pmc_down2";
inline constexpr const char* gu(unsigned m) {
    return m > 6 ? "vj_verify_pmc_gu12" : m > 4 ? "vj_verify_pmc_gu6" : "vj_verify_pmc_gu4";
}
inline constexpr const char* down(unsigned m) {
    return m > 6 ? "vj_verify_pmc_down12" : m > 4 ? "vj_verify_pmc_down6" : "vj_verify_pmc_down4";
}
inline constexpr const char* hc(unsigned m) {
    return m > 6 ? "vj_verify_pmc_hc12" : "vj_verify_pmc_hc6";
}
inline constexpr const char* pre(unsigned m) {
    return m > 6 ? "vj_verify_pmc_pre12" : "vj_verify_pmc_pre6";
}
// VJ_DS41_VERIFY_MACRO_FUSED=1: T=3/R=1 geometry (25*ceil(M/3)+M workgroups).
inline constexpr const char* pre6_v2 = "vj_verify_pmc_pre6_v2";
inline constexpr const char* hc6_v2 = "vj_verify_pmc_hc6_v2";
inline constexpr uint32_t v2_blocks(uint32_t m) { return 25u * ((m + 2u) / 3u) + m; }
#ifdef __HIPCC__
#define PMC_HD __device__ __host__ __forceinline__
#else
#define PMC_HD inline
#endif
// Consecutive octet lanes read consecutive 128-bit vectors, not every other vector.
PMC_HD unsigned down_index(unsigned k, unsigned half) {
    return half * 24 + k;
}
// Expand two low bits per element and each stripe's high bit into
// XOR-8 biased nibbles. Consume activation words in order 0,2,1,3.
PMC_HD unsigned biased_stripes(unsigned low, unsigned high) {
    return (low & 0x33333333u) | (high & 0x44444444u) | 0x88888888u;
}
struct Routes {
    uint64_t bits[2]; // six groups of six slots per bank; no token straddles the boundary
    PMC_HD unsigned slots(unsigned m) const { return (bits[m / 6] >> (6 * (m % 6))) & 63; }
    PMC_HD bool first(unsigned i) const {
        const uint64_t bank = i < 36 ? bits[0] : bits[1];
        return !(i >= 36 && bits[0]) && !(bank & ((1ull << (i % 36)) - 1));
    }
    PMC_HD unsigned owners() const {
        unsigned mask = 0;
#ifdef __HIPCC__
#pragma unroll
#endif
        for (unsigned j = 0; j < 12; ++j)
            mask |= unsigned(slots(j) != 0) << j;
        return mask;
    }
};
#undef PMC_HD
} // namespace vjpmc
