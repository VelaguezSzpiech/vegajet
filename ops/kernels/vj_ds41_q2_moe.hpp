// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>

namespace vjq2moe {
// VJ_Q2_DOT8 stores the low two planes of Q3, without its third word.
// Keep the signed Q8 activation (including its original zero correction),
// rather than requantizing to signed nibbles between GU and down.
#if defined(__HIP__)
#define VJ_Q2_INLINE __host__ __device__ __forceinline__
#else
#define VJ_Q2_INLINE inline
#endif
VJ_Q2_INLINE uint32_t stripe(uint32_t w, unsigned j) { return (w >> (2*j)) & 0x03030303u; }
VJ_Q2_INLINE int dot(uint32_t w, uint32_t x, int d) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_sdot4(w, x, d, false);
#else
    for (unsigned i = 0; i < 32; i += 8) d += int8_t(w >> i) * int8_t(x >> i);
    return d;
#endif
}
template<class Vec>
VJ_Q2_INLINE int half_dot(uint32_t w, Vec a, int d = 0) {
    d = dot(stripe(w, 0), a.x, d);
    d = dot(stripe(w, 1), a.y, d);
    d = dot(stripe(w, 2), a.z, d);
    return dot(stripe(w, 3), a.w, d);
}
#undef VJ_Q2_INLINE
} // namespace vjq2moe
