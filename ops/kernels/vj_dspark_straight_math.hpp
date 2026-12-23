// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdint>

namespace vjdsparkstraight {
#if defined(__HIPCC__)
#define VJ_DSPARK_MATH __device__ __forceinline__
#else
#define VJ_DSPARK_MATH inline
#endif

// VM group-64 Q3 codes are stored as four interleaved eight-nibble
// vectors. The first two words carry the low two bits and h the high bit.
VJ_DSPARK_MATH uint32_t compact(uint32_t a, uint32_t b) {
    a &= 0x0f0f0f0fu; b &= 0x0f0f0f0fu;
    a = (a | a >> 4) & 0x00ff00ffu; b = (b | b >> 4) & 0x00ff00ffu;
    return ((a | a >> 8) & 0xffffu) | ((b | b >> 8) << 16);
}
template<class Dot8>
VJ_DSPARK_MATH int32_t q3_block_dot(uint32_t a, uint32_t b, uint32_t h,
                                   uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, Dot8 dot8) {
    const uint32_t p = (a & 0x33333333u) | ((h << 2) & 0x44444444u);
    const uint32_t q = ((a >> 2) & 0x33333333u) | ((h << 1) & 0x44444444u);
    const uint32_t r = (b & 0x33333333u) | (h & 0x44444444u);
    const uint32_t s = ((b >> 2) & 0x33333333u) | ((h >> 1) & 0x44444444u);
    return dot8(s, compact(x2 >> 4, x3 >> 4), dot8(r, compact(x2, x3),
           dot8(q, compact(x0 >> 4, x1 >> 4), dot8(p, compact(x0, x1), 0))));
}

// Stable expert union: the first occurrence owns one weight stream. Each
// nibble is a 1-based route slot, so a zero nibble means 'skip this row'.
template<class Ids>
VJ_DSPARK_MATH unsigned route_mask(unsigned rows, unsigned owner, unsigned k,
                                  unsigned experts, unsigned& id, Ids ids) {
    id = ids(owner/k)[owner%k];
    if (id >= experts) return 0;
    unsigned mask = 0;
    for (unsigned q=0; q<rows; ++q) {
        const auto row = ids(q);
        for (unsigned j=0; j<k; ++j) if (row[j]==id) {
            if (q*k+j < owner) return 0;
            mask |= (j+1) << (4*q);
        }
    }
    return mask;
}

VJ_DSPARK_MATH float hc_post_lane(const float* c, unsigned k, float p, float f,
                                  float x, float y, float z, float w) {
    return p*f + (c[k]*x + c[4+k]*y + c[8+k]*z + c[12+k]*w);
}

#undef VJ_DSPARK_MATH
}  // namespace vjdsparkstraight
