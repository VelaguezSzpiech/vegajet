// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#if defined(__SSE2__) && !defined(__FAST_MATH__)
#include <emmintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa_common.hpp"

namespace vegajet::ds41_iq1m::handoff {
// Two independent ordered reductions. A product of two FP32 inputs is
// exact in FP64, so each lane follows the scalar rms_norm addition chain.
inline void norms(const float* q,const float* k,const float* gq,const float* gk,
                  float eps,float* qa,float* kv) {
    auto sums=_mm_setzero_pd();
    for (unsigned j=0;j<512;j++) {
        auto x=_mm_set_pd(k[j],q[j]);
        sums=_mm_add_pd(sums,_mm_mul_pd(x,x));
    }
    double qq=_mm_cvtsd_f64(sums), kk=_mm_cvtsd_f64(_mm_unpackhi_pd(sums,sums));
    for (unsigned j=512;j<1280;j++) qq+=double(q[j])*q[j];
    auto apply=[&](const float* x,const float* g,float* out,unsigned n,double ss) {
        auto inv=_mm_set1_ps(1.0f/std::sqrt(float(ss/n)+eps));
        for (unsigned j=0;j<n;j+=4)
            _mm_storeu_ps(out+j,_mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(x+j),inv),_mm_loadu_ps(g+j)));
    };
    apply(q,gq,qa,1280,qq);
    apply(k,gk,kv,512,kk);
}

// One code in each 32-bit lane, nearest-even. Retain the sign of -0.
inline __m128i codes(__m128 x) {
    auto sign=_mm_srli_epi32(_mm_and_si128(_mm_castps_si128(x),_mm_set1_epi32(INT32_MIN)),24);
    auto a=_mm_min_ps(_mm_andnot_ps(_mm_set1_ps(-0.0f),x),_mm_set1_ps(448));
    auto bits=_mm_castps_si128(a);
    auto odd=_mm_and_si128(_mm_srli_epi32(bits,20),_mm_set1_epi32(1));
    bits=_mm_add_epi32(_mm_add_epi32(bits,odd),_mm_set1_epi32(0x7ffff));
    auto normal=_mm_sub_epi32(_mm_srli_epi32(bits,20),_mm_set1_epi32(120*8));
    auto tiny=_mm_cvtps_epi32(_mm_mul_ps(a,_mm_set1_ps(512)));
    auto mask=_mm_castps_si128(_mm_cmplt_ps(a,_mm_set1_ps(0x1p-6f)));
    return _mm_or_si128(sign,_mm_or_si128(_mm_and_si128(mask,tiny),_mm_andnot_si128(mask,normal)));
}

inline void window(const float* x,uint8_t* dst) {
    if (_MM_GET_ROUNDING_MODE()!=_MM_ROUND_NEAREST) return vj_csa::window_encode_row(x,dst,512);
    for (unsigned j=0;j<512;j+=32) {
        auto mx=_mm_setzero_ps();
        auto valid=_mm_castsi128_ps(_mm_set1_epi32(-1));
        for (unsigned i=j;i<j+32;i+=4) {
            auto a=_mm_andnot_ps(_mm_set1_ps(-0.0f),_mm_loadu_ps(x+i));
            valid=_mm_and_ps(valid,_mm_cmplt_ps(a,_mm_set1_ps(INFINITY)));
            mx=_mm_max_ps(mx,a);
        }
        if (_mm_movemask_ps(valid)!=15) return vj_csa::window_encode_row(x,dst,512);
        mx=_mm_max_ps(mx,_mm_movehl_ps(mx,mx));
        mx=_mm_max_ss(mx,_mm_shuffle_ps(mx,mx,0x55));
        float scale;
        auto peak=_mm_cvtss_f32(_mm_max_ss(mx,_mm_set_ss(1e-4f)));
        dst[512+j/32]=vj_csa::e8m0_ceil_byte(peak*(1.0f/448),&scale);
        const auto s=_mm_set1_ps(scale);
        auto pack=[&](unsigned i){return codes(_mm_div_ps(_mm_loadu_ps(x+i),s));};
        for (unsigned i=j;i<j+32;i+=16) {
            auto lo=_mm_packs_epi32(pack(i),pack(i+4));
            auto hi=_mm_packs_epi32(pack(i+8),pack(i+12));
            auto block=_mm_packus_epi16(lo,hi);
            std::memcpy(dst+i,&block,16);
        }
    }
}
} // namespace vegajet::ds41_iq1m::handoff
#endif
