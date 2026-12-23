// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cmath>
#include <cstdint>
#if defined(__SSE2__) && defined(__GLIBC__) && !defined(__FAST_MATH__)
#include <emmintrin.h>
#endif

namespace vegajet::ds41_iq1m {
// Return false to replay the original scalar path, including its nonfinite
// checks. Only the six winning exact scores are used for normalization.
inline bool screen_six(const float* z,const float* bias,uint32_t* ids,float* weights,
                       bool norm,float scale) {
#if defined(__SSE2__) && defined(__GLIBC__) && !defined(__FAST_MATH__)
    float best[6]{};
    unsigned n=0;
    const auto zero=_mm_setzero_ps(), one=_mm_set1_ps(1);
    for (unsigned i=0;i<384;i+=4) {
        const auto v=_mm_loadu_ps(z+i);
        const auto b=bias?_mm_loadu_ps(bias+i):zero;
        const auto mag=_mm_andnot_ps(_mm_set1_ps(-0.0f),v);
        const auto bm=_mm_andnot_ps(_mm_set1_ps(-0.0f),b);
        const auto limit=_mm_set1_ps(40);
        if (_mm_movemask_ps(_mm_and_ps(_mm_cmple_ps(mag,limit),_mm_cmple_ps(bm,limit)))!=15) return false;
        // exp(-|z|) <= (1+|z|/8)^-8. Cushion covers FP32 rounding
        // before adding the same bias (proofs/flow-screen). Never use
        // this bound to rank candidates, only to exclude strict losers.
        auto t=_mm_add_ps(one,_mm_mul_ps(mag,_mm_set1_ps(0.125f)));
        t=_mm_mul_ps(t,t); t=_mm_mul_ps(t,t); t=_mm_mul_ps(t,t);
        const auto hi=_mm_sqrt_ps(_mm_add_ps(_mm_max_ps(zero,v),_mm_div_ps(one,t)));
        const auto bound=_mm_add_ps(_mm_mul_ps(hi,_mm_set1_ps(1.001f)),b);
        unsigned mask=n<6 ? 15 : _mm_movemask_ps(_mm_cmpge_ps(bound,_mm_set1_ps(best[5])));
        while (mask) {
            unsigned e=i+__builtin_ctz(mask);
            mask&=mask-1;
            const float s=std::sqrt(z[e]>20 ? z[e] : std::log1pf(std::exp(z[e])));
            const float k=s+(bias?bias[e]:0.0f);
            if (n==6 && k<=best[5]) continue;
            unsigned j=n<6?n++:5;
            // Increasing ids and strict moves leave the smaller id first.
            while (j && k>best[j-1]) {
                best[j]=best[j-1]; ids[j]=ids[j-1]; weights[j]=weights[j-1]; --j;
            }
            best[j]=k; ids[j]=e; weights[j]=s;
        }
    }
    float sum=0;
    for (unsigned i=0;i<6;i++) sum+=weights[i];
    for (unsigned i=0;i<6;i++) {
        if (norm) weights[i]/=sum+1e-20f;
        weights[i]*=scale;
    }
    return true;
#else
    (void)z; (void)bias; (void)ids; (void)weights; (void)norm; (void)scale;
    return false;
#endif
}
} // namespace vegajet::ds41_iq1m
