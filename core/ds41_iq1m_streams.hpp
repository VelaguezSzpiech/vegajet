// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_ds41_engram_math.hpp"
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
namespace vegajet::ds41_iq1m::streams {
constexpr unsigned width=5120;
inline __m128 sum(const float* const* p,unsigned i) {
    auto s=_mm_add_ps(_mm_setzero_ps(),_mm_loadu_ps(p[0]+i));
    s=_mm_add_ps(s,_mm_loadu_ps(p[1]+i));
    return _mm_add_ps(s,_mm_loadu_ps(p[2]+i));
}
struct Moments { float x[4],k[4],dot[4]; };
// One chain per channel. Do not accumulate independent dimension stripes:
// that would change the 5120 serial rounding points of each scalar sum.
__attribute__((target("fma"))) inline Moments reduce(const float* x,const float* w,const float* const* p) {
    auto sx=_mm_setzero_ps(),sk=sx,sd=sx;
    for (unsigned i=0;i<width;i+=4) {
        __m128 a[4],k[4],q[4];
#pragma GCC unroll 4
        for (unsigned j=0;j<4;++j) {
            unsigned d=j*width+i;
            a[j]=_mm_loadu_ps(x+d);
            k[j]=sum(p,d);
            q[j]=_mm_mul_ps(a[j],_mm_loadu_ps(w+d));
        }
        _MM_TRANSPOSE4_PS(a[0],a[1],a[2],a[3]);
        _MM_TRANSPOSE4_PS(k[0],k[1],k[2],k[3]);
        _MM_TRANSPOSE4_PS(q[0],q[1],q[2],q[3]);
#pragma GCC unroll 4
        for (unsigned j=0;j<4;++j) {
            sx=_mm_fmadd_ps(a[j],a[j],sx);
            sk=_mm_fmadd_ps(k[j],k[j],sk);
            sd=_mm_fmadd_ps(q[j],k[j],sd);
        }
    }
    Moments m;
    _mm_storeu_ps(m.x,sx); _mm_storeu_ps(m.k,sk); _mm_storeu_ps(m.dot,sd);
    return m;
}
// Keep the gate and residual under the caller's original contraction policy.
inline void inject(float* x,const float* w,const float* const* p,float eps) {
    auto m=reduce(x,w,p);
    float gates[4];
    for (unsigned c=0;c<4;++c)
        gates[c]=vj_ds41::engram_gate(vj_ds41::engram_dot(m.dot[c],m.x[c],m.k[c],width,eps));
    for (unsigned i=0;i<width;i+=4) {
        auto value=sum(p,4*width+i);
#pragma GCC unroll 4
        for (unsigned c=0;c<4;++c) {
            float* dst=x+c*width+i;
            _mm_storeu_ps(dst,_mm_add_ps(_mm_loadu_ps(dst),_mm_mul_ps(_mm_set1_ps(gates[c]),value)));
        }
    }
}
} // namespace vegajet::ds41_iq1m::streams
#endif
