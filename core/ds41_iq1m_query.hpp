// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/ds41_iq1m_runtime.hpp"
#include <cmath>
#include <cstring>
#ifdef __SSE2__
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa_common.hpp"
#include <emmintrin.h>
#endif

namespace vegajet::ds41_iq1m {
// Two independent rank-zero projections. Only explicit pairs are packed;
// other same-rank lists may have a read-after-write dependency.
struct IndexPair {
    static constexpr unsigned input=1280+5120, output=4096+32;
    static bool valid(const Tp3DenseOp* ops) {
        for (unsigned j=0;j<2;++j) {
            const auto& a=ops[j];
            if (!a.index_pair || a.rank || !a.x_in || !a.y_out || !a.w_handle ||
                a.ggml_type!=uint32_t(GgmlType::BF16) || a.n_groups!=1 || a.m_tokens!=1 ||
                a.cols!=(j?5120u:1280u) || a.rows!=(j?32u:4096u)) return false;
        }
        return true;
    }
    static void pack(void* p,const Tp3DenseOp* ops) {
        std::memcpy(p,ops[0].x_in,1280*4);
        std::memcpy(static_cast<char*>(p)+1280*4,ops[1].x_in,5120*4);
    }
    static void unpack(const void* p,const Tp3DenseOp* ops) {
        std::memcpy(ops[0].y_out,p,4096*4);
        std::memcpy(ops[1].y_out,static_cast<const char*>(p)+4096*4,32*4);
    }
};

#ifdef __SSE2__
// Preserve the CSA reference's scalar scale reduction,
// including the exponent floor. Select decoded magnitudes directly, with
// alternating inclusive/exclusive ties and positive zero for either sign.
inline void query_block(const float* x,float* out) {
    float amax=6.f*vj_csa::pow2i(-126);
    for (unsigned i=0;i<32;++i) {
        float a=vj_csa::absf(x[i]);
        if (a>amax) amax=a;
    }
    float scale;
    vj_csa::e8m0_ceil_byte(amax*(1.f/6.f),&scale);
    const auto s=_mm_set1_ps(scale), sign=_mm_set1_ps(-0.f);
    for (unsigned i=0;i<32;i+=4) {
        auto t=_mm_div_ps(_mm_loadu_ps(x+i),s);
        auto a=_mm_andnot_ps(sign,t);
        // Sum exact binary increments. Unordered is code 7 as in e2m1_enc.
        auto half=_mm_set1_ps(.5f),one=_mm_set1_ps(1.f);
        auto m=_mm_and_ps(half,_mm_cmpnle_ps(a,_mm_set1_ps(.25f)));
        m=_mm_add_ps(m,_mm_and_ps(half,_mm_cmpnlt_ps(a,_mm_set1_ps(.75f))));
        m=_mm_add_ps(m,_mm_and_ps(half,_mm_cmpnle_ps(a,_mm_set1_ps(1.25f))));
        m=_mm_add_ps(m,_mm_and_ps(half,_mm_cmpnlt_ps(a,_mm_set1_ps(1.75f))));
        m=_mm_add_ps(m,_mm_and_ps(one,_mm_cmpnle_ps(a,_mm_set1_ps(2.5f))));
        m=_mm_add_ps(m,_mm_and_ps(one,_mm_cmpnlt_ps(a,_mm_set1_ps(3.5f))));
        m=_mm_add_ps(m,_mm_and_ps(_mm_set1_ps(2.f),_mm_cmpnle_ps(a,_mm_set1_ps(5.f))));
        m=_mm_or_ps(m,_mm_and_ps(sign,_mm_cmplt_ps(t,_mm_set1_ps(-.25f))));
        _mm_storeu_ps(out+i,_mm_mul_ps(m,s));
    }
}
inline void transform_query(float* q,float* out,unsigned pos,const float* freq) {
    float s[32],c[32];
    for (unsigned i=0;i<32;++i) {
        float angle=float(pos)*freq[i];
        s[i]=std::sin(angle); c[i]=std::cos(angle);
    }
    for (unsigned h=0;h<4096;h+=128) {
        float* t=q+h+64;
        for (unsigned i=0;i<32;++i) {
            float x=t[2*i],y=t[2*i+1];
            t[2*i]=x*c[i]-y*s[i]; t[2*i+1]=x*s[i]+y*c[i];
        }
        for (unsigned i=h;i<h+128;i+=32) query_block(q+i,out+i);
    }
}
#endif
} // namespace vegajet::ds41_iq1m
