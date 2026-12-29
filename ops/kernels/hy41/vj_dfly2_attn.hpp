// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
#include <math.h>
namespace vegajet::b6 {
// Grid groups (local heads,slot?1:6); each block 256 threads. All per-head
// tables are pre-offset by first local head. block has already had RoPE.
// slot=0: backbone, all six own keys visible. slot 1..5: correction, only
// block[0..slot] visible in the second, separately normalized branch.
struct Attention {
    // Paired cos,sin [6][32][2] published by the preceding KV RoPE.
    uint64_t q,keys,valid,block,sink,phase,oq,os,relative,block_sink,gate,gate_bias;
    unsigned pos,slot,heads,pad;
    bool ready() const {
        if (!pos || pos>1048576-6 || slot>5 || (heads!=16 && heads!=24)) return false;
        if (!q || !keys || !valid || !block || !sink || !phase || !oq || !os || (keys|block)%16) return false;
        return !slot || (relative && block_sink && gate && gate_bias);
    }
};
static_assert(sizeof(Attention)==112);
#if defined(__HIP_DEVICE_COMPILE__)
#define VJ_FOLD __device__ __forceinline__
#else
#define VJ_FOLD inline
#endif
VJ_FOLD float fast_exp(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __expf(x);
#else
    return expf(x);
#endif
}
struct Fold {
    float top,den;
    // Sink contributes to the denominator only and exactly once, in wave 0.
    VJ_FOLD void push(float score,float& old,float& next) {
        float m=fmaxf(top,score);
        float decay=fast_exp(-fabsf(top-score));
        old=score>top?decay:1.f; next=score>top?1.f:decay;
        den=fmaf(den,old,next); top=m;
    }
};
VJ_FOLD float rotation(float v,float other,float c,float s,bool odd) {
    return fmaf(odd?other:-other,s,v*c);
}
VJ_FOLD float merge(const float* part,float* weights) {
    float m=fmaxf(fmaxf(part[0],part[2]),fmaxf(part[4],part[6]));
    float den=0;
    for (unsigned i=0;i<4;i++) {
        weights[i]=fast_exp(part[2*i]-m);
        den=fmaf(weights[i],part[2*i+1],den);
    }
    return 1.f/den;
}
#undef VJ_FOLD
} // namespace vegajet::b6
