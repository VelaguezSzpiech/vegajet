// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// Select operands, not rounded products. This retains both original FMA
// contractions, including when a new maximum rescales the running prefix.
__device__ __forceinline__ void iq_csa_fold(float s,float x,float y,
        float& m,float& l,float& a,float& b) {
    const bool grow=s>m;
    const float w=csa_exp_le0(-fabsf(s-m));
    l=fmaf(grow ? l : 1.f,w,grow ? 1.f : l);
    a=fmaf(grow ? a : x,w,grow ? x : a);
    b=fmaf(grow ? b : y,w,grow ? y : b);
    m=grow ? s : m;
}
