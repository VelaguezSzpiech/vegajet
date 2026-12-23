// SPDX-License-Identifier: AGPL-3.0-only
// B6 hyper-connections. W11 dfly2_ref.py mixes: row-normalize first,
// then column; 19 further rounds of row/column normalization.
#ifndef VJ_B6_EMU
#include <hip/hip_runtime.h>
#endif
#include "vj_dfly2_hc.hpp"
using namespace vegajet::b6;
namespace {
constexpr unsigned D=5120;
#define DEV __device__ __forceinline__
template<class T> DEV auto view(uint64_t a) { return reinterpret_cast<T __attribute__((address_space(1)))*>(a); }
DEV float reduce(float v) {
#pragma unroll
    for (unsigned j=32;j;j/=2) v+=__shfl_xor(v,j);
    return v;
}
DEV float sum(const float* v) { return v[0]+v[1]+v[2]+v[3]; }
DEV float four(float v,unsigned stride) {
    v+=__shfl_xor(v,stride);
    return v+__shfl_xor(v,stride*2);
}
DEV float sigmoid(float v) { return 1.f/(1.f+__expf(-v)); }
}
// Grid 78 groups: 72 paired projections and six RMS+quantizations.
extern "C" __global__ __launch_bounds__(256,6) void vj_dfly2_hc_pre(Pre a) {
    __shared__ float red[3][4];
    unsigned t=threadIdx.x,g=blockIdx.x;
    bool pair=g<72;
    unsigned m=pair?g/12:g-72,n=pair?4*D:D;
    auto x=view<const float>(pair?a.x:a.col)+m*n;
    float ss=0,u=0,v=0;
    if (pair) {
        auto fn=view<const float>(a.fn)+(g%12)*8*D;
#pragma unroll 4
        for (unsigned i=t;i<4*D;i+=256) {
            float b=x[i];
            ss=fmaf(b,b,ss); u=fmaf(fn[i],b,u); v=fmaf(fn[i+4*D],b,v);
        }
        u=reduce(u); v=reduce(v);
        if (!(t&63)) { red[1][t/64]=u; red[2][t/64]=v; }
    } else {
#pragma unroll 4
        for (unsigned i=t;i<D;i+=256) ss=fmaf(x[i],x[i],ss);
    }
    ss=reduce(ss);
    if (!(t&63)) red[0][t/64]=ss;
    __syncthreads();
    float inv=rsqrtf(sum(red[0])/float(n)+1e-20f);
    if (pair) {
        if (!t) {
            view<float>(a.z)[2*g]=sum(red[1])*inv;
            view<float>(a.z)[2*g+1]=sum(red[2])*inv;
        }
    } else {
#pragma unroll 1
        for (unsigned i=t;i<D;i+=256) {
            unsigned dst=m*D+i;
            float y=x[i]*inv*view<const float>(a.norm)[i];
            if (a.router) view<float>(a.router)[dst]=y;
            float p=fabsf(y);
#pragma unroll
            for (unsigned j=16;j;j/=2) p=fmaxf(p,__shfl_xor(p,j));
            float scale=p*(1.f/127.f);
            view<int8_t>(a.q)[dst]=scale>0?int8_t(__float2int_rn(y/scale)):0;
            if (!(t&31)) view<float>(a.s)[dst/32]=scale;
        }
    }
}
// Grid 6 x 20 groups. One wave evaluates the small HC transform while
// the other waves load residuals. Use the same collapsed row for next pre.
extern "C" __global__ __launch_bounds__(256,6) void vj_dfly2_hc_post(Post a) {
    __shared__ float mix[24];
    unsigned m=blockIdx.x,t=threadIdx.x,d=blockIdx.y*256+t;
    auto x=view<float>(a.x)+m*4*D+d;
    float old[4]={x[0],x[D],x[2*D],x[3*D]},p=view<const float>(a.partial)[m*D+d];
    if (t<64) {
        unsigned l=t&15;
        auto z=view<const float>(a.z)+m*24;
        auto base=view<const float>(a.base),sc=view<const float>(a.scale);
        if (t<4) {
            mix[t]=sigmoid(fmaf(z[t],sc[0],base[t]))+1e-6f;
            mix[4+t]=2.f*sigmoid(fmaf(z[4+t],sc[1],base[4+t]));
        }
        float c=fmaf(z[8+l],sc[2],base[8+l]);
        float mx=fmaxf(c,__shfl_xor(c,1));
        mx=fmaxf(mx,__shfl_xor(mx,2));
        c=__expf(c-mx);
        c=c/four(c,1)+1e-6f;
        c/=four(c,4)+1e-6f;
#pragma unroll 1
        for (unsigned j=1;j<20;j++) {
            c/=four(c,1)+1e-6f;
            c/=four(c,4)+1e-6f;
        }
        if (t<16) mix[8+t]=c;
    }
    __syncthreads();
    float col=0;
#pragma unroll
    for (unsigned k=0;k<4;k++) {
        float y=0;
#pragma unroll
        for (unsigned j=0;j<4;j++) y=fmaf(old[j],mix[8+j*4+k],y);
        y=fmaf(mix[4+k],p,y);
        x[k*D]=y; col=fmaf(mix[k],y,col);
    }
    view<float>(a.col)[m*D+d]=col;
}
