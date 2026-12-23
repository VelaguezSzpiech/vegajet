// SPDX-License-Identifier: AGPL-3.0-only
// B6-specific top-three, not the target top-six. Scoring follows W11:
// bias only for selection, normalized unbiased sqrt-softplus times 1.5.
#ifndef VJ_B6_EMU
#include <hip/hip_runtime.h>
#endif
#include "vj_dfly2_route.hpp"
using namespace vegajet::b6;
namespace {
constexpr unsigned D=5120;
#define DEV __device__ __forceinline__
template<class T> DEV auto view(uint64_t a) { return reinterpret_cast<T __attribute__((address_space(1)))*>(a); }
DEV float score(float x) { return sqrtf(fmaxf(0,x)+log1pf(__expf(-fabsf(x)))); }
}
#define KERNEL extern "C" __global__ __launch_bounds__(256,6) void
// 128 WGs. Load each BF16 gate weight once for all six activations.
KERNEL vj_dfly2_gate(Gate a) {
    __shared__ float part[6][4];
    unsigned t=threadIdx.x,e=blockIdx.x;
    float z[6]{};
#pragma unroll 1
    for (unsigned i=t;i<D;i+=256) {
        float w=__uint_as_float(unsigned(view<const uint16_t>(a.weight)[e*D+i])<<16);
#pragma unroll
        for (unsigned m=0;m<6;m++) z[m]=fmaf(w,view<const float>(a.x)[m*D+i],z[m]);
    }
#pragma unroll
    for (unsigned m=0;m<6;m++) {
#pragma unroll
        for (unsigned j=32;j;j/=2) z[m]+=__shfl_xor(z[m],j);
        if (!(t&63)) part[m][t/64]=z[m];
    }
    __syncthreads();
    if (t<6) view<float>(a.logits)[t*128+e]=part[t][0]+part[t][1]+part[t][2]+part[t][3];
}
// Six WGs. Wave 0 folds the two halves; tie break on the lower id.
KERNEL vj_dfly2_top(Top a) {
    unsigned t=threadIdx.x,m=blockIdx.x;
    if (t>=64) return;
    auto z=view<const float>(a.logits)+m*128;
    auto bias=view<const float>(a.bias);
    float lo=score(z[t])+bias[t],hi=score(z[t+64])+bias[t+64];
    float value[3]{};
#pragma unroll
    for (unsigned k=0;k<3;k++) {
        float best=fmaxf(lo,hi);
#pragma unroll
        for (unsigned j=32;j;j/=2) best=fmaxf(best,__shfl_xor(best,j));
        float id=lo==best?float(t):hi==best?float(t+64):128.f;
#pragma unroll
        for (unsigned j=32;j;j/=2) id=fminf(id,__shfl_xor(id,j));
        unsigned e=unsigned(id);
        if (e>=128) e=0; // keep all reads in bounds even for poisoned logits
        if (!t) {
            view<uint32_t>(a.ids)[3*m+k]=e;
            value[k]=score(z[e]);
        }
        if (t==e) lo=-INFINITY;
        if (t+64==e) hi=-INFINITY;
    }
    if (!t) {
        float inv=1.5f/(value[0]+value[1]+value[2]+1e-20f);
#pragma unroll
        for (unsigned i=0;i<3;i++) view<float>(a.weights)[3*m+i]=value[i]*inv;
    }
}
// Grid 6 x 20. The host supplies decoded target Q5_K rows, no embedding copy.
KERNEL vj_dfly2_seed(Seed a) {
    unsigned m=blockIdx.x,i=blockIdx.y*256+threadIdx.x;
    float v=m?view<const float>(a.mask)[i]:fmaf(view<const float>(a.gate)[i],view<const float>(a.fused)[i],view<const float>(a.anchor)[i]);
    view<float>(a.col)[m*D+i]=v;
#pragma unroll
    for (unsigned k=0;k<4;k++) view<float>(a.x)[(m*4+k)*D+i]=v;
}
// Correction width/256 WGs. No clamp here (unlike the backbone FFN).
KERNEL vj_dfly2_silu(Silu a) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    float x=view<const float>(a.gate)[i];
    float y=x/(1+__expf(-x))*view<const float>(a.up)[i];
    float peak=fabsf(y);
#pragma unroll
    for (unsigned j=16;j;j/=2) peak=fmaxf(peak,__shfl_xor(peak,j));
    float scale=peak*(1.f/127.f);
    view<int8_t>(a.q)[i]=scale>0?int8_t(__float2int_rn(y/scale)):0;
    if (!(i&31)) view<float>(a.s)[i/32]=scale;
}
