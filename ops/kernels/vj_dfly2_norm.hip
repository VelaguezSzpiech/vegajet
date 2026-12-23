// SPDX-License-Identifier: AGPL-3.0-only
// W11 dfly2f_norms adapted for split Q5_K embeddings (decoded FP32 rows)
// and phase reuse by every local attention head.
#ifndef VJ_B6_EMU
#include <hip/hip_runtime.h>
#endif
#include "vj_dfly2_norm.hpp"
#include "vj_dfly2_attn.hpp"
using namespace vegajet::b6;
namespace {
template<class T> __device__ __forceinline__ auto view(uint64_t a) {
    return reinterpret_cast<T __attribute__((address_space(1)))*>(a);
}
__device__ __forceinline__ float reduce(float v) {
#pragma unroll
    for (unsigned j=32;j;j/=2) v+=__shfl_xor(v,j);
    return v;
}
template<unsigned N> __device__ __forceinline__ void normalize(Norm a,unsigned row,bool second) {
    __shared__ float sums[4];
    unsigned t=threadIdx.x;
    auto x=view<const float>(a.mode==Norm::pair && second?a.x2:a.x)+row*a.stride+(N==512?1280:0);
    auto w=view<const float>(second?a.w2:a.w);
    float data[N/256],ss=0;
#pragma unroll
    for (unsigned i=0;i<N/256;i++) {
        data[i]=x[t+256*i];
        ss=fmaf(data[i],data[i],ss);
    }
    ss=reduce(ss);
    if (!(t&63)) sums[t/64]=ss;
    __syncthreads();
    float inv=rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])*(1.f/N)+1e-20f);
    if constexpr (N==512) {
        unsigned slot=a.slot+row;
        auto blk=view<float>(a.y)+slot*512;
        blk[t]=data[0]*inv*w[t];
        float v=data[1]*inv*w[t+256];
        if (t>=192) {
            float s,c;
            sincosf(float(a.pos+slot)*view<const float>(a.freq)[(t-192)/2],&s,&c);
            view<float>(a.phase)[slot*64+t-192]=(t&1)?s:c;
            v=rotation(v,__shfl_xor(v,1),c,s,t&1);
        }
        blk[t+256]=v;
    } else {
#pragma unroll 5
        for (unsigned i=0;i<N/256;i++) {
            unsigned col=i*256+t,off=(second?N:0)+row*N+col;
            float v=(N==5120?x[col]:data[i])*inv*w[col];
            if (a.mode==Norm::final_rms) view<float>(a.y)[off]=v;
            else {
                float peak=fabsf(v);
#pragma unroll
                for (unsigned j=16;j;j/=2) peak=fmaxf(peak,__shfl_xor(peak,j));
                float scale=peak*(1.f/127.f);
                view<int8_t>(a.q)[off]=scale>0?int8_t(__float2int_rn(v/scale)):0;
                if (!(t&31)) view<float>(a.s)[off/32]=scale;
            }
        }
    }
}
}
extern "C" __global__ __launch_bounds__(256,5) void vj_dfly2_norm(Norm a) {
    bool second=blockIdx.x>=a.rows;
    unsigned row=second?blockIdx.x-a.rows:blockIdx.x;
    if (a.mode!=Norm::qkv) normalize<5120>(a,row,second);
    else if (second) normalize<512>(a,row,true);
    else normalize<1280>(a,row,false);
}
