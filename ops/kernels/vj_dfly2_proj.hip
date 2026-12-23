// SPDX-License-Identifier: AGPL-3.0-only
// W11 engine_f3 tile_q8 data order. On-chip reuse across the six block
// positions. Output can feed Q8 directly, avoiding a separate wo_a pass.
#include "vj_dfly2_proj.hpp"
#ifdef VJ_B6_CPU
#include <cmath>
#define VJ_P inline
#else
#include <hip/hip_runtime.h>
#define VJ_P __device__ __forceinline__
#endif
namespace {
using vegajet::b6::Proj;
#ifdef VJ_B6_CPU
template<class T> inline auto load(uint64_t a) { return reinterpret_cast<const T*>(a); }
inline int dot4(uint32_t w,uint32_t x,int sum) {
    for (unsigned i=0;i<32;i+=8) sum+=int8_t(w>>i)*int8_t(x>>i);
    return sum;
}
#else
template<class T> VJ_P auto load(uint64_t a) { return reinterpret_cast<const T __attribute__((address_space(1)))*>(a); }
template<class T> VJ_P auto store(uint64_t a) { return reinterpret_cast<T __attribute__((address_space(1)))*>(a); }
VJ_P int dot4(uint32_t w,uint32_t x,int sum) { return __builtin_amdgcn_sdot4(int(w),int(x),sum,false); }
#endif

template<unsigned M> VJ_P void partial(Proj a,unsigned tile,unsigned wave,unsigned lane,float (&out)[M]) {
    unsigned offset=a.group?(tile/16)*a.cols:0;
    unsigned width=a.cols/128; // blocks of 32 per wave, even
    unsigned start=wave*width;
    auto w=load<uint32_t>(a.codes);
    auto scales=load<_Float16>(a.scales);
#pragma unroll 1
    for (unsigned block=start;block<start+width;block+=2) {
        unsigned at=tile*a.cols+block*32+lane;
#pragma unroll
        for (unsigned h=0;h<2;h++) {
            uint32_t packed[8];
#pragma unroll
            for (unsigned i=0;i<8;i++) packed[i]=w[((at-lane)*2+lane+h*64)*8+i];
            float ws=float(scales[2*at+h]);
#pragma unroll
            for (unsigned m=0;m<M;m++) {
                unsigned col=m*a.xstride+offset+(block+h)*32;
                int d=0;
#pragma unroll
                for (unsigned i=0;i<8;i++) d=dot4(packed[i],load<uint32_t>(a.xq)[col/4+i],d);
                out[m]=fmaf(float(d)*ws,load<float>(a.xs)[col/32],out[m]);
            }
        }
    }
}
#ifndef VJ_B6_CPU
template<unsigned M> VJ_P void project(Proj a) {
    __shared__ float parts[4*M*64];
    unsigned tid=threadIdx.x,lane=tid&63,wave=__builtin_amdgcn_readfirstlane(tid>>6);
    float p[M]{};
    partial<M>(a,blockIdx.x,wave,lane,p);
#pragma unroll
    for (unsigned m=0;m<M;m++) parts[(wave*M+m)*64+lane]=p[m];
    __syncthreads();
#pragma unroll 1
    for (unsigned m=wave;m<M;m+=4) {
        unsigned i=m*64+lane;
        float v=parts[i]+parts[i+M*64]+parts[i+2*M*64]+parts[i+3*M*64];
        unsigned dst=m*a.ystride+blockIdx.x*64+lane;
        if (a.y) {
            auto y=store<float>(a.y);
            y[dst]=a.add?y[dst]+v:v;
        } else {
            float peak=fabsf(v);
#pragma unroll
            for (int j=16;j;j>>=1) peak=fmaxf(peak,__shfl_xor(peak,j));
            float scale=peak*(1.f/127.f);
            store<int8_t>(a.yq)[dst]=scale>0?int8_t(__float2int_rn(v/scale)):0;
            if (!(lane&31)) store<float>(a.ys)[dst/32]=scale;
        }
    }
}
#endif
}
#ifndef VJ_B6_CPU
extern "C" __global__ __launch_bounds__(256,5) void vj_dfly2_proj_m1(Proj a) { project<1>(a); }
extern "C" __global__ __launch_bounds__(256,5) void vj_dfly2_proj_m6(Proj a) { project<6>(a); }
#endif
