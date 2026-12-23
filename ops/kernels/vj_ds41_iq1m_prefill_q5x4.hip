// SPDX-License-Identifier: AGPL-3.0-only
// Four independent prefill rows, one half-wave per output channel. Preserve
// the original 32-lane reduction, including separate dot and minimum terms.
#include <hip/hip_runtime.h>
#include "ops/kernels/vj_ds41_iq1m_dense_abi.hpp"
#include "ops/kernels/vj_ds41_iq1m_q5_header.hpp"

using namespace vegajet::ds41_iq1m_dense_abi;
namespace {
template<class T> using Global=T __attribute__((address_space(1)))*;
struct Words { uint32_t lo,hi; };
struct Eight { float v[8]; };

__device__ __forceinline__ uint32_t codes(unsigned low,unsigned high,unsigned group) {
    return ((low >> (4*(group&1))) & 0x0f0f0f0fu) |
           (((high >> group) & 0x01010101u) << 4);
}
}

extern "C" __global__ __launch_bounds__(256,4)
void vj_ds41_iq1m_prefill_q5x4(DenseF32Args a) {
    if (a.abi!=kDenseAbiMagic || !a.n_groups || (a.cols&255) || (a.rows&7) || a.add_to_out) return;
    const unsigned g=blockIdx.y%a.n_groups, token=4*(blockIdx.y/a.n_groups);
    const unsigned wave=__builtin_amdgcn_readfirstlane(threadIdx.x>>6);
    const unsigned first=blockIdx.x*8+wave*2;
    if (first>=a.rows || token+4>a.m_tokens) return;
    const unsigned lane=threadIdx.x&31, side=(threadIdx.x>>5)&1;
    const unsigned group=lane>>2, offset=(lane&3)*8, blocks=a.cols>>8;
    const unsigned bytes=blocks*176;
    const auto weight=reinterpret_cast<Global<const unsigned char>>(a.w_ptr)+
        (uint64_t(g)*a.rows+first)*bytes;
    const auto input=reinterpret_cast<Global<const float>>(a.x_f32)+uint64_t(token)*a.x_stride+uint64_t(g)*a.cols;
    float accum[4]{};
    #pragma nounroll
    for (unsigned b=0;b<blocks;b++) {
        const auto w=weight+(b*176+(side?bytes:0));
        Q5Header h;
        Words high,low;
        __builtin_memcpy(&h,w,sizeof h);
        __builtin_memcpy(&high,w+16+offset,sizeof high);
        __builtin_memcpy(&low,w+48+(group>>1)*32+offset,sizeof low);
        Eight inputs[4];
        #pragma unroll
        for (unsigned i=0;i<4;i++)
            __builtin_memcpy(&inputs[i],input+i*a.x_stride+b*256+lane*8,sizeof(Eight));
        __builtin_amdgcn_sched_barrier(0);
        const auto f=q5_factors(h,group);
        const unsigned p=codes(low.lo,high.lo,group), q=codes(low.hi,high.hi,group);
        Eight values;
        #pragma unroll
        for (unsigned j=0;j<8;j++) values.v[j]=float(((j<4?p:q)>>(8*(j&3)))&255u);
        #pragma unroll
        for (unsigned i=0;i<4;i++) {
            const Eight& x=inputs[i];
            float sx=0,dot=0;
            #pragma unroll
            for (unsigned j=0;j<8;j++) {
                dot=fmaf(values.v[j],x.v[j],dot);
                sx+=x.v[j];
            }
            accum[i]+=fmaf(f.scale,dot,-(f.minimum*sx));
        }
    }
    const auto out=reinterpret_cast<Global<float>>(a.y_out)+uint64_t(token)*a.y_stride+uint64_t(g)*a.rows+first+side;
    #pragma unroll
    for (unsigned i=0;i<4;i++) {
        float v=accum[i];
        #pragma unroll
        for (unsigned d=16;d;d>>=1) v+=__shfl_xor(v,d);
        if (!lane) out[i*a.y_stride]=v;
    }
}
