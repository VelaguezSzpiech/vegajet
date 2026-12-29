// SPDX-License-Identifier: AGPL-3.0-only
// One token, 1 x 1024. The thirteen sums are independent; publish all at once.
// As for vj_hy41_step.hip build with -ffp-contract=off.
#ifdef HY41_EMU
#include "tests/hy41_emu.hpp"
#define EN_PTR(T,p) reinterpret_cast<T*>(p)
#else
#include <hip/hip_runtime.h>
#include "ops/kernels/vj_global_ptr.hiph"
#define EN_PTR(T,p) VJ_GLOBAL_PTR(T,p)
#endif
#include "core/hy41_step_abi.hpp"
using namespace vegajet::hy41;
static __device__ __forceinline__ float en_wave(float v) {
#pragma unroll
    for (int d=1;d<64;d*=2) v+=__shfl_xor(v,d,64);
    return v;
}
#ifdef VJ_HY_NO_ENTRY        // body for ops/kernels/vj_hy41_rk.hip
static __device__ __forceinline__ void vj_hy41_engram_parallel(EngramKA a) {
#else
extern "C" __global__ __launch_bounds__(1024) void vj_hy41_engram_parallel(EngramKA a) {
#endif
    __shared__ float part[16][13], total[13];
    const unsigned t=threadIdx.x, w=t/64;
    auto kv=EN_PTR(const float,a.kv);
    auto bias=EN_PTR(const float,a.kv_b);
    auto gate=EN_PTR(const float,a.gate);
    auto x=EN_PTR(float,a.streams);
#pragma nounroll
    for (unsigned c=0;c<4;++c) {
        float sk=0,sx=0,dot=0;
#pragma unroll
        for (unsigned i=0;i<3;++i) {
            const unsigned j=c*kDim+i*1024+t;
            const float k=kv[j]+bias[j], v=x[j];
            sk+=k*k; sx+=v*v; dot+=v*k*gate[j];
        }
        sk=en_wave(sk); sx=en_wave(sx); dot=en_wave(dot);
        if (!(t&63)) {
            part[w][3*c]=sk; part[w][3*c+1]=sx; part[w][3*c+2]=dot;
        }
    }
    float sv=0;
#pragma unroll
    for (unsigned i=0;i<3;++i) {
        const unsigned j=4*kDim+i*1024+t;
        const float k=kv[j]+bias[j]; sv+=k*k;
    }
    sv=en_wave(sv);
    if (!(t&63)) part[w][12]=sv;
    __syncthreads();
    if (t<13) {
        float sum=0;
#pragma unroll
        for (unsigned i=0;i<16;++i) sum+=part[i][t];
        total[t]=sum;
    }
    __syncthreads();
    const float inv=rsqrtf(total[12]/float(kDim)+kEngramEps);
    float g[4];
#pragma unroll
    for (unsigned c=0;c<4;++c) {
        const float ik=rsqrtf(total[3*c]/float(kDim)+kEngramEps);
        const float d=total[3*c+2]*ik*rsqrtf(total[3*c+1]/float(kDim)+kEngramEps)*rsqrtf(float(kDim));
        const float r=sqrtf(fmaxf(fabsf(d),1e-6f));
        g[c]=1.f/(1.f+expf(d<0.f?r:-r));
    }
#pragma nounroll
    for (unsigned i=0;i<3;++i) {
        const unsigned j=i*1024+t;
        const float s=(kv[4*kDim+j]+bias[4*kDim+j])*inv*EN_PTR(const float,a.gamma)[j];
#pragma unroll
        for (unsigned c=0;c<4;++c) x[c*kDim+j]+=s*(g[c]+EN_PTR(const float,a.scale)[c*kDim+j]);
    }
}
#undef EN_PTR
