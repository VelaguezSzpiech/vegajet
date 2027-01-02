// SPDX-License-Identifier: AGPL-3.0-only
// Sixteen groups each publish eight triples. Only the last producer in each
// 128-cell tile continues as a mixing group; no full-grid rendezvous.
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#ifdef HY41_EMU
#include "tests/hy41_emu_amd.hpp"
#endif
#include "core/hy41_out_site_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_cells.hiph"
namespace vegajet::hy41 {
static __device__ __forceinline__ bool out_site_publish(const OutSiteKA& args,unsigned g,float* scratch) {
    using namespace simd;
    const unsigned t=threadIdx.x, b=t/16, l=t%16;
    constexpr unsigned nb=8;
    const unsigned src=b;
    float x[16];
    __builtin_memcpy(x,tp<const float>(args.x)+t*16,64);
    // Row stride between successive iterations is constant except at 8,16.
    // Each chunk gets the same 16-lane reduction as the original row1.
#pragma nounroll
    for(unsigned i=0;i<24;++i){
        const unsigned row=g*8+(i%8)+(i/8)*kCells;
        const auto w=tp<const uint8_t>(args.w)+row*q8_stride(nb*256);
        uint32_t q[4];uint16_t h;
        __builtin_memcpy(q,w+q8_off(src,l),16);
        __builtin_memcpy(&h,w+q8_scale_off(nb,src,l),2);
        float v=0;
#pragma unroll
        for(unsigned j=0;j<4;++j)v=dot4(q[j],x+j*4,v);
        v*=simd::half(h);
#ifndef HY41_EMU
        asm volatile("" : "+v"(v)); // round before DPP
#endif
        v=sum16(v);
        if(l==15)scratch[i*nb+b]=v;
    }
    __syncthreads();
    if(t<24){
        float v=0;
#pragma unroll
        for(unsigned i=0;i<nb;++i)v+=scratch[t*nb+i];
        tp<float>(args.site.s.partial)[g*8+t%8+(t/8)*kCells]=v;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
    __syncthreads();
    if(!t){
        auto count=tp<uint32_t>(args.counters)+g/kOutSiteTile;
#ifdef HY41_EMU
        const auto prior=atomicAdd(count,1u);
#else
        const auto prior=__hip_atomic_fetch_add(count,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
#endif
        scratch[0]=prior==kOutSiteTile-1 ? 1.f : 0.f;
        if(prior==kOutSiteTile-1)*count=0;
    }
    __syncthreads();
#ifdef HY41_EMU
    if(!scratch[0])return false;
#else
    if(!__builtin_amdgcn_readfirstlane(__builtin_bit_cast(uint32_t,scratch[0])))return false;   // a whole wave leaves or stays
#endif
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
    __syncthreads();
    return true;
}
}
#define VJ_HY_OUT_SITE 1
#define VJ_HY_SITE4 1
#include "ops/kernels/hy41/vj_hy41_site.hip"
