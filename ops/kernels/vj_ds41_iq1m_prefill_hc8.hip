// SPDX-License-Identifier: AGPL-3.0-only
// Eight disjoint mHC rows. Reuse the dual half-row mix from sol_dual;
// unlike the 44-group path no group waits for a different group to run.
#define VJ_SOL_DUAL
#include "ops/kernels/vj_ds41_hc_pre_v2.hip"
#undef VJ_SOL_DUAL

namespace vjhcv2 {
#ifdef VJ_DS41_HC_PRE_V2_CPU_EMU
inline
#else
__device__ __forceinline__
#endif
VjDs41HcPreV2Args prefill_row(VjDs41HcPreV2Args a,unsigned i) {
    a.x+=81936*i; a.pre_in+=81936*i;
    a.scratch+=kScratchBytes*i; a.status+=4*i;
    a.pre+=96*i; a.post+=96*i; a.comb+=96*i;
    a.y+=20480*i; a.n=1;
    return a;
}
#ifdef VJ_DS41_HC_PRE_V2_CPU_EMU
inline
#else
__device__ __forceinline__
#endif
float4 collapse4(float4 c,float4 u,float4 v,float4 w,float4 z) {
    float4 y;
    y.x=(c.x*u.x+c.y*v.x)+(c.z*w.x+c.w*z.x);
    y.y=(c.x*u.y+c.y*v.y)+(c.z*w.y+c.w*z.y);
    y.z=(c.x*u.z+c.y*v.z)+(c.z*w.z+c.w*z.z);
    y.w=(c.x*u.w+c.y*v.w)+(c.z*w.w+c.w*z.w);
    return y;
}
}
#ifndef VJ_DS41_HC_PRE_V2_CPU_EMU
extern "C" __global__ __launch_bounds__(256,4)
void vj_ds41_iq1m_prefill_hc8(vjhcv2::VjDs41HcPreV2Args tile) {
    using namespace vjhcv2;
    const unsigned i=blockIdx.y,t=threadIdx.x;
    if (i>=tile.n || tile.n>8) return;
    const auto a=prefill_row(tile,i);
    if (a.dim!=5120 || a.flags!=kOutF32 || !tile.scratch || !tile.norm_w || !tile.y) {
        if (!t && !blockIdx.x && tile.status) *vjg<unsigned>(a.status)=1;
        return;
    }
    if (blockIdx.x<48) { sol_mix(a); return; }
    if (blockIdx.x!=48) return;
    // Same four ordered sums and 8 half-wave reductions as HC v2. Each
    // thread retains its own five vectors until the inverse is available.
    __shared__ float sums[8];
    const auto x=vjgc<float>(a.x);
    const auto c=ld_f4<true>(vjgc<float>(a.pre_in));
    float4 values[5];
    float sx=0,sy=0,sz=0,sw=0;
    #pragma unroll
    for (unsigned j=0;j<5;j++) {
        auto p=x+4*(t+256*j);
        auto u=ld_f4<true>(p),v=ld_f4<true>(p+5120);
        auto w=ld_f4<true>(p+10240),z=ld_f4<true>(p+15360);
        const auto y=collapse4(c,u,v,w,z);
        values[j]=y;
        sx=fmaf(y.x,y.x,sx); sy=fmaf(y.y,y.y,sy);
        sz=fmaf(y.z,y.z,sz); sw=fmaf(y.w,y.w,sw);
        __builtin_amdgcn_sched_barrier(0);
    }
    const float part=warp32_sum((sx+sy)+(sz+sw));
    if (!(t&31)) sums[t>>5]=part;
    __syncthreads();
    if (!t) {
        float sum=sums[0]+sums[1];
        for (unsigned j=2;j<8;j++) sum+=sums[j];
        sums[0]=1.f/sqrtf(sum/5120.f+a.norm_eps);
    }
    __syncthreads();
    float inv=sums[0];
    #pragma unroll
    for (unsigned j=0;j<5;j++) {
        unsigned offset=4*(t+256*j);
        const auto g=ld_f4<false>(vjgc<float>(a.norm_w)+offset);
        auto y=values[j];
        y.x=(y.x*inv)*g.x; y.y=(y.y*inv)*g.y;
        y.z=(y.z*inv)*g.z; y.w=(y.w*inv)*g.w;
        st_f4<false>(vjg<float>(a.y)+offset,y);
    }
}
#endif
