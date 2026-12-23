// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_dot4_hdr.hip"
#include "vj_ds41_fitq_act_bridge.hip"
#include "vj_ds41_fitq_verify.hpp"
#include "vj_prefill_moe_fitq_t3.hpp"
#undef VJ_FITQ_HELPERS_ONLY

namespace fitq_prefill {
using namespace fitq_hdr;
// One CTA per expert. Keep invalid IDs for the W4 status check but use
// slab zero for their finite intermediate, exactly like select_slot().
extern "C" __global__ __launch_bounds__(128)
void vj_prefill_fitq_groups(GroupArgs a) {
    U t=threadIdx.x, id=blockIdx.x;
    if (id>=a.experts || !a.m || a.m>max_rows) return;
    __shared__ U masks[128];
    U mask=0;
    if (t<a.m) {
        auto ids=ptr<const U>(a.ids+mul24(t,a.id_stride));
        auto wt=ptr<const U>(a.weights+mul24(t,a.wt_stride));
#pragma nounroll
        for (U j=0;j<6;++j) {
            U e=ids[j];
            if ((e<a.experts ? e : 0)==id) mask|=1u<<j;
            if (!id) {
                ptr<U>(a.compact)[t*6+j]=e;
                ptr<U>(a.compact)[(a.m+t)*6+j]=wt[j];
            }
        }
    }
    masks[t]=mask;
    __syncthreads();
    if (!t) {
        auto group=ptr<Group>(a.groups)+id;
        U n=0;
        for (U i=0;i<a.m;++i) if (masks[i]) group->owner[n++]=(i<<8)|masks[i];
        group->n=n;
    }
    __builtin_amdgcn_s_waitcnt(0);
}

// One CTA owns an entire 16-row band for ALL owners of the expert.
// Trade K parallelism for fanout: L = 16,8,4,2,1 lanes per output,
// eight accumulators per lane. Each K stripe is fetched once even for
// a 128-way hotspot. Each token contributes one Q8 vector per K tile.
extern "C" __global__ __launch_bounds__(256,5)
void vj_prefill_fitq_project(Project a) {
    U id=blockIdx.y, band=blockIdx.x, k=a.k, rows=k==5120 ? 768 : 5120;
    if (id>=a.experts || band>=rows/16 || (k!=768 && k!=5120)) return;
    auto group=reinterpret_cast<const Group __attribute__((address_space(4)))*>(a.groups)+id;
    U n=group->n;
    if (!n || n>128) return;
    U shift=n<=8 ? 4 : n<=16 ? 3 : n<=32 ? 2 : n<=64 ? 1 : 0;
    U L=1u<<shift, t=threadIdx.x, r=t>>4, lane=t&(L-1), first=((t&15)>>shift)*8;
    U row=band*16+r, stride=1474560+2*rows;
    uint64_t bank=a.bank+id*stride;
    auto w=ptr<const uint4>(bank+band*(6*k));
    __shared__ uint4 weights[96], q[128];
    __shared__ U owners[128], offsets[128];
    __shared__ Header headers[128];
    __shared__ float scales[16];
    if (t<16) scales[t]=float(ptr<const _Float16>(bank+1474560)[band*16+t]);
    if (t<n) {
        U owner=ptr<const Group>(a.groups)[id].owner[t], m=owner>>8;
        U off=k==768 ? mul24(6*m+__builtin_ctz(owner&63),784) : m*5136;
        owners[t]=owner; offsets[t]=off;
        auto h=ptr<const Header>(a.frames+off);
        headers[t]={h->act_scale,h->sum_q};
    }
    __syncthreads();
    U owner_idx=t>>shift;
    U src=owner_idx<n ? offsets[owner_idx]+lane*16 : 0;
    int acc[8]={};
    U j=r*3>>1, base=lane*24;
#pragma nounroll
    for (U b=0;b<k;b+=16*L) {
        if (b) __syncthreads();
        if (t<L*6) weights[t]=w[b*6/16+t];
        if (owner_idx<n) q[t]=*ptr<const uint4>(a.frames+8+src+b);
        __syncthreads();
        auto ring=reinterpret_cast<const U*>(weights)+base;
        Row d=decode<12,true>(ring[j ? j-1 : 23],ring[j],ring[j+1],(r&1)*16);
#pragma unroll
        for (U i=0;i<8;++i) if (first+i<n) {
            uint4 v=q[((first+i)<<shift)+lane];
            acc[i]=block(d,v.x,v.y,v.z,v.w,acc[i]);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    float scale=scales[r];
#pragma unroll
    for (U i=0;i<8;++i) if (first+i<n) {
        int v=acc[i];
#pragma unroll
        for (U delta=8;delta;delta>>=1) if (L>delta) v+=__shfl_xor(v,delta,64);
        if (!lane) {
            U owner=owners[first+i], m=owner>>8;
            float y=epilogue(v,headers[first+i],a.unit,scale);
            for (U mask=owner&63;mask;mask&=mask-1)
                ptr<float>(a.out)[(m*6+__builtin_ctz(mask))*rows+row]=y;
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(384)
void vj_prefill_fitq_bridge(fitq_verify::GuBridge a) {
    U slot=blockIdx.y, lane=threadIdx.x&63, j=(threadIdx.x>>6)*128+lane;
    U off=slot*768*4;
    float2 g=inverse(a.gate+off,a.signs_out,j,lane);
    float2 u=inverse(a.up+off,a.signs_out,j,lane);
    float x=swiglu(g.x,u.x), y=swiglu(g.y,u.y);
    asm("" : "+v"(x), "+v"(y));
    __shared__ fitq_act::Scratch s;
    fitq_act::bridge<6,1,true>({0,a.signs_in,a.frames+slot*784,768,0},s,x,y);
    __builtin_amdgcn_s_waitcnt(0);
}
}
#undef DEV
