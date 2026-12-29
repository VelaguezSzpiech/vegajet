// SPDX-License-Identifier: AGPL-3.0-only
// Ten independent rows, weight read once per output. Eight waves
// cooperate on each 1024-column tile, including the Q8 epilogue.
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
using namespace vegajet::m5n;
#ifndef M10_AUX
#define M10_AUX 3
#endif
#ifndef M10_UNROLL
#define M10_UNROLL 1
#endif

// All activation and output row selectors are in [0,9]. Select the
// stride's four binary multiples without a vector 32-bit multiply.
__device__ __forceinline__ unsigned row10(unsigned n, unsigned stride) {
    return ((n&1) ? stride : 0u) + ((n&2) ? stride<<1 : 0u) +
           ((n&4) ? stride<<2 : 0u) + ((n&8) ? stride<<3 : 0u);
}
extern "C" __global__ __launch_bounds__(512,6) void vj_m5n_once10(const GemvSetFastKA) {
    using namespace vegajet::m5n::fastm;
    const auto* a=(const __attribute__((address_space(4))) GemvSetFastKA*)__builtin_amdgcn_kernarg_segment_ptr();
    unsigned s=0,first=0;
    while(s+1<a->nseg && blockIdx.x>=a->seg[s].wg_end)first=a->seg[s++].wg_end;
    const auto& seg=*(const FastSeg*)&a->seg[s];
    const unsigned wg=blockIdx.x-first,K=seg.cols,nb=K/32,tid=threadIdx.x,l=tid%64,wave=VJ_UNIFORM(tid/64);
    const unsigned qs=seg.xd?K:K+4*nb,ds=seg.xd?4*nb:qs;
    const Srd wq=make_srd(seg.wq,seg.rows*K),wd=make_srd(seg.wd,seg.rows*nb*2);
    const Srd xq=make_srd(seg.xq,10*qs),xd=make_srd(seg.xd?(const void*)seg.xd:seg.xq+K,10*ds);
    __shared__ Tile1024<10> L;
#pragma unroll 1
    for(unsigned p=0;p<a->rg*4;p+=8) {
        const unsigned r=(a->rg==8 ? wg<<5 : wg<<3)+p+wave;
        float acc[10]={};
#pragma unroll M10_UNROLL
        for(unsigned k=0;k<K;k+=1024) {
            const uint4 w=buf<uint4,M10_AUX>(wq,l*16,r*K+k);
            const auto d=buf<uint16_t,M10_AUX>(wd,l&~1u,r*nb*2+k/16);
            L.xq[tid]=buf<uint4>(xq,wave*qs+l*16,k);
            if(tid<128)L.xq[512+tid]=buf<uint4>(xq,(8+wave)*qs+l*16,k);
            if(tid<320)L.xd[tid]=buf<float>(xd,row10(tid/32,ds)+(tid%32)*4,k/8);
            __syncthreads();
#pragma unroll
            for(unsigned t=0;t<10;t++) {
                acc[t]=fmaf(vegajet::m5n::fastm::half(d)*L.xd[t*32+l/2],dot16(w,L.xq[t*64+l]),acc[t]);
                VJ_SCHED_BARRIER();
            }
            __syncthreads();
        }
        if(r<seg.rows){
            emit_rows<8,64>(acc,l,8,r,p+wave,seg.flags,seg.y+row10(l&7,seg.y_stride),0,L.out);
            emit_rows<2,64>(acc+8,l,2,r,p+wave,seg.flags,seg.y+row10(8+(l&1),seg.y_stride),0,L.out+256);
        }
    }
    if(seg.flags & kSegQ8Out) {
        __syncthreads();
        if(tid<320){
            const unsigned at=row10(tid/32,seg.y_q_cols)+wg*32;
            store_q8_lane(L.out[tid],seg.y_xq+at+tid%32,tid%32?nullptr:seg.y_xd+at/32);
        }
    }
#ifndef M5N_EMU
    __builtin_amdgcn_s_waitcnt(0);
#endif
}
