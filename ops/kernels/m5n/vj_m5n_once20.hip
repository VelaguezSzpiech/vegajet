// SPDX-License-Identifier: AGPL-3.0-only
// Full 20-row segment set. Router and GDP gates are dispatched separately.
// Every wave streams one 1024-column weight tile once for all twenty rows.
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"

#ifndef M5N_ONCE_AUX
#define M5N_ONCE_AUX 3
#endif
#ifndef M5N_ONCE_UNROLL
#define M5N_ONCE_UNROLL 1
#endif

using namespace vegajet::m5n;
using namespace vegajet::m5n::fastm;

extern "C" __global__ __launch_bounds__(256,6) void vj_m5n_once20(const GemvSetFastKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetFastKA*)__builtin_amdgcn_kernarg_segment_ptr();
    uint32_t s=0, first=0;
    while (s+1u<a->nseg && blockIdx.x>=a->seg[s].wg_end) first=a->seg[s++].wg_end;
    const auto& seg=*(const FastSeg*)&a->seg[s];
    const uint32_t tid=threadIdx.x, wave=VJ_UNIFORM(tid>>6);
    const uint32_t wg=blockIdx.x-first, rg=a->rg, K=seg.cols;
    const uint32_t qs=seg.xd ? K : K+K/8u, ds=seg.xd ? K/8u : qs;
    const Srd sq=make_srd(seg.xq,20u*qs), sd=make_srd(seg.xd ? static_cast<const void*>(seg.xd) : seg.xq+K,20u*ds);
    const Srd wq=make_srd(seg.wq,seg.rows*K), wd=make_srd(seg.wd,seg.rows*(K/16u));
    extern __shared__ uint4 xq[];
    float* xd = reinterpret_cast<float*>(xq+20*64); float* out=xd+20*32;
#pragma unroll 1
    for (uint32_t p=0; p<rg; ++p) {
        const uint32_t local=p*4u+wave, row=wg*(4u*rg)+local;
        float acc[20]={};
#pragma unroll 1
        for (uint32_t k=0; k<K; k+=1024u) {
            // Buffer bounds give zero on padded weight rows. All four waves
            // still participate in every input load and workgroup barrier.
            uint32_t lr=tid;
            asm volatile("" : "+v"(lr));
            lr &= 63u;
            const uint4 w=buf<uint4,M5N_ONCE_AUX>(wq,lr*16u,row*K+k);
            const float scale=half(buf<uint16_t,M5N_ONCE_AUX>(wd,lr&~1u,(row*K+k)/16u));
            // The input row is wave-uniform. The high half of each
            // wave loads the following scale row by adding one stride.
#pragma unroll M5N_ONCE_UNROLL
            for(uint32_t t=0;t<20u;t+=4u)
                xq[t*64u+tid]=buf<uint4>(sq,lr*16u,k+(t+wave)*qs);
#pragma unroll M5N_ONCE_UNROLL
            for(uint32_t t=0;t<20u;t+=8u) {
                if(t+2u*wave<20u)
                    xd[t*32u+tid]=buf<float>(sd,(lr&31u)*4u+(lr>=32u?ds:0u),k/8u+(t+2u*wave)*ds);
            }
            __syncthreads();
#pragma unroll
            for(uint32_t j=0;j<20;++j) {
                const uint4 x=xq[j*64u+lr];
                acc[j]=fmaf(scale*xd[j*32u+(lr>>1)],dot16(w,x),acc[j]);
                VJ_SCHED_BARRIER();
            }
            __syncthreads();
        }
        if(row<seg.rows) {
#pragma unroll
            for (uint32_t t=0; t<20; t+=4) {
                uint32_t lr=tid;
                asm volatile("" : "+v"(lr));
                emit_rows<4,64>(acc+t,lr & 63u,4,row,local,seg.flags,seg.y+t*seg.y_stride,seg.y_stride,out+t*32u);
                VJ_SCHED_BARRIER();
            }
        }
    }
    if(seg.flags & kSegQ8Out) {
        __syncthreads();
        for(uint32_t i=tid; i<20*32; i+=256) {
            const uint32_t at=(VJ_UNIFORM(i>>6)*2u)*seg.y_q_cols
                             + ((i&32u)?seg.y_q_cols:0u) + wg*32u + (i&31u);
            store_q8_lane(out[i],seg.y_xq+at,(i&31u)?nullptr:seg.y_xd+(at>>5));
        }
    }
}
