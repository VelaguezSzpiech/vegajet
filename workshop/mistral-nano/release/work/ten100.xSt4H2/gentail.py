from pathlib import Path
src=Path('../../src/ops/kernels')
s=(src/'vj_gemv_q8_body.hiph').read_text()
i=s.index('    const uint32_t n16 = K >> 4;',s.index('    // 2) segment of this workgroup'))
frag='''#ifdef VJ_Q8_BLOCKED_N
    // A row of blocked Q8 is spread across the K blocks of a 32-output strip.
    // The existing prologue above supplies the same rounded activations for M=1..4.
    constexpr unsigned tile=VJ_Q8_BLOCKED_N;
    const unsigned row=(bx-wg0)*tile, n=tid&(tile-1), batch=tid/tile;
    const unsigned group=(row>>5);
    const auto q=vegajet::m5n::fastm::make_srd((const void*)wqb,K*rows);
    const auto d=vegajet::m5n::fastm::make_srd((const void*)wdb,nb*rows*2);
    const unsigned start=(row&31)+n, end=nb;
    float acc[4]={};
    for(unsigned u=batch;u<end;u+=256/tile){
        unsigned xoff=(u*32+start);
        auto lo=vegajet::m5n::fastm::buf<uint4,0>(q,32*xoff-16*start,group*32*K);
        auto hi=vegajet::m5n::fastm::buf<uint4,0>(q,32*xoff-16*start+512,group*32*K);
        auto bits=vegajet::m5n::fastm::buf<uint16_t,0>(d,2*xoff,group*2*K);
        float dw=vegajet::m5n::fastm::half(bits);
#pragma unroll
        for(unsigned t=0;t<4;t++)if(t<M){
            const auto v=(const uint4*)(sq+t*K+u*32);
            auto a=v[0],b=v[1];
            auto p=gemv_sdot4(lo.w,a.w,gemv_sdot4(lo.z,a.z,gemv_sdot4(lo.y,a.y,gemv_sdot4(lo.x,a.x,0))));
            auto x=gemv_sdot4(hi.w,b.w,gemv_sdot4(hi.z,b.z,gemv_sdot4(hi.y,b.y,gemv_sdot4(hi.x,b.x,p))));
            acc[t]=fmaf(float(x),dw*sd[t*nb+u],acc[t]);
            VJ_SCHED_BARRIER();
        }
    }
    __syncthreads();
    float* partial=(float*)lds;
    for(unsigned t=0;t<M;++t){
        float v=acc[t];
#pragma unroll
        for(unsigned o=32;o>=tile;o>>=1)v+=__shfl_xor(v,o,64);
        if(tid%64<tile)partial[(t*4+tid/64)*tile+n]=v;
    }
    __syncthreads();
    if(tid<4*tile&&batch<M){
        auto* at=partial+batch*(4*tile)+n;
        float z=(at[0]+at[tile*2])+(at[tile]+at[tile*3]);
        y[batch*ys+row+n]=mode==vegajet::ops::kGemvCrelu2?gemv_crelu2(z):z;
    }
    return;
#endif
'''
frag=frag.replace('    // A row','    {\n    // A row').replace('    return;\n#endif','    return;\n    }\n#endif').replace('y[batch*ys+row+n]', 'y[__umul24(batch,ys)+row+n]')
s=s[:i]+frag+s[i:]
Path('tail.hiph').write_text(s)
k='''// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
#include "tail.hiph"
#include "ops/kernels/m5n/vj_m5n_fmv.hiph"
#include "ops/kernels/m5n/vj_m5n_set_abi.hpp"
using namespace vegajet::m5n;
static_assert(sizeof(GemvSetKA)==864);
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(48))) void short_set(const GemvSetKA) {
    const auto* a=(const __attribute__((address_space(4))) GemvSetKA*)__builtin_amdgcn_kernarg_segment_ptr();
    const unsigned bx=blockIdx.x;
    unsigned p=0,first=0;
    while(p<kSetGemvs && bx>=a->end[p])first=a->end[p++];
    if(p<kSetGemvs){
        const auto& g=*(const GemvQ8FusedKA*)&a->g[p];
        if(g.m==1)gemv_q8_body<false,false,true>(g,bx-first,0u,nullptr);
        else gemv_q8_body<false,false>(g,bx-first,0u,nullptr);
        return;
    }
    const unsigned f=bx>=a->fend0;
    if(f)first=a->fend0;
    const FmvKA fa{a->f[f].w,a->f[f].x,a->f[f].y,a->f[f].rows};
    for(unsigned t=0;t<a->m;t++){
        unsigned tid=threadIdx.x;
        VJ_OPAQUE(tid);
        if(a->bf16[f])fmv_bf16_wg(fa,bx-first,t,tid);
        else fmv_f32_wg(fa,bx-first,t,tid);
        __syncthreads();
    }
}
'''
Path('short.hip').write_text(k)
Path('shortabi').write_text('short_set=864\n')
import re
cmd=Path('tsplay').read_text().replace('spartabi','shortabi').replace('splay.hip','short.hip')
Path('tshort').write_text(re.sub(r"--grid '[^']+'", """--grid '{"VJ_Q8_BLOCKED_N":[8,16,32]}'""",cmd))
