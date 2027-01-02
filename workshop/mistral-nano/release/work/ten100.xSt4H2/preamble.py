from pathlib import Path
src=Path('../../src/ops/kernels/m5n')
s=(src/'vj_m5n_mtp.hip').read_text()
s=s.replace('MtpFrontKA','MultiIn').replace('vj_m5n_mtp_front','batch_front').replace('t ? a->h + size_t(t - 1u) * kMixDim : a->h0','a->hist[t]')
s=s.replace('using namespace vegajet::m5n;', '''#include "ops/kernels/m5n/vj_m5n_draft_head_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
using namespace vegajet::m5n;
using namespace vegajet::m5n::fastm;
'''+Path('preamble').read_text())
d=(src/'vj_m5n_draft_head.hip').read_text()
s+='\n'+d[d.index('__device__ __forceinline__ void wave_best'):d.index('// x as 24 chunks')]
s+='''
// Two exact scores for each 256-row stripe. The two shard leaders must be among these.
extern "C" __global__ __launch_bounds__(64) void batch_pick(const MultiPick a) {
    const unsigned lane=threadIdx.x,m=blockIdx.y,g=blockIdx.x;
    const unsigned j=g*256+lane;
    auto lg=make_srd(a.logits,gridDim.y*a.rows*4u);
    float best=-INFINITY,second=-INFINITY;
    unsigned first=~0u,next=~0u;
#pragma unroll
    for(unsigned u=0;u<4;u++){
        unsigned i=j+64*u;
        float z=buf<float>(lg,i*4,m*a.rows*4);
        z=i<a.rows?(isfinite(z)?z:3.4e38f):-INFINITY;
        if(z>best){next=first;second=best;first=i;best=z;}
        else if(z>second){next=i;second=z;}
    }
    float b=best;
    unsigned id=first;
    wave_best(b,id);
    if(id==first)best=second,first=next;
    wave_best(best,first);
    if(!lane){
        unsigned dst=m*kDraftCands+g*2;
        a.ids[dst]=id;
        a.ids[dst+1]=first;
        a.values[dst]=b;
        a.values[dst+1]=best;
    }
}
'''
Path('fastmtp.hip').write_text(s)
Path('frontabi').write_text('batch_front=280\nbatch_pick=32\n')
import re
cmd=Path('tadj').read_text().replace('adj.hip','fastmtp.hip').replace('tileabi','frontabi').replace('--jobs 3','--jobs 1')
Path('tfront').write_text(re.sub(r"--grid '[^']+'", "--grid '{\"MULTI\":[1]}'",cmd))
