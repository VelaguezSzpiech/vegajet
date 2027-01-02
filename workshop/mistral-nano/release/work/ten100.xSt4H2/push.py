from pathlib import Path
src=Path('../../src/ops/kernels/m5n')
s=Path('splay.hip').read_text()
a=s.index('    struct Weights')
b=s.index('#if PIPE')
body=s[a:b]
body=body.replace('n*16,(u*2)*g.rows*16','(n&31u)*16+((l>>5)*K*32u),n0*K+(u*2)*32u*16').replace('n*16,(u*2+1)*g.rows*16','(n&31u)*16+((l>>5)*K*32u),n0*K+(u*2+1)*32u*16').replace('n*2,u*g.rows*2','(n&31u)*2+((l>>5)*K*2u),n0*(K>>4)+u*32u*2')
body=body.replace('((l>>5)*K*32u)','((l>>5)?(K<<5):0u)').replace('((l>>5)*K*2u)','((l>>5)?(K<<1):0u)')
body=body.replace('((from+r<m)?r:0)*qs','r*qs').replace('((from+r<m)?r:0)*ds','r*ds')
out='''// SPDX-License-Identifier: AGPL-3.0-only
// One group owns the three stripes for 64 output cells, with one partial per K plane.
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
#include "ops/kernels/m5n/vj_m5n_glue_abi.hpp"
using namespace vegajet::m5n;
using namespace vegajet::m5n::fastm;
struct Push {
    const int8_t* w; const uint16_t* d; const int8_t* x; const float* xs;
    AllreduceKA ar;
    unsigned cols,m;
};
static_assert(sizeof(Push)==176);
extern "C" __global__ __launch_bounds__(192*SPLIT_K) __attribute__((amdgpu_num_vgpr(48))) void push(const Push) {
    const auto* a = (const __attribute__((address_space(4))) Push*)__builtin_amdgcn_kernarg_segment_ptr();
    const unsigned tid=threadIdx.x, l=tid&63u, w=VJ_UNIFORM(tid>>6);
    constexpr unsigned R=ROWS;
    const unsigned m=a->m,K=a->cols,nb=K/32;
    const unsigned tile=blockIdx.x&15, m0=(blockIdx.x>>4)*R;
    const unsigned from=min(m0,m-R);
    const unsigned n0=tile*64+(w/SPLIT_K)*1024;
    const unsigned chunks=(nb+SPLIT_K-1)/SPLIT_K;
    const unsigned start=(w%SPLIT_K)*chunks, end=min(start+chunks,nb);
    const unsigned qs=K, ds=nb;
    auto wq=make_srd(a->w,3072*K),wd=make_srd(a->d,3072*K/16);
    const auto* xq=a->x+from*qs;
    const auto* xd=a->xs+from*ds;
    float acc[COLS][R]={};
''' + body + '''
#pragma unroll 1
    for(unsigned u=start;u<end;u++) {
        auto z=load(u);
        dot(z,u);
    }
    __shared__ float part[3*SPLIT_K][R][64];
#pragma unroll
    for(unsigned r=0;r<R;++r) part[w][r][l]=acc[0][r];
    __syncthreads();
    if(w>=R||from+w<m0)return;
    const unsigned col=tile*64+l, i=from+w;
    const unsigned pos=i*1024+col;
    unsigned words[2]={0u,a->ar.tag<<16};
#pragma unroll
    for(unsigned e=0;e<3;e++){
        float p[SPLIT_K];
#pragma unroll
        for(unsigned j=0;j<SPLIT_K;j++)p[j]=part[e*SPLIT_K+j][w][l];
#pragma unroll
        for(unsigned s=SPLIT_K/2;s;s/=2){
#pragma unroll
            for(unsigned j=0;j<s;j++)p[j]+=p[j+s];
        }
        auto h=static_cast<_Float16>(p[0]);
        a->ar.x[i*3072+col+e*1024]=p[0];
        words[e>>1]|=unsigned(__builtin_bit_cast(uint16_t,h))<<((e&1u)*16);
    }
    const auto me=a->ar.me;
    const uint64_t cell=(uint64_t(words[1])<<32)|words[0];
    const unsigned left=me==0?1:0, right=me==2?1:2;
    __builtin_nontemporal_store(cell,a->ar.tx[left]+pos);
    __builtin_nontemporal_store(cell,a->ar.tx[right]+pos);
    __builtin_amdgcn_s_waitcnt(0);
}
'''
Path('push.hip').write_text(out)
Path('pushabi').write_text('push=176\n')
a=(src/'vj_m5n_ar.hiph').read_text()
r=a[a.index('    const uint64_t *r0'):a.index('    return true;')]
p='''// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/m5n/vj_m5n_overlap_m_body.hiph"
using namespace vegajet::m5n;
static_assert(sizeof(MixFastKA)==280);
__device__ static __forceinline__ bool fetch(const AllreduceKA& a, unsigned tile, float* v) {
    constexpr unsigned E=3;
    const unsigned at=tile*1024+threadIdx.x, tag=a.tag & 65535u;
    const uint32_t p0=a.me==0?1:0,p1=a.me==2?1:2;
'''+r+'''
    return true;
}
extern "C" __global__ __launch_bounds__(1024) __attribute__((amdgpu_num_vgpr(48))) void pull(const MixFastKA) {
    const auto* k=VJ_KERNARG(MixFastKA);
    const unsigned t=blockIdx.x;
    float* x=k->ar.x+t*3072+threadIdx.x;
    float u[3];
#pragma unroll
    for(unsigned e=0;e<3;e++)u[e]=float((_Float16)x[1024*e]);
    if(!fetch(*(const AllreduceKA*)&k->ar,t,u))return;
#pragma unroll
    for(unsigned e=0;e<3;e++) x[1024*e]=u[e];
    write_mix_wg<true>(*(const WriteMixKA*)&k->mix,t,u);
}
'''
Path('pull.hip').write_text(p)
Path('pullabi').write_text('pull=280\n')
import re
cmd=Path('tsplay').read_text().replace('spartabi','pushabi').replace('splay.hip','push.hip')
Path('tpush').write_text(re.sub(r"--grid '[^']+'", """--grid '{"ROWS":[2,3,4,5,6],"SPLIT_K":[2,4],"TWODOT":[0],"LOW":[1],"COLS":[1]}'""",cmd))
Path('tpull').write_text(re.sub(r"--grid '[^']+'", """--grid '{"VJ_GEMV_ROWS":[2]}'""",cmd).replace("push","pull"))
