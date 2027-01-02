# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import sys
v=sys.argv[1]; n=int(v[1:]); q=v.startswith('a'); assert 0<=n<32
s=Path('ops/kernels/vj_hy41_draft_split.hip').read_text()
s='#define HY41_DRAFT_SEPARATE_APPEND\n'+s[:s.index('extern "C" __global__')]
s=s.replace('if (h>=a.nh || a.M!=MR) return;', '''uint32_t leave;
    asm volatile("v_readfirstlane_b32 %0, %1" : "=s"(leave) : "v"(uint32_t(blockIdx.x/(rows/16u)>=a.nh) | uint32_t(a.M!=MR)));
    if (leave) return;''')
a=s.index('    for (unsigned s=128;'); b=s.index('        const unsigned at=',a)
if not n&1:
    body='''    __syncthreads();
    const unsigned m=t>>6, l=t&63u;
    if (m>=MR) return;
    float val=(part[m][l]+part[m][l+128])+(part[m][l+64]+part[m][l+192]);
    val+=__shfl_xor(val,32,64);
    val+=__shfl_xor(val,16,64);
    if (l>=16) return;
    {
'''
else:
    body='''    __syncthreads();
    if (t>=16*MR) return;
    const unsigned m=t/16, l=t%16;
    float tree[16];
    UNROLL for (unsigned i=0;i<16;++i) tree[i]=part[m][l+16*i];
    UNROLL for (unsigned d=8;d>0;d>>=1)
        UNROLL for (unsigned i=0;i<d;++i) tree[i]+=tree[i+d];
    const float val=tree[0];
    {
'''
s=s[:a]+body+s[b:].replace('part[m][t]','val')
if n&2:s=s.replace('    for (unsigned c=t/16;', '    UNROLL for (unsigned c=t/16;')
if n&4:
    s=s.replace('    float acc[MR]={};','''    float early[MR];
    UNROLL for (unsigned m=0;m<MR;++m) {
        if constexpr (Q) early[m]=gp<const float>(a.q)[(m*a.nh+h)*256+192+(j&63u)];
        else early[m]=gp<const float>(a.gate)[(m*a.nh+h)*256+j];
    }
    __builtin_amdgcn_sched_barrier(0);
    float acc[MR]={};''').replace('x[j]*r[0]','early[m]*r[0]').replace('__expf(-gp<const float>(a.gate)[at+j])','__expf(-early[m])')
if n&8:
    s=s.replace('float v[8];','float v[8]; typedef unsigned Pack __attribute__((ext_vector_type(4),aligned(4))); const Pack words=*reinterpret_cast<G<const Pack>>(p);').replace('unsigned u=p[k];','unsigned u=words[k];')
if n&16:
    s=s.replace('const unsigned t=threadIdx.x, row=', 'const unsigned t=((threadIdx.x+64u*(blockIdx.x&3u))&255u), row=')
s+='extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_'+('q' if q else 'value')+'_r3(AttnDKA a) { project<'+('true' if q else 'false')+',3>(a); }\n'
Path(sys.argv[2]).write_text(s)
