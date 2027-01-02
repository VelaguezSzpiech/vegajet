#!/usr/bin/env python3
from pathlib import Path
import sys
kind=sys.argv[1];assert kind in ['post','front','middle','pair','one','onefront','row','onepipe','onefast','onelate']
b=Path('/srv/dev-bulk/builds/hy41/astra2')/'qkg5'/kind;b.mkdir(exist_ok=True,parents=True)
s=Path('../src/ops/kernels/vj_hy41_trips2.hip').read_text();s=s[:s.index('extern "C"')]
s+='''struct Qkg { LinQkKA a; uint64_t gate_w, x, gate_y; uint32_t tiles, pad; };
static_assert(sizeof(Qkg)==136);
extern "C" __global__ __launch_bounds__(512, 1) __attribute__((amdgpu_num_vgpr(48))) void vj_hy41_lin_qk_t(Qkg k) {
    const LinQkKA a = k.a;
    asked(a.q_b, a.k_b, a.qd, a.part, a.rope, a.nh);
    __shared__ float part[512];
    const uint32_t raw = q8s::uniform(blockIdx.x), end = 4u * a.nh + 1u;
'''
s+='    const uint32_t extra = k.tiles'+('' if kind.startswith('one') else ' / 2u')+';\n'
if kind in ('front','onefront','onepipe','onefast'):s+='    const uint32_t g = raw < extra ? raw + end : raw - extra;\n'
elif kind=='middle':s+='    const uint32_t g = raw < 3u*a.nh ? raw : raw < 3u*a.nh + extra ? end + raw - 3u*a.nh : raw - extra;\n'
elif kind=='row':s+='    const uint32_t g = raw < end-1u ? raw : raw == end-1u ? end-1u+extra : raw-1u;\n'
else:s+='    const uint32_t g = raw;\n'
s+='''    if (g < 3u*a.nh) lin_product(a,g/3u,g%3u,part);
    __builtin_amdgcn_sched_barrier(0);
    if (g - 3u*a.nh < a.nh) lin_last_quarter(a,g-3u*a.nh,part);
    __builtin_amdgcn_sched_barrier(0);
    if (g == end-1u) lin_row(a,part);
    __builtin_amdgcn_sched_barrier(0);
    if (g-end < extra) {
        const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6);
'''
if kind.startswith('one'):
 s+='''        const uint32_t tile=g-end, first=wave*6u;
        const auto w=k.gate_w+(uint64_t(tile)*48u+first)*kQ8sRec;
        const auto xp=q8s::cp(k.x+first*256u);
        float dot[12]; uint32_t scales[6];
#pragma unroll
        for(uint32_t j=0;j<6u;++j) {
            auto r=q8s::load_rec(w+j*kQ8sRec);
            scales[j]=r.s;
#pragma unroll
            for(uint32_t h=0;h<2u;++h){
                const auto x=q8s::load_x32(xp+j*64u+h*32u);
                float d=q8s::dot16(r.q[2*h],x.a,0.f);
                dot[2*j+h]=q8s::dot16(r.q[2*h+1],x.b,d);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        const uint32_t slot=(wave/2u)*64u+lane;
#pragma unroll
        for(uint32_t st=0;st<2u;++st){
            if ((wave&1u)==st){
                float v=st?part[slot]:0.f;
#pragma unroll
                for(uint32_t j=0;j<12u;++j)v=q8s::scaled(dot[j],scales[j/2u],j&1u,v);
                part[slot]=v;
            }
            __syncthreads();
        }
        if(wave==0u) gp<float>(k.gate_y)[tile*64u+lane]=part[lane]+part[lane+64u]+part[lane+128u]+part[lane+192u];
'''
else:
 s+='''        const uint32_t half=wave/4u, first=(wave&3u)*12u;
        const uint32_t tile=TILE;
        part[wave*64u+lane]=q8s::rows64(k.gate_w+(uint64_t(tile)*48u+first)*kQ8sRec,k.x+first*256u,12u);
        __syncthreads();
        if(!(wave&3u)) {
            const float* p=part+half*256u+lane;
            gp<float>(k.gate_y)[tile*64u+lane]=p[0]+p[64]+p[128]+p[192];
        }
'''.replace('TILE','g-end+half*extra' if kind=='pair' else '2u*(g-end)+half')
if kind in ('onepipe','onefast','onelate'):
 a=s.index('        float dot[12]');end=s.index('        const uint32_t slot=',a)
 cap=64 if kind=='onefast' else 56
 s=s[:a]+Path('g5pipe.hiph').read_text()+s[end:]
 s=s.replace('amdgpu_num_vgpr(48)',f'amdgpu_num_vgpr({cap})')
s+='    }\n}\n';(b/'qkg.hip').write_text(s)
