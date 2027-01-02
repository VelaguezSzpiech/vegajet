from pathlib import Path
p=Path('work')
s=Path('src/ops/kernels/q4/vj_q4_attn.hip').read_text()
s=s[s.index('    static_assert(kQsaMaxBlocks <= 1024u * 32u);',s.index('void vj_q4_select_cut(')):s.index('// Keep exactly the multiply')]
s=s.replace('    uint32_t prefix', '''    uint32_t vals[32];
#pragma unroll
    for(unsigned u=0;u<8;u++){
        uint4 v=reinterpret_cast<const uint4*>(sc)[t*8+u];
        vals[u*4]=v.x;vals[u*4+1]=v.y;vals[u*4+2]=v.z;vals[u*4+3]=v.w;
        if constexpr(Bar){ Q4_SCHED_BARRIER(); }
    }
    uint32_t prefix''').replace('17u : pass == 1 ? 6u','Shift : pass == 1 ? Shift-11u').replace('pass == 2 ? 63u','pass == 2 ? (1u<<(Shift-11))-1u').replace('120u * 64u','Shift==17 ? 120u*64u : 128u*512u')
s=s[:s.index('#pragma unroll 1\n        for (uint32_t b')] + '''#pragma unroll
        for(uint32_t i=0;i<32;i++){
            uint32_t v=vals[i],bin=(v>>shift)&last;
            if(pass==0){
                const uint32_t high=v>>Shift;
                bin=high<base?0:high>=base+2047?2047:high-base;
            }
            if(t*32+i<nb&&(v&mask)==prefix)atomicAdd(&hist[last-bin],1u);
            if constexpr(Bar){ Q4_SCHED_BARRIER(); }
        }
''' +s[s.index('        __syncthreads();\n        const uint32_t c0'):]
s=s[:s.index('#pragma unroll\n    for (uint32_t i = 0; i < 32;')] + '''#pragma unroll
    for(unsigned u=0;u<32;u++){
        greater|=uint32_t(vals[u]>prefix)<<u;
        equal|=uint32_t(vals[u]==prefix)<<u;
        if constexpr(Bar){ Q4_SCHED_BARRIER(); }
    }
    const uint32_t rest=nb>t*32?nb-t*32:0;
    if(rest<32){greater&=(1u<<rest)-1;equal&=(1u<<rest)-1;}
''' +s[s.index('    uint32_t skip = cut_scan'):]
s='#include "ops/kernels/q4/vj_q4_attn.hip"\ntemplate<unsigned Shift,bool Bar> __device__ __forceinline__ void sel10(const AttnSplitKA ka){\n'+s
r='RUN(vj_q4_select_cut)\n'
for shift in (14,17):
 for b in (0,1):
  n=f'vj_q4_sel10_{shift}_{b}'
  s+=f'extern "C" __global__ __launch_bounds__(1024) void {n}(const AttnSplitKA ka){{sel10<{shift},{b}>(ka);}}\n'
  r+=f'if(strstr(getenv("TEST"),"{n}")){{RUN({n})}}\n'
(p/'sel10.inc').write_text(s)
(p/'sel10.run').write_text(r)
s=(p/'select5.cpp').read_text().replace('sel5.','sel10.').replace(' RUN(vj_q4_qsa_select_wide)','')
(p/'sel10.cpp').write_text(s)
