from pathlib import Path
p=Path('work')
s=Path('src/ops/kernels/q4/vj_q4_attn.hip').read_text()
s=s[s.index('    const auto& a = ka.attn;',s.index('void vj_q4_index_plane(')):s.index('// Two output rows per wave:')]
s=s.replace('blockIdx.x * 64u + Q4_UNIFORM(threadIdx.x >> 6) * 16u','(blockIdx.x * 4u + Q4_UNIFORM(threadIdx.x >> 6)) * B').replace('i<16u','i<B')
s=s.replace('        Q4_SCHED_BARRIER();\n        float dot[16];','''        const uint32_t b=i+half0+((lane & 15u)>>2);
        uint32_t scale=0;
#ifdef Q4_EMU
        if(first+b<nb)
#endif
        if constexpr(Early)scale=buf_ld<uint32_t>(keys,(b-i)*kPackIdx+128u);
        Q4_SCHED_BARRIER();
        float dot[4];''')
s=s.replace('for (uint32_t u=0; u<4; ++u)\n#pragma unroll','for (uint32_t u=0; u<4; ++u){\n            float v[4];\n#pragma unroll').replace('dot[u*4u+h] =','v[h] =')
s=s[:s.index('#pragma unroll\n        for (uint32_t j=0; j<8;')] + '''            float l=add10<1,Dpp>(v[0],v[1]),r=add10<1,Dpp>(v[2],v[3]);
            dot[u]=add10<2,Dpp>(l,r);
            if constexpr(Bar) { Q4_SCHED_BARRIER(); }
        }
''' +s[s.index('        vjred::step<4'):]
s=s.replace('        const uint32_t b = i+half0+((lane & 15u)>>2);','').replace('const uint32_t scale = buf_ld','if constexpr(!Early)scale = buf_ld')
s='''template<unsigned D,bool F> __device__ __forceinline__ float add10(float a,float b){
#if defined(Q4_EMU) || !defined(__HIP_DEVICE_COMPILE__)
    return a+vjred::lane_xor<D>(b);
#else
    if constexpr(!F)return a+vjred::lane_xor<D>(b);
    float r;
    if constexpr(D==1)asm("v_add_f32_dpp %0, %1, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(r):"v"(b),"v"(a));
    else asm("v_add_f32_dpp %0, %1, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(r):"v"(b),"v"(a));
    return r;
#endif
}
template<unsigned B,bool Early,bool Dpp,bool Bar>
__device__ __forceinline__ void scan10(const AttnSplitKA ka){
'''+s
run=''
for b in (8,16,32,64):
 for early in (0,1):
  for dpp,bar in ((0,0),(1,0),(1,1)):
   name=f'vj_q4_scan10_{b}_{early}_{dpp}_{bar}'
   s+=f'extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void {name}(AttnSplitKA ka){{scan10<{b},{early},{dpp},{bar}>(ka);}}\n'
   run+=f'RUN({name},{b*4})\n'
(p/'scan10.inc').write_text(s)
(p/'scan10.run').write_text(run)
for src,name in (('index','scan10'),('index_cpu','scan10_cpu')):
 s=Path(f'src/swarm-probe/{src}.cpp').read_text().replace('#include <vector>','#include "scan10.inc"\n#include <cstring>\n#include <vector>').replace('S = 120832','S = 122880')
 if src=='index':
  s=s.replace('vj_q4_index_plane<<<dim3((S/4+63)/64,M),256>>>(ka);','''vj_q4_index_plane<<<dim3((S/4+63)/64,M),256>>>(ka);
#define RUN(name,n) if(strstr(getenv("TEST"),#name)){name<<<dim3((S/4+n-1)/n,M),256>>>(ka);if(hipDeviceSynchronize()!=hipSuccess)std::abort();}
#include "scan10.run"''')
 else:
  s=s.replace('        emu::launch(M,1,1,1024,[&]{ vj_q4_qsa_select_wide(ka); });','''#define RUN(name,n) if(strstr(getenv("TEST"),#name)){std::fill(partial.begin(),partial.end(),-1.f);emu::launch((S/4+n-1)/n,M,1,256,[&]{ name(ka); });assert(!memcmp(ref.data(),partial.data(),partial.size()*sizeof(float)));}
#include "scan10.run"
        emu::launch(M,1,1,1024,[&]{ vj_q4_qsa_select_wide(ka); });''')
 (p/(name+'.cpp')).write_text(s)
