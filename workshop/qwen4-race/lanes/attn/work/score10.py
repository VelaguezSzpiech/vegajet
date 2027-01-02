from pathlib import Path
p=Path('work')
a=(p/'scan10.inc').read_text().split('template<unsigned B,bool Early')[0]
a=a.replace('    else asm("v_add_f32_dpp', '    else if constexpr(D==4)asm("v_add_f32_dpp %0, %1, %2 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(r):"v"(b),"v"(a));\n    else if constexpr(D==8)asm("v_add_f32_dpp %0, %1, %2 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(r):"v"(b),"v"(a));\n    else asm("v_add_f32_dpp').replace('    return a+vjred::lane_xor<D>(b);','    return a+__shfl_xor(b,!F?D:D==4?7:D==8?15:D);')
s=Path('src/ops/kernels/q4/vj_q4_attn.hip').read_text()
s=s[s.index('    const auto& a = ka.attn;',s.index('void vj_q4_scores_four(')):s.index('// Aligned one-KV / eight-query shard.')]
s=s.replace('m * 8u + blockIdx.x * 4u','m * 8u + blockIdx.x * H').replace('    float q[4][4];','    const uint32_t f=lane ^ (Mirror && (lane&4)?3:0) ^ (Mirror && (lane&8)?4:0);\n    float q[H][4];').replace('h < 4;','h < H;').replace('(lane & 3u)','(f & (H-1))').replace('(lane >> 2) & 3u','(f / H) & 3u').replace('float d[4];','float d[H];')
s=s[:s.index('            dot[u] =')] + '''            float lo=add10<2,true>(add10<1,true>(d[0],d[1]),add10<1,true>(d[2],d[3]));
            if constexpr(H==8){
                float hi=add10<2,true>(add10<1,true>(d[4],d[5]),add10<1,true>(d[6],d[7]));
                dot[u]=add10<4,Mirror>(lo,hi);
            }else dot[u]=lo;
            if constexpr(Bar){ Q4_SCHED_BARRIER(); }
        }
        if constexpr(H==4){
            for(unsigned j=0;j<2;j++){
                float x=dot[2*j],y=dot[2*j+1];
                dot[j]=add10<4,Mirror>(f&4?y:x,f&4?x:y);
            }
        }
#pragma unroll
        for(unsigned j=0;j<H/4;j++){
            float x=dot[2*j],y=dot[2*j+1];
            dot[j]=add10<8,Mirror>(f&8?y:x,f&8?x:y);
        }
        vjred::step<16,H*4,16>(dot,lane);
''' +s[s.index('        dot[0] += vjred::lane_xor<32>'):]
s=s.replace('if (lane < 16','if (lane < H*4').replace('            for(unsigned j=0;j<2;j++)','\n#pragma unroll\n            for(unsigned j=0;j<2;j++)')
s=a+'template<unsigned H,bool Mirror,bool Bar> __device__ __forceinline__ void score10(const AttnSplitKA ka){\n'+s
r=''
for h in (4,8):
 for mirror in (0,1):
  for bar in (0,1):
   name=f'vj_q4_s10_{h}_{mirror}_{bar}'
   s+=f'extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void {name}(AttnSplitKA ka){{score10<{h},{mirror},{bar}>(ka);}}\n'
   for z in (8,16,24,32):r+=f'RUN({name},{8//h},{z})\n'
(p/'score10.inc').write_text(s)
(p/'score10.run').write_text(r)
s=Path('src/swarm-probe/scores_four.cpp').read_text().replace('#include <algorithm>','#include "score10.inc"\n#include <algorithm>').replace('    vj_q4_scores_packed<<<dim3(3,M,8),256>>>(ka);','')
s=s.replace('    assert(!std::memcmp(sc.data(), ref.data(), sc.size()*sizeof(float)));','''    assert(!std::memcmp(sc.data(), ref.data(), sc.size()*sizeof(float)));
#define RUN(name,g,z) if(strstr(getenv("TEST"),#name) && z==16){ka.attn.pad0=z;std::fill(sc.begin(),sc.end(),-77);emu::launch(g,M,z,256,[&]{name(ka);});assert(!memcmp(sc.data(),ref.data(),ref.size()*4));}
#include "score10.run"''').replace('    vj_q4_scores_four<<<dim3(2,M,16),256>>>(ka);','''    vj_q4_scores_four<<<dim3(2,M,16),256>>>(ka);
#define RUN(name,g,z) if(strstr(getenv("TEST"),#name)&&atoi(getenv("Z"))==z){ka.attn.pad0=z;name<<<dim3(g,M,z),256>>>(ka);if(hipDeviceSynchronize()!=hipSuccess)std::abort();}
#include "score10.run"''')
(p/'score10.cpp').write_text(s)

