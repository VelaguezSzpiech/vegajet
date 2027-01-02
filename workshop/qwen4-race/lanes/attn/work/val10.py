from pathlib import Path
p=Path('work')
s=(p/'values3.inc').read_text().replace('template<uint32_t Heads, uint32_t G, bool SrdV>', 'template<unsigned Mode,unsigned Tile,unsigned Deq>').replace('fixed_values_body','lane_values').replace('constexpr uint32_t P = kAttnParts / G;', 'constexpr unsigned Heads=8,G=16,P=2; constexpr bool SrdV=true;')
s=s.replace('    float part[P][Heads];','''    // Each wave visits at most 33 aligned groups of four, including the tail.
    const uint32_t at=w*8u+(lane&1u)*4u+(lane>>1)*128u;
    const uint32_t token=at<R.n?R.token(at):0u;
    const uint32_t pre=Mode==1?token:token*kPackValue;
#ifdef Q4_EMU
    __shared__ uint32_t all[16][64];
    all[w][lane]=pre;
    __syncthreads();
#endif
    float part[P][Heads];''').replace('            const uint32_t t=R.token(i);','''            const uint32_t j=(i>>7)*2+p;
#ifdef Q4_EMU
            const uint32_t x=all[w][j];
#else
            const uint32_t x=__builtin_amdgcn_readlane(pre,j);
#endif
            const uint32_t base=Mode==1?x*kPackValue:x;''').replace('const uint32_t offset=(t+(i+u<R.n?u:0))*kPackValue;', 'const uint32_t offset=base+(i+u<R.n?u*kPackValue:0);').replace('d[u]=float(int32_t(code << (c&1u ? 24u:28u)) >> 28)*f16_bits_to_f32(scale);','''const int val=Deq ? int32_t(code << (28u-4u*(c&1u)))>>28 : int32_t(code << (c&1u ? 24u:28u)) >> 28;
                d[u]=float(val)*f16_bits_to_f32(scale);''')
s=s.replace('#pragma unroll 1\n    for (uint32_t g','''    if constexpr(Tile==0) {
#pragma unroll 1
    for (uint32_t g''').replace('    if (w>=Heads) return;', '''    } else {
        __shared__ float tile[Tile?Tile:1][32][64];
#pragma unroll
        for(uint32_t h=0;h<8;h+=Tile){
            if(h)__syncthreads();
#pragma unroll
            for(uint32_t u=0;u<Tile;++u){tile[u][w*2][lane]=part[0][h+u];tile[u][w*2+1][lane]=part[1][h+u];}
            __syncthreads();
            if(w>=h && w<h+Tile){
                float sum=0.f;
#pragma unroll 8
                for(uint32_t j=0;j<32;++j)sum+=tile[w-h][j][lane];
                s_total[w][lane]=sum;
            }
        }
        __syncthreads();
    }
    if (w>=Heads) return;''')
r='RUN(vj_q4_fixed_values,4,1024)\n'
for mode in (1,2):
 for tile in (0,1,2):
  for deq in (0,1):
   name=f'vj_q4_laneval_{mode}_{tile}_{deq}'
   s+=f'extern "C" __global__ __launch_bounds__(1024) void {name}(AttnSplitKA ka) {{lane_values<{mode},{tile},{deq}>(ka);}}\n'
   r+=f'RUN({name},4,1024)\n'
(p/'val10.inc').write_text('#include "ops/kernels/q4/vj_q4_attn.hip"\n'+s)
(p/'val10.run').write_text(r)
s=(p/'valprobe.cpp').read_text().replace('sweep3.hip','val10.inc').replace('dispatch3.inc','val10.run').replace(' RUN(vj_q4_values_packed,4,1024)','').replace('run(1,118088,512);','run(3,118088,512);').replace('if(m==0 && M>1)pos[m]=1;', 'if(m==0 && M>3)pos[m]=1;')
(p/'val10.cpp').write_text(s)
