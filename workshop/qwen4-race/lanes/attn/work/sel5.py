from pathlib import Path
w=Path('work')
s=Path('src/ops/kernels/q4/vj_q4_full_attn.hip').read_text()
s=s[s.index('__device__ __forceinline__ uint32_t qsa_scan16'):s.index('// 4. Online Flash')]
s=s.replace('qsa_scan16(', 'cut_scan<Dpp>(').replace('__device__ __forceinline__ uint32_t cut_scan<Dpp>', 'template<bool Dpp>\n__device__ __forceinline__ uint32_t cut_scan')
s=s.replace('#pragma unroll 1\n    for (uint32_t i = 0; i < w; ++i) before += waves[i];','''    if constexpr (Dpp) {
        const uint32_t j=t&15u;
        float x=j<w?float(waves[j]):0.f;
        x=vjred::sum8_dpp(x); x+=vjred::lane_xor<8>(x);
        before+=uint32_t(x);
    } else {
#pragma unroll 1
        for (uint32_t i = 0; i < w; ++i) before += waves[i];
    }''')
s=s.replace('extern "C" __global__ __launch_bounds__(1024) void vj_q4_qsa_select_wide','template<bool Dpp,bool Narrow>\n__device__ __forceinline__ void cut_impl')
s=s.replace('waves[5][16], cut[3], left[3]', 'waves[6][16], cut[4], left[4], all[4]')
s=s.replace('uint32_t prefix = 0, rank = k, mask = 0;', 'uint32_t prefix = 0, rank = k, mask = 0; bool restart = false;')
s=s.replace('pass < 3;', 'pass < (Narrow?4:3);')
s=s.replace('const uint32_t bits = pass ? 10u : 11u, shift = 20u - pass*10u, last = (1u << bits) - 1u;', '''const bool window=Narrow && !restart;
        const uint32_t stage=pass-uint32_t(restart);
        const uint32_t shift=window?(pass==0?17u:pass==1?6u:0u):20u-stage*10u;
        const uint32_t last=window?(pass==2?63u:2047u):(stage?1023u:2047u);
        constexpr uint32_t base=120u*64u;''')
s=s.replace('if (at < nb && (v[i] & mask) == prefix) atomicAdd(&hist[last - ((v[i] >> shift) & last)], 1u);', '''uint32_t bin=(v[i]>>shift)&last;
                if(Narrow && pass==0){const uint32_t x=v[i]>>17; bin=x<base?0:x>=base+2047?2047:x-base;}
                if(at<nb && (v[i]&mask)==prefix)atomicAdd(&hist[last-bin],1u);''')
s=s.replace('cut[pass] = prefix | ((last - 2u*t - second) << shift);','''cut[pass]=last-2u*t-second;
            all[pass]=rank==before+c0+(second?c1:0u);''')
s=s.replace('prefix = cut[pass]; rank = left[pass]; mask |= last << shift;', '''uint32_t bucket=cut[pass];
        if(Narrow && pass==0){
            if(bucket==0 || bucket==2047){restart=true;continue;}
            bucket+=base;
        }
        prefix|=bucket<<shift;
        rank=left[pass]; mask=~0u<<shift;
        if(!shift || all[pass])break;''')
s=s.replace('waves[4]', 'waves[5]').replace('waves[3]', 'waves[4]')
with (w/'sel5.inc').open('w') as f,(w/'sel5.run').open('w') as calls:
 f.write(s)
 for d in (0,1):
  for n in (0,1):
   name=f'vj_q4_sel_{d}_{n}';f.write(f'extern "C" __global__ __launch_bounds__(1024) void {name}(AttnSplitKA ka) {{cut_impl<{d},{n}>(ka);}}\n');calls.write(f'RUN({name})\n')
