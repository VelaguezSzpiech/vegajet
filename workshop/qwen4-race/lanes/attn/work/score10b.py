from pathlib import Path
p=Path('work')
s=(p/'score10.inc').read_text().split('extern "C"')[0]
s=s.replace(') * 4u;\n    if (start',') * 2u;\n    if (start').replace('a.pad0 * 16u','a.pad0 * 8u').replace('(f / H) & 3u','(f / H) & 1u').replace('u < 4;','u < 2;').replace('j<H/4','j<1').replace('H*4,16','H*2,16').replace('lane < H*4','lane < H*2')
s=s.replace('            float d[H];','''            float z[2];
#pragma unroll
            for(unsigned g=0;g<2;g++){
            float d[4];''').replace('for (uint32_t h = 0; h < H; ++h) {','for (uint32_t l = 0; l < 4; ++l) {\n                const unsigned h=g*4+l;').replace('d[h] = fmaf','d[l] = fmaf')
s=s[:s.index('            float lo=')] + '''            z[g]=add10<2,true>(add10<1,true>(d[0],d[1]),add10<1,true>(d[2],d[3]));
            if constexpr(Bar){ Q4_SCHED_BARRIER(); }
            }
            dot[u]=add10<4,Mirror>(z[0],z[1]);
''' +s[s.index('            if constexpr(Bar){ Q4_SCHED_BARRIER(); }\n        }\n        if constexpr(H==4)'):]
s+=(p/'score10.inc').read_text().split('void vj_q4_s10_4_1_1(AttnSplitKA ka){score10<4,1,1>(ka);}\n')[1].replace('vj_q4_s10_', 'vj_q4_s10b_')
(p/'score10b.inc').write_text(s)
(p/'score10b.run').write_text(''.join(i.replace('vj_q4_s10_','vj_q4_s10b_') for i in (p/'score10.run').read_text().splitlines(True) if '_8_' in i))
(p/'score10b.cpp').write_text((p/'score10.cpp').read_text().replace('score10.','score10b.'))
