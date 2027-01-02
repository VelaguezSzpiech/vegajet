from pathlib import Path
s=Path('work/native_trits.hip').read_text()
s=s.replace('const uint32_t (&xh)[8], const uint32_t (&xl)[8]', 'const float (&xh)[16], const float (&xl)[16]')
s=s.replace('''            float h0,h1,l0,l1;
            unpack_f16x2(xh[o*4+j],h0,h1);
            unpack_f16x2(xl[o*4+j],l0,l1);''','''            float h0=xh[o*8+2*j],h1=xh[o*8+2*j+1];
            float l0=xl[o*8+2*j],l1=xl[o*8+2*j+1];''')
s=s.replace('uint32_t xh[8], xl[8];','float xh[16], xl[16];')
s=s.replace('for (unsigned j = 0; j < 8u; ++j) split_x2(xv[2u * j], xv[2u * j + 1u], xh[j], xl[j]);','''for (unsigned j = 0; j < 8u; ++j) {
            uint32_t h,l;split_x2(xv[2*j],xv[2*j+1],h,l);
            unpack_f16x2(h,xh[2*j],xh[2*j+1]);
            unpack_f16x2(l,xl[2*j],xl[2*j+1]);
        }''')
s=s.replace('for (unsigned j = 0; j < 8u; ++j) { xh[j] = 0u; xl[j] = 0u; }','for (unsigned j = 0; j < 16u; ++j) { xh[j] = 0.0f; xl[j] = 0.0f; }')
s=s.replace('gu_native_trits_m6','gu_native_regs_m6')
s=s.replace("""                const Raw16 ur = us.load(voff_d, voff_q, voff_h, soff);
                soff += row_bytes;
                __builtin_amdgcn_sched_barrier(0);
                float gv, uv;
                eval_gu_pair(lds, gr, ur, shift0, shift0 + 3u, xh, xl, sx8, gv, uv);""", """                float gv = eval_one16(lds, gr, shift0, xh, xl, sx8);
                asm volatile("" : "+v"(gv));
                __builtin_amdgcn_sched_barrier(0);
                const Raw16 ur = us.load(voff_d, voff_q, voff_h, soff);
                float uv = eval_one16(lds, ur, shift0, xh, xl, sx8);
                soff += row_bytes;""")
Path('work/native_regs.hip').write_text(s)
b=Path('work/native_trits_bridge.cpp').read_text().replace('#include "native_trits.hip"','#include "native_regs.hip"')
b=b.replace('uint32_t xh[8],xl[8];\n    for(unsigned j=0;j<8;j++)split_x2(x[2*j],x[2*j+1],xh[j],xl[j]);','''float xh[16],xl[16];
    for(unsigned j=0;j<8;j++){
        uint32_t h,l;split_x2(x[2*j],x[2*j+1],h,l);
        unpack_f16x2(h,xh[2*j],xh[2*j+1]);
        unpack_f16x2(l,xl[2*j],xl[2*j+1]);
    }''')
Path('work/native_regs_bridge.cpp').write_text(b)
