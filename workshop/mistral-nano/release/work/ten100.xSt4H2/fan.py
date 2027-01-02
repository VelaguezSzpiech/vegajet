from pathlib import Path
src=Path('../../src/ops/kernels/m5n/vj_m5n_compact.hip').read_text()
src=src.replace('    uint2 q[M5N_GROUP][UP ? 96 : 176];','''#if PLANAR == 1
    uint4 q[M5N_GROUP][UP ? 48 : 88];
#elif PLANAR == 2
    unsigned q[M5N_GROUP][4][UP ? 48 : 88];
#else
    uint2 q[M5N_GROUP][UP ? 96 : 176];
#endif''')
src=src.replace('            const auto v = x.q[t][4 * k + j];','''#if PLANAR == 1
            auto p4=x.q[t][2*k+j/2];
            const uint2 v=j%2 ? uint2{p4.z,p4.w} : uint2{p4.x,p4.y};
#elif PLANAR == 2
            const uint2 v={x.q[t][j%2*2][2*k+j/2],x.q[t][j%2*2+1][2*k+j/2]};
#else
            const auto v = x.q[t][4 * k + j];
#endif''')
src=src.replace('        for (unsigned i = l; i < 2 * cols; i += 64)\n            ((uint4*)L.x.q[t])[i] = src[i];','''        for(unsigned i=l;i<2*cols;i+=64){
#if PLANAR == 2
            const auto v=src[i];
            L.x.q[t][0][i]=v.x;L.x.q[t][1][i]=v.y;L.x.q[t][2][i]=v.z;L.x.q[t][3][i]=v.w;
#else
            ((uint4*)L.x.q[t])[i]=src[i];
#endif
        }''')
for width in (1,2,4,8):src=src.replace('dotrow<%d, 2>'%width,'dotrow<%d, STRIP>'%width)
src=src.replace('            dotrow<4, STRIP>(rec, rows, row, cols, L.x, acc);\n#if M5N_GROUP == 8','''            dotrow<4, STRIP>(rec, rows, row, cols, L.x, acc);
#if M5N_GROUP == 8
#if EXTRA == 6
        else if(nt<=6)
            dotrow<6, STRIP>(rec, rows, row, cols, L.x, acc);
#endif''')
src=src.replace('        else if (nt <= 4)','''#if EXTRA == 3
        else if (nt==3)
            dotrow<3, STRIP>(rec, rows, row, cols, L.x, acc);
#endif
        else if (nt <= 4)''')
src=src.replace('#define BLOCK 256','#define BLOCK UPBLOCK')
Path('fan.hip').write_text(src)
for side in ('up','down'):
 text=Path('tpulse'+side).read_text().replace('pulse.hip','fan.hip')
 grid='{"M5N_GROUP":[8],"PLANAR":[0,1,2],"STRIP":[1,2],"EXTRA":[0,3,6],"UPBLOCK":'+('[256,512]' if side=='up' else '[1024]')+'}'
 text=text[:text.index('--grid')]+"--grid '"+grid+"' "+text[text.index('--work-dir'):]
 Path('tfan'+side).write_text(text)
