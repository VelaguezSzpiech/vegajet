from pathlib import Path
import os
s=(Path(os.environ['S'])/'ops/kernels/m5n/vj_m5n_strip.hip').read_text()
i=s.index('    auto wq =')
j=s.index('#pragma unroll 1',i)
s=s[:i]+'''    auto wq = make_srd(g.wq, g.rows * K / 2), wd = make_srd(g.wd, g.rows * K / 16);
    const auto* xq = g.xq + from * qs;
    float acc[COLS][R] = {};
    const unsigned low = (l & 31) * 16 + ((l & 32) * (K/2));
    const unsigned ds_off = (l & 31) * 2 + ((l & 32) * K / 16);
    struct W { uint4 q; uint16_t d; };
    auto load = [&](unsigned u, unsigned j) {
        const unsigned n = n0 + j * 64;
        return W{buf<uint4,0>(wq,low,n*(K/2)+u*512),buf<uint16_t,0>(wd,ds_off,n*(K/16)+u*64)};
    };
    auto dot = [&](W b, unsigned u, unsigned j) {
        const unsigned ww[4]={b.q.x,b.q.y,b.q.z,b.q.w};
        float dw = vegajet::m5n::fastm::half(b.d);
        int sum=0;
#pragma unroll
        for(unsigned k=0;k<4;k++)sum=__builtin_amdgcn_sdot8(ww[k],0x11111111,sum,false);
#pragma unroll
        for(unsigned r=0;r<R;r++){
            const auto* x=(const unsigned*)(xq+r*qs+u*32);
            const float dx=*(const float*)(xq+r*qs+K+u*4);
            int hi=0,lo=sum*8;
#pragma unroll
            for(unsigned k=0;k<4;k++){
                const unsigned a=x[k], c=x[k+4];
                unsigned ll=((a&0x0f0f0f0fu)|((c<<4)&0xf0f0f0f0u))^0x88888888u;
                unsigned hh=((a>>4)&0x0f0f0f0fu)|(c&0xf0f0f0f0u);
                hi=__builtin_amdgcn_sdot8(ww[k],hh,hi,false);
                lo=__builtin_amdgcn_sdot8(ww[k],ll,lo,false);
            }
            acc[j][r]=fmaf(float(hi*16+lo),dw*dx,acc[j][r]);
        }
    };
''' + s[j:]
Path('w4.hip').write_text(s)
