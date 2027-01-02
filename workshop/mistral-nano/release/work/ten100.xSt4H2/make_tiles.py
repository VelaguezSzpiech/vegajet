from pathlib import Path
src=Path('tilep.hip').read_text()
s=src[:src.index('    unsigned n0=')]+'''    const unsigned n0=(blockIdx.x-base)*(64u*COLS);
    if(m0>=a->m)return;
    const unsigned qs=3456;
    auto wq=make_srd(g.wq,g.rows*K),wd=make_srd(g.wd,g.rows*K/16);
    const auto* xq=g.xq+m0*qs;
    float acc[COLS][R]={};
    struct Weights {
       uint4 lo[COLS],hi[COLS];uint16_t d[COLS];
    };
    auto load=[&](unsigned u){
        Weights b;
#pragma unroll
        for(unsigned j=0;j<COLS;j++){
            unsigned n=n0+l+j*64;
            b.lo[j]=buf<uint4,0>(wq,n*16,(u*2)*g.rows*16);
            b.hi[j]=buf<uint4,0>(wq,n*16,(u*2+1)*g.rows*16);
            b.d[j]=buf<uint16_t,0>(wd,n*2,u*g.rows*2);
        }
        return b;
    };
    auto dot=[&](const Weights& b,unsigned u){
''' + src[src.index('        uint4 xa'):src.index('            unsigned n=n0')]+'''            uint4 lo=b.lo[j],hi=b.hi[j];
            float dw=vegajet::m5n::fastm::half(b.d[j]);
''' + src[src.index('#pragma unroll\n            for(unsigned r=0'):src.index('                if(SCHED')]+'''            }
        }
        VJ_SCHED_BARRIER();
    };
#if PIPE
    auto b0=load(0);
#pragma unroll 1
    for(unsigned u=0;u<95;u++){
        auto b1=load(u+1);
        VJ_SCHED_BARRIER();
        dot(b0,u);
        b0=b1;
    }
    dot(b0,95);
#else
#pragma unroll 1
    for(unsigned u=0;u<96;u++){
        auto b0=load(u);
        dot(b0,u);
    }
#endif
#pragma unroll
    for(unsigned r=0;r<R;r++)if(m0+r<a->m){
#pragma unroll
        for(unsigned j=0;j<COLS;j++)
            g.y[(m0+r)*g.y_stride+n0+l+j*64]=acc[j][r];
    }
}
'''
Path('thin.hip').write_text(s.replace('j<4;j++','j<COLS;j++').replace('hi.x,a1.x,0','hi.x,a1.x,p').replace('float(p+q)','float(q)'))
s=Path('tileall.cpp').read_text().replace('unsigned m=12;m<=30;m++)for(unsigned variant:{0,1,2,3,4,6}', 'unsigned m:{10,14,16,17,20,24,30})for(unsigned variant=0;variant<12;variant++')
s=s.replace('std::string(variant<4?"tg2/v00":"tg/v00")+std::to_string(variant)','std::string(variant<10?"thin/v00":"thin/v0")+std::to_string(variant)').replace('unsigned end=b.gate_wgs+b.router_wgs;', 'unsigned end=b.gate_wgs+b.router_wgs;unsigned col=1+(variant/2)%2;').replace('(b.seg[j].rows+255)/256','b.seg[j].rows/(64*col)').replace('variant>=4?20:16','4*(3+variant/4)')
Path('screen.cpp').write_text(s)
s=Path('t2').read_text().replace('tilep.hip','thin.hip').replace('"ROWS":[4,5],"AUX":[0,3],"SCHED":[1,2]','"ROWS":[3,4,5],"COLS":[1,2],"PIPE":[0,1]')
Path('tune').write_text(s)
