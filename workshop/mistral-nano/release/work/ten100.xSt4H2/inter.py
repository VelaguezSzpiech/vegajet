from pathlib import Path
src=Path('adj.hip').read_text()
s=src[:src.index('    float acc[COLS]')]+'''    const unsigned n=n0+l, N=g.rows;
    float acc[R]={};
    float save[6][R];
#pragma unroll 1
    for(unsigned u=0;u<64;++u){
        uint4 w[3]; uint16_t scale[3];
#pragma unroll
        for(unsigned j=0;j<3;j++){
            const unsigned v=u+j*64;
            w[j]=buf<uint4,0>(wq,n*16,v*N*16);
            scale[j]=buf<uint16_t,0>(wd,n*2,(v/2)*N*2);
        }
        VJ_SCHED_BARRIER();
        float y[R]={};
#pragma unroll
        for(unsigned j=0;j<3;++j){
            const unsigned v=u+j*64;
            float d=vegajet::m5n::fastm::half(scale[j]);
#pragma unroll
            for(unsigned r=0;r<R;r++){
                auto a0=*(const uint4*)(xq+r*qs+v*16);
                auto dx=*(const float*)(xq+r*qs+3072+(v/2)*4);
                y[r]=fmaf(dot16(w[j],a0),d*dx,y[r]);
            }
#if PHASE
            VJ_SCHED_BARRIER();
#endif
        }
#if MODE==0
#pragma unroll
        for(unsigned r=0;r<R;r++)acc[r]+=y[r];
#else
        bool keep=true;
#pragma unroll
        for(unsigned i=0;i<6;i++)if(keep){
            bool done=!(u&(1u<<i));
#pragma unroll
            for(unsigned r=0;r<R;r++){
                if(done)save[i][r]=y[r];
                else y[r]+=save[i][r];
            }
            keep=!done;
        }
        if(keep){
#pragma unroll
            for(unsigned r=0;r<R;r++)acc[r]=y[r];
        }
#endif
    }
#pragma unroll
    for(unsigned r=0;r<R;r++)if(from+r>=m0)g.y[(from+r)*g.y_stride+n]=acc[r];
}
'''
Path('inter.hip').write_text(s)
Path('tinter').write_text(Path('tadj').read_text().replace('adj.hip','inter.hip').replace('"ROWS":[3,4,5,6],"TWODOT":[0,1],"RB":[4,8],"PIPE":[0,1],"LOW":[1],"COLS":[1]','"ROWS":[2,3,4,5],"MODE":[0,1],"PHASE":[0,1],"RB":[8]'))
s=Path('ascreen.cpp').read_text().replace('variant<32','variant<16').replace('adj1/v0','inter1/v0').replace('unsigned rb=(variant&2)?8:4','unsigned rb=8').replace('m+variant/8+2)/(variant/8+3)','m+variant/4+1)/(variant/4+2)').replace('if(mx>=1e-4)','if(mx>=1e-4 || ((variant&2)&&bad))')
Path('iscreen.cpp').write_text(s)
Path('ibuild').write_text(Path('tab').read_text().replace('screen.cpp -o screen','iscreen.cpp -o iscreen'))
