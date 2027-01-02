from pathlib import Path
src=Path('blocked.hip').read_text()
i=src.index('    const unsigned n0=')
j=src.index('extern "C"',i)
src=src[:i]+'''    const unsigned n0=nr*(64*COLS);
    if(n0>=g.rows)return;
    const unsigned from=min(m0,m-R);
    const unsigned qs=K+K/8;
    auto wq=make_srd(g.wq,g.rows*K),wd=make_srd(g.wd,g.rows*K/16);
    const auto* xq=g.xq+from*qs;
    float acc[COLS][R]={};
    const unsigned low=(l&31)*16+((l&32)*K);
    const unsigned ds_off=(l&31)*2+((l&32)*K/16);
    struct W { uint4 lo,hi;uint16_t d; };
    auto load=[&](unsigned u,unsigned j){
        W b;
        const unsigned n=n0+j*64;
        b.lo=buf<uint4,0>(wq,low,n*K+u*1024);
        b.hi=buf<uint4,0>(wq,low,n*K+u*1024+512);
        b.d=buf<uint16_t,0>(wd,ds_off,n*(K>>4)+u*64);
        return b;
    };
    auto dot=[&](W b,unsigned u,unsigned j){
        uint4 xa[R],xb[R];float xs[R];
#pragma unroll
        for(unsigned r=0;r<R;r++){
           const auto* x=(const uint4*)(xq+r*qs+u*32);
           xa[r]=x[0];xb[r]=x[1];
           xs[r]=*(const float*)(xq+K+r*qs+u*4);
        }
#if LOCK==1
        VJ_SCHED_BARRIER();
#endif
        float dw=vegajet::m5n::fastm::half(b.d);
        int p[R];
#pragma unroll
        for(unsigned r=0;r<R;r++) {
            uint4 x=xa[r],l=b.lo;
            p[r]=dot4(l.w,x.w,dot4(l.z,x.z,dot4(l.y,x.y,dot4(l.x,x.x,0))));
        }
#if LOCK==2
        VJ_SCHED_BARRIER();
#endif
#pragma unroll
        for(unsigned r=0;r<R;r++){
            uint4 y=xb[r],h=b.hi;
            int v=dot4(h.w,y.w,dot4(h.z,y.z,dot4(h.y,y.y,dot4(h.x,y.x,p[r]))));
            acc[j][r]=fmaf(float(v),dw*xs[r],acc[j][r]);
        }
#if COLS>1
        VJ_SCHED_BARRIER();
#endif
    };
#if PIPE
    auto a0=load(start,0);
#pragma unroll 1
    for(unsigned u=start;u<start+chunks-1;u++){
        auto a1=load(u+1,0);
        VJ_SCHED_BARRIER();
        dot(a0,u,0);
        a0=a1;
    }
    dot(a0,start+chunks-1,0);
#else
#pragma unroll 1
    for(unsigned u=start;u<start+chunks;u++){
#pragma unroll
        for(unsigned j=0;j<COLS;j++)dot(load(u,j),u,j);
        VJ_SCHED_BARRIER();
    }
#endif
#pragma unroll
    for(unsigned r=0;r<R;r++)if(from+r>=m0){
#pragma unroll
        for(unsigned j=0;j<COLS;j++)if(n0+l+j*64<g.rows){
            if constexpr(SPLIT_K==1) g.y[(from+r)*g.y_stride+n0+l+j*64]=acc[j][r];
            else g.y_xd[(split*m+from+r)*g.rows+n0+l+j*64]=acc[j][r];
        }
    }
}

''' + src[j:]
Path('axis.hip').write_text(src)
b=Path('tblocked').read_text().replace('blocked.hip','axis.hip')
for k,g in enumerate(['{"ROWS":[4,5,6],"SPLIT_K":[4,8],"PIPE":[1,0],"LOCK":[0,1,2],"RB":[8],"COLS":[1],"GENERIC":[0]}','{"ROWS":[4,5],"SPLIT_K":[4,8],"PIPE":[0],"LOCK":[0,1,2],"RB":[8],"COLS":[2,4],"GENERIC":[0]}']):
 t=b[:b.index('--grid')]+f"--grid '{g}' "+b[b.index('--work-dir'):]
 Path('taxis'+str(k)).write_text(t)
