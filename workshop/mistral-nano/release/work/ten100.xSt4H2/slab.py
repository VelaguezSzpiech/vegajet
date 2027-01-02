from pathlib import Path
src=Path('blocked.hip').read_text()
src=src.replace('    __shared__ union {','''    constexpr unsigned R=ROWS, K=3072, chunks=96/SPLIT_K;
    static_assert(96%SPLIT_K==0 && SPLIT_K>=2);
    __shared__ union {
        struct {uint4 lo[R][chunks], hi[R][chunks]; float d[R][chunks];} x;''')
i=src.index('    constexpr unsigned R=ROWS;')
j=src.index('    auto wq=',i)
src=src[:i]+'''    const unsigned tid=threadIdx.x, l=tid&63u, w=VJ_UNIFORM(tid>>6),m=a->m;
    const unsigned order=blockIdx.x-base;
    unsigned groups=(m+R-1)/R;
    unsigned nr=order/groups,m0=(order%groups)*R;
    unsigned split=nr%SPLIT_K;
    const unsigned start=split*chunks;
    const unsigned n0=(nr/SPLIT_K)*256+w*64;
    const unsigned from=m>=R?min(m0,m-R):0;
    for(unsigned t=tid;t<chunks*R;t+=256) {
        const unsigned r=t/chunks, x=t%chunks;
        const unsigned at=from+r<m?from+r:0;
        const auto* line=g.xq+__umul24(at,3456);
        const auto* a=(const uint4*)(line+((start+x)<<5));
        const auto* d=(const float*)(line+3072);
        L.x.lo[r][x]=a[0];
        L.x.hi[r][x]=a[1];
        L.x.d[r][x]=d[start+x];
    }
    __syncthreads();
    if(n0>=g.rows)return;
'''+src[j:]
i=src.index('    const auto* xq=')
j=src.index('    float acc',i)
src=src[:i]+src[j:]
i=src.index('        uint4 xa[R]')
j=src.index('        VJ_SCHED_BARRIER();\n    };',i)
src=src[:i]+'''        const float dw=vegajet::m5n::fastm::half(b.d[0]);
        const uint4 lo=b.lo[0],hi=b.hi[0];
#pragma unroll
        for(unsigned r=0;r<R;r++){
            uint4 x=L.x.lo[r][u-start],y=L.x.hi[r][u-start];
            float dx=L.x.d[r][u-start];
            int p=dot4(lo.w,x.w,dot4(lo.z,x.z,dot4(lo.y,x.y,dot4(lo.x,x.x,0))));
            int q=dot4(hi.w,y.w,dot4(hi.z,y.z,dot4(hi.y,y.y,dot4(hi.x,y.x,p))));
            acc[0][r]=fmaf(float(q),dw*dx,acc[0][r]);
#if BARRIER
            if (r%BARRIER==BARRIER-1)VJ_SCHED_BARRIER();
#endif
        }
'''+src[j:]
src=src.replace('min(start+chunks,nb)','start+chunks')
Path('slab.hip').write_text(src)
b=Path('tblocked').read_text().replace('blocked.hip','slab.hip')
b=b[:b.index('--grid')]+'''--grid '{"ROWS":[4,5,6],"SPLIT_K":[4,8],"PIPE":[1,0],"BARRIER":[0,2],"RB":[8],"COLS":[1]}' '''+b[b.index('--work-dir'):]
Path('tslab').write_text(b)
