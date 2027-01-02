from pathlib import Path
src=Path('blocked.hip').read_text()
src=src.replace('        float4 router[8*64];','''        float4 router[8*64];
        float sums[4][ROWS][64];''')
a=src.index('    unsigned wave=order*4+w;')
b=src.index('    const unsigned chunks=',a)
src=src[:a]+'''    unsigned groups=(m+R-1)/R;
#if NFAST
    unsigned n=(g.rows+63)/64;
    unsigned nr=order%n,m0=(order/n)*R;
#else
    unsigned nr=order/groups,m0=(order%groups)*R;
#endif
    const unsigned split=w;
'''+src[b:]
src=src.replace('if(r==2)VJ_SCHED_BARRIER();','if((r&1)==1)VJ_SCHED_BARRIER();')
a=src.index('#pragma unroll\n    for(unsigned r=0;r<R;r++)if(from+r>=m0')
b=src.index('\n}\n\nextern',a)
src=src[:a]+'''#pragma unroll
    for(unsigned r=0;r<R;r++)L.sums[w][r][l]=acc[0][r];
    __syncthreads();
#pragma unroll
    for(unsigned r=w;r<R;r+=4) if(from+r>=m0&&from+r<m&&n0+l<g.rows){
        float a=L.sums[0][r][l]+L.sums[2][r][l];
        float b=L.sums[1][r][l]+L.sums[3][r][l];
        g.y[(from+r)*g.y_stride+n0+l]=a+b;
    }''' +src[b:]
Path('fold.hip').write_text(src)
b=Path('tblocked').read_text().replace('blocked.hip','fold.hip')
b=b[:b.index('--grid')]+'''--grid '{"GENERIC":[0,1],"ROWS":[3,4,5,6],"SPLIT_K":[4],"PIPE":[0],"NFAST":[0,1],"LOW":[1,0],"RB":[8],"COLS":[1],"TWODOT":[0]}' '''+b[b.index('--work-dir'):]
Path('tfold').write_text(b)
