from pathlib import Path
src=Path('exp8_v0.hip').read_text()
s=src[:src.index('  int sum[T]')]+'''  uint2 dec[4];
#pragma unroll
  for(unsigned j=0;j<4;j++)dec[j]=make_uint2(e2m1_sub(u[j]),e2m1_sub(u[j]>>4));
  VJ_SCHED_BARRIER();
#pragma unroll
  for(unsigned t=0;t<T;t++){
    int p=0;
#pragma unroll
    for(unsigned j=0;j<4;j++){
        const auto v=x.q[t][4*k+j];
        p=sdot4(dec[j].y,v.y,sdot4(dec[j].x,v.x,p));
    }
    a[t]=fmaf(float(p),d*x.s[t][k],a[t]);
    if(t%2==1)VJ_SCHED_BARRIER();
  }
}
''' + src[src.index('template<unsigned T,unsigned P>'):]
s=s.replace('rad*cols*16','__umul24(rad,cols)*16').replace('rad*cols);','__umul24(rad,cols));')
s=s.replace('unsigned n=(cols+3-s)>>2;', 'unsigned n=(cols+3-s)>>2;')
s=s.replace('dotrow<1,3>','dotrow<1,2>').replace('dotrow<2,2>','dotrow<2,1>')
Path('exp8.hip').write_text(s)
