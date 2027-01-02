from pathlib import Path
src=Path('linear.hip').read_text()
i=src.index('  unsigned off0;')
j=src.index('#pragma unroll\n  for(unsigned t=0;t<T;t++){\n    a[t]+=',i)
s=src[:i]+'''  const unsigned n=cols/4;
  const unsigned tail=cols%4;
  const unsigned first=row*4+s;
  unsigned i=0;
#pragma unroll 1
  for(;i+P<=n;i+=P){
     uint4 tmp[P];unsigned sc[P];
#pragma unroll
     for(unsigned j=0;j<P;j++){
        unsigned off=(i+j)*rad*4;
        tmp[j]=buf<uint4,AUX>(w,first*16,off*16);
        sc[j]=buf<uint8_t,AUX>(d,first,off);
     }
     VJ_SCHED_BARRIER();
#pragma unroll
     for(unsigned j=0;j<P;j++)dp<T>(tmp[j],expert_scale(sc[j]),s+4*(i+j),x,a);
  }
  if(P>1){
#pragma unroll 1
    for(;i<n;i++){
      unsigned off=i*rad*4;
      dp<T>(buf<uint4,AUX>(w,first*16,off*16),expert_scale(buf<uint8_t,AUX>(d,first,off)),s+4*i,x,a);
    }
  }
  if(s<tail){
    const unsigned off=n*rad*4+__umul24(row,tail)+s;
    dp<T>(buf<uint4,AUX>(w,off*16),expert_scale(buf<uint8_t,AUX>(d,off)),s+4*n,x,a);
  }
''' + src[j:]
Path('lanes.hip').write_text(s)
Path('tlanes').write_text(Path('lgrid').read_text().replace('linear.hip','lanes.hip').replace('"EXP_PREFETCH":[2]', '"EXP_PREFETCH":[2,3]'))
s=Path('coded.cpp').read_text().replace('for(unsigned j=0;j<hs*768/2;j++)w[j]=tab[w[j]];','''unsigned R=&v==&bank[0]?hs:768,C=hs*768/(R*32);
     std::vector<unsigned char> packed(R*C*17);
     unsigned blocks=R*C;
     for(unsigned i=0;i<R;i++)for(unsigned j=0;j<C;j++){
        unsigned dst=(j/4)*4*R+i*std::min(C-(j/4)*4,4u)+j%4;
        for(unsigned b=0;b<16;b++)packed[dst*16+b]=tab[w[(i*C+j)*16+b]];
        packed[blocks*16+dst]=w[blocks*16+i*C+j];
     }
     memcpy(w,packed.data(),packed.size());''')
s=s.replace("if(file[0]=='l')limit=","if(file[0]=='l'||file[0]=='t')limit=")
Path('lanes.cpp').write_text(s)
Path('blanes').write_text(Path('bcoded').read_text().replace('coded','lanes'))
