from pathlib import Path
src=Path('exp8_v2.hip').read_text()
s=src.replace('template<unsigned T>\n', '''__device__ __forceinline__ unsigned twice(unsigned w){
  const unsigned a=perm8(0x9084807eu,0x7a787468u,w&0x07070707u);
  return (a+(w&0x08080808u))^0x80808080u;
}
template<unsigned T>
''').replace('e2m1_sub(', 'twice(').replace('float(p),d*', 'float(p>>1),d*')
s=s.replace('  const unsigned tile=blockIdx.y,item=blockIdx.x;\n  if(item>=arg.nitems[0])return;', '''  const unsigned count=arg.nitems[0];
  const unsigned tiles=UP?(arg.hs+BLOCK/4-1)/(BLOCK/4):(768/(BLOCK/4));
  for(unsigned ix=blockIdx.x;ix<tiles*count;ix+=gridDim.x){
#if ORDER
  const unsigned item=ix/tiles,tile=ix%tiles;
#else
  const unsigned tile=ix/count,item=ix%count;
#endif''')
s=s.rstrip()[:-1]+'''  __syncthreads();
  }
}
'''
s=s.replace('for(unsigned t=w;t<nt;t+=BLOCK/64){','''unsigned capacity=nt<=2?nt:(nt<=4?4:8);
  for(unsigned t=w;t<capacity;t+=BLOCK/64){
    unsigned t0=t<nt?t:0;''').replace('it.tok[t>>1]>>(8*(t&1))','it.tok[t0>>1]>>(8*(t0&1))').replace('__umul24(base+t,arg.hs)','__umul24(base+t0,arg.hs)').replace('__umul24(base+t,cols)','__umul24(base+t0,cols)')
Path('coded.hip').write_text(s)
s=Path('eg').read_text().replace('exp8.hip','coded.hip').replace('"EXP_PREFETCH":[1,2],"AUX":[0,3]', '"EXP_PREFETCH":[2],"AUX":[0,3],"ORDER":[0,1]')
Path('cgrid').write_text(s)
s=Path('expert_screen.cpp').read_text().replace(' int sample=0;', ''' auto remap=[&](auto &v){
   unsigned char map[16]={5,11,6,12,13,14,7,15,5,4,9,3,2,1,8,0};
   unsigned char tab[256];
   for(int i=0;i<256;i++)tab[i]=map[i&15]|(map[i>>4]<<4);
   for(unsigned e=0;e<512;e++){
     unsigned char* w=&v[e*stride];
     for(unsigned j=0;j<hs*768/2;j++)w[j]=tab[w[j]];
   }
   return (const uint8_t*)send(v);
 };
 auto u8=remap(bank[0]),d8=remap(bank[1]);
 int sample=0;''')
s=s.replace('  auto d=c.down;d.items=alt;d.nitems=an;', '  auto d=c.down;d.items=alt;d.nitems=an;u.w1=u8;d.w2=d8;')
s=s.replace('unsigned limit=m*10;', 'unsigned limit=getenv("LIMIT")?atoi(getenv("LIMIT")):360;').replace('limit,768/(block/4),1,block','limit,1,1,block').replace('limit,(hs+block/4-1)/(block/4),1,block','limit,1,1,block')
Path('coded.cpp').write_text(s)
Path('bcoded').write_text(Path('bescreen').read_text().replace('expert_screen','coded'))
