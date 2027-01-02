from pathlib import Path
import os
b=Path(os.environ['B'])
s=(b/'cbench.cpp').read_text()
s=s[:s.index(' Kernel base')]+s[s.index(' for(int f=1;'):]
s=s.replace('auto packed=a;', 'auto packed=a,oracle=a,low=a; double xy=0,xx=0,yy=0;')
i=s.index('   }\n   if(up)outputs.resize')
j=s.index('      auto run=',i)
s=s[:i]+'''
      oracle.seg[j]=low.seg[j]=seg;
      if(K==3072&&!seg.xd){
        std::vector<int8_t> pq(p.size()/2),full(p.size());
        for(unsigned n=0;n<N;n++)for(unsigned u=0;u<K/32;u++){
          auto h=(n>>5)*K+u*32+(n&31);
          const auto off=(n>>5)*K*32+u*1024+(n&31)*16;
          int mx=0;
          for(int k=0;k<32;k++)mx=std::max(mx,std::abs(int(p[off+(k/16)*512+k%16])));
          _Float16 sf;memcpy(&sf,&r[h],2);
          _Float16 new_sf=float(sf)*mx/7.f;
          memcpy(&r[h],&new_sf,2);
          for(int k=0;k<32;k++){
             auto ix=off+(k/16)*512+k%16;int val=p[ix];
             int q4=mx?int(nearbyint(val*7./mx)):0;
             full[ix]=q4;
             pq[h*16+k%16]|=(q4&15)<<(k/16*4);
             double x=val*double(sf),y=q4*double(new_sf);xx+=x*x;xy+=x*y;yy+=y*y;
          }
        }
        auto put=[&](auto& v){auto bytes=v.size()*sizeof(v[0]);auto ptr=q.alloc(bytes);sys.to_device(ptr,v.data(),bytes);return ptr;};
        oracle.seg[j].wq=(int8_t*)put(full);
        low.seg[j].wq=(int8_t*)put(pq);
        oracle.seg[j].wd=low.seg[j].wd=(uint16_t*)put(r);
      }
   }
   if(up)outputs.resize(1);
   const auto& g=a.seg[0];
   bool fixed=g.cols==3072&&!g.xd;
   if(g.cols==3072&&!fixed)continue;
   for(unsigned m:{20,30}) {
    unsigned code=a.gate_wgs&&a.router_wgs?(m==20?17:5):a.router_wgs?(m==20?21:11):
        g.rows>=87000?(m==20?17:5):(a.gate_wgs||g.rows==4096)&&m==30?11:23;
    unsigned v=g.cols==1536?38:g.cols==4096?34:m==20?38:42;
    unsigned splits=fixed?(code%12>=6?8:4):4;
    unsigned rows=fixed?4+code/12:2+v%24/4;
    double cos=xx>0?xy/sqrt(xx*yy):0;
    for(int variant:{1,2}){
      if(variant==2&&(!fixed||cos<.995))continue;
      std::string basefile="../n32bank/long20_"+std::string(fixed?"a":"b")+std::to_string(fixed?code:v)+".co";
      std::string name="../goal130/k/"+std::string(variant==2?"w":fixed?"q":"b")+std::to_string(fixed?code:v)+".co";
      Kernel direct[2],finish[2];
      for(int k:{0,1}){
        direct[k]=q.load(k?name:basefile,"tile2d",modules);
        finish[k]=q.load(k?name:basefile,"collapse",modules);
      }
      bool checking=true;
''' + s[j:]
s=s.replace('auto b=packed;', 'auto b=variant==2?(id?low:checking?oracle:packed):packed;b.m=m;')
s=s.replace('R=id?rows:2+v/4,S=id?splits:(1u<<(v&3))','R=rows,S=splits').replace('seg.cols!=3072 || seg.xd ||','seg.cols%32 ||').replace('96%S','(fixed&&96%S)').replace('id?mode:1','1')
s=s.replace('if(mx>=1e-4)','if(bad)').replace('variant,mx);break;', 'variant,mx);return 2;').replace('std::vector<double> times[2];','checking=false; std::vector<double> times[2];')
s=s.replace(' %u %g\\n",argv[f],m,times',' %u %g cos=%.8f\\n",argv[f],m,times').replace('variant,mx);fflush','variant,mx,cos);fflush')
Path('bench.cpp').write_text(s)
