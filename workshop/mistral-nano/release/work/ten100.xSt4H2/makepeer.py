from pathlib import Path
src=Path('../wavesplit/cells.cpp').read_text()
s=src[:src.index(' unsigned tag=1;')]
s=s.replace('int main(){','''#include <iostream>
struct Push {const int8_t* w;const uint16_t* d;const int8_t* x;const float* xs;AllreduceKA ar;unsigned cols,m;};
int main(int argc,char**argv){
 const int ranks=getenv("SINGLE")?1:3;
 unsigned nm=0,tag=1;
''')
s=s.replace(' Kernel base[3],pair[3],write[3];',' Kernel base[3],pull[3],push[3][10],prod[3][2],reduce[3][2];')
s=s.replace('for(unsigned i=0;i<3;i++){','for(int i=0;i<ranks;i++){',1)
a=s.index('    write[i]=');b=s.index('    auto buf=',a)
s=s[:a]+'''    pull[i]=q[i].load("pull1/v000.hsaco","pull",modules[i]);
    for(unsigned j=0;j<10;j++)push[i][j]=q[i].load("push1/v00"+std::to_string(j)+".hsaco","push",modules[i]);
    for(unsigned j=0;j<2;j++){
        std::string p="sply1/v01"+std::to_string(3+j)+".hsaco";
        prod[i][j]=q[i].load(p,"tile2d",modules[i]);
        reduce[i][j]=q[i].load(p,"collapse",modules[i]);
    }
'''+s[b:]
s+=''' for(int f=1;f<argc;f++){
  std::ifstream in(argv[f],std::ios::binary);
  auto u=[&](){unsigned v;if(!in.read((char*)&v,4))die("header");return v;};
  if(u()!=30||u()!=2||u()!=1||u()!=0||u()!=0||u()!=3072)die("down shape");
  const unsigned K=u();
  if(u()!=0||!u()||u()!=3072)die("down flags");u();
  const unsigned nb=K/32;
  std::vector<int8_t> inq(K*30),wq(3072*K),block(wq.size()),packed(wq.size());
  std::vector<float> xd(nb*30);
  std::vector<uint16_t> wd(3072*nb),ds(wd.size()),db(wd.size());
  auto read=[&](auto& v){if(!in.read((char*)v.data(),v.size()*sizeof(v[0])))die("short snap");};
  read(inq);read(xd);read(wq);read(wd);if(in.peek()!=EOF)die("snapshot ABI");
  for(unsigned n=0;n<3072;n++){
    for(unsigned j=0;j<K/16;j++){
      auto src=&wq[n*K+j*16];memcpy(&packed[(j*3072+n)*16],src,16);
      memcpy(&block[(n/32)*32*K+(j*32+n%32)*16],src,16);
    }
    for(unsigned j=0;j<nb;j++){
        db[(n/32)*K+j*32+n%32]=ds[j*3072+n]=wd[n*nb+j];
    }
  }
  GemvSetFastKA refa[3]{};Push candidate[3]{};
  for(int i=0;i<ranks;i++){
    auto load=[&](auto& v){auto bytes=v.size()*sizeof(v[0]);auto p=q[i].alloc(bytes);sys.to_device(p,v.data(),bytes);return p;};
    auto& a=refa[i];a.nseg=1;a.rg=2;
    auto& g=a.seg[0];g.cols=K;g.rows=g.y_stride=3072;g.y=ar[i].x;g.y_q_cols=12;
    g.xq=(int8_t*)load(inq);g.xd=(float*)load(xd);
    g.wq=(int8_t*)load(packed);g.wd=(uint16_t*)load(ds);g.y_xd=(float*)q[i].alloc(4*N*4);
    candidate[i]={(int8_t*)load(block),(uint16_t*)load(db),g.xq,g.xd,{},K,0};
    std::rotate(inq.begin(),inq.begin()+K,inq.end());std::rotate(xd.begin(),xd.begin()+nb,xd.end());
  }
  for(unsigned m:{10,16,18,20,24,30})for(unsigned j=0;j<10;j++){
    if(getenv("SHORT")&&m!=20&&m!=30&&m!=16)continue;
    if(getenv("PICK")&&!(std::atoi(getenv("PICK"))&(1<<j)))continue;
    unsigned split=2u<<(j&1),R=2+j/2;
    auto run=[&](int pass,unsigned rep){
      for(unsigned it=0;it<rep;it++,tag++)for(int i=0;i<ranks;i++){
        auto a=ar[i];a.tag=tag&65535;a.count=m*3072;
        unsigned b=(tag%2)*3;
        for(int p=0;p<3;p++){
           a.tx[p]=cells[ranks==1?0:p]+(b+(ranks==1?p:i))*per;
           a.rx[p]=cells[i]+(b+p)*per;
        }
        if(!pass){
            auto t=refa[i];t.m=m;t.seg[0].wg_end=12*((m+3)/4)*split;
            q[i].dispatch(prod[i][j&1],t,true,t.seg[0].wg_end);
            q[i].dispatch(reduce[i][j&1],t,true,12,m);
            q[i].dispatch(base[i],MixFastKA{a,mix[i]},true,m,1,1,1024);
        }else{
            auto t=candidate[i];t.ar=a;t.m=m;
            q[i].fence_all=pass==2;
            q[i].dispatch(push[i][j],t,true,16*((m+R-1)/R),1,1,192*split);
            q[i].dispatch(pull[i],MixFastKA{a,mix[i]},true,m,1,1,1024);
            q[i].fence_all=false;
        }
      }
      auto t=std::chrono::steady_clock::now();
      for(int i=0;i<ranks;i++)q[i].submit();
      for(int i=0;i<ranks;i++)q[i].wait();
      double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count()/rep;
      for(int i=0;i<ranks;i++)if(*ar[i].status)die("peer status");
      return us;
    };
    for(int p:{0,1,2}){
       for(int i=0;i<ranks;i++)sys.to_device(mix[i].s,state.data(),3*N*4);
       run(p,1);
       for(int i=0;i<ranks;i++){
        float* ptr[]={ar[i].x,mix[i].s,mix[i].read[0].out,mix[i].read[1].out};
        for(int k=0;k<4;k++){
            std::vector<float>vals(m*3072*(k==1?3:1));sys.from_device(vals.data(),ptr[k],vals.size()*4);
            if(!p)ref[i][k]=vals;
            if(memcmp(ref[i][k].data(),vals.data(),vals.size()*4)){
                size_t bad=0;double mx=0;
                for(size_t u=0;u<vals.size();u++){bad+=ref[i][k][u]!=vals[u];mx=std::max(mx,double(fabs(ref[i][k][u]-vals[u])));}
                fprintf(stderr,"FAIL m=%u j=%u rank=%d output=%d bad=%zu mx=%g\\n",m,j,i,k,bad,mx);return !sys.release()+2;
            }
        }
       }
    }
    std::vector<double> time[3];
    for(int k=0;k<41;k++)for(int t=0;t<3;t++){
       int p=(t+k)%3;
       auto v=run(p,4);time[p].push_back(v);
    }
    for(auto& row:time)std::sort(row.begin(),row.end());
    printf("PEER %d %u %u v%u %.3f %.3f %.3f\\n",ranks,K,m,j,time[0][20],time[1][20],time[2][20]);fflush(stdout);
  }
 }
 return !sys.release();
}
'''
Path('xpair.cpp').write_text(s)
