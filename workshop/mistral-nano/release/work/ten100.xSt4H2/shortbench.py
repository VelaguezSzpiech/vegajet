from pathlib import Path
src=Path('b32bench.cpp').read_text()
s='''#include "ops/kernels/m5n/vj_m5n_set_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_gemm_q8_abi.hpp"
''' +src[:src.index('   if(up)outputs.resize(1);')]
s+='''   for(unsigned j=0;j<a.nseg;j++){
    auto g=a.seg[j],h=packed.seg[j];unsigned N=g.rows,K=g.cols;
    if(N>4096||N%32||K>4096)die("uncovered shape");
    const unsigned row=K+(!g.xd?K/8:0);
    std::vector<int8_t> v(30*row),x(32*K,0);
    std::vector<float> d(K),deq(4*K);
    sys.from_device(v.data(),g.xq,v.size());
    if(g.xd)sys.from_device(d.data(),g.xd,30*K/8);
    for(unsigned m=0;m<30;++m){
        memcpy(&x[m*K],&v[m*row],K);
        if(!g.xd)memcpy(&d[m*(K/32)],&v[m*row+K],K/8);
    }
    for(unsigned i=0;i<4*K;++i)deq[i]=x[i]*d[i/32];
    auto xf=q.alloc(4*K*4),xq=q.alloc(32*K),xd=q.alloc(K*4);
    sys.to_device(xf,deq.data(),4*K*4);sys.to_device(xq,x.data(),x.size());sys.to_device(xd,d.data(),d.size()*4);
    auto y=q.alloc(8*32*N*4);auto ys=q.alloc(32*N/8);
    for(unsigned m:{1,2,3,4})for(unsigned vv=0;vv<3;vv++){
      Kernel ref=q.load(m==1?"long20_vj_m5n_set.co":"long20_vj_m5n_multi.co",m==1?"vj_m5n_gemv_set":"vj_m5n_gemv_set_m",modules);
      auto fast=q.load("tail5/v00"+std::to_string(vv)+".hsaco","short_set",modules);
      auto run=[&](unsigned mode){
        GemvSetKA t{};t.m=m;
        auto& b=t.g[0];
        b.m=m;b.cols=b.x_stride=K;b.rg=4;b.nseg=1;b.scale=1;b.x=(uint64_t)xf;
        b.wq[0]=(uint64_t)(mode?h.wq:g.wq);b.wd[0]=(uint64_t)(mode?h.wd:g.wd);
        b.y[0]=(uint64_t)y;b.rows[0]=b.y_stride[0]=N;
        b.accumulate=up?2:0;
        unsigned n=N/(mode?(8<<vv):16);
        b.wg_end[0]=n;
        for(auto& k:t.end)k=n;
        q.dispatch(mode?fast:ref,t,true,n,1,1,256,std::max(2304u,m*K*9/8));
      };
      std::vector<float> base(m*N),cand(base);
      for(int p:{0,1}){
          run(p);q.submit();q.wait();
          sys.from_device((p?cand:base).data(),y,m*N*4);
      }
      float mx=0;
      for(unsigned t=0;t<m*N;t++){
        float z=std::abs(base[t]-cand[t]);
        if(!std::isfinite(z))die("NaN");
        mx=std::max(mx,z);
      }
      std::vector<double> dur[2];
      for(int iter=0;iter<41;iter++)for(unsigned ii=0;ii<2;ii++){
        unsigned sel=ii^(iter&1);for(int rep=0;rep<4;rep++)run(sel);
        auto now=std::chrono::steady_clock::now();q.submit();q.wait();dur[sel].push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-now).count()/4);
      }
      for(auto& t:dur)std::sort(t.begin(),t.end());
      printf("%s %ux%u %u %u %.2f %.2f %g\\n",mx<1.e-4?"SHORT":"FAIL",N,K,m,vv,dur[0][20],dur[1][20],mx);fflush(stdout);
    }
    for(unsigned m:{5,11,16,31,32})for(unsigned sk:{1,2,4,8})for(int kind=0;kind<4;kind++){
      if((kind==1&&!up)||(kind==2&&N!=768)||(sk!=1&&(kind==1||kind==2)))continue;
      unsigned t=(K/32+1)/2;
      if(sk>1 && (N*sk>12288||(t+sk-1)/sk*(sk-1)>=t))continue;
      std::string name=kind==3?"vj_m5n_gemm_q8_wide":"vj_m5n_gemm_q8_32x32";
      if(sk>1)name+="_sk";else if(kind==1)name+="_crelu2_q8";else if(kind==2)name+="_splitq8";
      auto old=q.load(kind==3?"long20_vj_m5n_gemm_q8_wide.co":"long20_vj_m5n_gemm_q8.co",name,modules);
      auto fast=q.load(kind==3?"prwide2/v000.hsaco":"pr322/v000.hsaco",name,modules);
      bool ep=kind==1||kind==2;
      std::vector<char>ref;
      for(int p:{0,1}){
         auto w=p?h:g;
         GemmQ8KA arg{w.wq,w.wd,(int8_t*)xq,(float*)xd,y,(float*)ys,N,K,m,K,N,sk|(unsigned(p)<<31)};
         unsigned size=ep?N*m:N*m*sk*4;
         std::vector<char> out(size+(ep?N*m/8:0),p?97:23);
         sys.to_device(y,out.data(),size);if(ep)sys.to_device(ys,out.data()+size,N*m/8);
         q.dispatch(p?fast:old,arg,true,1,N/32,sk,128);q.submit();q.wait();
         sys.from_device(out.data(),y,size);if(ep)sys.from_device(out.data()+size,ys,N*m/8);
         if(!p)ref=std::move(out);
         else if(out!=ref){fprintf(stderr,"BAD PREFILL %ux%u M%u SK%u kind%d\\n",N,K,m,sk,kind);return !sys.release()+2;}
      }
      printf("PREFILL %ux%u %u %u %d EXACT\\n",N,K,m,sk,kind);
    }
   }
 }
 return !sys.release();
}
'''
Path('shortbench.cpp').write_text(s)
