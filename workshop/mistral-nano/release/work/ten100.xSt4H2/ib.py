from pathlib import Path
src=Path('fanbench.cpp').read_text()
s=src[:src.index(' for(auto&[name,r]:L.rule)')]+'''
 for(auto&[name,r]:L.rule)if(name.ends_with(".indexer.attn_q_b.weight")){p=name.substr(0,name.find("indexer.attn_q_b.weight"));break;}
 if(p.empty())die("no index projection");
 constexpr unsigned n=512,k=3072,rows=30,nb=k/32;
 auto W=L.q8(p+"indexer.attn_q_b.weight");
 auto w=L.f32(p+"indexer.q_norm.weight"),b=L.f32(p+"indexer.q_norm.bias");
 if(W.rows!=n||W.cols!=k||w.size()!=k||b.size()!=k)die("index shape");
 auto Z=W;
 for(unsigned i=0;i<n;++i){
   for(unsigned u=0;u<k/16;++u)memcpy(&Z.q[(i>>5)*k*32+(u*32+(i&31))*16],&W.q[(i*k)+u*16],16);
   for(unsigned u=0;u<nb;++u)Z.d[(i>>5)*k+u*32+(i&31)]=W.d[i*nb+u];
 }
 std::ifstream in("../wavesplit/group_1536x3072_256x3072_256x3072_128x3072_768x3072.bin",std::ios::binary);
 unsigned h[11];
 if(!in.read((char*)h,sizeof h)||h[0]!=rows||h[5]!=1536||h[6]!=k||h[7]||h[8])die("capture");
 std::vector<float>x(rows*k);
 for(unsigned t=0;t<rows;++t){
    int8_t v[k];float scale[nb];
    if(!in.read((char*)v,k)||!in.read((char*)scale,sizeof scale))die("capture row");
    for(unsigned i=0;i<k;++i){x[t*k+i]=v[i]*scale[i/32];if(!std::isfinite(x[t*k+i]))die("nan capture");}
 }
 printf("projection %s %u %u rows %u\\n",p.c_str(),n,k,rows);
 if(argc==3)return 0;
'''+src[src.index(' System sys;sys.init()'):src.index(' auto items=')]+'''
 auto ln=K("attn","layernorm"),lq=K("prefill_attn_moe","layernorm_q8"),quant=K("moe","quant");
 auto gem=q.load("long20_vj_gemv_q8_fused.co","vj_gemv_q8_fused",mods);
 auto y=(float*)q.alloc(n*rows*4);
 auto yref=(float*)q.alloc(n*rows*4);
 auto xnorm=(float*)q.alloc(k*rows*4);
 auto qx=(int8_t*)q.alloc(k*rows);
 auto dx=(float*)q.alloc(rows*nb*4);
 auto tmp=(float*)q.alloc(rows*n*8*4);
 mk::LayerNormArgs la{(float*)send(x),(float*)send(w),(float*)send(b),xnorm,k,1e-6f};
 struct LnQ8KA{mk::LayerNormArgs ln;int8_t* q;float* sc;};
 GemvQ8FusedKA g{};
 g.nseg=1;g.rg=4;g.scale=1;g.cols=g.x_stride=k;
 g.wq[0]=(uint64_t)send(W.q);g.wd[0]=(uint64_t)send(W.d);
 g.rows[0]=g.y_stride[0]=n;g.wg_end[0]=n/16;
 vm::GemvSetFastKA z{};z.nseg=1;z.rg=2;
 auto& a=z.seg[0];a.rows=n;a.cols=k;a.xq=qx;a.xd=dx;
 a.wq=(const int8_t*)send(Z.q);a.wd=(const uint16_t*)send(Z.d);
 a.y=y;a.y_stride=n;a.y_q_cols=n/256;a.y_xd=tmp;
 for(unsigned m:{8,10,12,14,16,17,18,19,20,21,22,23,24,26,28,30}){
  z.m=m;
  auto orig=[&](){
    q.dispatch(ln,la,true,m);
    for(unsigned t=0;t<m;t+=4){
      g.m=std::min(m-t,4u);g.x=(uint64_t)(xnorm+t*k);g.y[0]=(uint64_t)(yref+t*n);
      q.dispatch(gem,g,t==0,n/16,1,1,256,ops::gemv_q8_fused_lds_bytes(g.m,k));
    }
  };
  orig();q.submit();q.wait();
  std::vector<float>gold(m*n),dst(m*n);
  sys.from_device(gold.data(),yref,m*n*4);
  for(unsigned v:{30,31,34,35,38,39,42}){
    auto f="ship/long20_b"+std::to_string(v)+".co";
    auto tile=q.load(f,"tile2d",mods),red=q.load(f,"collapse",mods);
    unsigned R=2+(v-24)/4,S=1u<<(v&3);
    if(!R||R>m||!S||S>8||nb%S||m>rows)die("launch bounds");
    a.wg_end=(n/64*((m+R-1)/R)*S+3)/4;
    for(int fused:{0,1}){
     auto candidate=[&](){
        if(fused)q.dispatch(lq,LnQ8KA{la,qx,dx},true,m,1,1,1024);
        else{q.dispatch(ln,la,true,m);q.dispatch(quant,mk::QuantArgs{xnorm,qx,dx,k,0,0},true,k/64,m,1,64);}
        q.dispatch(tile,z,true,a.wg_end);
        q.dispatch(red,z,true,n/256,m);
     };
     std::fill(dst.begin(),dst.end(),NAN);sys.to_device(y,dst.data(),m*n*4);
     candidate();q.submit();q.wait();sys.from_device(dst.data(),y,m*n*4);
     float mx=0;
     for(unsigned i=0;i<m*n;i++){
        if(!std::isfinite(dst[i])||!std::isfinite(gold[i]))die("nonfinite");
        mx=std::max(mx,std::abs(dst[i]-gold[i]));
     }
     if(mx>=1e-4){printf("FAIL idx %u %u %g\\n",m,v+100*fused,mx);continue;}
     std::vector<double> times[2];
     for(unsigned i=0;i<41;i++)for(unsigned j:{0,1}){
       unsigned c=j^(i%2);
       for(int r=0;r<4;++r)if(c)candidate();else orig();
       auto t=std::chrono::steady_clock::now();q.submit();q.wait();
       times[c].push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count()/4);
     }
     for(auto&v:times)std::sort(v.begin(),v.end());
     printf("PASS idx %u %.3f %.3f %u %g\\n",m,times[0][20],times[1][20],v+100*fused,mx);fflush(stdout);
    }
  }
 }
 return !sys.release();
}
'''
Path('ibench.cpp').write_text(s)
