from pathlib import Path
src=Path('coded.cpp').read_text()
s=src[:src.index(' int sample=0;')]+'''
 auto bias=L.f32("blk.10.exp_probs_b.bias");
 auto lg=(float*)q.alloc(30*2048),bi=(float*)q.alloc(2048),rw=(float*)q.alloc(1200);
 auto ids=(int32_t*)q.alloc(1200);
 auto refs=(uint32_t*)q.alloc(1200);
 sys.to_device(bi,bias.data(),2048);
 auto pick=K("moe","router_topk"),scatter=K("moe","router_plan");
 auto p2=q.load("p8/v001.hsaco","pick",mods);
 vjhsa::Kernel group[2],up8[2],down8[2];
 for(int k:{0,1}){
    group[k]=q.load(k?"p8/v001.hsaco":"p8/v000.hsaco","group8",mods);
    up8[k]=q.load(k?"lu1/v000.hsaco":"lu1/v004.hsaco","routed",mods);
    down8[k]=q.load(k?"ld1/v000.hsaco":"ld1/v004.hsaco","routed",mods);
 }
 auto u=b.s.up;u.w1=u8;auto d=c.down;d.w2=d8;
 unsigned sample=0,ntests=0;std::set<unsigned> seen;
 std::ifstream f("route.bin",std::ios::binary);
 if(!f)die("capture");
 for(uint32_t m=0;f.read((char*)&m,4);sample++){
    if(m<10||m>30)die("width");
    int32_t ref[40*320];
    f.read((char*)ref,sizeof ref);
    float v[30*512];
    f.read((char*)v,2048*m);
    sys.to_device(lg,v,2048*m);
    f.read((char*)v,768*m);sys.to_device(z,v,768*m);
    f.read((char*)v,96*m);sys.to_device(zs,v,96*m);
    if(!f)die("short");
    mk::RouterArgs r{lg,bi,ids,rw,3.16f};
    mk::PlanArgs a{ids,items,refs,num,m};
    b.s.m=m; c.items=b.s.items=m*10;
    auto emit=[&](int alt){
        q.dispatch(alt?p2:pick,r,true,m,1,1,64);
        q.dispatch(alt?group[alt-1]:scatter,a,true,1);
        if(alt){
            q.dispatch(up8[alt-1],u,true,m*10*22);
            q.dispatch(down8[alt-1],d,true,m*10*12);
        }else{
            q.dispatch(s2,b,true,b.s.items*22);
            q.dispatch(down,c,true,c.items*3,1,1,1024);
        }
    };
    float old[300];std::vector<uint8_t> good;
    unsigned ng[3];
    for(int k:{0,1,2}){
       emit(k);q.submit();q.wait();
       uint32_t len,rf[300];int32_t out[300];mk::Item it[300]; float w[300];
       sys.from_device(&len,num,4);if(!len||len>10*m)die("items");
       ng[k]=len;
       sys.from_device(out,ids,40*m);sys.from_device(w,rw,40*m);
       if(memcmp(out,ref+10*320,40*m))die("ids");
       if(k==0)memcpy(old,w,40*m);else if(memcmp(old,w,40*m))die("rw");
       sys.from_device(rf,refs,40*m);sys.from_device(it,items,len*sizeof(mk::Item));
       std::set<unsigned> active;
       std::map<unsigned,std::pair<int,int>> inv;
       for(unsigned t=0;t<len;t++){
          if(!it[t].ntok||it[t].ntok>(k==2?8:4))die("count");
          for(unsigned i=0;i<it[t].ntok;i++)inv[(k?it[t].pad[0]:4*t)+i]={t,i};
       }
       if(inv.size()!=10*m)die("slots");
       unsigned limit=k?10*m:len*4;
       for(unsigned t=0;t<m*10;t++){
          auto [j,h]=inv.at(rf[t]);
          unsigned l=k?(it[j].tok[h/2]>>(8*(h&1)))&255u:it[j].tok[h];
          if(rf[t]>=limit||j>=(int)len||it[j].expert!=(unsigned)out[t]||l!=t/10||!active.insert(rf[t]).second)die("refs");
       }
       std::vector<uint8_t> got;
       auto take=[&](const void*p,unsigned stride){
          std::vector<uint8_t> sb(stride*limit);
          sys.from_device(sb.data(),p,sb.size());
          for(unsigned i=0;i<m*10;i++)got.insert(got.end(),sb.data()+stride*rf[i],sb.data()+stride*(rf[i]+1));
       };
       take(h,hs);take(sc,hs/8);take(part,768*4);
       if(!k)good=got;else if(good!=got)die("expert active output");
    }
    ntests+=m*10;
    if(!seen.insert(m).second&&sample!=49&&sample!=90&&sample!=118)continue;
    for(int alt:{1,2}){
    std::vector<double> us[2],diff;
    for(int j=0;j<41;j++){
      for(int k:{0,1}){
        int c=k^(j&1);emit(c*alt);
        auto start=std::chrono::steady_clock::now();q.submit();q.wait();
        us[c].push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count());
      }
      diff.push_back(us[0].back()-us[1].back());
    }
    for(auto&u:us)std::sort(u.begin(),u.end());
    std::sort(diff.begin(),diff.end());
    printf("PASS %u M%u x%u groups %u->%u %.3f %.3f 28L %.4f\\n",sample,m,4*alt,ng[0],ng[alt],us[0][20],us[1][20],diff[20]*.028);
    fflush(stdout);}
 }
 printf("matched %u routes across %u samples, ids, weights, refs, activations, scales and down outputs\\n",ntests,sample);
 return !sys.release();
}
'''
Path('integrated.cpp').write_text(s)
Path('binteg').write_text(Path('bcoded').read_text().replace('coded','integrated'))
