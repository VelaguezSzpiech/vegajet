from pathlib import Path
src=Path('expert.cpp').read_text()
s=src[:src.index(' constexpr unsigned hs=')]+'''
 auto bias=L.f32(p+"exp_probs_b.bias");
 if(bias.size()!=512)die("bad bias");
 std::ifstream f("route.bin",std::ios::binary);
 if(!f)die("input");
 if(argc==3){
    std::ofstream out("rbias.bin",std::ios::binary);out.write((char*)bias.data(),2048);
    return 0;
 }
 System sys;sys.init();Queue q;q.create(sys,0);
 std::map<std::string,hsa_executable_t> mods;
 auto pick=q.load("long20_vj_m5n_moe.co","vj_m5n_router_topk",mods);
 auto scatter=q.load("long20_vj_m5n_moe.co","vj_m5n_router_plan",mods);
 auto p2=q.load("quick1/v000.hsaco","pick",mods),s2=q.load("quick1/v000.hsaco","scatter",mods);
 auto lg=(float*)q.alloc(30*2048),bi=(float*)q.alloc(2048),rw=(float*)q.alloc(1200);
 auto ids=(int32_t*)q.alloc(1200); auto items=(mk::Item*)q.alloc(300*sizeof(mk::Item));
 auto num=(uint32_t*)q.alloc(4),refs=(uint32_t*)q.alloc(1200);
 sys.to_device(bi,bias.data(),2048);
 unsigned sample=0,ntests=0;std::set<unsigned> seen;
 for(uint32_t m=0;f.read((char*)&m,4);sample++){
    if(m<10||m>30)die("width");
    int32_t ref[40*320];
    f.read((char*)ref,sizeof ref);
    float v[30*512];
    f.read((char*)v,2048*m);
    f.seekg(m*864,std::ios::cur);
    sys.to_device(lg,v,2048*m);
    mk::RouterArgs r{lg,bi,ids,rw,3.16f};
    mk::PlanArgs a{ids,items,refs,num,m};
    auto emit=[&](int alt){
        q.dispatch(alt?p2:pick,r,true,m,1,1,64);
        q.dispatch(alt?s2:scatter,a,true,1);
    };
    float old[300];
    for(int k:{0,1}){
       emit(k);q.submit();q.wait();
       uint32_t len,rf[300];int32_t out[300];mk::Item it[300]; float w[300];
       sys.from_device(&len,num,4);if(!len||len>10*m)die("items");
       sys.from_device(out,ids,40*m);sys.from_device(w,rw,40*m);
       if(memcmp(out,ref+10*320,40*m))die("ids");
       if(k==0)memcpy(old,w,40*m);else if(memcmp(old,w,40*m))die("rw");
       sys.from_device(rf,refs,40*m);sys.from_device(it,items,len*sizeof(mk::Item));
       std::set<unsigned> active;
       for(unsigned t=0;t<m*10;t++){
          unsigned j=rf[t]/4,h=rf[t]%4;
          if(j>=len||it[j].expert!=(unsigned)out[t]||h>=it[j].ntok||it[j].tok[h]!=t/10||!active.insert(rf[t]).second)die("refs");
       }
    }
    ntests+=m*10;
    if(!seen.insert(m).second)continue;
    std::vector<double> us[2],diff;
    for(int j=0;j<41;j++){
      for(int k:{0,1}){
        int c=k^(j&1);
        for(unsigned t=0;t<12;t++)emit(c);
        auto start=std::chrono::steady_clock::now();q.submit();q.wait();
        us[c].push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/12);
      }
      diff.push_back(us[0].back()-us[1].back());
    }
    for(auto&u:us)std::sort(u.begin(),u.end());
    std::sort(diff.begin(),diff.end());
    printf("router M%u %.3f %.3f 28L %.4f\\n",m,us[0][20],us[1][20],diff[20]*.028);
    fflush(stdout);
 }
 printf("matches %u sample %u exact expert IDs, weights and references\\n",ntests,sample);
 return !sys.release();
}
'''
Path('quicks.cpp').write_text(s)
Path('bquick').write_text(Path('bescreen').read_text().replace('expert_screen','quicks'))
