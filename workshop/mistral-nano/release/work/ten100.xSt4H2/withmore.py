from pathlib import Path
src=Path('expert.cpp').read_text()
s=src.replace('  // MORE',r'''
  if(!std::getenv("CHECKALL")&&sample>3)continue;
  if(std::getenv("PMC")&&sample<2)continue;
  auto mks=[&](unsigned width){
     std::vector<mk::Item> out;
     unsigned first=0;
     for(auto&[id,t]:order){
       for(unsigned k=0;k<t.size();k+=width){
         mk::Item it{};
         it.expert=id;it.ntok=std::min<unsigned>(width,t.size()-k);
         it.pad[0]=first*4+k;
         for(unsigned i=0;i<it.ntok;i++)it.tok[i/2]|=t[k+i]<<(8*(i&1));
         out.push_back(it);
       }
       first+=(t.size()+3)/4;
     }
     if(first!=rows.size())die("layout");
     return out;
  };
  auto copy=[&](unsigned side){
     std::vector<char> ans;
     auto get=[&](void*p,unsigned n){
        std::vector<char> v(rows.size()*4*n);
        sys.from_device(v.data(),p,v.size());
        for(unsigned j=0;j<rows.size();j++)ans.insert(ans.end(),&v[4*j*n],v.data()+(4*j+rows[j].ntok)*n);
     };
     if(!side){get(h,hs);get(sc,hs/8);}
     else get(part,768*4);
     return ans;
  };
  auto clear=[&](unsigned side){
    if(!side){check(hsa_amd_memory_fill(h,0xdeadbeef,cap*hs),"clear");check(hsa_amd_memory_fill(sc,0xdeadbeef,cap*hs/8),"clear");}
    else check(hsa_amd_memory_fill(part,0xdeadbeef,cap*4*768),"clear");
  };
  auto alt=(mk::Item*)q.alloc(cap*sizeof(mk::Item));
  auto an=(uint32_t*)q.alloc(4);
  auto u=b.s.up;u.items=alt;u.nitems=an;
  auto d=c.down;d.items=alt;d.nitems=an;
  setup(rows);
  tick([&]{orig(2);});
  for(unsigned side:{0,1}){
    auto expected=copy(side);
    std::ifstream variants(side?"dlist":"ulist");
    unsigned block,T;
    for(std::string file;variants>>file>>T>>block;){
        auto kernel=q.load(file,"routed",mods);
        auto gr=mks(T);unsigned count=gr.size();
        sys.to_device(alt,gr.data(),count*sizeof(mk::Item));sys.to_device(an,&count,4);
        auto cand=[&]{
            unsigned limit=m*10;
            if(side)q.dispatch(kernel,d,true,limit,768/(block/4),1,block);
            else q.dispatch(kernel,u,true,limit,(hs+block/4-1)/(block/4),1,block);
        };
        clear(side);tick(cand);
        auto got=copy(side);
        if(expected!=got){
          auto idx=std::mismatch(got.begin(),got.end(),expected.begin()).first-got.begin();
          printf("FAIL %u M%u %s location %zu\n",sample,m,file.c_str(),size_t(idx));fflush(stdout);tick([&]{orig(side);});continue;
        }
        std::vector<double> us[2],diff;
        for(int j=0;j<(getenv("PMC")?3:41);j++){
            for(int i:{0,1}){unsigned k=i^(j&1);us[k].push_back(tick([&]{if(k)cand();else orig(side);}));}
            diff.push_back(us[0].back()-us[1].back());
        }
        for(auto&v:us)std::sort(v.begin(),v.end());
        std::sort(diff.begin(),diff.end());
        printf("PASS %u M%u %u %s %.3f %.3f %.3f %u\n",sample,m,side,file.c_str(),us[0][diff.size()/2],us[1][diff.size()/2],diff[diff.size()/2],count);
        fflush(stdout);
    }
    tick([&]{orig(side);});
  }
''')
Path('expert_screen.cpp').write_text(s)
