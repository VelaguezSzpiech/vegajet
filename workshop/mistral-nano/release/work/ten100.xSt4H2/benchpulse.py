from pathlib import Path
src=Path('fmix.cpp').read_text()
i=src.index('  if(!std::getenv("CHECKALL")')
j=src.index('  auto mks=[&]',i)
src=src[:i]+src[j:]
i=src.index('  for(unsigned side:{1})')
src=src[:i]+'''  for(unsigned side:{0,1}){
    auto expected=copy(side);
    unsigned T=m<=17?4:8;
    auto gr=mks(T);unsigned count=gr.size();
    sys.to_device(alt,gr.data(),count*sizeof(mk::Item));sys.to_device(an,&count,4);
    std::string kind=side?"down":"up",sym="vj_m5n_compact_"+kind;
    auto base=q.load("ship/long20_vj_m5n_"+kind+std::to_string(T)+".co",sym,mods);
    auto run=[&](Kernel& k,unsigned n){
        if(side){ auto a=c;a.down=d;q.dispatch(k,a,true,n*3,1,1,1024);}
        else q.dispatch(k,u,true,n*22,1,1,256);
    };
    clear(side);tick([&]{run(base,m*10);});
    if(expected!=copy(side))die("baseline mismatch");
    std::ifstream variants("pulselist");
    unsigned block,p;
    for(std::string file;variants>>file>>block>>p;){
        if(block!=T||file[1]!=(side?'d':'u'))continue;
        auto kernel=q.load(file,sym,mods);
        for(unsigned limit:{32,48,64,80,96}){
          if(limit>=m*10)continue;
          auto cand=[&]{run(kernel,limit);};
          clear(side);tick(cand);
          if(expected!=copy(side))die("candidate mismatch");
          std::vector<double> us[2],diff;
          for(int j=0;j<(getenv("PMC")?3:41);j++){
              for(int i:{0,1}){unsigned k=i^(j&1);us[k].push_back(tick([&]{if(k)cand();else run(base,m*10);}));}
              diff.push_back(us[0].back()-us[1].back());
          }
          for(auto&v:us)std::sort(v.begin(),v.end());
          std::sort(diff.begin(),diff.end());
          printf("PASS %u M%u %u %u %u %.3f %.3f %.3f %u\\n",sample,m,side,p,limit,us[0][diff.size()/2],us[1][diff.size()/2],diff[diff.size()/2],count);
          fflush(stdout);
        }
    }
    tick([&]{orig(side);});
  }
 }
}
'''
Path('benchpulse.cpp').write_text(src)
