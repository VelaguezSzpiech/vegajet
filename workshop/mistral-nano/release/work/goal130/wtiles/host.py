from pathlib import Path
src=Path('../k/packed.cpp').read_text()
src=src.replace('if(K==3072&&!seg.xd){','''if(!((K==3072 && !seg.xd) || (K!=3072 && seg.xd)))die("activation layout");
      {
        const auto stride=seg.xd?K:K+K/8;''').replace('std::vector<uint8_t> a8(30*(K+K/8));','std::vector<uint8_t> a8(30*stride);').replace('unsigned i=m*(K+K/8)+b+t;', 'unsigned i=m*stride+b+t;')
src=src.replace('auto packed=a,oracle=a,low=a; double xy=0,xx=0,yy=0;','auto packed=a,oracle=a,low=a; double xy=0,xx=0,yy=0,worst=1;')
src=src.replace('        std::vector<uint32_t> meta','        double x0=xx,y0=yy,z0=xy;\n        std::vector<uint32_t> meta')
src=src.replace('        auto put=', '        worst=std::min(worst,(xy-z0)/sqrt((xx-x0)*(yy-y0)));\n        auto put=')
start=src.index('   for(unsigned m:{20,30})')
end=src.index('        b.gate_wgs=',start)
cost=Path('../k/tune.cpp').read_text()
src=src[:start]+'''   if(worst<.995) {printf("SENSITIVE %s min=%.8f\\n",argv[f],worst);continue;}
'''+cost[cost.index('   for(unsigned m:{15,20,30})'):cost.index('    double cos=0;')]+'''    double cos=xx>0?xy/sqrt(xx*yy):0;
    for(unsigned rr : {3,4,5,6})for(unsigned ss:{1,2,4,8}) {
      if((fixed && rows==rr && splits==ss) || (g.rows>=87000 && ss>4))continue;
      unsigned variant=10*rr+ss;
      std::string basefile="../n32bank/long20_"+std::string(fixed?"a":"b")+std::to_string(fixed?code:v)+".co";
      const std::string path="../goal130/wtiles/";
      std::string name=path+std::string(fixed?"w":"d")+std::to_string(variant)+".co";
      std::string expanded=fixed?(ss>=4?std::string("../n32bank/long20_")+(ss==4?"a5.co":"a11.co"):path+"q"+std::to_string(ss)+".co"):path+"dq"+std::to_string(ss)+".co";
      Kernel direct[3],finish[3];
      for(int k:{0,1,2}){
        auto file=k==2?expanded:k?name:basefile;
        direct[k]=q.load(file,"tile2d",modules);
        finish[k]=q.load(file,"collapse",modules);
      }
      bool checking=true;
      auto run=[&](int id){
        auto b=id?low:checking?oracle:packed;b.m=m;
        const unsigned R=id?rr:checking?4:rows,S=id||checking?ss:splits;
        const int module=id?1:checking?2:0;
'''+src[end:]
src=src.replace('q.dispatch(direct[id]','q.dispatch(direct[module]').replace('q.dispatch(finish[id]','q.dispatch(finish[module]')
src=src.replace('std::vector<double> times[2];','std::vector<double> times[2],diff;').replace('for(unsigned i=0;i<(getenv("PMC")?3:41);i++)for','for(unsigned i=0;i<31;i++)for').replace('         }\n         for(auto&v:times)', '           if(x==1)diff.push_back(times[0].back()-times[1].back());\n         }\n         std::sort(diff.begin(),diff.end());\n         for(auto&v:times)')
src=src.replace('cos=%.8f\\n",','cos=%.8f paired=%.3f mincos=%.8f p10=%.3f p90=%.3f\\n",').replace(',variant,mx,cos);',',variant,mx,cos,diff.at(15),worst,diff.at(3),diff.at(27));')
assert 'diff.push_back' in src and 'worst=std::min' in src
Path('tiles.cpp').write_text(src)
Path('bt').write_text(Path('../k/bpack').read_text().replace('k/packed','wtiles/tiles'))
Path('sample.py').write_text(Path('../act/sample.py').read_text().replace('goal130/act/job','goal130/wtiles/job'))
Path('job').write_text(Path('../k/job').read_text().split('if [ "$1"')[0]+'exec "$K/tiles" ../wavesplit/group_*.bin\n')
