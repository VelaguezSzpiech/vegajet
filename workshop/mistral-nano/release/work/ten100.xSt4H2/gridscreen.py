from pathlib import Path
s=Path('ascreen.cpp').read_text()
i=s.index('   auto packed=a;')
j=s.index('      auto run=[&]',i)
s=s[:i]+'''   if(up||a.rg!=2)continue;
   for(unsigned m:{10,12,14,15,16,17,18,19,20,22,24,26,28,30})for(unsigned variant=0;variant<16;variant++){
      if(getenv("QUICK") && m!=10&&m!=16&&m!=20&&m!=24&&m!=30)continue;
      if(getenv("ONLY")&&std::atoi(getenv("ONLY"))!=int(variant))continue;
      if((variant&1)&&a.seg[0].cols!=3072)continue;
      if((variant&1)&&a.seg[0].xd)continue;
      unsigned width=variant<4?8:variant<8?6:variant<12?5:4;
      a.m=m;
      auto name=std::string(variant<10?"grid2/v00":"grid2/v0")+std::to_string(variant)+".hsaco";
      if(!std::ifstream(name))continue;
      auto direct=q.load(name,"tile2d",modules);
'''+s[j:]
i=s.index('          auto b=packed;')
j=s.index('          q.dispatch(direct,b',i)
s=s[:i]+'''          auto b=a;b.gate_wgs=b.gdp.nh*((m+3)/4);b.router_wgs*=(m+7)/8;
          unsigned end=b.gate_wgs+b.router_wgs;
          for(unsigned j=0;j<b.nseg;j++)b.seg[j].wg_end=(end+=b.seg[j].rows/8*((m+width-1)/width));
'''+s[j:]
Path('gridscreen.cpp').write_text(s)
