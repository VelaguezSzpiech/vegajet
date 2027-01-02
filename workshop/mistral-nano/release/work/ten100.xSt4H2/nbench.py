from pathlib import Path
src=Path('sph.cpp').read_text()
a=src.index('   auto packed=a;')
b=src.index('      std::vector<char>ref;',a)
t=src[:a]+'''   if(up)outputs.resize(1);
   for(unsigned m:{14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30})for(unsigned variant=0;variant<24;variant++){
      if(getenv("QUICK")&&m!=16&&m!=18&&m!=20&&m!=24&&m!=30)continue;
      if(getenv("PMC")&&m!=20&&m!=30)continue;
      if(getenv("ONLY") && variant!=std::atoi(getenv("ONLY")))continue;
      bool xd=a.seg[0].xd!=nullptr;
      if(xd!=(variant>=12))continue;
      unsigned rows=(variant%12)/4+4, splits=(variant&2)?8:4;
      a.m=m;
      auto name=std::string(variant<10?"native1/v00":"native1/v0")+std::to_string(variant)+".hsaco";
      if(!std::ifstream(name))continue;
      auto direct=q.load(name,"tile2d",modules);
      bool single=up || (a.nseg==1&&m<=17&&!(xd&&m<=16&&a.seg[0].cols!=4096));
      int width=m==17||(!xd&&m==18)?6:8;
      auto tg=single?q.load("long20_vj_m5n_reg"+std::to_string(m)+".co","direct",modules):
              q.load("ship/long20_vj_m5n_grid"+std::string(xd?"":"f")+std::to_string(width)+".co","vj_m5n_grid",modules);
      auto run=[&](int id){
        auto b=a;
        if(!id&&single){
            b.seg[0].wg_end=b.seg[0].rows/8;
            q.dispatch(tg,b,true,b.seg[0].wg_end,1,1,512);return;
        }
        b.gate_wgs=b.gdp.nh*((m+3)/4);b.router_wgs*=(m+7)/8;
        unsigned end=b.gate_wgs+b.router_wgs;
        for(unsigned j=0;j<b.nseg;j++){
          auto& seg=b.seg[j];
          unsigned n=seg.rows;
          if(id)seg.wg_end=(end+=((n*splits/64)*((m+rows-1)/rows)+3)/4);
          else seg.wg_end=(end+=n/8*((m+width-1)/width));
        }
        q.dispatch(id?direct:tg,b,true,end);
      };
'''+src[b:]
Path('nbench.cpp').write_text(t)
Path('nbuild').write_text(Path('spbuild').read_text().replace('sph','nbench'))
Path('njob').write_text('''set -eu
gpuq verify
export QUICK=1
exec ./nbench ../wavesplit/group_*.bin
''')
Path('nrun').write_text(Path('sprun').read_text().replace('split reduction and interleaved tiles','wave-local reduction and interleaved tiles').replace('spsample.py','nsample.py'))
Path('nsample.py').write_text(Path('sample.py').read_text().replace('job.sh','njob'))
