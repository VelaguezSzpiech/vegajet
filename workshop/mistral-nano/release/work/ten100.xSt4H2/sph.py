from pathlib import Path
s=Path('ascreen.cpp').read_text()
s=s.replace('N%128','N%8')
s=s.replace('seg.wq=(int8_t*)w;seg.wd=(uint16_t*)wd;', '''seg.wq=(int8_t*)w;seg.wd=(uint16_t*)wd;
      seg.y_xd=(float*)q.alloc(8*30*N*4);''')
s=s.replace('for(unsigned m:{12,16,17,20,24,30})for(unsigned variant=0;variant<32;variant++){','''for(unsigned m:{18,20,24,30})for(unsigned variant=0;variant<12;variant++){
      if(getenv("ONLY") && variant!=std::atoi(getenv("ONLY")))continue;
      unsigned rows=variant/4+4, splits=(variant&2)?8:4;''')
s=s.replace('adj1/v','spl2/v').replace('auto direct=q.load(name,"tile2d",modules);','''auto direct=q.load(name,"tile2d",modules);
      auto finish=q.load(name,"collapse",modules);
      int width=m==18?6:8;
      auto tg=q.load("ship/long20_vj_m5n_gridf"+std::to_string(width)+".co","vj_m5n_grid",modules);''')
i=s.index('        bool first=true;')
j=s.index('      };',i)
s=s[:i]+'''        auto b=id?packed:a;
        b.gate_wgs=b.gdp.nh*((m+3)/4);b.router_wgs*=(m+7)/8;
        unsigned end=b.gate_wgs+b.router_wgs,endr=0;
        for(unsigned j=0;j<b.nseg;j++){
          auto& seg=b.seg[j];
          unsigned n=seg.rows;
          if(id){
            seg.wg_end=(end+=((n+63)/64*((m+rows-1)/rows)*splits+3)/4);
            seg.y_q_cols=(endr+=(n+255)/256);
          }else seg.wg_end=(end+=n/8*((m+width-1)/width));
        }
        if(!id)q.dispatch(tg,b,true,end);
        else{q.dispatch(direct,b,true,end);q.dispatch(finish,b,true,endr,m);}
''' + s[j:]
Path('sph.cpp').write_text(s)
Path('spbuild').write_text(Path('abuild').read_text().replace('ascreen','sph'))
Path('spjob').write_text('''set -eu
gpuq verify
exec ./sph ../wavesplit/group_1024*bin ../wavesplit/group_1536*bin ../wavesplit/group_87392*bin
''')
Path('sprun').write_text(Path('grun').read_text().replace('adjacent Q8 batch tiles','split reduction and interleaved tiles').replace('sample.py','spsample.py'))
Path('spsample.py').write_text(Path('sample.py').read_text().replace('job.sh','spjob'))
