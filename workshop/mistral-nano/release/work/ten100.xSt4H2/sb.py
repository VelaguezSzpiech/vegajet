from pathlib import Path
src=Path('b32bench.cpp').read_text()
i=src.index('   for(unsigned m:{')
j=src.index('      std::vector<char>ref;',i)
src=src[:i]+'''   if(xd||a.seg[0].cols!=3072)continue;
   for(unsigned m:{10,16,18,20,24,30}) {
      if(getenv("QUICK")&&m!=16&&m!=20&&m!=30)continue;
      if(getenv("PMC")&&m!=20&&m!=30)continue;
      std::ifstream li(getenv("LIST")?getenv("LIST"):"slablist");
      unsigned variant,rows,splits,mode;
      for(std::string name;li>>name>>variant>>rows>>splits>>mode;){
      if(a.seg[0].rows>87000&&splits>4)continue;
      if(getenv("ONLY") && variant!=std::atoi(getenv("ONLY")))continue;
      a.m=packed.m=m;
      const auto& g=a.seg[0];
      int v=a.gate_wgs?(!a.router_wgs?11:m<=8?3:m<=10?7:10):
          a.router_wgs?(m<=8?2:m<=10?7:m<=16?10:11):
          g.rows==4096?(m>=25?9:11):g.rows>=87000?(m==10||m==20?12:10):m<=10?7:11;
      std::string basefile="ship/long20_b"+std::to_string(v)+".co";
      Kernel direct[2],finish[2];
      for(int k:{0,1}){
        direct[k]=q.load(k?name:basefile,"tile2d",modules);
        finish[k]=q.load(k?name:basefile,"collapse",modules);
      }
      auto run=[&](int id){
        auto b=packed;
        const unsigned R=id?rows:2+v/4,S=id?splits:(1u<<(v&3));
        b.gate_wgs=b.gdp.nh*((m+3)/4);b.router_wgs*=(m+7)/8;
        unsigned end=b.gate_wgs+b.router_wgs,endr=0;
        for(unsigned j=0;j<b.nseg;j++){
          auto& seg=b.seg[j];
          unsigned n=seg.rows;
          unsigned groups=(m+R-1)/R;
          seg.wg_end=(end+=(id&&mode==1?(n+255)/256*groups*S:((n+63)/64*groups*S+3)/4));
          seg.y_q_cols=(endr+=(n+255)/256);
        }
        q.dispatch(direct[id],b,true,end);
        if(S>1)q.dispatch(finish[id],b,true,endr,m);
      };
''' +src[j:]
src=src.replace(' return !sys.release();',' }\n return !sys.release();')
Path('sbench.cpp').write_text(src)
