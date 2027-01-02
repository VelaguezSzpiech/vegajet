from pathlib import Path
s=Path('../wavesplit/bench.cpp').read_text()
s=s[:s.index(' for(int i=0;i<8;i++)')]+s[s.index(' for(int f=1;'):]
s=s[:s.index('   for(unsigned m:{8,10,20,30})')]+'''
   for(unsigned m:{8,10,20}){
      if(m==20&&a.nseg==1)continue;
      a.m=m;
      for(int rep=0;rep<6;rep++){
         for(unsigned j=0;j<m;){
            auto b=lane_tile(a,j);
            q.dispatch(base[b.m],b,true,b.gate_wgs+b.router_wgs+grid);
            j+=b.m;
         }
         q.submit();q.wait();
      }
   }
 }
 return !sys.release();
}
'''
Path('pm.cpp').write_text(s)
