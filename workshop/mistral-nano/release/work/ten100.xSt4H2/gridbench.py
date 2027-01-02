from pathlib import Path
s=Path('gridall.cpp').read_text()
s=s.replace('for(unsigned m:{10,12,14,15,16,17,18,19,20,22,24,26,28,30})for(unsigned variant=0;variant<32;variant++){','''for(unsigned m=8;m<=30;m++)for(unsigned variant:{20,21,30,31}){''')
s=s.replace('if(getenv("QUICK") && m!=10&&m!=16&&m!=20&&m!=24&&m!=30)continue;', '''if(a.seg[0].rows>87000&&m!=10&&m!=12&&m!=16&&m!=17&&m!=18&&m!=20&&m!=24&&m!=30)continue;
      bool use_single=a.nseg==1&&m<=17&&!(a.router_wgs||a.gate_wgs);
      auto single=q.load("long20_vj_m5n_reg"+std::to_string(m)+".co","direct",modules);''')
s=s.replace('if(!id)for(unsigned j=0;j<m;){','''if(!id&&use_single){
          auto b=a;b.seg[0].wg_end=b.seg[0].rows/8;
          q.dispatch(single,b,true,b.seg[0].wg_end,1,1,512);return;
        }
        if(!id)for(unsigned j=0;j<m;){''')
Path('gridbench.cpp').write_text(s)
