from pathlib import Path
src=Path('../wavesplit/cells.cpp').read_text()
s=src.replace('    pair[i]=q[i].load("long20_vj_m5n_pair40.co","pair40",modules[i]);','').replace('for(auto& t:x[i])t=rand(rnd);','for(auto& t:x[i])t=rand(rnd)*1e-8f;').replace('for(unsigned m:{8,10,20,30})for(int pass:{0,1,2})for(int rep:{1,8}){','for(unsigned m:{10,16,20,24,30})for(int set=0;set<13;set++)for(int pass:{0,1,2,3})for(int rep:{32}){')
a=s.index('       if(pass==1)')
b=s.index('    }\n    auto t=',a)
s=s[:a]+'''       if(pass==1)q[i].dispatch(write[i],mix[i],true,m,1,1,1024);
       else q[i].dispatch(base[i],MixFastKA{a,mix[i]},true,m,1,1,1024,0,pass==2);
'''+s[b:]
a=s.index('    unsigned bad[');b=s.index(' return !sys.release();',a)
s=s[:a]+'''    for(auto& a:ar)if(*a.status)die("peer status");
    if(set>1)printf("m %u set %d arm %d us %.4f\\n",m,set,pass,us);
 }
'''+s[b:]
Path('bceiling.cpp').write_text(s)
