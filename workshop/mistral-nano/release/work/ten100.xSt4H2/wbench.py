from pathlib import Path
src=Path('cbench.cpp').read_text()
s=src[:src.index('   bool up=')]+'''
   if(a.nseg!=1 || a.seg[0].flags!=4 || a.seg[0].xd || a.seg[0].cols!=512 || a.seg[0].rows!=3072 ||
       a.gate_wgs || a.router_wgs || tiles!=48 || a.seg[0].y_stride!=3072)die("output shape");
   auto scratch=(uint64_t)q.alloc(partial_bytes(3072)),nx=(uint64_t)q.alloc(16384),nd=(uint64_t)q.alloc(2048);
   for (int i=0;i<2;++i)for(int j=0;j<3;++j)opt[i][j]=q.load(i?"long20_vj_m5n_wave_out30.co":"long20_vj_m5n_wave_out20.co",j==0?"wave64":j==1?"merge64":"norm64",modules);
'''+src[src.index('   auto packed=a;'):src.index('   if(up)outputs.resize(1);')]+'''
   for(unsigned m:{8,10,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30}){
    for(int variant:{-2,-1,30,31,34,35,38,39,42}){
      a.m=packed.m=m;
      Kernel tile{},collapse{};
      auto file="ship/long20_b"+std::to_string(variant)+".co";
      unsigned R=variant>0?2+(variant-24)/4:0,S=variant>0?(1u<<(variant&3)):0;
      if(variant>0){
        if(!R||R>m||!S||S>8||16%S)die("stride");
        tile=q.load(file,"tile2d",modules); collapse=q.load(file,"collapse",modules);
      }
      auto run=[&](int id){
        if(!id && m!=20 && m!=30){
          for(unsigned j=0;j<m;){
              auto b=lane_tile(a,j);
              if(b.m<2 || b.m>8)die("base");
              q.dispatch(base[b.m],b,true,grid);
              j+=b.m;
          }
          return;
        }
        auto b=(id && variant>0)?packed:a;
        unsigned pi=id?unsigned(variant==-2):unsigned(m==30);
        b.gdp.proj=nx;b.gdp.rec=nd;
        q.dispatch(opt[pi][2],b,true,m,1,1,128);
        b.seg[0].xq=(int8_t*)nx;b.seg[0].xd=(float*)nd;
        if(!id || variant<0){
          b.gdp.proj=scratch;
          b.seg[0].wg_end=tiles;
          unsigned waves=std::max((m+3)/4,3u);
          if(waves>8)die("waves");
          q.dispatch(opt[pi][0],b,true,tiles,2,1,waves*64,waves*64*4*4*5);
          q.dispatch(opt[pi][1],b,true,tiles,m,1,64);
        }else{
          unsigned groups=(m+R-1)/R;
          b.seg[0].wg_end=(tiles*groups*S+3)/4;
          b.seg[0].y_q_cols=12;
          q.dispatch(tile,b,true,b.seg[0].wg_end);
          if(S>1)q.dispatch(collapse,b,true,12,m);
        }
      };
'''+src[src.index('      std::vector<char>ref;'):]
s=s.replace('%u %g\\n','%d %g\\n')
Path('wbench.cpp').write_text(s)
