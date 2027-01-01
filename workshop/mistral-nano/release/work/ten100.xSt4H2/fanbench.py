from pathlib import Path
src=Path('benchpulse.cpp').read_text()
a=src.index('    std::ifstream variants("pulselist");')
b=src.index('          clear(side);tick(cand);',a)
src=src[:a]+'''    auto oldgrp=gr;
    setup(oldgrp);
    auto ou=u;ou.items=items;ou.nitems=num;
    auto od=c;od.down=d;od.down.items=items;od.down.nitems=num;
    auto ref=[&]{if(side)q.dispatch(base,od,true,m*10*3,1,1,1024);else q.dispatch(base,ou,true,m*10*22);};
    std::ifstream variants(getenv("LIST")?getenv("LIST"):"fanlist");
    unsigned block,p;
    auto next=mks(8);count=next.size();
    sys.to_device(alt,next.data(),count*sizeof(mk::Item));sys.to_device(an,&count,4);
    for(std::string file;variants>>file>>p>>block;){
        if(file[1]!=(side?'d':'u'))continue;
        if(side?block!=1024:(block!=256&&block!=512)) die("tile");
        auto kernel=q.load(file,sym,mods);
        {
          unsigned limit=m*10*((side?768:hs)+block/4-1)/(block/4);
          unsigned groups=m*10*(((side?768:hs)+block/4-1)/(block/4));
          if(groups!=m*10*(side?3:block==256?22:11))die("shape");
          auto cand=[&]{
            if(side){auto a=c;a.down=d;q.dispatch(kernel,a,true,groups,1,1,1024);}
            else q.dispatch(kernel,u,true,groups,1,1,block);
          };
''' +src[b:]
src=src.replace('if(k)cand();else run(base,m*10);','if(k)cand();else ref();').replace('    tick([&]{orig(side);});\n  }','    setup(rows);tick([&]{orig(side);});\n  }')
src=src.replace('if(expected!=copy(side))die("candidate mismatch");','if(expected!=copy(side)){fprintf(stderr,"FAIL M%u side=%u %s\\n",m,side,file.c_str());tick(ref);continue;}')
src=src.replace('unsigned limit=m*10*((side?768:hs)+block/4-1)/(block/4);','unsigned limit=block;')
Path('fanbench.cpp').write_text(src)
