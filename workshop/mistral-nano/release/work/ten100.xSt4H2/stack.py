exec(open('twelve.py').read())
link('duo','fdduo/v000.hsaco')
sub('    vjhsa::Kernel norm3072;', '    vjhsa::Kernel norm3072,duo;')
sub('        s.norm3072=K("inln","norm3072");', '        s.norm3072=K("inln","norm3072");s.duo=K("duo","vj_m5n_compact_down");')
sub('peer=2,variant=0;', 'peer=2,variant=0,duowidth=99;')
sub('            s.q.dispatch(s.fuse8[M > 17], a, true, M +', '''            s.q.dispatch(M>=duowidth && M>17?s.duo:s.fuse8[M>17], a, true, M +''')
sub('kind<26;kind++','kind<33;kind++')
sub('                    pm=kind==1||kind==3||kind==7;', '''                    duowidth=kind>=26&&kind<31?18:99;
                    if(kind>=26){
                        price=2;confidence=.72;
                        force_width=kind<=29||kind>=31;
                        depth=kind==26||kind==27||kind==31?1:2;
                    }
                    pm=kind==1||kind==3||kind==7||kind==27||kind==29;''')
sub('                spmode=15;peer=0;dwindow=128;', '                duowidth=99;spmode=15;peer=0;dwindow=128;')
Path('stack.cpp').write_text(s)
