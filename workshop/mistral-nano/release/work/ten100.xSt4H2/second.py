exec(open('build1.py').read())
s=s.replace('static int thin_mode=0;', 'static int thin_mode=0, qm=0;')
s=s.replace('vjhsa::Kernel tile[6],','vjhsa::Kernel pick, scatter, tile[32],')
s=s.replace('for(unsigned j:{0,1,4,5})s.tile[j]=K(("tiny"+std::to_string(j)).c_str(),"tile2d");','''for(unsigned j:{2,6,10,11,14,15,18,22,26,30})s.tile[j]=K(("adj"+std::to_string(j)).c_str(),"tile2d");
        s.pick=K("quick","pick");s.scatter=K("quick","scatter");''')
for j in [2,6,10,11,14,15,18,22,26,30]:
 f=Path(f'long20_adj{j}.co')
 if not f.exists():f.symlink_to(f'adj1/v{j:03}.hsaco')
f=Path('long20_quick.co')
if not f.exists():f.symlink_to('quick1/v000.hsaco')
s=s.replace('if(lane_step && gdp && thin_mode && M>=12 && (thin_mode==1||M>16)){','''if(lane_step && gdp && thin_mode && M>=12 && (thin_mode!=3||M>16) && (thin_mode!=4||!moe) && (thin_mode!=5||moe)){
            bool split=thin_mode==1||thin_mode==3||thin_mode==4||thin_mode==5||(thin_mode==6&&moe)||(thin_mode==7&&!moe);
            unsigned v=M>=25?(moe?10:26):M>=17?(moe&&M<=18?2:10):11;
            if(split)v+=4;
            unsigned h=3+v/8;''')
s=s.replace('seg.rows/64);', '(seg.rows/64*((M+h-1)/h)+3)/4);')
i=s.index('            unsigned v=(M>=13')
j=s.index('        } else launch(s, t0);',i)
s=s[:i]+'''            s.q.dispatch(s.tile[v],a,true,end);
'''+s[j:]
s=s.replace('if (moe) s.q.dispatch(s.k.router, s1.router, false, M, 1, 1, 64);','if (moe) s.q.dispatch(qm?s.pick:s.k.router, s1.router, false, M, 1, 1, 64);')
s=s.replace('if (moe) s.q.dispatch(s.k.plan, s1.plan, true, 1);','if (moe) s.q.dispatch(qm?s.scatter:s.k.plan, s1.plan, !(qm&&gdp&&!replay_gdp), 1);')
s=s.replace('s.q.dispatch(s.direct[m], a, true, g.wg_end, 1, 1, 512);','s.q.dispatch(s.direct[m], a, !(qm&&up&&g.rows!=4096), g.wg_end, 1, 1, 512);')
# Use an explicit sibling parameter only for the GD output and independent expert up paths.
s=s.replace('const auto stage2 = [&](uint32_t wgs) {','const auto stage2 = [&](uint32_t wgs, bool barrier=true) {')
s=s.replace('vm::Stage2LanesKA{s2, lane_rows}, true, wgs);','vm::Stage2LanesKA{s2, lane_rows}, barrier, wgs);')
s=s.replace('return stage2(up_wgs);','return stage2(up_wgs, !qm);')
i=s.index('                for(int n:{10,8})for(int kind:')
j=s.index('                std::ifstream recall',i)
s=s[:i]+'''                for(int n:{10,8})for(int kind=0;kind<39;kind++){
                    if(n==8&&!(kind==0||kind==1||kind==2||kind==28||kind==29))continue;
                    e.flush();
                    qm=kind!=0&&kind!=1&&kind!=37&&kind!=38&&kind!=34;
                    thin_mode=(kind>=4&&kind<25)?1+(kind-4)%7:
                                  kind==28||kind==31||kind==33||kind==36?1:kind==29||kind==32?2:0;
                    force_width=kind==3||(kind>=11&&kind<25)||kind==25||kind==27||(kind>=30&&kind<=32)||kind==34||kind==35||kind==36;
                    int depth=(kind==0||kind==26||kind==38)?0:((kind>=18&&kind<=25)||kind==27)?2:1;
                    pm=kind>=30&&kind<=32;measure_round=true;
                    for(auto& r:e.r)r.q.set_profile(pm);
                    fprintf(stderr,"CASE %d %d\\nMETA thin %d qm %d forced %d k %d\\n",n,kind,thin_mode,qm,force_width,depth);
                    std::deque<Req> group(test.begin(),test.begin()+n);
                    for(auto& q:group)q.max_new=64;
                    serve_lanes(e,group,lanes,eos_list,32,depth,false,false,stderr);
                    e.flush();
                    for(auto& r:e.r)r.q.set_profile(false);
                    force_width=pm=measure_round=false;
                }
                thin_mode=1;qm=1;
''' + s[j:]
assert s.count('g.rows!=4096')==1 and s.count('s.scatter:s.k.plan')==1 and s.count('!qm);')==1
Path('facts.cpp').write_text(s)
