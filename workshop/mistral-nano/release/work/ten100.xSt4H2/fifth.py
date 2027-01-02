exec(open('mtptest.py').read())
for k in (0,8):
 f=Path('long20_fuse'+('4' if k else '8')+'.co')
 if not f.exists():f.symlink_to(f'mix1/v{k:03}.hsaco')
sub('static int mtpv=0, trace_pass=0;', 'static int mtpv=0, trace_pass=0, fuse=1, group_limit=17, repeat_tile=0;')
sub('vjhsa::Kernel group[2],','vjhsa::Kernel fuse8[2], group[2],')
sub('s.group[i]=K(i?"group8":"group4","group8");','''s.group[i]=K(i?"group8":"group4","group8");
            s.fuse8[i]=K(i?"fuse8":"fuse4","routed");''')
sub('s.q.dispatch(s.k.down_mix_fast, a, true, M, 1, 1, 1024, 0, ar_system);\n            s.q.dispatch(s.xdown[ex_mode],a.down,false,items*12);','''if(fuse)s.q.dispatch(s.fuse8[M>group_limit],a,true,M+items*3,1,1,1024,0,ar_system);
            else{
              s.q.dispatch(s.k.down_mix_fast, a, true, M, 1, 1, 1024, 0, ar_system);
              s.q.dispatch(s.xdown[M>group_limit],a.down,false,items*12);
            }''')
s=s.replace('s.group[ex_mode]','s.group[M>group_limit]').replace('s.xup[ex_mode]','s.xup[M>group_limit]')
sub('if(first && abl==3) s.q.dispatch(s.k.gemv_fast[a.m],a,true,a.gate_wgs+a.router_wgs+t.wgs);','''if(first&&repeat_tile && (repeat_tile==1||(repeat_tile==2&&(a.router_wgs||a.gate_wgs))||
                                  (repeat_tile==3&&a.nseg==1&&a.seg[0].rows==3072))) {
                     s.q.dispatch(s.k.gemv_fast[a.m],a,true,a.gate_wgs+a.router_wgs+t.wgs);
                }''')
h=Path('wide4.hpp').read_text()
h=h.replace('namespace vegajet::m5n {','''static int planv=0;
namespace vegajet::m5n {''')
h=h.replace('n<ms.size();++n) ms[n]=ms[n-1]+0.75;', '''n<ms.size();++n) ms[n]=ms[n-1]+0.75;
        if(planv)ms={0,6.6,8.2,9.1,10,11.8,12.6,13.4,13.6,16,16.1,16.6,17.4,18.3,19.1,20.2,21,23,25.3,25.9,26.6,27.5,28.4,29.4,30.5,34.4,34.9,35,36,37.2,37.4};''')
h=h.replace('ms[n] += (measured[n] ? 0.1 : 1.0)', 'ms[n] += (planv?0.12:measured[n] ? 0.1 : 1.0)')
h=h.replace('p.rate = p.tokens / (cost.ms[a] + cost.ms[b] + draft_ms);', '''p.rate = p.tokens / (cost.ms[a] + cost.ms[b] + draft_ms);
        if(planv==2&&a>16)continue;
        if(planv==3&&a>24)continue;''')
h=h.replace('(d && !::force_width && c.reach[d] <= gate.row_cost())','(d && !::force_width && c.reach[d] <= (planv>=3 ? 0.74 : gate.row_cost()))')
h=h.replace('(d && !::force_width && !gate.worth_drafting','(d && !::force_width && planv<3 && !gate.worth_drafting')
Path('wide5.hpp').write_text(h)
sub('#include "wide4.hpp"','#include "wide5.hpp"')
i=s.index('                qm=1;ex_mode=1;thin_mode=0;')
j=s.index('                std::ifstream recall',i)
s=s[:i]+'''                qm=1;thin_mode=0;
                for(int n:{10,8})for(int kind=0;kind<34;kind++){
                    if(n==8&&!(kind==0||kind==2||kind==8||kind==13||kind==24))continue;
                    e.flush();
                    group_limit=kind==4?0:kind==5?30:17;
                    fuse=kind!=3&&kind!=28;
                    mtpv=kind>=6&&kind<21?1+(kind-6)/5:(kind>=24&&kind<=27)?3:0;
                    planv=kind>=6&&kind<21?(kind-6)%5:(kind==22||kind==23)?1:0;
                    force_width=kind==1||kind==4||kind==5||kind==24||kind==25||kind>=29;
                    int depth=kind==0||kind==27?0:(kind==25||kind==23||planv>=3)?2:1;
                    repeat_tile=kind>=30&&kind<33?kind-29:0;
                    pm=kind==24||kind==25;measure_round=true;
                    for(auto& r:e.r)r.q.set_profile(pm);
                    fprintf(stderr,"CASE %d %d\\nMETA mtpv %d planv %d forced %d k %d\\n",n,kind,mtpv,planv,force_width,depth);
                    std::deque<Req> group(test.begin(),test.begin()+n);
                    for(auto& q:group)q.max_new=64;
                    serve_lanes(e,group,lanes,eos_list,32,depth,false,false,stderr);
                    e.flush();
                    for(auto& r:e.r)r.q.set_profile(false);
                    force_width=pm=measure_round=false;
                }
                mtpv=3;thin_mode=0;group_limit=17;fuse=1;planv=1;qm=1;repeat_tile=0;
''' + s[j:]
Path('fifth.cpp').write_text(s)
