exec(open('fifth.py').read())
import re
for name,id in [('open8',5),('open6',15),('down_grid',4),('down_grid6',14)]:
 f=Path('long20_'+name+'.co')
 if not f.exists():f.symlink_to(f'grid3ok/v{id:03}.hsaco')
sub('static int mtpv=0,', 'static int grid_mode=3, mtpv=0,')
sub('vjhsa::Kernel group[2],','vjhsa::Kernel group[2],') if False else None
sub('vjhsa::Kernel fuse8[2],','vjhsa::Kernel grid[4], fuse8[2],')
s=re.sub(r'        for\(unsigned j:\{2,6,10,11,14,15,18,22,26,30\}\).*?;\n','',s)
sub('s.pick=K("group8","pick");','''s.pick=K("group8","pick");
        s.grid[0]=K("open8","tile2d");s.grid[1]=K("open6","tile2d");
        s.grid[2]=K("down_grid","tile2d");s.grid[3]=K("down_grid6","tile2d");''')
i=s.index('        auto transposed=')
j=s.index('        auto F = ',i)
s=s[:i]+s[j:]
s=re.sub(r'^.*b.thin\[\d\]=transposed.*$','',s,flags=re.M)
i=s.index('        if(lane_step && gdp && thin_mode')
j=s.index('        if (select) {',i)
s=s[:i]+'''        launch(s,t0);
'''+s[j:]
sub('        // Direct Q8 reads one weight block per wave across the active batch.', '''        if (lane_step && grid_mode && t.a.rg==2 && t.a.m>=9 && t.a.m<=30) {
            const unsigned m=t.a.m;
            const auto& g=t.a.seg[0];
            bool open=(t.a.gate_wgs||t.a.router_wgs) && (grid_mode&1);
            bool down=g.xd && g.rows==3072 && (g.cols==1536||g.cols==1600||g.cols==1632||g.cols==4096)
                          && !g.flags && t.a.nseg==1 && (grid_mode&2) && (m>=18||(m>=14 && m<=16 && g.cols!=4096));
            bool vocab=!t.a.gate_wgs&&!t.a.router_wgs&&t.a.nseg==1&&g.cols==3072&&g.rows>=87000&&m>=18&&(grid_mode&4);
            if(open||down||vocab){
                auto a=t.a;
                const bool six=(m<=12||m==17||m==18)&&!(down&&m==18);
                const unsigned h=six?6:8;
                if(a.gate_wgs)a.gate_wgs=a.gdp.nh*((m+3)/4);
                a.router_wgs*=(m+7)/8;
                unsigned end=a.gate_wgs+a.router_wgs;
                for(unsigned j=0;j<a.nseg;j++){
                    auto& b=a.seg[j];
                    if(b.rows%8||b.flags||(!down&&(b.cols!=3072||b.xd)))die("Q8 tile layout");
                    b.wg_end=(end+=b.rows/8*((m+h-1)/h));
                }
                return void(s.q.dispatch(s.grid[2*down+six],a,true,end));
            }
        }
        // Direct Q8 reads one weight block per wave across the active batch.''')
h=Path('wide5.hpp').read_text().replace('static int planv=0;','static int planv=0;static double fair=0;')
h=h.replace('        const auto plan = wide::select(active, curve, draft_ms, probe);','''        if(fair>0 && active.size()>1){
            auto rate=[&](uint32_t i){
                const auto& a=pool.at[i].r;
                return (double(a.ids.size()-1)+6.4)/(4+a.k_hist[0]+a.k_hist[1]+a.k_hist[2]+a.k_hist[3]);
            };
            double avg=0;
            for(const auto& c:active)avg+=rate(c.lane);
            avg/=active.size();
            for(auto& c:active)for(int j=1;j<=c.depth;++j)
                c.reach[j]*=std::clamp(1.0+fair*(avg-rate(c.lane)),0.60,1.4);
        }
        const auto plan = wide::select(active, curve, draft_ms, probe);''')
Path('wide6.hpp').write_text(h)
sub('#include "wide5.hpp"','#include "wide6.hpp"')
i=s.index('                qm=1;thin_mode=0;')
j=s.index('                std::ifstream recall',i)
s=s[:i]+Path('teach.inc').read_text()+'''                qm=1;fuse=1;group_limit=17;thin_mode=0;grid_mode=7;
                teacher(1,"grid10");teacher(2,"grid20");teacher(3,"grid30");
                for(int n:{10,8})for(int kind=0;kind<34;kind++){
                    if(n==8&&!(kind==0||kind==2||kind==7||kind==9||kind==11||kind==13||kind==23||kind==29))continue;
                    e.flush();
                    grid_mode=kind==1||kind==2||kind==25||kind==28||kind==33?0:kind==3?1:kind==4?2:kind==5?3:7;
                    mtpv=kind==2||kind==7||kind==28||kind==29||kind>=30?0:kind==8||kind==9||kind==10||kind==16||kind==19||kind==21?1:3;
                    planv=(kind==1||kind==2||kind==7||kind==8||kind==11||kind==28||kind==29)?0:
                          kind==10||kind==13?2:kind==17||kind==19?3:kind==18?4:1;
                    fair=kind==14||kind==16||kind==19?0.65:kind==15?1.5:0;
                    force_width=(kind>=3&&kind<=6)||kind>=20&&kind<=27||kind>=30;
                    int depth=kind==0||kind==1||kind==24?0:kind==17||kind==18||kind==19||kind==22||kind==23||kind==31?2:1;
                    pm=kind==20||kind==22||kind==32;measure_round=true;
                    for(auto& r:e.r)r.q.set_profile(pm);
                    fprintf(stderr,"CASE %d %d\\nMETA mtpv %d planv %d forced %d k %d\\n",n,kind,mtpv,planv,force_width,depth);
                    std::deque<Req> group(test.begin(),test.begin()+n);
                    for(auto& q:group)q.max_new=64;
                    serve_lanes(e,group,lanes,eos_list,32,depth,false,false,stderr);
                    e.flush();
                    for(auto& r:e.r)r.q.set_profile(false);
                    force_width=pm=measure_round=false;
                }
                mtpv=1;grid_mode=7;fair=0;planv=1;
''' + s[j:]
Path('sixth.cpp').write_text(s)
