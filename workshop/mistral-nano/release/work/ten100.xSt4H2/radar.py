exec(open('stack.py').read())
from pathlib import Path
assert Path('../diag/long20_vj_m5n_stamp.co').is_file()
link('vj_m5n_stamp','../diag/long20_vj_m5n_stamp.co')
link('biasd','fdbias/v003.hsaco')
sub('s.duo=K("duo"','s.duo=K("biasd"')
sub('static unsigned spmode=15', 'static unsigned tail_cut=0,spmode=15')
sub('static double confidence=0;static int price=0;', 'static double confidence=0,coeff=.65;static int price=0;static unsigned maxrows=30;static bool tracing=false;')
sub('#include "wide11.hpp"', '#include "wideradar.hpp"')
w=Path('wide11.hpp').read_text()
w=w.replace('if ((::price == 3','if(a>maxrows)continue;\n        if ((::price == 3').replace('0.65 * (avg','coeff * (avg')
w=w.replace('    if(price==1)','''    if(price>=5)curve.ms={0,6.6,8.2,9.1,10,10.7,11.3,11.7,12.4,13.08,13.51,13.99,15.11,15.52,15.54,15.95,16.64,17.91,18.57,19.82,19.25,20.65,21.92,22.65,22.5,24.45,25.1,25.66,26.01,26.3,26.6};
    if(price==6)for(unsigned j=11;j<=30;++j)curve.ms[j]-=.036*(j-10);
    if(price==1)''')
w=w.replace('        const auto plan = wide::select','''        if (tracing) for(const auto& c:active)
            fprintf(stderr,"DRAW %u %zu %d %.4f %.4f %.4f %.5f %.5f %.5f\\n",c.lane,pool.at[c.lane].r.ids.size(),c.depth,c.margin[0],c.margin[1],c.margin[2],c.reach[1],c.reach[2],c.reach[3]);
        const auto plan = wide::select''')
w=w.replace('                    if (!c.suffix && i < c.depth)', '''                    if(tracing && i<c.depth) fprintf(stderr,"KEEP %u %zu %d %d\\n",c.lane,l.r.ids.size(),i,int(match));
                    if (!c.suffix && i < c.depth)''')
Path('wideradar.hpp').write_text(w)
# Measure the exposed X2 time without affecting any quality run. Keep slot arithmetic local in this diagnostic.
sub('                s.q.dispatch(s.k.ar_mix_fast, vm::MixFastKA{cell_args(ar_args(k, s.*buf, M * D), layout), mix(s)}, true, M, 1, 1, 1024, 0, ar_system);','''                if(tail_cut && buf==&Rank::part) s.q.dispatch(s.k.write_mix_fast,mix(s),true,M,1,1,1024);
                else s.q.dispatch(s.k.ar_mix_fast, vm::MixFastKA{cell_args(ar_args(k, s.*buf, M * D), layout), mix(s)}, true, M, 1, 1, 1024, 0, ar_system);''')
# Label selected critical stages and actual concurrent packets when collecting s_memrealtime.
sub('            s.q.dispatch(s.sp[v],a,!(up&&g.rows!=4096),end);','''            s.q.dispatch(s.sp[v],a,!(up&&g.rows!=4096),end);
            if(s.q.tag){
                std::string desc=std::to_string(g.rows)+"x"+std::to_string(g.cols)+(a.router_wgs?"r":"");
                s.q.labels.back()+="_"+desc;
            }''')
sub('            if(splits>1)s.q.dispatch(s.red[v],a,true,endr,m);','''            if(splits>1)s.q.dispatch(s.red[v],a,true,endr,m);
            if(s.q.tag)s.q.labels.back()+="_"+std::to_string(g.rows)+"x"+std::to_string(g.cols);''')
sub('                s.q.dispatch(s.sp[v],t.a,true,seg.wg_end);','''                s.q.dispatch(s.sp[v],t.a,true,seg.wg_end);
                if(s.q.tag)s.q.labels.back()+="_vocab";''')
sub('                if(split>1)s.q.dispatch(s.red[v],t.a,true,seg.y_q_cols,rows);','''                if(split>1)s.q.dispatch(s.red[v],t.a,true,seg.y_q_cols,rows);
                if(s.q.tag)s.q.labels.back()+="_vocab";''')
sub('                    if(!full&&d==2)continue;', '                    if(d==3)continue;')
sub('force_width=d==2;price=d==4?2:0;confidence=d==4?.72:0;', 'force_width=d==2;price=2;confidence=d==4?.8:0;maxrows=30;coeff=.65;')
sub('for(variant=0;variant<=1;++variant){','for(variant=0;variant<=0;++variant){')
i=s.index('                for(int n:{10,8})for(int kind=0;kind<33;kind++){')
j=s.index('                    pm=kind==1||',i)
s=s[:i]+'''                variant=0;
                for(int n:{10,8})for(int kind:{0,1,2,3,4,7,5,6,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26}){
                    if(n==8&&!(kind==0||kind==2||kind==4||kind==8||kind==9||kind==13||kind==16||kind==18||kind==25))continue;
                    e.flush();dwindow=128;peer=0;headmode=3;coeff=.65;
                    force_width=kind<=7;
                    duowidth=kind==5||kind==6||kind==10||kind==14?23:99;
                    int depth=kind<=1?0:kind==2||kind==3||kind==11||kind==23?1:kind>=21&&kind<=22?3:2;
                    price=kind<=11||kind>=24?2:kind==15||kind==16?6:5;
                    confidence=n==8||kind==11||kind==12||kind==16||kind==23||kind==26?0:kind==17?.65:kind==19?.95:.8;
                    maxrows=kind==20?20:kind==18||kind==24?24:30;
                    if(kind==9||kind==13||kind==17)coeff=1.35;
                    if(kind==15||kind==19)coeff=.25;
                    tracing=kind==2||kind==4;
''' + s[j:]
sub('pm=kind==1||kind==3||kind==7||kind==27||kind==29;', 'pm=kind==1||kind==3||kind==7;')
sub('for(auto& q:group)q.max_new=64;', 'for(auto& q:group)q.max_new=kind==25||kind==26?256:64;')
sub('force_width=pm=measure_round=false;', 'tracing=force_width=pm=measure_round=false;')
sub('duowidth=99;spmode=15;peer=0;dwindow=128;confidence=price=0;nano_suffix=false;', 'duowidth=99;spmode=15;peer=0;dwindow=128;confidence=.8;price=2;maxrows=30;coeff=.65;nano_suffix=false;')
# Controlled fixed row probes after meaningful generation. Reuse 3 consecutive 32-token tilings from raw oracle.
a=s.index('                std::vector<std::vector<int>> oracle(10);')
b=s.index('#if defined(M5N_TAGS) && defined(M5N_ONCE)',a)
block=s[a:b];block=block[:block.index('                };',block.index('if(profile)print_profile'))+19]
block=block.replace('e.index_mode=flag==4?Engine::coarse:flag==5?Engine::cross:flag==6?Engine::stacked:Engine::exact;', 'e.index_mode=Engine::stacked;')
block=block.replace('e.abl=flag;','e.abl=flag;tail_cut=flag==22;')
block=block.replace('                    for(int j=0;j<steps;++j){','''                    for(auto& rank:e.r)rank.q.totals.clear();
                    for(int j=0;j<steps;++j){''')
block+='''
                for(int m:{10,20,30}){
                    arm("wall",m,m==10?96:32,false,0);
                    arm("clock",m,10,false,7);
                }
                for(int m:{20,30}){
                    arm("before",m,32,false,0);
                    arm("x2off",m,32,false,22);
                    arm("after",m,32,false,0);
                }
                e.abl=0;tail_cut=0;
'''
sub('                test=prose;\n                shorter(8192', '                test=prose;\n'+block+'\n                shorter(8192')
# X2 is skipped only in the bypassed activation timing arm, never keep/index its predictions.
Path('radar.cpp').write_text(s)
