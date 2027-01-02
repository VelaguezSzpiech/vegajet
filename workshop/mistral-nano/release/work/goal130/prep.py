from pathlib import Path
import os
b=Path(os.environ['B'])
s=(b/'finalab.cpp').read_text()
h=(b/'bank/tools/m5n/m5n_wide_sched.hpp').read_text()
s=s.replace('static constexpr unsigned dwindow = 128;', '''static unsigned dwindow = 128;
static double goal_conf=.80;
static bool capture_routes=false;''')
s=s.replace('s.q.alloc(C * 40)', 's.q.alloc(C * 40 + 40*320*4)')
i=s.index('s1.router = mk::RouterArgs')
j=s.index('s1.quant',i)
s=s[:i]+'''auto ids = s.ids;
            if(capture_routes && lane_step && !draft && &s==&r[0]){
                auto idx=&b-s.blocks.data();
                if(idx<0 || idx>=40 || M>30)die("capture bounds");
                ids+=320*idx;
            }
            '''+s[i:j].replace('s.ids','ids')+s[j:]
s=s.replace('ms = ms_since(t) + owed;', '''ms = ms_since(t) + owed;
            if(capture_routes){
                int32_t ids[40][320];
                e.sys.from_device(ids,e.r[0].ids,sizeof(ids));
                fprintf(stderr,"EXPERT %zu",rows.size());
                for(size_t k=0;k<e.r[0].blocks.size();k++)if(e.r[0].blocks[k].ffn=='E'){
                    std::set<int> seen;
                    for(size_t j=0;j<rows.size()*10;j++){
                        if(unsigned(ids[k][j])>=vm::kExpertCount)die("capture id");
                        seen.insert(ids[k][j]);
                    }
                    fprintf(stderr," %zu",seen.size());
                }
                fprintf(stderr,"\\n");
            }''',1)
h=h.replace('? 0.80 : 0','? goal_conf : 0').replace('pool.finish(l);','''fprintf(stderr,"LANE %llu %u %zu %u %d\\n",(unsigned long long)counts.rounds,c.lane,l.r.ids.size(),unsigned(cm.keep),k);
                pool.finish(l);''').replace('st.tokens += made;', '''fprintf(stderr,"STEP %llu %zu %zu %zu %.6f %.6f %.6f\\n",(unsigned long long)counts.rounds,group.size(),rows.size(),made,ms,overhead,std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count());
            st.tokens += made;''')
Path('wide.hpp').write_text(h)
s=s.replace('"tools/m5n/m5n_wide_sched.hpp"','"wide.hpp"')
i=s.index('auto small=teacher(1,"w4_10")')
j=s.index('unsigned trial_no=',i)
s=s[:i]+s[j:]
i=s.index('// Raw target replay for 256')
j=s.index('std::vector<std::vector<int>> oracle',i)
s=s[:i]+'''auto run=[&](unsigned w,double c,int k,bool trace=false){
                    if((w!=128 && w!=256 && w!=512)||w>e.topk||w>ring||w%128)die("window");
                    dwindow=w;goal_conf=c;capture_routes=trace;
                    fprintf(stderr,"ARMGO %u %.3f %d %d\\n",w,c,k,int(trace));
                    play(10,256,k,true);
                    if(e.heat.paused_ms())die("thermal pause");
                    capture_routes=false;
                };
                run(128,.80,2);
                run(256,.80,2);
                run(512,.80,2);
                for(double c:{.70,.90})for(unsigned w:{512,256,128})run(w,c,2);
                run(128,.80,1);
                run(512,.80,2);
                run(256,.80,2);
                run(128,.80,2);
                run(128,.80,2,true);
                '''+s[j:]
s=s.replace('for(int c:{0,1}){\n                    e.flush();enable_rows=c;','for(int c:{1}){\n                    e.flush();enable_rows=c;')
Path('probe.cpp').write_text(s)
for line,code in [
('s.q.dispatch(s.sp[v], a, !(up && g.rows != 4096), end);','if(!(up && g.rows != 4096))label_set("tile");'),
('if (splits > 1) s.q.dispatch(s.red[v], a, true, endr, m);','if(splits>1)label_set("reduce");'),
('s.q.dispatch(s.sp[v], t.a, true, seg.wg_end);','if(s.q.tag)s.q.labels.back()="vocab_"+std::to_string(w.rows);'),
('if (split > 1) s.q.dispatch(s.red[v], t.a, true, seg.y_q_cols, rows);','if(s.q.tag)s.q.labels.back()="vred_"+std::to_string(w.rows);')]:
 assert s.count(line)==1
 s=s.replace(line,line+' '+code)
Path('probe.cpp').write_text(s)
