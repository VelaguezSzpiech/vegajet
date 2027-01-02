from pathlib import Path
src=Path('../../src/tools/m5n')
s=(src/'vj_m5n_engine.cpp').read_text()
h=(src/'m5n_wide_sched.hpp').read_text().replace('    constexpr size_t m = kLaneMaxRows;', '''    constexpr size_t m = kLaneMaxRows;
    if(::force_width){
        Plan p; p.tokens=0;
        for(auto& c:active){p.runs[c.lane]=1+c.depth;p.rows+=1+c.depth;p.tokens+=1+c.depth;}
        return p;
    }''')
Path('wide.hpp').write_text(h)
s=s.replace('#include "tools/m5n/m5n_wide_sched.hpp"','''static bool force_width=false, measure_round=false, pm=false;
#include "wide.hpp"''')
s=s.replace('        std::vector<int> step(const std::vector<vm::LaneRow>& rows,', '''        void path(char phase,size_t rows,double ms){
            if(!measure_round)return;
            fprintf(stderr,"PART %c %zu %.7f",phase,rows,ms);
            for(auto& s:e.r){
                auto& q=s.q;
                if(pm && q.dev==0){
                    fprintf(stderr," idle=%.5f",q.idle_us);
                    for(auto& [key,v]:q.path)fprintf(stderr," %s=%.5f",key.c_str(),v.second);
                }
                q.path.clear();q.idle_us=0;q.span_us=0;
            }
            fprintf(stderr,"\\n");
        }
        std::vector<int> step(const std::vector<vm::LaneRow>& rows,''')
s=s.replace('auto out = e.step_rows(rows, toks, next);','auto out = e.step_rows(rows, toks, next);\n            path(\'V\',rows.size(),ms_since(t));')
s=s.replace('const auto got = e.draft_lanes(rows, toks, before);','const auto got = e.draft_lanes(rows, toks, before);\n            path(\'D\',rows.size(),ms_since(t0));')
s=s.replace('owed = ms_since(t0);','owed = ms_since(t0);path(\'C\',rows.size(),owed);')
i=s.index('                for(int d:{0,1}){',s.index('if(mode=="final")'))
j=s.index('                mode="pi";',i)
s=s[:i]+'''                for(auto& r:e.r)fprintf(stderr,"KA %u %d\\n",r.q.dev,r.q.vram_kernarg);
                for(int n:{8,10})for(int kind:{0,1,2,3}){
                    e.flush();
                    force_width=kind>=2;pm=kind==3;measure_round=true;
                    for(auto& r:e.r)r.q.set_profile(pm);
                    fprintf(stderr,"CASE %d %d\\n",n,kind);
                    std::deque<Req> group(test.begin(),test.begin()+n);
                    for(auto& q:group)q.max_new=64;
                    serve_lanes(e,group,lanes,eos_list,32,kind?1:0,false,false,stderr);
                    e.flush();
                    for(auto& r:e.r)r.q.set_profile(false);
                    force_width=pm=measure_round=false;
                }
'''+s[j:]
Path('facts.cpp').write_text(s)
