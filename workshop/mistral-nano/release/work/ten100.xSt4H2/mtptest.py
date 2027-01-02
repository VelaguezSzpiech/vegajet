# Experiment in the private tree, separate from the deployment entry point.
exec(open('third.py').read())
sub('static int thin_mode=0, qm=1, ex_mode=1;', '''static int thin_mode=0, qm=1, ex_mode=1;
static int mtpv=0, trace_pass=0;''')
sub('struct Req {', '''struct DraftTrial {
    int depth;
    std::vector<vm::LaneRow> rows;
    std::vector<int> tokens;
    std::vector<vm::LaneDraft> out;
};
static std::vector<DraftTrial> dtrace;
static size_t traceat;
struct Req {''')
m=(src/'m5n_spec_engine.inc').read_text()
m=m.replace('            gemv(s, true, s.mtp_in, {{s.eh_proj, s.mtp_x, D}});\n            const Write spread', '''            if((mtpv&1) && M>=8 && s.mtp_inq) {
                s.q.dispatch(s.k.quant,mk::QuantArgs{s.mtp_in,s.mtp_inq,s.mtp_ins,2*D,0,0},true,2*D/64,M,1,64);
                FastSet t(M,2);
                t.add(s.eh_proj,s.mtp_inq,s.mtp_ins,s.mtp_x,D).wg_end=D/8;
                s.q.dispatch(s.direct[M],t.a,true,D/8,1,1,512);
            } else gemv(s, true, s.mtp_in, {{s.eh_proj, s.mtp_x, D}});
            const Write spread''')
i=m.index('        uint32_t base = 0;',m.index('std::vector<Draft> draft_lanes'))
m=m[:i]+'''        if((mtpv&2)&&n>=8) {
            for(auto& s:r){
                auto norm=mix_args(s,nullptr,nullptr,nullptr,{read_of(Gates{{1.0f,0.0f,0.0f}},s.shared_norm,s.h)});
                norm.read[0].q=s.hq;
                s.q.dispatch(s.k.write_mix_fast,norm,true,n,1,1,1024);
                const auto& w=screen_head(s);
                FastSet t(n,2);
                t.add(w,s.hq,nullptr,s.logits,w.rows).wg_end=w.rows/8;
                s.q.dispatch(s.direct[n],t.a,true,w.rows/8,1,1,512);
                vm::ArgmaxKA a{s.logits,s.top,s.result,w.rows,s.short_base};
                s.q.dispatch(s.k.argmax_part,a,true,vm::argmax_parts(w.rows),n);
                s.q.dispatch(s.k.argmax_final,a,true,n,1,1,64);
            }
            flush();
            std::vector<float> margin(n);
            auto ids=read_argmax(n,margin.data());
            std::vector<Draft> out;
            for(unsigned t=0;t<n;t++)out.push_back({int(draft_map.at(ids[t])),margin[t]});
            return out;
        }
'''+m[i:]
assert m.count('if((mtpv&1)')==1
Path('spec_trial.inc').write_text(m)
sub('#include "tools/m5n/m5n_spec_engine.inc"','#include "spec_trial.inc"')
sub('            std::vector<Engine::HiddenRow> before;\n            for (size_t t', '''            if(trace_pass==2){
                const auto& v=dtrace.at(traceat++);
                if(depth!=v.depth||toks!=v.tokens||rows!=v.rows)die("draft replay input mismatch");
                ms=0;
                return v.out;
            }
            std::vector<Engine::HiddenRow> before;
            for (size_t t''')
sub('            return out;\n        }\n        void commit(const std::vector<vm::LaneCommit>& done) {','''            if(trace_pass==1)dtrace.push_back({depth,rows,toks,out});
            return out;
        }
        void commit(const std::vector<vm::LaneCommit>& done) {
            if(trace_pass==2){owed=0;return;}''')
h=Path('wide.hpp').read_text().replace('(d && !gate.worth_drafting','(d && !::force_width && !gate.worth_drafting').replace('(d && c.reach[d] <= gate.row_cost())','(d && !::force_width && c.reach[d] <= gate.row_cost())')
Path('wide4.hpp').write_text(h)
sub('#include "wide.hpp"','#include "wide4.hpp"')
i=s.index('                auto teacher=[&]')
j=s.index('                std::ifstream recall',i)
s=s[:i]+'''                qm=1;ex_mode=1;thin_mode=0;
                for(int n:{10})for(int kind=0;kind<26;kind++){
                    e.flush();
                    ex_mode=(kind<21);
                    mtpv=kind>=6&&kind<18?1+(kind-6)/4:kind==18||kind==21?3:kind==19||kind==22?1:0;
                    trace_pass=(kind==1||kind==3)?1:kind==2||kind==4?2:0;
                    if(trace_pass==1)dtrace.clear();
                    traceat=0;
                    force_width=trace_pass||(kind>=6&&kind<=17&&(kind-6)%4<2);
                    int depth=!kind||kind==25?0:(kind==3||kind==4||kind==5||(kind>=6&&kind<=17&&(kind-6)%2))?2:1;
                    pm=kind==23;measure_round=true;
                    for(auto& r:e.r)r.q.set_profile(pm);
                    fprintf(stderr,"CASE %d %d\\nMETA thin %d qm %d forced %d k %d\\n",n,kind,mtpv,ex_mode,force_width,depth);
                    std::deque<Req> group(test.begin(),test.begin()+n);
                    for(auto& q:group)q.max_new=64;
                    serve_lanes(e,group,lanes,eos_list,32,depth,false,false,stderr);
                    e.flush();
                    if(trace_pass==2&&traceat!=dtrace.size())die("draft replay width");
                    for(auto& r:e.r)r.q.set_profile(false);
                    force_width=pm=measure_round=false;
                }
                mtpv=0;thin_mode=0;ex_mode=1;qm=1;
'''+s[j:]
Path('trial.cpp').write_text(s)
