from pathlib import Path
p=Path('tools/m5n/m5n_fast_bench.inc')
s=p.read_text()
def mod(f,t):
 global s
 assert s.count(f)==1,repr(f)
 s=s.replace(f,t)
mod('    auto restore=[&]{','''#ifdef M5N_CONCISE
    float strength=0;
    unsigned protected_lanes=0;
#endif
    auto restore=[&]{
#ifdef M5N_CONCISE
        e.thoughts.reset();
#endif''')
mod('    while(plan>>op){','''    while(plan>>op){
#ifdef M5N_CONCISE
        if(op=="concise") {
            if(!(plan>>strength>>protected_lanes) || !(strength>=0 && strength<=1) || protected_lanes>=16)
                die("invalid concise benchmark request");
            e.drop_recorded();
            e.flush();
            std::fprintf(stderr,"CONCISE %.5f %u\\n",strength,protected_lanes);
            continue;
        }
#endif''')
mod('op=="decode" || op=="recall" || op=="reverse"', 'op=="decode" || op=="answer" || op=="recall" || op=="reverse"')
mod('            while(e.heat.vrmem()>118){','            const int cold=op=="answer"?116:118;\n            while(e.heat.vrmem()>cold){')
mod('                q.max_new=int(n);','''                q.max_new=int(n);
#ifdef M5N_CONCISE
                q.concise=(protected_lanes>>i)&1u ? 0.f : strength;
#endif''')
mod('            e.seen_split={};\n            if(op=="reverse")','''#ifdef M5N_CONCISE
            key+=":"+std::to_string(strength)+":"+std::to_string(protected_lanes);
#endif
            e.seen_split={};
            if(op=="reverse")''')
mod('                    const int first=e.prefill_lane(lane,original[i].ids,32);','''#ifdef M5N_CONCISE
                    e.thoughts.start(lane,original[i].ids.size(),original[i].concise);
#endif
                    const int first=e.prefill_lane(lane,original[i].ids,32);''')
mod('            e.record_state(physical(i),false);','''            e.record_state(physical(i),false);
#ifdef M5N_CONCISE
            if (name=="lowrank") e.thoughts.start(physical(i),stop,strength);
#endif''')
mod('            auto out=e.step_rows(rows,tokens,{});','''#ifdef M5N_CONCISE
            if (name=="lowrank") {
                // Both arms consume an identical held-thought segment.
                // Fixed-width timings stay separate from organic TTA.
                for (unsigned j=0;j<m;++j) {
                    if (!k && (!j || rows[j-1].lane!=rows[j].lane)) tokens[j]=34;
                    else if (tokens[j]==2 || tokens[j]==35) tokens[j]=100;
                }
            }
#endif
            auto out=e.step_rows(rows,tokens,{});''')
p.write_text(s)
p=Path("tools/m5n/vj_m5n_engine.cpp")
s=p.read_text()
mod('        Clock::time_point decode_start{};', '''        Clock::time_point decode_start{};
#ifdef M5N_CONCISE
        Clock::time_point cohort_start=Clock::now();
        std::array<double,10> visible_ms{};
        std::array<bool,10> thought_open{};
        void observe(size_t i,int token) {
            if (visible_ms.at(i)>0) return;
            if (token==34 || token==35) thought_open[i]=(token==34);
            else if (!thought_open[i] && token!=2) visible_ms[i]=ms_since(cohort_start);
        }
#endif''')
mod('                decode_start=Clock::now();','''                decode_start=Clock::now();
#ifdef M5N_CONCISE
                observe(i,first);
#endif''')
mod('            if(e.check_raw) {\n                bool live=true;', '''            if(!in && (e.check_raw || e.save_raw)) {
                bool live=true;''')
mod('                    e.first_split(i,row.pos-reqs[i].ids.size()+1,unsigned(t),unsigned(rows.size()),out[t]);','''#ifdef M5N_CONCISE
                    observe(i,out[t]);
#endif
                    if(e.check_raw)e.first_split(i,row.pos-reqs[i].ids.size()+1,unsigned(t),unsigned(rows.size()),out[t]);''')
mod('        if(e.save_raw)e.raw_tokens.at(i)=q.ids;', '''#ifdef M5N_CONCISE
        if(!in)std::fprintf(stderr,"ANSWER %zu %.6f %.6f\\n",i,be.visible_ms.at(i),since(be.cohort_start));
#endif
        if(e.save_raw)e.raw_tokens.at(i)=q.ids;''')
mod('        if (e.retain) e.touch_resting(q.lane);','''#ifdef M5N_CONCISE
        e.thoughts.start(q.lane,0,0);
#endif
        if (e.retain) e.touch_resting(q.lane);''')
p.write_text(s)
