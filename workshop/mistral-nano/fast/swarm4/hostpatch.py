from pathlib import Path
p=Path('vj_m5n_engine.cpp')
s=p.read_text()
def repl(a,b,n=1):
 global s
 assert s.count(a)==n,(a,s.count(a))
 s=s.replace(a,b)
repl('#include "tools/m5n/m5n_arena.hpp"', '''#include "tools/m5n/m5n_arena.hpp"
#ifdef M5N_SWARM4
#include "tools/m5n/m5n_swarm_dispatch.hpp"
#endif''')
repl('#if defined(M5N_INT8_ROWS) && defined(M5N_FAST_BENCH)', '#if defined(M5N_INT8_ROWS) && (defined(M5N_FAST_BENCH) || defined(M5N_SWARM4_BENCH))',3)
for text in ['    vjhsa::Kernel control_mix','        s.control_mix = K(', '    unsigned tail_permille = 0;']:
 repl('#ifdef M5N_FAST_BENCH\n'+text,'#if defined(M5N_FAST_BENCH) || defined(M5N_SWARM4_BENCH)\n'+text)
repl('    vjhsa::Kernel route12,', '''#ifdef M5N_SWARM4
    vjhsa::Kernel swarm_strip;
#ifdef M5N_SWARM4_BENCH
    vjhsa::Kernel golden_mix, golden_down[2];
#endif
#endif
    vjhsa::Kernel route12,''')
repl('    unsigned low_options=3523;', '''#ifdef M5N_SWARM4
    // A profile lasts for the whole request. In particular a draft rejection
    // may change M but must not change the quantizer or the expert policy.
    unsigned low_options=256;
    bool swarm_upgrade=true;
    vm::swarm::Policy swarm_policy=vm::swarm::short_draft;
    bool golden_transport() const {
#ifdef M5N_SWARM4_BENCH
        return use_int8 && !tail_permille;
#elif defined(M5N_INT8_ROWS) && !defined(M5N_TURBO_MAX)
        return true;
#else
        return false;
#endif
    }
#else
    unsigned low_options=3523;
#endif''')
repl('        return kCompact && lanes>1 && vm::row8::use_rows', '''#ifdef M5N_SWARM4
        if(golden_transport()) return kCompact && lanes>1 && M>=9 && M<=vm::kLaneMaxRows
                                      && fast_m() && cells && half && merged();
#endif
        return kCompact && lanes>1 && vm::row8::use_rows''')
repl('        s.collapse_ep=K("collapse_ep","collapse_ep");','''        s.collapse_ep=K("collapse_ep","collapse_ep");
#ifdef M5N_SWARM4
        s.swarm_strip=K("swarm_strip","swarm_strip8");
#ifdef M5N_SWARM4_BENCH
        s.golden_mix=K("golden_mix","vj_m5n_row_mix_i8");
        for (int i=0;i<2;++i)
            s.golden_down[i]=K(i?"golden_down8":"golden_down4","vj_m5n_compact_down");
#endif
#endif''')
repl('        auto* block_ids=reinterpret_cast<uint32_t*>(s.score+M*131072);','''#ifdef M5N_SWARM4
        // Golden code objects place their 2048 block IDs at this offset.
        auto* block_ids=reinterpret_cast<uint32_t*>(s.score+M*32768);
#else
        auto* block_ids=reinterpret_cast<uint32_t*>(s.score+M*131072);
#endif''')
repl('#if defined(M5N_FAST_ARENA) && M5N_SCORE_COARSE==2','#if (defined(M5N_FAST_ARENA) || defined(M5N_SWARM4)) && M5N_SCORE_COARSE==2',2)
repl('        bool regroup=(low_options&1) && packable && !packed && M>=4 && M<=12;', '''#ifdef M5N_SWARM4
        bool regroup=swarm_upgrade && packable && !packed && vm::swarm::long_score(M,span.runs);
        for(unsigned i=0;regroup && i<span.runs;++i)
            regroup=(span.run[i]>>8)*span.runs==M;
#else
        bool regroup=(low_options&1) && packable && !packed && M>=4 && M<=12;
#endif''')
repl('            if (regroup) {\n                const vm::IdxScoreLanesKA short_query', '''            if (regroup) {
                const vm::IdxScoreLanesKA short_query''')
repl('            if ((low_options & 1) && lane_step && splits==8 && m>=2 && m<=12 && a.nseg) {','''#ifdef M5N_SWARM4
            if (swarm_upgrade && lane_step && splits==8 && a.nseg && (m==10 || m==30)) {
                unsigned n=0;
                bool eligible=true;
                for (unsigned j=0;j<a.nseg;++j) {
                    const auto& seg=a.seg[j];
                    eligible &= seg.cols==3072 && !seg.xd && seg.rows && !(seg.rows%64);
                    n+=seg.rows;
                }
                const bool gdp=a.gate_wgs && !a.router_wgs && !(a.gdp.nh%2) && vm::swarm::gdp_strip(m,n);
                const bool route=a.router_wgs && !a.gate_wgs && a.router.rows==512 && vm::swarm::router_strip(m,n);
                if (eligible && (gdp || route)) {
                    a.gate_wgs/=2;
                    a.router_wgs/=2;
                    unsigned tiles=a.gate_wgs+a.router_wgs;
                    for (unsigned j=0;j<a.nseg;++j) a.seg[j].wg_end=(tiles+=a.seg[j].rows/64);
                    s.q.dispatch(s.swarm_strip,a,true,tiles,m/10,1,512,20480);
                    return;
                }
            }
#endif
            if ((low_options & 1) && lane_step && splits==8 && m>=2 && m<=12 && a.nseg) {''')
repl('            if ((low_options & 1) && lane_step && m>=2 && m<=12 && up && splits==8 &&','''#ifdef M5N_SWARM4
            if (swarm_upgrade && lane_step && up && splits==8 && a.nseg==1 && vm::swarm::fuse_activation(m,g.rows)) {
#else
            if ((low_options & 1) && lane_step && m>=2 && m<=12 && up && splits==8 &&''')
repl('                // Keep original y_q_cols and y_xd', '''#endif
                // Keep original y_q_cols and y_xd''')
repl('                const auto& row_kernel = use_int8 ? s.row_mix : s.control_mix;','''#ifdef M5N_SWARM4_BENCH
                const auto& row_kernel = golden_transport() ? s.golden_mix : use_int8 ? s.row_mix : s.control_mix;
#else
                const auto& row_kernel = use_int8 ? s.row_mix : s.control_mix;
#endif''')
repl('            const auto& fused = use_int8 ? s.row_down[M > 17] : s.control_down[M > 17];','''#ifdef M5N_SWARM4_BENCH
            const auto& fused = golden_transport() ? s.golden_down[M > 17] :
                                 use_int8 ? s.row_down[M > 17] : s.control_down[M > 17];
#else
            const auto& fused = use_int8 ? s.row_down[M > 17] : s.control_down[M > 17];
#endif''')
repl('            const unsigned scratch = low ?', '''            const unsigned scratch =
#ifdef M5N_SWARM4
                golden_transport() ? 0u :
#endif
                low ?''')
repl('                ,e.fast_policy\n#endif','''                ,e.fast_policy
#elif defined(M5N_SWARM4)
                ,e.swarm_policy
#endif''')
def common(snapshot,needle):
 global s
 start=s.index('void serve_lanes(');idx=s.index(needle,start)
 assert s[idx-len(snapshot):idx]==snapshot,(needle,s[idx-55:idx])
 s=s[:idx-len(snapshot)]+snapshot.replace('#ifdef M5N_FAST_BENCH','#if defined(M5N_FAST_BENCH) || defined(M5N_SWARM4_BENCH)')+s[idx:]
for needle in ['        Clock::time_point decode_start', '            if(!in && first>=0)', '            verify_ms+=ms-owed;', '            launch_ms+=ms-owed;', '            append_ms+=owed;', '#ifdef M5N_CONCISE\n        if(!in)std::fprintf(stderr,"ANSWER']:
 common('#ifdef M5N_FAST_BENCH\n',needle)
repl('#if defined(M5N_FAST_BENCH) && defined(M5N_CONCISE)','#if (defined(M5N_FAST_BENCH) || defined(M5N_SWARM4_BENCH)) && defined(M5N_CONCISE)')
for term in ['                if(e.save_shapes)e.verify_slots.', '                if(e.check_raw)e.first_split(i,0', '            if(e.save_shapes)e.verify_shapes.', '                    if(e.check_raw)e.first_split(i,row.', '        if(e.save_raw)e.raw_tokens.at', '        if(e.check_raw)e.paired_tokens.at']:
 idx=s.index(term); end=s.index('\n',idx)
 s=s[:idx]+'#ifdef M5N_FAST_BENCH\n'+s[idx:end]+'\n#endif'+s[end:]
repl('            if (mode == "teacher") {','''            if (mode == "teacher"
#ifdef M5N_SWARM4_BENCH
                || mode=="swarm4"
#endif
            ) {''')
repl('                for (unsigned w = 1; w <= 3; ++w)\n                    teacher(w, "teacher" + std::to_string(w * 10));','''#ifdef M5N_SWARM4_BENCH
                if(mode=="swarm4") {
#include "tools/m5n/m5n_swarm_bench.inc"
                    return 0;
                }
#endif
                for (unsigned w = 1; w <= 3; ++w)
                    teacher(w, "teacher" + std::to_string(w * 10));''')
p.write_text(s)
