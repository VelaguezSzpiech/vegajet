from pathlib import Path
p=Path("tools/m5n/m5n_lane_sched.hpp")
s=p.read_text().replace('struct LaneResult {','''#ifdef M5N_FAST_ARENA
inline constexpr int kLaneDraftLimit=5;
#else
inline constexpr int kLaneDraftLimit=kMtpDepth;
#endif
struct LaneResult {''').replace('std::array<uint32_t, kMtpDepth + 1> k_hist','std::array<uint32_t, kLaneDraftLimit + 1> k_hist').replace('std::array<uint32_t, kMtpDepth> tried','std::array<uint32_t, kLaneDraftLimit> tried')
p.write_text(s)
p=Path("tools/m5n/m5n_wide_sched.hpp")
s=p.read_text().replace('#include "m5n_lane_sched.hpp"','#include "m5n_lane_sched.hpp"\n#ifdef M5N_FAST_ARENA\n#include "m5n_fast_policy.hpp"\n#endif')
s=s.replace('kMtpDepth + 1> in','kLaneDraftLimit + 1> in').replace('kMtpDepth + 1> reach','kLaneDraftLimit + 1> reach')
s=s.replace('// Exact prefix-constrained','''#ifdef M5N_FAST_ARENA
#include "m5n_fast_planner.inc"
#endif
// Exact prefix-constrained''')
s=s.replace('uint32_t probe_every = 32) {','''uint32_t probe_every = 32
#ifdef M5N_FAST_ARENA
                         , FastPolicy policy = {}
#endif
                         ) {''')
s=s.replace('    size_t peak_active=0;','''    size_t peak_active=0;
#ifdef M5N_FAST_ARENA
    static_assert(kLaneDraftLimit+1==FastPolicy::fed);
    wide::Planner planner;
    std::array<wide::Curve,4> warm{};
    std::vector<ChatSuffix> suffixes(lanes);
    if((policy.suffix || policy.adaptive) && lanes>4)throw std::invalid_argument("Nano Fast width");
    for(size_t n=1;n<=4;++n)planner.configure(warm[n-1],n);
#endif''')
s=s.replace('        double draft_ms = 0;\n#ifdef M5N_SUFFIX','''        double draft_ms = 0;
#ifdef M5N_FAST_ARENA
        const bool adaptive=policy.adaptive;
        auto& current=adaptive?warm.at(active.size()-1):curve;
        if(adaptive)planner.balance(active,pool.at,policy.fair);
        if(policy.suffix && !skip)for(auto& c:active){
            const auto& lane=pool.at[c.lane];
            suffixes[c.lane].propose(c,lane,reqs[lane.req],policy.match,[&](int t){return pool.is_eos(t);});
        }
#else
        auto& current=curve;
        constexpr bool adaptive=false;
#endif
#ifdef M5N_SUFFIX''')
s=s.replace('(d && c.reach[d] <= (confidence > 0 ?', '(d && !adaptive && c.reach[d] <= (confidence > 0 ?')
s=s.replace('''                if (go.empty() ||
                    (d && confidence == 0 && !gate.worth_drafting(d, reach, 2 * kLaneMaxRows - active.size())))
                    break;''','''                if (go.empty()) break;
#ifdef M5N_FAST_ARENA
                if (adaptive && d && !planner.extend(active,current,draft_ms,go,d))break;
#endif
                if (!adaptive && d && confidence == 0 && !gate.worth_drafting(d,reach,2*kLaneMaxRows-active.size()))break;''')
s=s.replace('                gate.drafted(go.size(), ms);','''                gate.drafted(go.size(), ms);
#ifdef M5N_FAST_ARENA
                if(adaptive && ms>0 && ms<5){
                    auto& estimate=planner.launch[go.size()];
                    estimate+=.08*(ms-estimate);
                }
#endif''')
s=s.replace('                    c.reach[d+1] = c.reach[d] * gate.odds.p(d, c.margin[d]);','''                    double odds=gate.odds.p(d,c.margin[d]);
#ifdef M5N_FAST_ARENA
                    if(adaptive)odds=planner.odds.p(d,c.margin[d]);
#endif
                    c.reach[d+1]=c.reach[d]*odds;''')
s=s.replace('        const auto plan = wide::select(active, curve, draft_ms, probe);','''        const auto plan =
#ifdef M5N_FAST_ARENA
            adaptive ? wide::allocate(active,current,draft_ms+planner.extra,planner.weight) :
#endif
            wide::select(active,curve,draft_ms,probe);''')
s=s.replace('            curve.observe(rows.size(), ms);','            current.observe(rows.size(), ms);')
s=s.replace('                    if (!c.suffix && i < c.depth) gate.odds.learn(i, c.margin[i], match);','''                    if (!c.suffix && i < c.depth) {
                        gate.odds.learn(i,c.margin[i],match);
#ifdef M5N_FAST_ARENA
                        if(adaptive)planner.odds.learn(i,c.margin[i],match);
#endif
                    }''')
p.write_text(s)
p=Path("tools/m5n/vj_m5n_engine.cpp")
s=p.read_text().replace('    bool reading_prompt=false;','''#ifdef M5N_FAST_ARENA
    vm::FastPolicy fast_policy{};
#endif
    bool reading_prompt=false;''')
s=s.replace('vm::run_lanes_wide(be,todo,uint32_t(lanes),eos,e.topk,max_k,gate,result,&ws)','''vm::run_lanes_wide(be,todo,uint32_t(lanes),eos,e.topk,max_k,gate,result,&ws,32
#ifdef M5N_FAST_ARENA
                ,e.fast_policy
#endif
                )''')
p.write_text(s)
p=Path('tools/m5n/m5n_fast_bench.inc')
s=p.read_text().replace('e.bench_flags>31)', 'e.bench_flags>255)').replace('            std::fprintf(stderr,"FAST_VARIANT', '''            e.fast_policy={bool(e.bench_flags&32),bool(e.bench_flags&64),bool(e.bench_flags&128)};
            std::fprintf(stderr,"FAST_VARIANT''')
p.write_text(s)
