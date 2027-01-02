from pathlib import Path
p=Path('m5n_heat.hpp')
p.write_text(p.read_text().replace('#ifdef M5N_FAST_ARENA','#if defined(M5N_FAST_ARENA) || defined(M5N_SWARM4)'))
p=Path('m5n_lane_sched.hpp')
p.write_text(p.read_text().replace('#ifdef M5N_FAST_ARENA','#if defined(M5N_FAST_ARENA) || defined(M5N_SWARM4)',1))
p=Path('m5n_wide_sched.hpp')
s=p.read_text().replace('#include "m5n_lane_sched.hpp"','#include "m5n_lane_sched.hpp"\n#ifdef M5N_SWARM4\n#include "m5n_swarm_dispatch.hpp"\n#endif')
s=s.replace('#ifdef M5N_FAST_ARENA\n#include "m5n_fast_policy', '#if defined(M5N_FAST_ARENA) || defined(M5N_SWARM4)\n#include "m5n_fast_policy')
s=s.replace('#ifdef M5N_FAST_ARENA\ninline constexpr int proposal_limit', '#if defined(M5N_FAST_ARENA) || defined(M5N_SWARM4)\ninline constexpr int proposal_limit')
s=s.replace(', FastPolicy policy = {}\n#endif',', FastPolicy policy = {}\n#elif defined(M5N_SWARM4)\n                         , swarm::Policy swarm_policy = {}\n#endif')
s=s.replace('    LaneStats st;', '''#ifdef M5N_SWARM4
    std::vector<ChatSuffix> suffixes(lanes);
#endif
    LaneStats st;''')
s=s.replace('        constexpr bool adaptive=false;\n#endif','''        constexpr bool adaptive=false;
#ifdef M5N_SWARM4
        // At most five guesses per contiguous run, and the wide planner
        // still admits at most 30 rows in total. The index is private per
        // request even when all ten lanes share a checkpoint.
        if (swarm_policy.suffix && !skip) for(auto& c:active) {
            const auto& lane=pool.at[c.lane];
            suffixes[c.lane].propose(c,lane,reqs[lane.req],9,[&](int t){return pool.is_eos(t);});
        }
#endif
#endif''')
s=s.replace('            for (int d = 0; d < max_k; ++d) {','''            int allowed=max_k;
#ifdef M5N_SWARM4
            if (active.size()>=8) allowed=std::min(max_k,swarm_policy.depth);
#endif
            for (int d = 0; d < allowed; ++d) {''')
s=s.replace('#ifdef M5N_PACKED\n                const double confidence', '#if defined(M5N_SWARM4)\n                const double confidence = active.size() >= 9 ? swarm_policy.confidence : 0;\n#elif defined(M5N_PACKED)\n                const double confidence')
p.write_text(s)
