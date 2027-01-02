from pathlib import Path
src=Path('engine-base.cpp')
s=src.read_text()
def edit(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a))
 s=s.replace(a,b)
edit('#include "ops/kernels/vj_m5n_gdp_abi.hpp"', '''#include "ops/kernels/vj_m5n_gdp_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_gdp_replay_abi.hpp"''')
edit('struct Kernels {','''struct Kernels {
    vjhsa::Kernel gdp_replay;''')
edit('    vm::LaneRows lane_rows{};', '''    vm::LaneRows lane_rows{};
    bool replay = [] { const char* p = std::getenv("M5N_REPLAY"); return p && !std::strcmp(p,"1"); }();
    std::array<bool, vm::kLaneMaxLanes> replay_live{};
    std::array<uint32_t, vm::kLaneMaxLanes> replay_origin{};''')
edit('        k.gdp_gates_v2 = K(','''        if (replay && lanes > 1) k.gdp_replay = K("vj_m5n_gdp_replay","vj_m5n_gdp_replay");
        k.gdp_gates_v2 = K(''')
edit('        const uint32_t s1_wgs = s1.gdp_wgs + s1.ln_wgs + moe + (s1.moe_waves + s1.attn_waves + 3) / 4;', '''        const bool replay_gdp = replay && gdp && lane_step;
        if (replay_gdp) {
            vm::GdpReplayKA ka{};
            ka.g = s1.gdp;
            if (lane_rows.runs > std::size(ka.runs)) die("GDP replay run count");
            for (uint32_t j = 0; j < lane_rows.runs; ++j) {
                const uint32_t run = lane_rows.run[j], i = run & 255, packed = lane_rows.row[i];
                const uint32_t l = packed >> vm::kPositionBits, p = packed & vm::kPositionMask;
                const uint32_t start = replay_live[l] ? replay_origin[l] : p;
                if (p < start || !(run >> 8) || (run >> 8) > vm::kGdpStepMaxM) die("GDP replay history");
                ka.runs[j] = {i, l, p, run >> 8, start};
            }
            s.q.dispatch(s.k.gdp_replay, ka, true, nh, 4, lane_rows.runs);
            s1.gdp_wgs = 0;  // the existing stage still routes MoE alongside GDP
        }
        const uint32_t s1_wgs = s1.gdp_wgs + s1.ln_wgs + moe + (s1.moe_waves + s1.attn_waves + 3) / 4;''')
edit('        if (lane_step && moe && opt.router_split', '''        if (!s1_wgs) { /* replay is the entire stage of a dense GDP layer */ }
        else if (lane_step && moe && opt.router_split''')
edit('s.routed}, !select, s1_wgs + 1);','s.routed}, !select && !replay_gdp, s1_wgs + 1);')
edit('vm::Stage1LanesKA{s1, lane_rows}, !select, s1_wgs);','vm::Stage1LanesKA{s1, lane_rows}, !select && !replay_gdp, s1_wgs);')
edit('            set_lane(rows[0].lane);\n            record_step(rows[0].pos);','''            set_lane(rows[0].lane);
            // Stock scalar GDP expects the exact state at p%8. First
            // materialize to a non-overlapping slot, then copy after a
            // dispatch barrier. Never alter live metadata while recording.
            if (replay_live[lane]) {
                const uint32_t p = rows[0].pos, origin = replay_origin[lane];
                if (p < origin) die("GDP replay before origin");
                for (auto& s : r) for (auto& b : s.blocks) if (b.mixer == 'G') {
                    vm::GdpReplayKA ka{};
                    ka.g = b.gdp;  // set_lane already offset both rings
                    ka.runs[0] = {0, 0, p, 0, origin};
                    s.q.dispatch(s.k.gdp_replay, ka, true, ka.g.nh, 4);
                    const uint32_t bytes = uint32_t(gdp_state(ka.g.nh));
                    const uint64_t src = ka.g.s_ring + ((origin + 6u) & 7u) * bytes;
                    const uint64_t dst = ka.g.s_ring + (p & 7u) * bytes;
                    if (src != dst) s.q.dispatch(s.k.state_copy, vm::StateCopyKA{dst, src, bytes, 0}, true,
                                                  (bytes + vm::kCacheCopyGroup - 1) / vm::kCacheCopyGroup);
                }
            }
            record_step(rows[0].pos);''')
edit('        ++lane_steps[rows.size()];','''        ++lane_steps[rows.size()];
        // Record-ahead may be discarded, so update the epoch only on submission.
        if (replay) for (const auto& w : rows) {
            if (!replay_live[w.lane]) replay_origin[w.lane] = w.pos;
            replay_live[w.lane] = rows.size() > 1;
        }''')
edit('    int prefill(const std::vector<int>& ids, uint32_t chunk, float* margin) {','''    int prefill(const std::vector<int>& ids, uint32_t chunk, float* margin) {
        replay_live[lane] = false;  // prefill starts fresh or restores a stock prompt snapshot''')
Path('engine-replay.cpp').write_text(s)
