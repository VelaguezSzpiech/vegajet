from pathlib import Path
import difflib
old=Path('before.cpp').read_text()
s=old
def rep(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
rep('#include "tools/m5n/m5n_hsa.hpp"','#include "tools/m5n/m5n_hsa.hpp"\n#include "tools/m5n/m5n_lane_tiles.hpp"')
rep('vjhsa::Kernel stage1_lanes, stage2_lanes','vjhsa::Kernel stage1_lanes, recur_lanes, stage2_lanes')
rep('static_assert(vm::kLaneMaxRows <= vm::kCellTiles);','constexpr uint32_t kExchangeTiles = std::max(vm::kLaneMaxRows, vm::kCellTiles);')
rep('R * vm::kCellTiles * 1024','R * kExchangeTiles * 1024')
rep('size_t(vm::kCellTiles) * 1024','size_t(kExchangeTiles) * 1024')
rep('size_t(8) * vm::kArgmaxParts','size_t(vm::kLaneMaxRows) * vm::kArgmaxParts')
rep('s.result = static_cast<uint32_t*>(sys.host_alloc(64));','s.result = static_cast<uint32_t*>(sys.host_alloc(8 * vm::kLaneMaxRows));')
rep('if (rows > 8) die("argmax: too many rows");','if (rows > vm::kLaneMaxRows) die("argmax: too many rows");')
rep('if (M >= kGemmMinM) return gemm(s, bar, x, segs);','if (M >= kGemmMinM && !lane_step) return gemm(s, bar, x, segs);')
rep('            k.stage1_lanes = K("vj_m5n_lanes", "vj_m5n_stage1_lanes");','''#ifdef M5N_TEN
            const auto large = [&](int part, const char* name) {
                const auto mod = "vj_m5n_r" + std::to_string(vm::kLaneMaxRows) + "_" + std::to_string(part);
                return K(mod.c_str(), name);
            };
            k.stage1_lanes = large(1, "vj_m5n_stage1_lanes_large");
            k.recur_lanes = large(1, "vj_m5n_recur_lanes_large");
            k.stage2_lanes[0] = large(2, "vj_m5n_stage2_lanes_large");
            k.idx_score_lanes = large(3, "vj_m5n_idx_score_lanes");
            k.idx_select_lanes = large(3, "vj_m5n_idx_select_lanes");
            k.attn_chunk_lanes = large(4, "vj_m5n_attn_chunk_lanes");
            k.attn_merge_lanes = large(5, "vj_m5n_attn_merge_lanes");
#else
            k.stage1_lanes = K("vj_m5n_lanes", "vj_m5n_stage1_lanes");''')
rep('            k.attn_merge_lanes = K("vj_m5n_lanes", "vj_m5n_attn_merge_lanes");','            k.attn_merge_lanes = K("vj_m5n_lanes", "vj_m5n_attn_merge_lanes");\n#endif')
rep('        if (opt.router_split && t.a.m > vm::kFastMaxM && t.a.router_wgs) {','''#ifdef M5N_TEN
        if (t.a.m > 8) {
            for (uint32_t first = 0; first < t.a.m;) {
                const auto a = vm::lane_tile(t.a, first);
                s.q.dispatch(s.k.gemv_fast[a.m], a, first == 0, a.gate_wgs + a.router_wgs + t.wgs);
                first += a.m;
            }
            return;
        }
#endif
        if (vm::kLaneMaxRows <= 8 && opt.router_split && t.a.m > vm::kFastMaxM && t.a.router_wgs) {''')
rep('            if (wide) {  // the same 32 rows a group, on 16 waves','''#ifdef M5N_TEN
            if (M > 4) {
                // Only the m latent exchange groups use this kernel. All rows
                // still share the same allreduce layout and sequence tag.
                s.q.dispatch(s.k.up_lat_fast[1], l, true, M, 1, 1, 256, 0, ar_system);
                FastSet t(M, up_rg);
                t.a.seg[0] = l.up;
                t.a.nseg = 1;
                t.wgs = wgs;
                launch(s,t);
                continue;
            }
#endif
            if (wide) {  // the same 32 rows a group, on 16 waves''')
rep('        if (lane_step && moe && opt.router_split && M > vm::kFastMaxM) s.q.dispatch','''#ifdef M5N_TEN
        if (lane_step) {
            s1.gdp_wgs /= 4;  // convolution once per lane/head, recurrence in four groups
            const uint32_t total = s1.gdp_wgs + s1.ln_wgs + (s1.moe_waves + s1.attn_waves + 3) / 4;
            const vm::Stage1LanesKA ka{s1, lane_rows};
            s.q.dispatch(s.k.stage1_lanes, ka, !select, total);
            if (moe) s.q.dispatch(s.k.router, s1.router, false, M, 1, 1, 64);
            if (gdp) s.q.dispatch(s.k.recur_lanes, ka, true, 4 * s1.gdp_wgs);
            if (moe) s.q.dispatch(s.k.plan, s1.plan, true, 1);
        } else
#endif
        if (lane_step && moe && opt.router_split && M > vm::kFastMaxM) s.q.dispatch''')
rep('else if (opt.router_quick) {  // the rows are one chat','else if (vm::kLaneMaxRows <= 8 && opt.router_quick) {  // the rows are one chat')
rep('if (lane_step) s.q.dispatch(s.k.stage2_lanes[M > vm::kFastMaxM]', 'if (lane_step) s.q.dispatch(s.k.stage2_lanes[vm::kLaneMaxRows <= 8 && M > vm::kFastMaxM]')
rep('            s2.o = o.a.seg[0];','''#ifdef M5N_TEN
            if (lane_step) {
                launch(s, o);
                return stage2(up_wgs);
            }
#endif
            s2.o = o.a.seg[0];''')
rep('reqs.size() < had + 8','reqs.size() < had + vm::kLaneMaxLanes')
rep('if (kResident && (lanes != 8 || !serve || spec != "mtp" || chunk != 32))','if (kResident && (lanes != int(vm::kLaneMaxLanes) || !serve || spec != "mtp" || chunk != 32))')
rep('e.ctx_rows = (lanes == 8 ? kCtxCap','e.ctx_rows = (lanes >= 8 ? kCtxCap')
rep('e.wide_verify=wide_verify;', 'e.wide_verify=wide_verify || vm::kLaneMaxRows > 8;')
Path('after.cpp').write_text(s)
path='tools/m5n/vj_m5n_engine.cpp'
Path('engine.diff').write_text(''.join(difflib.unified_diff(old.splitlines(True),s.splitlines(True),'a/'+path,'b/'+path)))
