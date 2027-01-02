from pathlib import Path
import re
root=Path('staged/tools/m5n');root.mkdir(exist_ok=True,parents=True)
def get(f):
 global s,path
 path=root/f
 s=(Path('origin')/f).read_text()
def sub(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a))
 s=s.replace(a,b)
def save():path.write_text(s)
get('vj_m5n_engine.cpp')
def switch(a,b):sub(a,'#ifdef M5N_PACKED\n'+b+'\n#else\n'+a+'\n#endif')
sub('#include <emmintrin.h>','#include <emmintrin.h>\n#if defined(M5N_PACKED) && defined(__SSSE3__)\n#include <tmmintrin.h>\n#endif')
sub('struct Rank {','''#ifdef M5N_PACKED
static constexpr bool kCompact = true;
#else
static constexpr bool kCompact = false;
#endif
struct Rank {
#ifdef M5N_PACKED
    vjhsa::Kernel group[2], xup[2], fuse8[2], pick, grid[4];
#endif''')
sub('        s.ep = K("vj_m5n_reg8", "ep");','''        s.ep = K("vj_m5n_reg8", "ep");
#ifdef M5N_PACKED
        s.pick = K("vj_m5n_plan8", "vj_m5n_pick");
        for (int i = 0; i < 2; ++i) {
            s.group[i] = K(i ? "vj_m5n_plan8" : "vj_m5n_plan4", "vj_m5n_group");
            s.xup[i] = K(i ? "vj_m5n_up8" : "vj_m5n_up4", "vj_m5n_compact_up");
            s.fuse8[i] = K(i ? "vj_m5n_down8" : "vj_m5n_down4", "vj_m5n_compact_down");
        }
        s.grid[0] = K("vj_m5n_gridf8", "vj_m5n_grid");
        s.grid[1] = K("vj_m5n_gridf6", "vj_m5n_grid");
        s.grid[2] = K("vj_m5n_grid8", "vj_m5n_grid");
        s.grid[3] = K("vj_m5n_grid6", "vj_m5n_grid");
#endif''')
sub('                uint32_t* w = codes + (i * (c.len / 32) + b) * 4;\n#if defined(M5N_LOAD_SSE2) && defined(__SSE2__)', '''                uint32_t* w = codes + (i * (c.len / 32) + b) * 4;
#ifdef M5N_PACKED
                // Recode both signs of zero and the 14 other E2M1 values for e2m1_twice().
                alignas(16) static constexpr uint8_t map[]{5, 11, 6, 12, 13, 14, 7, 15, 5, 4, 9, 3, 2, 1, 8, 0};
#endif
#if defined(M5N_LOAD_SSE2) && defined(__SSE2__) && (!defined(M5N_PACKED) || defined(__SSSE3__))''')
switch('                const auto x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));','''                const auto raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
                const auto lut = _mm_load_si128(reinterpret_cast<const __m128i*>(map));
                const auto mask = _mm_set1_epi8(15);
                const auto x = _mm_or_si128(_mm_shuffle_epi8(lut, _mm_and_si128(raw, mask)),
                    _mm_slli_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask)), 4));''')
switch('                    w[k / 8] |= nib << (4 * (k % 8));','                    w[k / 8] |= uint32_t(map[nib]) << (4 * (k % 8));')
for a in ['up','down']:
 sub('k.'+a+' = K("vj_m5n_moe",','k.'+a+' = K(kCompact ? "vj_m5n_xone" : "vj_m5n_moe",')
for a in ['up_p01_push','up_b2','down_p01','down_b2']:
 sub('k.moe_'+a+' = K("vj_m5n_moe_prefill",','k.moe_'+a+' = K(kCompact ? "vj_m5n_xp'+('up' if a.startswith('up') else 'dn')+'" : "vj_m5n_moe_prefill",')
sub('bool fast_m() const { return (lane_step || (fast_opt && M <= vm::kFastMaxM))', 'bool fast_m() const { return (lane_step || (!kCompact && fast_opt && M <= vm::kFastMaxM))')
sub('bool overlaps(const Block& b) const { return overlap &&', 'bool overlaps(const Block& b) const { return !kCompact && overlap &&')
sub('if (moe && attn_down && tune.down == 1 && M == 1)', 'if (!kCompact && moe && attn_down && tune.down == 1 && M == 1)')
sub('g.wgs + up_wgs, 1, 1, 256, g.lds);','''g.wgs + (kCompact ? 0 : up_wgs), 1, 1, 256, g.lds);
            if (kCompact) s.q.dispatch(s.k.up, up, false, items, (b.hs + 63) / 64);''')
switch('            s.q.dispatch(M > 1 ? s.k.stage2_m : s.k.stage2, s2, true, s2.prep_wgs + up_wgs);','            s.q.dispatch(s.k.up, up, true, items, (b.hs + 63) / 64);')
switch('            if (moe) s.q.dispatch(s.k.router, s1.router, false, M, 1, 1, 64);','            if (moe) s.q.dispatch(s.pick, s1.router, false, M, 1, 1, 64);')
switch('            if (moe) s.q.dispatch(s.k.plan, s1.plan, true, 1);','''            // The recurrence barrier already waits for pick. Grouping and recurrence write disjoint buffers.
            if (moe) s.q.dispatch(s.group[M > 17], s1.plan, !(gdp && !replay_gdp), 1);''')
sub('const auto stage2 = [&](uint32_t wgs) {','const auto stage2 = [&](uint32_t wgs, bool barrier = true) {')
switch('            if (lane_step) s.q.dispatch(s.k.stage2_lanes[vm::kLaneMaxRows <= 8 && M > vm::kFastMaxM], vm::Stage2LanesKA{s2, lane_rows}, true, wgs);','''            if (lane_step) {
                if (s2.prep_wgs) s.q.dispatch(s.k.stage2_lanes[0], vm::Stage2LanesKA{s2, lane_rows}, barrier, s2.prep_wgs);
                if (moe) s.q.dispatch(s.xup[M > 17], s2.up, barrier && !s2.prep_wgs, up_wgs);
            }''')
sub('vm::Stage2LanesKA{s2, lane_rows}, true, wgs);','vm::Stage2LanesKA{s2, lane_rows}, barrier, wgs);')
sub('return stage2(up_wgs);','return stage2(up_wgs, !kCompact);')
switch('            s.q.dispatch(s.k.down_mix_fast, a, true, M + items * (vm::kLatentDim / 256) * down_chunks(), 1, 1, 1024, 0, ar_system);','''            if (down_chunks() != 1) die("compact expert down requires one chunk");
            s.q.dispatch(s.fuse8[M > 17], a, true, M + items * (vm::kLatentDim / 256), 1, 1, 1024, 0, ar_system);''')
sub('s.q.dispatch(s.direct[m], a, true, g.wg_end, 1, 1, 512);','s.q.dispatch(s.direct[m], a, !(kCompact && up && g.rows != 4096), g.wg_end, 1, 1, 512);')
sub('        // Direct Q8 reads one weight block per wave across the active batch.', '''#ifdef M5N_PACKED
        // Pair adjacent M tiles for each block of eight outputs. Each tile uses the original Q8 reduction.
        if (lane_step && t.a.rg == 2 && t.a.m >= 9 && t.a.m <= 30) {
            const unsigned m = t.a.m;
            const auto& g = t.a.seg[0];
            const bool open = t.a.gate_wgs || t.a.router_wgs;
            const bool down = g.xd && g.rows == 3072 && !g.flags && t.a.nseg == 1 &&
                              (g.cols == 1536 || g.cols == 1600 || g.cols == 1632 || g.cols == 4096) &&
                              (m >= 18 || (m >= 14 && m <= 16 && g.cols != 4096));
            const bool vocab = !open && t.a.nseg == 1 && g.cols == 3072 && g.rows >= 87000 && m >= 18;
            if (open || down || vocab) {
                auto a = t.a;
                const bool six = m <= 12 || m == 17 || (m == 18 && !down);
                const unsigned h = six ? 6 : 8;
                if (a.gate_wgs) a.gate_wgs = a.gdp.nh * ((m + 3) / 4);
                a.router_wgs *= (m + 7) / 8;
                unsigned end = a.gate_wgs + a.router_wgs;
                for (unsigned j = 0; j < a.nseg; ++j) {
                    auto& b = a.seg[j];
                    if (b.rows % 8 || b.flags || (!down && (b.cols != 3072 || b.xd))) die("Q8 tile layout");
                    b.wg_end = (end += b.rows / 8 * ((m + h - 1) / h));
                }
                s.q.dispatch(s.grid[2 * down + six], a, true, end);
                return;
            }
        }
#endif
        // Direct Q8 reads one weight block per wave across the active batch.''')
save()
get('m5n_spec_engine.inc')
sub('            gemv(s, true, s.mtp_in, {{s.eh_proj, s.mtp_x, D}});','''#ifdef M5N_PACKED
            if (M >= 8 && M <= vm::kLaneMaxRows && s.mtp_inq) {
                s.q.dispatch(s.k.quant, mk::QuantArgs{s.mtp_in, s.mtp_inq, s.mtp_ins, 2 * D, 0, 0}, true, 2 * D / 64, M, 1, 64);
                FastSet t(M, 2);
                t.add(s.eh_proj, s.mtp_inq, s.mtp_ins, s.mtp_x, D).wg_end = D / 8;
                s.q.dispatch(s.direct[M], t.a, true, D / 8, 1, 1, 512);
            } else
#endif
            gemv(s, true, s.mtp_in, {{s.eh_proj, s.mtp_x, D}});''')
save()
get('m5n_wide_sched.hpp')
sub('    Curve() { for (size_t n=9;n<ms.size();++n) ms[n]=ms[n-1]+0.75; }','''    Curve() {
#if defined(M5N_PACKED) && defined(M5N_WIDE30)
        // Warm start from the three-card 250K sweep. Avoid extrapolating across tile boundaries.
        ms = {0, 6.6, 8.2, 9.1, 10, 11.8, 12.6, 13.4, 13.6, 16, 16.1, 16.6, 17.4, 18.3, 19.1, 20.2,
              21, 23, 25.3, 25.9, 26.6, 27.5, 28.4, 29.4, 30.5, 34.4, 34.9, 35, 36, 37.2, 37.4};
#else
        for (size_t n = 9; n < ms.size(); ++n) ms[n] = ms[n - 1] + 0.75;
#endif
    }''')
switch('        ms[n] += (measured[n] ? 0.1 : 1.0) * (t - ms[n]);','        ms[n] += 0.12 * (t - ms[n]);')
sub('        const auto plan = wide::select(active, curve, draft_ms, probe);','''#ifdef M5N_PACKED
        // A lane losing successive draft slots should get the next marginal slot.
        // Four virtual rounds at 1.6 tokens smooth the first few decisions.
        if (active.size() >= 9) {
            auto rate = [&](uint32_t i) {
                const auto& a = pool.at[i].r;
                return (double(a.ids.size() - 1) + 6.4) / (4 + a.k_hist[0] + a.k_hist[1] + a.k_hist[2] + a.k_hist[3]);
            };
            double avg = 0;
            for (const auto& c : active) avg += rate(c.lane);
            avg /= active.size();
            for (auto& c : active)
                for (int j = 1; j <= c.depth; ++j)
                    c.reach[j] *= std::clamp(1.0 + 0.65 * (avg - rate(c.lane)), 0.60, 1.4);
        }
#endif
        const auto plan = wide::select(active, curve, draft_ms, probe);''')
save()
