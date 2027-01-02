# engine32.py FILE: puts way 32 (rows256) into the prefill engine. Every place must be found exactly once, else nothing is written.
import sys
f=sys.argv[1]; s=open(f).read(); n=0
def r(a,b,c=1):
    global s,n
    if s.count(a)!=c: sys.exit(f"{s.count(a)} places instead of {c}: {a[:110]}")
    s=s.replace(a,b); n+=1
# table of the ways
r('constexpr int kWayCount = 32;','''// rows256 (32): rows128all with 256 rows wherever 256 real rows are left, 128 and then 64 behind them. Sums of 64 rows, promises the bits of whole.
constexpr int kWayCount = 33;''')
r('"attsmall", "rows128all"};','"attsmall", "rows128all", "rows256"};')
r('rest = false, rows128 = false; };','rest = false, rows128 = false, rows256 = false; };')
r('static constexpr Form with_rows128(Form f) { f.rows128 = true; return f; }\n','static constexpr Form with_rows128(Form f) { f.rows128 = true; return f; }\nstatic constexpr Form with_rows256(Form f) { f.rows128 = f.rows256 = true; return f; }\n')
r('return way == 31u ? with_rows128(form_of(kRows128Base)) :','return way == 32u ? with_rows256(form_of(kRows128Base)) : way == 31u ? with_rows128(form_of(kRows128Base)) :')
r('static_assert(form_of(31u).rows128 &&','static_assert(form_of(32u).rows256 && form_of(32u).rows128 && !form_of(31u).rows256 && form_of(31u).rows128 &&')
r('static bool g_rows128 = false;','static bool rows256_on = false;      // the running way takes 256 rows, set by set_way\nstatic bool g_rows256 = false;      // --rows256: way 32 for every case, also for --ends\nstatic bool g_rows128 = false;')
r('// Rows of the batch that starts at pos in a text of n tokens. rows128: 128 where 128 real rows are left, else like same8.','// Rows of the batch that starts at pos in a text of n tokens. rows256: 256 where 256 real rows are left; rows128 and behind them: 128 where 128 real rows are left, else like same8.')
r('{ return form_of(way).rows128 && pos % 128u == 0u','{ if (form_of(way).rows256 && pos % 256u == 0u && n >= pos + 256u) return 256u; return form_of(way).rows128 && pos % 128u == 0u')
r('return g_rows128all ? 31u :','return g_rows256 ? 32u : g_rows128all ? 31u :')
r('N 128 rows.\n','N 128 rows, M 256 rows.\n')
r('"rvwj58asLRN"};','"rvwj58asLRN", "rvwj58asLRNM"};')
r("{'N', pf::rows128}};","{'N', pf::rows128}, {'M', rows256_on}};")
r('pf::rows128 = f.rows128;\n','pf::rows128 = f.rows128, rows256_on = f.rows256;\n')
# checks of the lists
r('const bool wide = pf::rows128 && N == 128u;      // 128 rows have plans of their own in every way, neither of the two for 64','const bool wide = pf::rows128 && (N == 128u || N == 256u); const std::string four = N == 256u ? "256" : "";      // 128 and 256 rows have plans of their own in every way, neither of the two for 64')
r('const bool own = x.kernel == "vj_hy41_pre_plan_mix" || x.kernel == "vj_hy41_pre_plan_keep"; if (own != wide && (own || std::string(x.what) == "plan"))','const bool any = x.kernel.rfind("vj_hy41_pre_plan_mix", 0) == 0 || x.kernel.rfind("vj_hy41_pre_plan_keep", 0) == 0, own = x.kernel == "vj_hy41_pre_plan_mix" + four || x.kernel == "vj_hy41_pre_plan_keep" + four; if (any != own || (own != wide && (own || std::string(x.what) == "plan")))')
r('''        const uint32_t W = sp ? pos / 64u + N / 64u : 9u, most = std::min(W, ''','''        if (N == 256u) {      // every 64 rows have the piece length of their own positions; where it changes there is one launch more
            const uint32_t W = sp ? pos / 64u + 4u : 9u, g = a.pos < pos ? 9u : (a.pos - pos) / 64u, end = g + (a.chunks ? x.gy / a.chunks / 2u : 0u); const std::string kernel = pos < 128u ? "vj_hy41_pre_values_v2" : sp ? "vj_hy41_pre_same_vals_sparse" : "vj_hy41_pre_same_vals_window";
            const uint32_t unit = pos < 128u ? 1u : 64u; bool ok = x.kernel == kernel && x.block == (pos < 128u ? 256u : 64u) && x.gx == a.nh * (pos < 128u ? 2u : 8u) && (a.sparse != 0u) == sp && a.W == W && a.chunks && a.chunk_w && x.gy % (2u * a.chunks) == 0u && a.pos % 64u == 0u && g == rows_seen[x.layer] / 64u && end > g && end <= 4u && uint64_t(a.chunks) * a.chunk_w >= uint64_t(W) * unit;
            const uint32_t limit = a.nh * 16u * 7u < 960u ? 8u : a.nh * 16u * 6u < 960u ? 7u : a.nh * 16u * 5u < 960u ? 6u : a.nh * 16u * 4u < 960u ? 5u : a.nh * 16u * 3u < 960u ? 4u : a.nh * 16u * 2u < 960u ? 3u : 2u;
            for (uint32_t q = g; ok && q < end; ++q) { const uint32_t w = sp ? pos / 64u + q + 1u : 9u, m = std::min(w, limit); ok = a.chunk_w == (w + m - 1u) / m * unit; }
            if (!ok) die("latents of layer " + std::to_string(x.layer) + ", 256 rows from " + std::to_string(pos) + ", launch from " + std::to_string(a.pos) + ": " + x.kernel + " with " + std::to_string(a.chunks) + " pieces of " + std::to_string(a.chunk_w));
            rows_seen[x.layer] += (end - g) * 64u; if (seen[x.layer] > 1u) --seen[x.layer], ++cut; ++(pos < 128u ? old : sp ? sparse : win); continue;
        }
        const uint32_t W = sp ? pos / 64u + N / 64u : 9u, most = std::min(W, ''')
r('uint32_t win = 0, sparse = 0, old = 0;\n','uint32_t win = 0, sparse = 0, old = 0, cut = 0; std::vector<uint32_t> rows_seen(kLayers, 0);\n')
r(''' of the scores");
    if (print) std::printf("LATENTS position''',''' of the scores");
    if (N == 256u) for (uint32_t i = 0; i < kLayers; ++i) if (seen[i] && rows_seen[i] != 256u) die("latents of layer " + std::to_string(i) + ": " + std::to_string(rows_seen[i]) + " of 256 rows");
    if (print && cut) std::printf("LATENTS position %u: %u layers in two launches\\n", pos, cut);
    if (print) std::printf("LATENTS position''')
r('static void check_counts(const std::vector<pf::Launch>& l, uint32_t layers, bool more, bool bf16, bool print) {\n','static void check_counts(const std::vector<pf::Launch>& l, uint32_t layers, uint32_t pos, uint32_t N, bool more, bool bf16, bool print) {\n    const int two = int(latent_launches(true, pos, N));\n')
r('// Way attend: every layer that has weighted latents has exactly one launch','// Launches of the latents of one layer: the piece length of a sparse layer changes inside a batch of 256 that starts at 256, 1024 or 1792, and only there; it then has exactly two.\nstatic uint32_t latent_launches(bool sparse, uint32_t pos, uint32_t N) { return sparse && N == 256u && (pos == 256u || pos == 1024u || pos == 1792u) ? 2u : 1u; }\n// Way attend: every layer that has weighted latents has exactly one launch')
r('if (seen[i] != lat[i] || seen[i] > 1u) die("attend of layer','if (lat[i] != seen[i] * latent_launches(is_sparse(i), pos, N) || seen[i] > 1u) die("attend of layer')
r('{"attend", 1}, {"latents", 1},','{"attend", 1}, {"latents", sp ? two : 1},')
r('check_counts(l, layers, more,','check_counts(l, layers, pos, batch, more,')
r('    if (!pf::rows128 && N <= 64u) return;\n','    if (N > (rows256_on ? 256u : pf::rows128 ? 128u : N) || (pf::rows128 && N != 32u && N != 64u && N != 128u && N != 256u)) die("rows128: a batch of " + std::to_string(N) + " rows in a way without it");\n    if (!pf::rows128 && N <= 64u) return;\n')
r('const char* const want = N != 128u ? (pf::small','const char* const want = N == 256u ? (k ? "vj_hy41_pre_plan_keep256" : "vj_hy41_pre_plan_mix256") : N != 128u ? (pf::small')
r('(N == 128u && m.cap[2] != (k ? 1024u : 512u))) bad','(N == 128u && m.cap[2] != (k ? 1024u : 512u)) || (N == 256u && (m.cap[0] != 819u || m.cap[1] != 512u || m.cap[2] != (k ? 2048u : 512u) || m.cap[3] != 512u))) bad')
r('w = sp ? (W + 5u) / 6u : 3u;','w = sp ? ((N == 256u ? a.pos / 64u + 1u : W) + 5u) / 6u : 3u;')

# switches, room, modules
r('else if (a == "--rows128all") g_rows128all = true;','else if (a == "--rows128all") g_rows128all = true; else if (a == "--rows256") g_rows256 = true;')
r('+ int(g_rows128all) +','+ int(g_rows128all) + int(g_rows256) +')
r('--rows128, --rows128all, --whole','--rows128, --rows128all, --rows256, --whole')
r('|| has_arm(31u) ||','|| has_arm(31u) || has_arm(32u) ||')
r('g_room = pf::rows128_room ? 128u : batch;','g_room = any_form([](const Form& f) { return f.rows256; }) ? 256u : pf::rows128_room ? 128u : batch;')
r('|| g_rows128 || g_rows128all) && against)','|| g_rows128 || g_rows128all || g_rows256) && against)')
r('bundle, rows128 and rows128all: they','bundle, rows128, rows128all and rows256: they')
r('!g_rows128 && !g_rows128all) || !decode_after','!g_rows128 && !g_rows128all && !g_rows256) || !decode_after')
r('--rows128 or --rows128all, --decode-after','--rows128, --rows128all or --rows256, --decode-after')
r('for (uint32_t e : g_ends) if (e && e < 129u) die("--ends with 128 rows: 0, or more than 128 tokens; shorter texts have no batch of 128 rows");','{ const uint32_t most = form_of(combined_way()).rows256 || form_of(g_ends_also).rows256 ? 256u : 128u; for (uint32_t e : g_ends) if (e && e <= most) die("--ends with " + std::to_string(most) + " rows: 0, or more than " + std::to_string(most) + " tokens; shorter texts have no batch of that size"); }')
r('    if (pf::rows128_room) kModules.push_back("vj_hy41_prefill_rows128");\n','    if (pf::rows128_room) kModules.push_back("vj_hy41_prefill_rows128");\n    if (g_room == 256u) kModules.push_back("vj_hy41_prefill_rows256");\n')
# dry: the smaller batches of the way are those of the ways without the larger ones, launch by launch; the larger ones are held against the batches of their own 64 rows
r('''                    if (pf::rows128 && batch == 64u) {      // the end of a text runs the way without 128 rows: its list launch by launch
                        const uint32_t base = cs.way == 31u ? kRows128Base : 24u;''','''                    if (pf::rows128 && batch > 64u) {      // every quarter or half of a large batch against the batch of its own 64 rows
                        const bool more = lean && !g_split && dump_ms.empty() && !wants_logits(cs) && ch + 1u < chunks; std::vector<std::vector<pf::Launch>> one; for (uint32_t q = 0; q < batch; q += 64u) one.push_back(prefill_list(c, pos + q, 64u, layers, loader.meta.router_scale, tag, wants_logits(cs), 64u, w[c], b[c], peers, more));
                        if (const std::string e = pf::check_quarters(dry_lists[c], one, pos, batch); !e.empty()) die(e); ++same_quarters;
                    }
                    if (pf::rows128 && (batch == 64u || (rows256_on && batch == 128u))) {      // the end of a text runs the way without 128 rows, or without 256 rows: its list launch by launch
                        const uint32_t base = batch == 128u ? 31u : cs.way >= 31u ? kRows128Base : 24u;''')
r('die("rows128: the batch of 64 rows from "','die("rows128: the batch of " + std::to_string(batch) + " rows from "')
r('dec_launches = 0, same_tails = 0;','dec_launches = 0, same_tails = 0, same_quarters = 0;')
r('%zu lists of 64 rows behind them equal to those of the way without 128 rows\\n", g_room, same_tails);','%zu lists of smaller batches behind them equal to those of the way without the larger ones, %zu large lists equal to those of their own 64 rows\\n", g_room, same_tails, same_quarters);')
r('#include "core/hy41_prefill_bounds.hpp"\n','#include "core/hy41_prefill_bounds.hpp"\n#include "core/hy41_prefill_quarters.hpp"\n')
# names of all kernels before the weights are loaded: also batches of 256, from a position with the new latents
r('''128u, probe_w, b[c], peers, false, !c)) if (seen.insert(x.kernel).second) (void)kernel(c, x.kernel.c_str());
            }''','''128u, probe_w, b[c], peers, false, !c)) if (seen.insert(x.kernel).second) (void)kernel(c, x.kernel.c_str());
            if (rows256_on) for (uint32_t p : {0u, 256u}) for (const pf::Launch& x : prefill_list(c, p, 256u, layers, loader.meta.router_scale, 1u, false, 256u, probe_w, b[c], peers, false, !c)) if (seen.insert(x.kernel).second) (void)kernel(c, x.kernel.c_str());
            }''')
# room: refuse before the weights are read
r('''    // Lesson acc4_multi (COMMON.md 11:55)''','''    if (g_room == 256u) for (uint32_t c = 0; c < kCards; ++c) {      // the larger buffers must leave 200 MiB of the arena free
        const uint64_t taken = dev.vram_arena(c).used() + sizes.at(c), all = dev.vram_arena(c).capacity(); std::printf("ROOM card %u: %.1f MiB of the arena free with 256 rows\\n", c, (double(all) - double(taken)) / double(kMiB));
        if (all < taken + 200u * kMiB) die("rows256: less than 200 MiB would stay free on card " + std::to_string(c));
    }
    // Lesson acc4_multi (COMMON.md 11:55)''')
# speed by position: a part is a whole batch
r('const size_t part = size_t(pos) / 128u; part >=','const size_t part = size_t(pos) / part_rows; part >=')
r('                    if (!ch) turn_cards_us = turn_wall_us = 0, turn_parts.clear();','                    const uint32_t part_rows = form_of(cs.way).rows256 ? 256u : 128u; if (!ch) turn_cards_us = turn_wall_us = 0, turn_parts.clear();')
r('cards us/tok per 128 positions:", kWays[cs.way], cs.round, cs.round & 1u ? "backwards" : "forwards"); for','cards us/tok per %u positions:", kWays[cs.way], cs.round, cs.round & 1u ? "backwards" : "forwards", part_rows); for')
r('turn_parts[p] / std::min<double>(128.0, double(n_real) - 128.0 * double(p))','turn_parts[p] / std::min<double>(double(part_rows), double(n_real) - double(part_rows) * double(p))')
r('const uint32_t batch = form_of(uint32_t(arm)).rows128 ? 128u : unit;      // a rest of 64 rows behind them counts as one of 128 here;','const uint32_t batch = form_of(uint32_t(arm)).rows256 ? 256u : form_of(uint32_t(arm)).rows128 ? 128u : unit;      // a smaller batch behind them counts as a large one here;')
# text ends: all seven orders behind a batch of 256, early (it starts before position 1024) and late
r('std::map<uint32_t, std::array<uint32_t, 3>> end_after;','std::map<uint32_t, std::array<uint32_t, 3>> end_after; std::map<uint32_t, std::map<std::string, std::array<uint32_t, 2>>> end_orders; std::string end_order; bool end_late = false;')
r('bool wide = false; for (const pf::Launch& x : lists[0]) wide |= x.kernel == "vj_hy41_pre_plan_keep"; if (!ch) end_prev = 0;','bool wide = false, four = false; for (const pf::Launch& x : lists[0]) wide |= x.kernel == "vj_hy41_pre_plan_keep", four |= x.kernel == "vj_hy41_pre_plan_keep256"; if (!ch) end_prev = 0, end_order.clear();\n                    if (four) end_order = "256", end_late = pos >= 1024u; else if (!end_order.empty()) end_order += (wide ? " 128" : " 64") + std::string(rn < batch ? " partly" : "");\n                    if (ch + 1u == total_chunks && !end_order.empty()) ++end_orders[cs.way][end_order][end_late];')
r('if (way && form_of(way).rows128) {\n','if (way && form_of(way).rows128) {\n        if (form_of(way).rows256) {      // every length must have ended in the batches its number of tokens asks for, no other; that a set of runs has all seven orders early and late is for the verdict script\n            std::map<std::string, std::array<uint32_t, 2>> want; for (uint32_t e : g_ends) { const uint32_t n = e ? e : uint32_t(cases[0].tokens.size()), r = n % 256u; want[end_order_of(r)][n / 256u >= 5u] += 1u; }\n            const bool ok = want == end_orders[way]; against_bad += !ok; for (const auto& [k, n] : end_orders[way]) std::printf("ENDS ORDER %s, %s: %u early, %u late\\n", kWays[way], k.c_str(), n[0], n[1]);\n            std::printf("ENDS ORDER %s: %zu lengths, the batches their numbers of tokens ask for: %s\\n", kWays[way], g_ends.size(), ok ? "PASS" : "FAIL");\n        }\n')
r('static uint32_t g_ends_also = 0;\n','static uint32_t g_ends_also = 0;\nstatic std::string end_order_of(uint32_t rest) { return std::string("256") + (rest >= 128u ? " 128" : "") + (rest % 128u >= 64u ? " 64" : "") + (rest % 64u ? " 64 partly" : ""); }      // batches from the last one of 256 rows on\n')

# the count of what ran: the large batches of a way are those of its largest size. The 128 rows behind 256 are counted by the text ends (ENDS ORDER)
r('if (form_of(cs.way).rows128 && batch == 128u) {','if (form_of(cs.way).rows128 && batch == (form_of(cs.way).rows256 ? 256u : 128u)) {')
r('std::vector<const char*> need{"vj_hy41_pre_plan_mix", "vj_hy41_pre_plan_keep"};','const uint32_t most = f.rows256 ? 256u : 128u; std::vector<const char*> need{f.rows256 ? "vj_hy41_pre_plan_mix256" : "vj_hy41_pre_plan_mix", f.rows256 ? "vj_hy41_pre_plan_keep256" : "vj_hy41_pre_plan_keep"};')
r('std::printf("ROWS128 RAN %s %s: %u launches%s\\n", kWays[way]','std::printf("ROWS%u RAN %s %s: %u launches%s\\n", most, kWays[way]')
r('std::printf("ROWS128 RAN %s: %u batches of 128 rows, %zu kernels of its own, %u never in one: %s\\n", kWays[way], full_n[way]','std::printf("ROWS%u RAN %s: %u batches of %u rows, %zu kernels of its own, %u never in one: %s\\n", most, kWays[way], full_n[way], most')
open(f,'w').write(s); print(n,"places")
