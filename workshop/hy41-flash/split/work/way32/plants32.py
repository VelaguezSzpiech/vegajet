#!/usr/bin/env python3
"""plants32.py FILE [dump]   (plain/work/way31b/plants31.py for 256 rows; 101, 127, 128 new; dump: no plants, for engines without way 32)     puts planted mistakes into a COPY of the engine source: VJ_PLANT26=K changes one launch of the list, before the list checks, 50 to 59 after them (address check). 60 to 79 delete a launch, 80 to 82 change a flag, 90 to 99 leave a switch of the way off. VJ_DUMP26=DIR writes every list, byte for byte, into one file per way; with dump only that is put in (for the older source). Never in the engine that is measured."""
import sys
DUMP = len(sys.argv) > 2
f = sys.argv[1]; assert '/plant32/' in f; t = open(f).read()
a = 'auto l = prefill_list_raw(c, pos, batch, layers, scale, tag, all_logits, rn, w, b, peers, more); check_experts('; b = next(x for x in ('check_counts(l, layers, pos, batch, more, w.router_bf16, print); return l;', 'check_counts(l, layers, more, w.router_bf16, print); return l;') if x in t); B1 = b.replace('return l;', ('' if DUMP else 'plant26(l, pos, batch, true); ') + 'dump26(l, c, pos); return l;'); h = 'static std::vector<pf::Launch> prefill_list(uint32_t c,'
assert t.count(a) == 1 and t.count(b) == 1 and t.count(h) == 1
t = t.replace(a, a.replace('check_experts(', ('' if DUMP else 'plant26(l, pos, batch, false); ') + 'check_experts(')).replace(b, B1)
t = t.replace(h, r'''static void plant26(std::vector<pf::Launch>& l, uint32_t pos, uint32_t N, bool after) {
    const char* e = std::getenv("VJ_PLANT26"); const int k = e ? std::atoi(e) : 0; if (!k || (k >= 50 && k < 60) != after) return;
    const auto swap = [](std::string& s, const char* a, const char* b) { const size_t i = s.find(a); if (i == std::string::npos) return false; s.replace(i, std::strlen(a), b); return true; };
    const auto pieces = [](pf::Launch& x, uint32_t i, uint32_t n) { pf::DiagKA a{}; std::memcpy(&a, x.ka, sizeof a); a.chunk[i] = n; std::memcpy(x.ka, &a, sizeof a); return true; };
    const auto lat = [](pf::Launch& x, auto f) { pf::LatentV2KA a{}; std::memcpy(&a, x.ka, sizeof a); f(a); std::memcpy(x.ka, &a, sizeof a); return true; };
    for (size_t i = 0; i < l.size(); ++i) { pf::Launch& x = l[i]; const std::string what = x.what; bool hit = false; const bool vals = x.kernel.rfind("vj_hy41_pre_same_vals_", 0) == 0;
        switch (k) {
        case 1: hit = swap(x.kernel, "_v9_t", "_v7_t"); break;
        case 2: hit = x.kernel.rfind("vj_hy41_pre_site_mix", 0) == 0 && swap(x.kernel, "_v2", ""); break;
        case 3: hit = what == "q_b" && pieces(x, 0, 64); break;
        case 4: hit = what == "engram kv" && pieces(x, 0, 256); break;
        case 5: hit = what == "index k" && pieces(x, 0, 256); break;
        case 6: hit = what == "dense gate+up" && pieces(x, 1, 256); break;
        case 7: hit = what == "dense down" && pieces(x, 0, 256); break;
        case 8: hit = what == "index k" && swap(x.kernel, "vj_hy41_pre_diag", "vj_hy41_pre_gemm"); break;
        case 10: hit = swap(x.kernel, "vj_hy41_pre_attend_window32", "vj_hy41_pre_attend_window"); break;
        case 11: hit = pos == 256u && swap(x.kernel, "vj_hy41_pre_attend_sparse", "vj_hy41_pre_score_v2"); break;
        case 20: hit = swap(x.kernel, "vj_hy41_pre_query_s", "vj_hy41_pre_query"); break;
        case 21: hit = swap(x.kernel, "vj_hy41_pre_index_store_s", "vj_hy41_pre_index_store"); break;
        case 22: hit = swap(x.kernel, "vj_hy41_pre_router_s", "vj_hy41_pre_router_v2"); break;
        case 23: hit = swap(x.kernel, "vj_hy41_pre_plan_s", "vj_hy41_pre_plan_v2"); break;
        case 30: hit = pos == 256u && swap(x.kernel, "vj_hy41_pre_same_vals_window", "vj_hy41_pre_values_v2"); break;
        case 31: hit = pos == 1856u && swap(x.kernel, "vj_hy41_pre_same_vals_sparse", "vj_hy41_pre_values_v2"); break;
        case 32: hit = pos == 64u && swap(x.kernel, "vj_hy41_pre_values_v2", "vj_hy41_pre_same_vals_window"); break;
        case 33: hit = vals && lat(x, [](auto& a) { a.chunk_w += 64u; }); break;
        case 34: if (vals) { l.erase(l.begin() + long(i)); hit = true; } break;
        case 35: hit = what == "latents" && pos == 256u && swap(x.kernel, "vj_hy41_pre_values_v2", "vj_hy41_pre_same_vals_window"); break;      // for the way without the new latents
        case 110: hit = x.layer == 19u && swap(x.kernel, "vj_hy41_pre_plan_keep256", "vj_hy41_pre_plan_mix256"); break;
        case 111: hit = N == 256u && (swap(x.kernel, "vj_hy41_pre_plan_keep256", "vj_hy41_pre_plan_s") || swap(x.kernel, "vj_hy41_pre_plan_mix256", "vj_hy41_pre_plan_s")); break;
        case 112: hit = N == 256u && what == "latents" && lat(x, [](auto& a) { a.chunk_w *= 2u; a.chunks = (a.chunks + 1u) / 2u; }); break;      // the piece of 128 rows
        case 113: hit = N == 64u && pos >= 128u && swap(x.kernel, "vj_hy41_pre_plan_s", "vj_hy41_pre_plan_mix256"); break;
        case 114: if (N == 256u && what == "attend") x.gy /= 2u, hit = true; break;
        case 115: if (N == 256u && what == "attend" && is_sparse(x.layer)) { pf::ScoreKA a{}; std::memcpy(&a, x.ka, sizeof a); --a.W; std::memcpy(x.ka, &a, sizeof a); hit = true; } break;
        case 116: hit = N == 256u && swap(x.kernel, "vj_hy41_pre_query_s", "vj_hy41_pre_query"); break;
        case 117: if (N == 256u && x.kernel == "vj_hy41_pre_plan_keep256") { pf::MoeKA a{}; std::memcpy(&a, x.ka, sizeof a); a.cap[2] = 1024u; std::memcpy(x.ka, &a, sizeof a); hit = true; } break;
        case 118: hit = x.layer == 18u && swap(x.kernel, "vj_hy41_pre_plan_mix256", "vj_hy41_pre_plan_keep256"); break;
        case 119: if (N == 256u && what == "plan") { l.erase(l.begin() + long(i)); hit = true; } break;
        case 120: if (N == 256u && vals) x.gy /= 2u, hit = true; break;
        case 121: hit = N == 256u && swap(x.kernel, "vj_hy41_pre_router_s", "vj_hy41_pre_router_v2"); break;
        case 122: if (N == 256u && what == "k_b") { pf::GemmKA a{}; std::memcpy(&a, x.ka, sizeof a); a.chunk *= 2u; std::memcpy(x.ka, &a, sizeof a); hit = true; } break;
        case 123: if (N == 64u && pos >= 128u && what == "turn" && pf::rows128) x.barrier = !x.barrier, hit = true; break;       // only the comparison of the tails sees it
        case 127: if (N == 128u && what == "turn" && rows256_on) x.barrier = !x.barrier, hit = true; break;       // only the comparison with the batch of way 31 sees it
        case 128: if (N == 256u && what == "out") { pf::DiagKA a{}; std::memcpy(&a, x.ka, sizeof a); a.w[0] += 256u; std::memcpy(x.ka, &a, sizeof a); hit = true; } break;      // only check_quarters
        case 124: hit = N == 256u && what == "q_b" && pieces(x, 0, 512); break;
        case 50: hit = vals && lat(x, [](auto& a) { a.lat += 1ull << 36; }); break;
        case 51: hit = vals && lat(x, [](auto& a) { a.scratch += 1ull << 36; }); break;
        case 52: hit = vals && lat(x, [](auto& a) { a.count += 1ull << 36; }); break;
        case 53: hit = vals && lat(x, [](auto& a) { a.e -= 1ull << 36; }); break;
        case 54: hit = vals && lat(x, [](auto& a) { a.cache += 1ull << 36; }); break;
        case 55: if (vals) x.gx += 8u, hit = true; break;
        case 80: hit = what == "index k" && x.layer == 0u; if (hit) { pf::DiagKA a{}; std::memcpy(&a, x.ka, sizeof a); a.flags[0] ^= 1u; std::memcpy(x.ka, &a, sizeof a); } break;
        case 81: hit = what == "engram kv"; if (hit) { pf::DiagKA a{}; std::memcpy(&a, x.ka, sizeof a); a.flags[0] ^= 1u; std::memcpy(x.ka, &a, sizeof a); } break;
        case 82: hit = what == "router+rd+sh_gu"; if (hit) { pf::DiagKA a{}; std::memcpy(&a, x.ka, sizeof a); a.flags[3] ^= 1u; std::memcpy(x.ka, &a, sizeof a); } break;
        case 79: if (what == "expert act") { const pf::Launch y = x; l.insert(l.begin() + long(i), y); hit = true; } break;      // one too many
        default: { static const char* const gone[] = {"q_b", "values", "out", "routed up", "shared down", "site attn", "site ffn", "index k", "engram kv", "dense gate+up", "dense down", "k_b", "combine", "expert down", "exchange ffn", "site head", "close"};
            if ((k >= 90 && k < 110) || k == 125 || k == 126) return;      // 127, 128 below
            if (k < 60 || k >= 60 + int(std::size(gone))) die("no such plant");
            if (what == gone[k - 60]) { l.erase(l.begin() + long(i)); hit = true; } break; }
        }
        if (hit) { static bool said = false; if (!said) std::printf("PLANTED %d at position %u, layer %u: %s\n", k, pos, unsigned(x.layer), what.c_str()), said = true; return; }
    }
}
''' + h, 1)
D = 'static uint32_t g_now_way = 0;\n' + '''static void dump26(const std::vector<pf::Launch>& l, uint32_t c, uint32_t pos) {
    const char* d = std::getenv("VJ_DUMP26"); if (!d) return; static std::map<std::string, std::FILE*> files; std::FILE*& f = files[kWays[g_now_way]]; if (!f && !(f = std::fopen((std::string(d) + "/" + kWays[g_now_way]).c_str(), "wb"))) die("dump");
    const auto w = [&](const void* p, size_t n) { if (std::fwrite(p, 1, n, f) != n) die("dump"); }; const uint64_t head[3] = {c, pos, l.size()}; w(head, sizeof head);
    for (const pf::Launch& x : l) { const uint32_t v[7] = {x.gx, x.gy, x.block, x.bytes, uint32_t(x.barrier), uint32_t(x.layer), uint32_t(x.kernel.size())}; w(v, sizeof v); w(x.kernel.data(), x.kernel.size()); w(x.what, std::strlen(x.what) + 1u); w(x.ka, x.bytes); }
    std::fflush(f);
}
'''
s = 'static void set_way(uint32_t way) {'; assert t.count(s) == 1
if DUMP: g = '    check_way(way);\n}'; assert t.count(g) == 1; t = t.replace(g, '    g_now_way = way;\n' + g)
else:
    g = '    check_way(way);\n}'; assert t.count(g) == 1
    t = t.replace(g, '''    g_now_way = way; if (const char* e = std::getenv("VJ_PLANT26")) if (const int k = std::atoi(e); k >= 90 && k <= 101 && (way == 26u || way >= 29u)) {
        bool* const s[] = {&pf::wide_experts, &pf::joined_sites, &pf::same_products, &pf::same_dense, &pf::attend_form, &pf::small_launches, &pf::same_latents, &pf::same_rest, &pf::relay_exchange, &lean, &pf::rows128, &rows256_on}; bool& v = *s[k - 90]; v = !v; std::printf("PLANTED %d switch turned over\\n", k); }
    check_way(way);\n}''')
t = t.replace(s, D + s)
if not DUMP:      # 126: behind check_rows128, so that check_latents alone sees today's kernel in a batch of 128 rows; every message says which thread made the list
    g = ' check_attend(l, pos, batch, print);'; assert t.count(g) == 1
    t = t.replace(g, ''' if (const char* e = std::getenv("VJ_PLANT26"); e && std::atoi(e) == (batch == 256u ? 126 : 125) && pos >= 128u && pf::rows128) for (pf::Launch& x : l) if (x.kernel == "vj_hy41_pre_same_vals_window") { x.kernel = "vj_hy41_pre_values_v2"; std::printf("PLANTED 125/126 at position %u, layer %u: latents\\n", pos, unsigned(x.layer)); break; }''' + g)
    g = 'static void plant26('; assert t.count(g) == 1; t = t.replace(g, '#include <unistd.h>\n#include <sys/syscall.h>\nstatic const char* made() { return syscall(SYS_gettid) == getpid() ? "main thread" : "read-ahead thread"; }\n' + g)
    n = t.count('PLANTED 125/126 at position %u, layer %u: latents\\n", pos, unsigned(x.layer))'); assert n == 1, n
    t = t.replace('PLANTED 125/126 at position %u, layer %u: latents\\n", pos, unsigned(x.layer))', 'PLANTED 125/126 at position %u, layer %u: latents, %s\\n", pos, unsigned(x.layer), made()), std::fflush(stdout)')
    g = '"PLANTED %d at position %u, layer %u: %s\\n", k, pos, unsigned(x.layer), what.c_str())'; assert t.count(g) == 1
    t = t.replace(g, '"PLANTED %d at position %u, layer %u: %s, %s\\n", k, pos, unsigned(x.layer), what.c_str(), made()), std::fflush(stdout)')
open(f, 'w').write(t)
