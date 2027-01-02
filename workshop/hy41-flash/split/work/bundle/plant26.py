#!/usr/bin/env python3
"""plant26.py FILE   puts planted mistakes into a COPY of the engine source: VJ_PLANT26=K changes one launch of the list, 1 to 49 before the list checks, 50 on after them (address check). Never in the engine that is measured."""
import sys
f = sys.argv[1]; assert '/split10/mut/' in f; t = open(f).read()
a = 'auto l = prefill_list_raw(c, pos, batch, layers, scale, tag, all_logits, rn, w, b, peers, more); check_experts('; b = 'check_latents(l, pos, print); return l;'; h = 'static std::vector<pf::Launch> prefill_list(uint32_t c,'
assert t.count(a) == 1 and t.count(b) == 1 and t.count(h) == 1
t = t.replace(a, a.replace('check_experts(', 'plant26(l, pos, false); check_experts(')).replace(b, 'check_latents(l, pos, print); plant26(l, pos, true); return l;')
t = t.replace(h, r'''static void plant26(std::vector<pf::Launch>& l, uint32_t pos, bool after) {
    const char* e = std::getenv("VJ_PLANT26"); const int k = e ? std::atoi(e) : 0; if (!k || (k >= 50) != after) return;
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
        case 30: hit = pos == 128u && swap(x.kernel, "vj_hy41_pre_same_vals_window", "vj_hy41_pre_values_v2"); break;
        case 31: hit = pos == 1856u && swap(x.kernel, "vj_hy41_pre_same_vals_sparse", "vj_hy41_pre_values_v2"); break;
        case 32: hit = pos == 64u && swap(x.kernel, "vj_hy41_pre_values_v2", "vj_hy41_pre_same_vals_window"); break;
        case 33: hit = vals && lat(x, [](auto& a) { a.chunk_w += 64u; }); break;
        case 34: if (vals) { l.erase(l.begin() + long(i)); hit = true; } break;
        case 35: hit = what == "latents" && pos == 256u && swap(x.kernel, "vj_hy41_pre_values_v2", "vj_hy41_pre_same_vals_window"); break;      // for the way without the new latents
        case 50: hit = vals && lat(x, [](auto& a) { a.lat += 1ull << 36; }); break;
        case 51: hit = vals && lat(x, [](auto& a) { a.scratch += 1ull << 36; }); break;
        case 52: hit = vals && lat(x, [](auto& a) { a.count += 1ull << 36; }); break;
        case 53: hit = vals && lat(x, [](auto& a) { a.e -= 1ull << 36; }); break;
        case 54: hit = vals && lat(x, [](auto& a) { a.cache += 1ull << 36; }); break;
        case 55: if (vals) x.gx += 8u, hit = true; break;
        default: die("no such plant");
        }
        if (hit) { static bool said = false; if (!said) std::printf("PLANTED %d at position %u, layer %u: %s\n", k, pos, unsigned(x.layer), what.c_str()), said = true; return; }
    }
}
''' + h)
open(f, 'w').write(t)
