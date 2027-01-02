// SPDX-License-Identifier: AGPL-3.0-only
// Arm form @join: the mixing sites run inside the launch of the product in front of them. Apply it to the finished list, after q8s_step_patch.
//   out (vj_hy41_q8s_one_l8 / _l16) + site ffn (vj_hy41_site4)     -> vj_hy41_q8s_site8 / 16     42 per step
//   ffn out (vj_hy41_q8_row1_nb8)   + site attn (vj_hy41_site4)    -> vj_hy41_ffn_out_site       37 per step (not before Engram layers and the head)
// All or nothing: a list with any other count is refused. The first launch of the list sets the tile counters to zero, side by side with `begin`,
// so that no state of an earlier step, also a broken one, is left.
#pragma once
#include "core/hy41_out_site.hpp"
#include "ops/kernels/hy41/vj_hy41_q8s_attn_abi.hpp"
#include <vector>
namespace vegajet::hy41 {
constexpr unsigned kJoinedOut = kLayers, kJoinedFfn = 37;
inline bool is_site_join(const char* k) { return !std::strcmp(k, "vj_hy41_q8s_site8") || !std::strcmp(k, "vj_hy41_q8s_site16") || !std::strcmp(k, "vj_hy41_ffn_out_site"); }

inline bool q8s_site_pair(const Launch& out, const Launch& site, uint64_t counters, Launch& joined) {
    if (!out.kernel || !site.kernel || !out.what || !site.what || std::strcmp(out.what, "out") || std::strcmp(site.what, "site ffn") || out.layer != site.layer ||
        std::strcmp(site.kernel, "vj_hy41_site4") || site.bytes != sizeof(SiteKA) || site.gx != kSiteGroups || site.gy != 1u || site.block != kSiteThreads ||
        out.bytes != sizeof(Q8sOneKA) || out.gx != kQ8sSiteGrid || out.gy != 1u || !counters || counters % 4u) return false;
    const bool wide = !std::strcmp(out.kernel, "vj_hy41_q8s_one_l16");
    if ((!wide && std::strcmp(out.kernel, "vj_hy41_q8s_one_l8")) || out.block != (wide ? 1024u : 512u)) return false;
    Q8sOneKA q{};
    Q8sSiteKA k{};
    std::memcpy(&q, out.ka, sizeof q), std::memcpy(&k.site, site.ka, sizeof k.site);
    if (q.mode != kQ8sStore || q.tmp || q.rows != kDim || !q.cols || q.cols % 64u || !q.w || !q.x || q.y != k.site.s.partial || k.site.s.sent || !k.site.s.ex.tag) return false;
    k.w = q.w, k.x = q.x, k.counters = counters, k.recs = q.cols / 64u;
    joined = {};
    joined.kernel = wide ? "vj_hy41_q8s_site16" : "vj_hy41_q8s_site8", joined.what = "out+site ffn", joined.layer = out.layer;
    joined.gx = kQ8sSiteGrid, joined.gy = 1u, joined.block = out.block, joined.bytes = sizeof k;
    std::memcpy(joined.ka, &k, sizeof k);
    return true;
}
// The two launches a joined one stands for, for the address check.
inline bool site_split(const Launch& x, Launch& product, Launch& site, uint64_t& counters) {
    if (!x.kernel || !is_site_join(x.kernel) || x.gy != 1u) return false;
    SiteKA s{};
    product = x;
    if (!std::strcmp(x.kernel, "vj_hy41_ffn_out_site")) {
        OutSiteKA k{};
        if (x.bytes != sizeof k || x.gx != kOutSiteGrid || x.block != kSiteThreads) return false;
        std::memcpy(&k, x.ka, sizeof k);
        Q8Args q{};
        uint32_t groups = 0;
        if (!q8_plan({{kDim, 1, kQ8Store, kFmtQ8, k.w, k.x, k.site.s.partial}}, 8, kOutSiteGrid, q, groups)) return false;
        product.kernel = "vj_hy41_q8_row1_nb8", product.gx = groups, product.block = 128u, product.bytes = sizeof q, std::memcpy(product.ka, &q, sizeof q);
        s = k.site, counters = k.counters;
    } else {
        Q8sSiteKA k{};
        const bool wide = !std::strcmp(x.kernel, "vj_hy41_q8s_site16");
        if (x.bytes != sizeof k || x.gx != kQ8sSiteGrid || x.block != (wide ? 1024u : 512u)) return false;
        std::memcpy(&k, x.ka, sizeof k);
        const Q8sOneKA q{k.w, k.x, k.site.s.partial, 0u, kDim, k.recs * 64u, kQ8sStore, 0u};
        product.kernel = wide ? "vj_hy41_q8s_one_l16" : "vj_hy41_q8s_one_l8", product.bytes = sizeof q, std::memcpy(product.ka, &q, sizeof q);
        s = k.site, counters = k.counters;
    }
    site = x, site.kernel = "vj_hy41_site4", site.gx = kSiteGroups, site.block = kSiteThreads, site.bytes = sizeof s, std::memcpy(site.ka, &s, sizeof s);
    return counters && !(counters % 4u) && !s.s.sent && s.s.partial;
}
template <class PlacedT>
inline bool site_join_list(std::vector<PlacedT>& list, uint64_t counters) {
    std::vector<PlacedT> v;
    unsigned outs = 0, ffns = 0;
    if (list.size() < 2u || !list[1].barrier || !counters || !list[0].x.what || std::strcmp(list[0].x.what, "begin")) return false;
    v.push_back(list[0]);
    CopyKA z{counters, 0u, kOutSiteCounterBytes / 4u};
    v[0].x = {}, v[0].x.kernel = "vj_hy41_copy", v[0].x.what = "zero counters", v[0].x.gx = v[0].x.gy = 1u, v[0].x.block = 256u, v[0].x.bytes = sizeof z, v[0].x.layer = list[0].x.layer;
    v[0].barrier = true, v[0].covers = 0;
    std::memcpy(v[0].x.ka, &z, sizeof z);
    for (size_t i = 0; i < list.size(); ++i) {
        PlacedT p = list[i];
        if (!i) p.barrier = false;                               // begin and the counters have no address in common; the next launch waits for both
        // The mixer starts as soon as its tile is done, so nothing else may run beside the pair: both barriers, and one on the launch after it.
        if (i + 1u < list.size() && p.barrier && list[i + 1u].barrier && (i + 2u >= list.size() || list[i + 2u].barrier)) {
            Launch j{};
            const bool a = q8s_site_pair(p.x, list[i + 1u].x, counters, j), f = !a && out_site_pair(p.x, list[i + 1u].x, counters, j);
            if (a || f) { p.x = j, p.covers += list[i + 1u].covers, outs += a, ffns += f, ++i; }
        }
        v.push_back(p);
    }
    if (outs != kJoinedOut || ffns != kJoinedFfn) return false;
    list.swap(v);
    return true;
}
}  // namespace vegajet::hy41
