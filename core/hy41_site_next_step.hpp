// SPDX-License-Identifier: AGPL-3.0-only
// Launch lists for core/hy41_site_next.hpp: after site_send_plan with lines and site_wire_plan, and after lin_patch.
#pragma once
#include "core/hy41_lin_step.hpp"
#include "core/hy41_site4.hpp"
#include "core/hy41_site_next.hpp"
#include <vector>
namespace vegajet::hy41 {
inline bool is_site_next(const char* k) { return !std::strcmp(k, "vj_hy41_site_in4"); }
inline bool site_next_pair(const Launch& site, const Launch& in4, Launch& joined) {
    LinInKA p; SiteIn4KA k{};
    if (!site.kernel || std::strcmp(site.kernel, "vj_hy41_site4_send64_mix") || site.bytes != sizeof(SiteKA) || site.gx != kSiteSendGroups || site.gy != 1u ||
        site.block != 2u * kSiteThreads || !lin_detail::get(in4, "vj_hy41_lin_in4", p) || in4.block != 256u) return false;
    std::memcpy(&k.site, site.ka, sizeof k.site);
    const HcSiteKA& s = k.site.s; const Q8sInKA& q = p.in;
    if (q.x != s.out || !q.nseg || q.nseg > 4u || in4.gx != q.wg_end[q.nseg - 1u] || in4.gx > 60u - kSiteSendGroups || k.site.sync % 64u || !p.d || !p.qd) return false;
    // A sending group may still read the partial sum when the product stores.
    const auto apart = [&](uint64_t at, uint64_t n) { return at && (at + n <= s.partial || s.partial + 3ull * kCells * 4u <= at); };
    for (uint32_t i = 0, from = 0; i < q.nseg; from = q.wg_end[i++]) {
        if (q.wg_end[i] <= from || !apart(q.y[i], (q.wg_end[i] - from) * 256ull)) return false;
        k.w[i] = q.w[i], k.y[i] = q.y[i], k.end[i] = uint8_t(q.wg_end[i]);
    }
    if (!apart(p.qd, kLinQd * 4ull)) return false;
    for (uint32_t i = q.nseg; i < 4u; ++i) k.end[i] = 255u;
    k.nseg = q.nseg, k.d = p.d, k.qd = p.qd;
    joined = site;
    joined.kernel = "vj_hy41_site_in4", joined.what = "site attn+q_a+kv_a", joined.gx = kSiteSendGroups + in4.gx, joined.bytes = sizeof k;
    std::memcpy(joined.ka, &k, sizeof k);
    return true;
}
// The two launches it stands for, for the address check; and the line of its own behind the sums.
inline bool site_next_split(const Launch& x, Launch& site, Launch& in4, uint64_t& ready) {
    if (!x.kernel || !is_site_next(x.kernel) || x.bytes != sizeof(SiteIn4KA) || x.gy != 1u || x.block != 2u * kSiteThreads || x.gx <= kSiteSendGroups || x.gx > 60u) return false;
    SiteIn4KA k; std::memcpy(&k, x.ka, sizeof k);
    if (!k.nseg || k.nseg > 4u || k.end[k.nseg - 1u] != x.gx - kSiteSendGroups || k.site.sync % 64u) return false;
    LinInKA p{}; p.in.x = k.site.s.out, p.in.nseg = k.nseg, p.d = k.d, p.qd = k.qd;
    for (uint32_t i = 0; i < 4u; ++i) p.in.wg_end[i] = i < k.nseg ? k.end[i] : 0xffffffffu, p.in.w[i] = k.w[i], p.in.y[i] = k.y[i];
    site = in4 = x;
    site.kernel = "vj_hy41_site4_send64_mix", site.gx = kSiteSendGroups, site.bytes = sizeof k.site;
    lin_detail::put(in4, "vj_hy41_lin_in4", x.what, x.gx - kSiteSendGroups, 256u, p);
    ready = k.site.sync + kReadyAt;
    return true;
}
// Both launches of a pair and the one behind it must have their barriers: nothing else runs beside the new one. count: pairs made.
template <class List> inline bool site_next_list(List& list, uint32_t& count) {
    List v; v.reserve(list.size()); count = 0;
    for (size_t i = 0; i < list.size(); ++i) {
        auto p = list[i]; Launch j{};
        if (i + 1u < list.size() && p.barrier && list[i + 1u].barrier && (i + 2u >= list.size() || list[i + 2u].barrier) && site_next_pair(p.x, list[i + 1u].x, j))
            p.x = j, p.covers += list[++i].covers, ++count;
        v.push_back(p);
    }
    if (!count) return false;
    list = std::move(v);
    return true;
}
}  // namespace vegajet::hy41
