// SPDX-License-Identifier: AGPL-3.0-only
// @trips: kernels of the one-row step with fewer trips to memory one after the other, or without work nobody reads (ops/kernels/vj_hy41_trips.hip):
// same groups, arguments and bits.
#pragma once
#include "core/hy41_ffn_abi.hpp"
#include "core/hy41_layout.hpp"
#include "core/hy41_lin.hpp"
#include "ops/kernels/hy41/vj_hy41_q8s_attn_abi.hpp"
#include <cstring>
namespace vegajet::hy41 {
struct TripsName { const char *base, *trips; uint32_t block, bytes; };
inline const TripsName* trips_names(uint32_t& n) {
    static const TripsName all[] = {{"vj_hy41_lin_in4", "vj_hy41_lin_in4_t", 256u, sizeof(LinInKA)}, {"vj_hy41_hc_site", "vj_hy41_close_t", 1024u, sizeof(HcSiteKA)},
        {"vj_hy41_q8s_val", "vj_hy41_q8s_val_t", 256u, sizeof(ValuesKA)}, {"vj_hy41_argmax", "vj_hy41_argmax_t", 1024u, sizeof(ArgmaxKA)},
        {"vj_hy41_engram_parallel", "vj_hy41_engram_parallel_t", 1024u, sizeof(EngramKA)}, {"vj_hy41_engram_rows", "vj_hy41_engram_rows_t", 256u, sizeof(EngramKA)}};
    n = 6u; return all;
}
inline const char* trips_base(const char* k) {                    // the kernel that a new one stands for, or null: every check of the old one holds for it
    if (!std::strcmp(k, "vj_hy41_engram_parallel_g")) return "vj_hy41_engram_parallel";
    if (!std::strcmp(k, "vj_hy41_lin_in16")) return "vj_hy41_lin_in4";
    if (!std::strcmp(k, "vj_hy41_site_en_mix_t")) return "vj_hy41_site_en_mix";         // engram2, ops/kernels/vj_hy41_engram2_trips.hip
    if (!std::strcmp(k, "vj_hy41_site_engram_t")) return "vj_hy41_site_engram";
    uint32_t n; const TripsName* t = trips_names(n);
    for (uint32_t i = 0; i < n; ++i) if (!std::strcmp(k, t[i].trips)) return t[i].base;
    return nullptr;
}
inline uint32_t trips_block(const char* k, uint32_t block) { return std::strcmp(k, "vj_hy41_lin_in16") ? block : block == 1024u ? 256u : 0u; }      // group size of the base kernel; 0: refused
// The launch at i is an exchange without a mixing behind it, and `out` is written again, whole, by a site without exchange before any launch names it.
template <class List> inline bool close_only(const List& list, size_t i) {
    HcSiteKA a, b; std::memcpy(&a, list[i].x.ka, sizeof a);
    if (a.mixes || a.M != 1u || a.sent || !a.partial || !a.ex.status || !a.ex.tag || a.ex.card >= kCards) return false;
    for (uint32_t c = 0; c < kCards; ++c) if (c != a.ex.card && (!a.ex.tx[c] || !a.ex.rx[c])) return false;
    while (++i < list.size()) {
        const Launch& x = list[i].x;
        if (!std::strcmp(x.kernel, "vj_hy41_site") && x.bytes >= sizeof b) { std::memcpy(&b, x.ka, sizeof b); if (b.out == a.out && !b.partial && b.mixes == 8u && b.M == 1u) return true; }
        for (uint32_t o = 0; o + 8u <= x.bytes; o += 8u) { uint64_t v; std::memcpy(&v, x.ka + o, 8); if (v >= a.out && v < a.out + kDim * 4ull) return false; }
    }
    return false;
}
inline bool en2_site(const char* k) { return k && !std::strncmp(k, "vj_hy41_site_engram", 19); }      // core/hy41_engram2_step.hpp
// Last change of a list. False and the list untouched: not one lin_in4 and values for every layer, one argmax, as many Engram rows as mixings and closes, or a close whose `out` is read.
template <class List> inline bool trips_patch(List& target, uint32_t layers) {
    List list = target;
    uint32_t n, seen[6] = {}; const TripsName* t = trips_names(n);
    for (auto& p : list) for (uint32_t i = 0; i < n; ++i) if (p.x.kernel && !std::strcmp(p.x.kernel, t[i].base)) {
        if (i == 1u && !close_only(list, size_t(&p - &list[0]))) break;      // the site before the head stays as it is
        if (p.x.block != t[i].block || p.x.bytes != t[i].bytes || p.x.gy != 1u) return false;
        p.x.kernel = t[i].trips, ++seen[i];
        break;
    }
    uint32_t en2 = 0; for (const auto& p : list) en2 += en2_site(p.x.kernel);     // engram2: its site launch does the work of close and mixing, only the rows are left
    if (seen[0] != layers || seen[2] != layers || seen[3] != 1u || !seen[5] || seen[4] + en2 != seen[5] || seen[1] != seen[4] || (en2 && seen[4])) return false;
    uint32_t mix = 0;
    if (en2) for (auto& p : list) { if (!std::strcmp(p.x.kernel, "vj_hy41_site_en_mix")) p.x.kernel = "vj_hy41_site_en_mix_t", ++mix; else if (!std::strcmp(p.x.kernel, "vj_hy41_site_engram")) p.x.kernel = "vj_hy41_site_engram_t"; else if (!std::strcmp(p.x.kernel, "vj_hy41_site_engram_x")) ++mix; }      // engram3 has no mix and one form only
    if (mix != en2) return false;
    target = std::move(list);
    return true;
}
// @in16, after trips_patch: q_a | kv_a (| index_k) with sixteen waves a group instead of four (vj_hy41_lin_in16 in ops/kernels/vj_hy41_rmi.hip).
template <class List> inline bool in16_patch(List& list, uint32_t layers) {
    uint32_t seen = 0;
    // rmi_in selects from only three segments. Sparse early gate tiles
    // following index_k form a fourth segment; the kernel would return
    // without writing even q_a. Reject before modifying any launch.
    for (const auto& p : list) if (p.x.kernel && !std::strcmp(p.x.kernel, "vj_hy41_lin_in4_t")) {
        LinInKA a;
        if (p.x.block != 256u || p.x.bytes != sizeof a) return false;
        std::memcpy(&a, p.x.ka, sizeof a);
        if (a.in.nseg < 2u || a.in.nseg > 3u) return false;
        ++seen;
    }
    if (seen != layers) return false;
    for (auto& p : list) if (p.x.kernel && !std::strcmp(p.x.kernel, "vj_hy41_lin_in4_t")) p.x.kernel = "vj_hy41_lin_in16", p.x.block = 1024u;
    return true;
}
// @gate1, after trips_patch: the Engram mixing with each gate worked out once (ops/kernels/vj_hy41_engram_gate1.hip). With engram2 there is no such launch and nothing to do. False: neither.
template <class List> inline bool gate1_patch(List& list) {
    uint32_t seen = 0;
    for (auto& p : list) if (p.x.kernel && !std::strcmp(p.x.kernel, "vj_hy41_engram_parallel_t")) p.x.kernel = "vj_hy41_engram_parallel_g", ++seen; else if (en2_site(p.x.kernel)) ++seen;
    return seen != 0u;
}
}  // namespace vegajet::hy41
