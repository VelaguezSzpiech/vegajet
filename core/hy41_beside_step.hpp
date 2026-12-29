// SPDX-License-Identifier: AGPL-3.0-only
// Launch lists for core/hy41_beside.hpp: the gate matrix moves from the first launch of an attention half into the launch of the attention core.
#pragma once
#include "core/hy41_beside.hpp"
#include "core/hy41_q8s_switch.hpp"
#include "core/hy41_slice.hpp"
#include <cstring>
#include <vector>
namespace vegajet::hy41 {
struct BesideOpts {
    uint64_t tmp = 0, done = 0;        // kBesideTmpBytes; kBesideDoneBytes, zero once
    uint64_t tr[kLayers] = {};         // sparse layers: kBesideTrBytes each, filled by beside_transpose_launch after loading
    uint32_t sub = 0;                  // position blocks per core group, 0: chosen
    uint32_t early_win = 0, early_spr = 0;   // gate tiles that stay in the first launch
    bool own_win = false, own_spr = false;   // the whole gate stays there; core (and index_store) as a launch of their own
};
inline bool beside_transpose_launch(uint64_t value, uint64_t gate, uint64_t dst, uint16_t layer, Launch& out) {
    if (!value || !gate || !dst) return false;
    const TransposeKA a{value, gate, dst};
    out = {};
    out.kernel = "vj_hy41_beside_transpose"; out.gx = out.gy = 1u; out.block = 256u; out.bytes = sizeof a; out.layer = layer; out.what = "transpose index";
    std::memcpy(out.ka, &a, sizeof a);
    return true;
}
// in4: q8s_in4 with q_a, kv_a, gate (, index_k). attend: the plain or the slice launch. store: index_store of a sparse layer below kMirrored, or null.
inline bool beside_launches(const Launch& in4, const Launch& attend, const Launch* store, const BesideOpts& o, Launch& small, Launch& both) {
    if (!in4.kernel || std::strcmp(in4.kernel, "vj_hy41_q8s_in4") || in4.gy != 1u || in4.bytes != sizeof(Q8sInKA) || in4.layer >= kLayers) return false;
    const bool sp = is_sparse(in4.layer);
    Q8sInKA in;
    std::memcpy(&in, in4.ka, sizeof in);
    if (in.nseg != (sp ? 4u : 3u) || in.wg_end[0] != kQRank / 64u || in.wg_end[1] != in.wg_end[0] + kKvRow / 64u || in.wg_end[2] <= in.wg_end[1] ||
        in4.gx != in.wg_end[in.nseg - 1u] || (sp && in.wg_end[3] != in.wg_end[2] + kIdxDim / 64u)) return false;
    if (!attend.kernel || attend.layer != in4.layer || attend.gy != 1u) return false;
    AttendKA a;
    if (!std::strcmp(attend.kernel, "vj_hy41_attend") && attend.bytes == sizeof a) std::memcpy(&a, attend.ka, sizeof a);
    else if (!std::strcmp(attend.kernel, "vj_hy41_slice") && attend.bytes == sizeof(SliceKA)) { SliceKA s; std::memcpy(&s, attend.ka, sizeof s); a = s.a; }
    else return false;
    if (a.sparse != uint32_t(sp) || bool(store) != sp) return false;
    BesideKA b;
    if (!beside_plan(a, o.tmp, o.done, o.sub, b)) return false;
    const uint32_t tiles = in.wg_end[2] - in.wg_end[1], early = sp ? o.early_spr : o.early_win;
    const bool own = sp ? o.own_spr : o.own_win;
    if (tiles * 64u != a.nh * kHeadDim || early >= tiles) return false;
    if (!own) b.x = in.x, b.gate_w = in.w[2] + uint64_t(early) * 48u * kQ8sRec, b.gate_y = in.y[2] + early * 256ull, b.gate_tiles = tiles - early;
    if (sp) {
        IndexStoreKA s;
        if (!store->kernel || std::strcmp(store->kernel, "vj_hy41_index_store") || store->layer != in4.layer || store->bytes != sizeof s) return false;
        std::memcpy(&s, store->ka, sizeof s);
        if (s.reset_sync || s.pos != a.pos || !o.tr[in4.layer] || s.ik != in.y[3]) return false;
        b.store = 1u; b.ik = s.ik; b.k_norm = s.k_norm; b.tr = o.tr[in4.layer]; b.ape = s.ape; b.c_norm = s.c_norm; b.pool_rope = s.pool_rope;
        b.raw = s.raw; b.keys = s.keys; b.screen = s.screen;
    }
    Q8sInKA q{};
    q.x = in.x;
    for (uint32_t i = 0; i < kQ8sMaxSeg; ++i) q.wg_end[i] = 0xffffffffu;
    uint32_t wg = 0;
    const auto seg = [&](uint32_t i, uint32_t n) { q.w[q.nseg] = in.w[i]; q.y[q.nseg] = in.y[i]; q.wg_end[q.nseg++] = wg += n; };
    seg(0, kQRank / 64u); seg(1, kKvRow / 64u);
    if (sp) seg(3, kIdxDim / 64u);
    if (early) seg(2, early);
    small = in4;
    small.gx = wg; small.what = sp ? "q_a+kv_a+index_k" : "q_a+kv_a";
    std::memcpy(small.ka, &q, sizeof q);
    if (own) small = in4;
    both = attend;
    static_assert(sizeof b <= sizeof both.ka);
    both.kernel = "vj_hy41_beside"; both.gx = b.core + b.store + b.gate_tiles; both.gy = 1u; both.block = 256u; both.bytes = sizeof b;
    both.what = own ? (sp ? "attend+index store" : "attend") : sp ? "attend+gate+index store" : "attend+gate";
    std::memset(both.ka, 0, sizeof both.ka);
    std::memcpy(both.ka, &b, sizeof b);
    return true;
}
// Rewrites a complete q8s list (elements .x Launch, .barrier, .covers) or leaves it as it was and returns false.
template <class List> inline bool beside_patch(List& target, uint32_t layers, const BesideOpts& o) {
    if (!layers || layers > kLayers) return false;
    List list = target, out;
    out.reserve(list.size());
    std::vector<uint8_t> seen(layers, 0), drop(list.size(), 0);
    for (size_t i = 0; i < list.size(); ++i) {
        if (drop[i]) continue;
        out.push_back(list[i]);
        const Launch& x = list[i].x;
        if (!x.kernel || std::strcmp(x.kernel, "vj_hy41_q8s_in4")) continue;
        const uint32_t l = x.layer;
        if (l >= layers || seen[l]) return false;
        const Launch *attend = nullptr, *store = nullptr;
        size_t at = 0, fold = 0;
        uint32_t covers = 0;
        for (size_t j = i + 1; j < list.size() && list[j].x.layer == l; ++j) {
            const char* k = list[j].x.kernel;
            if (!std::strcmp(k, "vj_hy41_index_store")) { if (store) return false; store = &list[j].x; drop[j] = 1; covers += list[j].covers; }
            else if (!std::strcmp(k, "vj_hy41_attend") || !std::strcmp(k, "vj_hy41_slice")) { if (attend) return false; attend = &list[j].x; at = j; }
            else if (!std::strcmp(k, "vj_hy41_slice_fold")) { if (fold) return false; fold = j; drop[j] = 1; covers += list[j].covers; }
            else if (!std::strcmp(k, "vj_hy41_values") || !std::strcmp(k, "vj_hy41_q8s_val")) break;
        }
        if (!attend || (fold && fold != at + 1)) return false;
        Launch small, both;
        if (!beside_launches(x, *attend, store, o, small, both)) return false;
        out.back().x = small;
        list[at].x = both;
        list[at].covers += covers;
        list[at].barrier = true;
        seen[l] = 1;
    }
    for (uint32_t l = 0; l < layers; ++l) if (!seen[l]) return false;
    target = std::move(out);
    return true;
}
}  // namespace vegajet::hy41
