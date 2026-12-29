// SPDX-License-Identifier: AGPL-3.0-only
// Launch lists for core/hy41_lin.hpp: the first five launches of an attention half with +beside become three.
#pragma once
#include "core/hy41_beside_step.hpp"
#include "core/hy41_lin.hpp"
#include <vector>
namespace vegajet::hy41 {
struct LinOpts { uint64_t qd = 0, part = 0; bool want_qr = false; };      // f32[kLinQd], f32[kMaxHeads][kLinRow]; want_qr: another launch reads qr
namespace lin_detail {
template <class KA> inline bool get(const Launch& x, const char* name, KA& a) {
    if (!x.kernel || std::strcmp(x.kernel, name) || x.bytes != sizeof a || x.gy != 1u) return false;
    std::memcpy(&a, x.ka, sizeof a);
    return true;
}
template <class KA> inline void put(Launch& x, const char* name, const char* what, uint32_t gx, uint32_t block, const KA& a) {
    static_assert(sizeof a <= sizeof x.ka);
    x.kernel = name; x.what = what; x.gx = gx; x.gy = 1u; x.block = block; x.bytes = sizeof a;
    std::memset(x.ka, 0, sizeof x.ka);
    std::memcpy(x.ka, &a, sizeof a);
}
}  // namespace lin_detail
// in4 (q_a, kv_a, index_k), query_norm, q_b, k_b, beside of one layer -> three launches
inline bool lin_launches(const Launch& in4, const Launch& norm, const Launch& q_b, const Launch& k_b, const Launch& core, const LinOpts& o, Launch out[3]) {
    Q8sInKA in; QueryNormKA n; Q8sOneKA q; AbsorbKA k; BesideKA b;
    if (!lin_detail::get(in4, "vj_hy41_q8s_in4", in) || !lin_detail::get(norm, "vj_hy41_query_norm", n) || !lin_detail::get(q_b, "vj_hy41_q8s_one_f8x2", q) ||
        !lin_detail::get(k_b, "vj_hy41_q8s_kb_loop", k) || !lin_detail::get(core, "vj_hy41_beside", b) || !o.qd || !o.part) return false;
    if (norm.layer != in4.layer || q_b.layer != in4.layer || k_b.layer != in4.layer || core.layer != in4.layer) return false;
    if (in.wg_end[0] != kQRank / 64u || in.wg_end[1] != in.wg_end[0] + kKvRow / 64u || n.qa != in.y[0] || n.kv != in.y[1] || q.x != n.qr || q.cols != kQRank ||
        q.mode != kQ8sStore || q.rows != k.nh * kHeadDim || k.q != q.y || b.qh != k.qh || b.nh != k.nh || b.pos != n.pos || b.sparse != n.sparse || k.rope != n.rope) return false;
    out[0] = in4; out[1] = q_b; out[2] = core;
    lin_detail::put(out[0], "vj_hy41_lin_in4", in4.what, in4.gx, 256u, LinInKA{in, n.qa_norm, o.qd});
    lin_detail::put(out[1], "vj_hy41_lin_qk", "q_b+k_b+norm", 4u * k.nh + 1u, 512u,
        LinQkKA{q.w, k.k_b, o.qd, k.rope, o.part, n.kv, n.kv_norm, n.cache, o.want_qr ? n.qa : 0u, o.want_qr ? n.qa_norm : 0u, o.want_qr ? n.qr : 0u, k.nh, n.pos, n.sparse, 0u});
    b.qh = o.part;
    lin_detail::put(out[2], "vj_hy41_lin_beside", core.what, core.gx, 256u, b);
    return true;
}
// Rewrites a finished +beside list (elements .x Launch, .barrier, .covers) or leaves it as it was and returns false. Before @card.
template <class List> inline bool lin_patch(List& target, uint32_t layers, uint64_t qd, uint64_t part) {
    if (!layers || layers > kLayers || !qd || !part) return false;
    List out;
    out.reserve(target.size());
    std::vector<uint8_t> seen(layers, 0);
    const auto uses = [](const Launch& x, uint64_t va) { for (uint32_t o = 0; o + 8u <= x.bytes; o += 8u) { uint64_t v; std::memcpy(&v, x.ka + o, 8); if (v == va) return true; } return false; };
    for (size_t i = 0; i < target.size();) {
        const Launch& x = target[i].x;
        if (!x.kernel || std::strcmp(x.kernel, "vj_hy41_q8s_in4")) { out.push_back(target[i++]); continue; }
        const uint32_t l = x.layer;
        if (l >= layers || seen[l]) return false;
        size_t end = i, at[5] = {i, 0, 0, 0, 0};
        const char* names[5] = {"vj_hy41_q8s_in4", "vj_hy41_query_norm", "vj_hy41_q8s_one_f8x2", "vj_hy41_q8s_kb_loop", "vj_hy41_beside"};
        for (; end < target.size() && target[end].x.layer == l && !at[4]; ++end)
            for (unsigned k = 1; k < 5u; ++k) if (!std::strcmp(target[end].x.kernel, names[k])) { if (at[k] || (!at[k - 1u] && k > 1u)) return false; at[k] = end; }
        if (!at[4]) return false;
        QueryNormKA n; AbsorbKA a;
        if (!lin_detail::get(target[at[1]].x, names[1], n) || !lin_detail::get(target[at[3]].x, names[3], a)) return false;
        LinOpts o; o.qd = qd; o.part = part;
        // Who else reads what is no longer made? qr is still made if asked for, q and the whole query are not.
        for (size_t j = i; j < target.size() && target[j].x.layer == l; ++j) {
            if (j == at[1] || j == at[2] || j == at[3] || j == at[4]) continue;
            if (uses(target[j].x, a.q) || uses(target[j].x, a.qh)) return false;
            if (uses(target[j].x, n.qr)) { if (j < at[1]) return false; o.want_qr = true; }
        }
        Launch y[3];
        if (!lin_launches(target[at[0]].x, target[at[1]].x, target[at[2]].x, target[at[3]].x, target[at[4]].x, o, y)) return false;
        for (size_t j = i; j < end; ++j) {
            if (j == at[2] || j == at[3]) continue;
            auto p = target[j];                                          // the second launch takes the place of query_norm: its readers follow it
            if (j == at[0]) p.x = y[0];
            if (j == at[1]) p.x = y[1], p.covers += target[at[2]].covers + target[at[3]].covers, p.barrier = true;
            if (j == at[4]) p.x = y[2], p.barrier = true;
            out.push_back(p);
        }
        if (at[1] + 1u < end && !target[at[1] + 1u].barrier) return false;
        seen[l] = 1;
        i = end;
    }
    for (uint32_t l = 0; l < layers; ++l) if (!seen[l]) return false;
    target = std::move(out);
    return true;
}
// @wide: vj_hy41_lin_in4 with twice the waves a group (ops/kernels/vj_hy41_lin_wide.hip): same groups, arguments and bits. Last change of a list; 0: nothing to change.
template <class List> inline uint32_t lin_wide_patch(List& list) {
    uint32_t n = 0;
    for (auto& p : list) if (p.x.kernel && !std::strcmp(p.x.kernel, "vj_hy41_lin_in4")) {
        if (p.x.block != 256u || p.x.bytes != sizeof(LinInKA) || p.x.gy != 1u) return 0;
        p.x.kernel = "vj_hy41_lin_in4_w8", p.x.block = 512u, ++n;
    }
    return n;
}
// @query: the attention core that asks for its query in one trip (ops/kernels/vj_hy41_lin_query.hip): same groups, arguments and bits. 0: nothing to change.
template <class List> inline uint32_t lin_query_patch(List& list) {
    uint32_t n = 0;
    for (auto& p : list) if (p.x.kernel && !std::strcmp(p.x.kernel, "vj_hy41_lin_beside")) {
        if (p.x.block != 256u || p.x.bytes != sizeof(BesideKA) || p.x.gy != 1u) return 0;
        p.x.kernel = "vj_hy41_lin_query", ++n;
    }
    return n;
}
// @core2, after lin_query_patch: the attention core that asks for its next block ahead, in 16 KiB of local memory (ops/kernels/vj_hy41_core2.hip):
// same groups, arguments and bits, a kernel for each layer type. 0: nothing to change.
template <class List> inline uint32_t core2_patch(List& list) {
    uint32_t n = 0;
    for (auto& p : list) if (p.x.kernel && !std::strcmp(p.x.kernel, "vj_hy41_lin_query")) {
        BesideKA b;
        if (p.x.block != 256u || p.x.bytes != sizeof b || p.x.gy != 1u) return 0;
        std::memcpy(&b, p.x.ka, sizeof b);
        if (b.sparse > 1u || (!b.sparse && (b.store || b.sel))) return 0;
        p.x.kernel = b.sparse ? "vj_hy41_core2_spr" : "vj_hy41_core2_win", ++n;
    }
    return n;
}
// @even: ffn_out (vj_hy41_q8_row1_nb8, one matrix of 3072 rows) in 300 groups instead of 240, five for each of the 60 units, so that all end together. Plan numbers only.
template <class List> inline uint32_t out_even_patch(List& list) {
    uint32_t n = 0;
    for (auto& p : list) if (p.x.kernel && !std::strcmp(p.x.kernel, "vj_hy41_q8_row1_nb8")) {
        Q8Args a;
        if (p.x.bytes != sizeof a) return 0;
        std::memcpy(&a, p.x.ka, sizeof a);
        if (a.nseg != 1u || a.s[0].rows != 3072u || a.s[0].wg_end != 240u || p.x.gx != 240u || ((a.s[0].shape >> 16) & 255u) == kQ8SwiGlu) return 0;
        a.s[0].wg_end = p.x.gx = 300u, a.s[0].q = 3072u / 300u, a.s[0].rem = 3072u % 300u;
        std::memcpy(p.x.ka, &a, sizeof a), ++n;
    }
    return n;
}
template <class Need> inline bool lin_spans(const Launch& x, uint64_t cache_bytes, Need need) {
    LinInKA i; LinQkKA q; BesideKA b;
    if (lin_detail::get(x, "vj_hy41_lin_in4", i) || lin_detail::get(x, "vj_hy41_lin_in4_w8", i)) {
        const Q8sInKA& a = i.in;
        if (!a.nseg || a.nseg > kQ8sMaxSeg || a.wg_end[0] != kQRank / 64u || x.gx != a.wg_end[a.nseg - 1u] || !need(a.x, kDim * 4ull, "x") ||
            !need(i.d, kQRank * 4ull, "qa_norm") || !need(i.qd, kLinQd * 4ull, "qd")) return false;
        for (uint32_t s = 0, from = 0; s < a.nseg; from = a.wg_end[s++])
            if (a.wg_end[s] <= from || !need(a.w[s], (a.wg_end[s] - from) * 64ull * q8_stride(kDim), "w") || !need(a.y[s], (a.wg_end[s] - from) * 256ull, "y")) return false;
        return true;
    }
    if (lin_detail::get(x, "vj_hy41_lin_qk", q)) return lin_qk_spans(q, x.gx, cache_bytes, need);
    if (!is_lin_core(x.kernel) || !lin_detail::get(x, x.kernel, b)) return false;
    if (!std::strncmp(x.kernel, "vj_hy41_core2_", 14) && (b.sparse > 1u || !is_core2(x.kernel, b.sparse != 0u) || (!b.sparse && (b.store || b.sel)))) return false;
    return need(b.qh, uint64_t(b.nh) * kLinRow * 4u, "partial queries") && beside_spans(b, x.gx, cache_bytes, need);
}
}  // namespace vegajet::hy41
