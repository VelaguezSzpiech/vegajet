// SPDX-License-Identifier: AGPL-3.0-only
// The fused attention half in the whole step: switch "attn" of core/hy41_arms.hpp. From "query norm" to "out" of a layer:
//   window layers                 vj_hy41_window (query norm, q_b, k_b, attend, values) + vj_hy41_out (output gate and output)
//   sparse layers below 2048      index k, index store as they are + vj_hy41_sparse + vj_hy41_out
//   sparse layers from 2048 on    query norm, index k, index store and the plain scan as they are + vj_hy41_sparse with its list + vj_hy41_out
// With switch `gate` the rows of attn_gate run as extra groups inside the window and the sparse launch.
// Positions below kMirrored only (one card holds the whole cache). Every address comes from the plain launches that are replaced.
#pragma once
#include "core/hy41_attn_layout.hpp"
#include "core/hy41_step.hpp"

namespace vegajet::hy41 {
// Zero before the first step. The epochs count launches: a list that has been built must run exactly once, in the order of building.
struct AttnBuffers { uint64_t tmp, sync, stmp, ssync, o, v[kLayers]; uint32_t epoch, sepoch; };
inline AttnBuffers alloc_attn(const Alloc& get, uint32_t layers) {
    AttnBuffers b{};
    b.tmp = get("attn tmp", attn::kTmp * 4u), b.sync = get("attn sync", attn::kSync * 4u), b.stmp = get("attn sparse tmp", attn::kSTmp * 4u), b.ssync = get("attn sparse sync", attn::kSSync * 4u);
    b.o = get("attn o", kMaxValueCols * 4u);
    for (uint32_t l = 0; l < layers; ++l) if (!is_sparse(l)) b.v[l] = get("attn window V", attn::kWinV * 2u);
    return b;
}
// list[at] is the "query norm" of a layer. Appends the fused half to out; returns the number of plain launches it replaces, 0: not possible (*why).
inline size_t attn_fast(const std::vector<Launch>& list, size_t at, AttnBuffers& s, std::vector<Launch>& out, std::string* why, const Launch* gate = nullptr, uint32_t gate_groups = 0) {
    const uint32_t l = list[at].layer;
    size_t end = at;
    const Launch *qn = nullptr, *qb = nullptr, *kb = nullptr, *att = nullptr, *val = nullptr, *o = nullptr;
    std::vector<Launch> keep;
    for (; end < list.size() && list[end].layer == l && !o; ++end) {
        const Launch& x = list[end];
        const std::string n = x.what;
        if (n == "query norm") qn = &x; else if (n == "q_b") qb = &x; else if (n == "k_b") kb = &x; else if (n == "attend") att = &x; else if (n == "values") val = &x;
        else if (n == "out") o = &x; else if (n.rfind("index", 0) == 0) keep.push_back(x); else { *why = "attn: launch " + n + " between query norm and out"; return 0; }
    }
    if (!qn || !qb || !kb || !att || !val || !o) { *why = "attn: attention half of layer " + std::to_string(l) + " is not complete"; return 0; }
    QueryNormKA q; DenseKA b, d; AbsorbKA k; AttendKA a; ValuesKA v;
    std::memcpy(&q, qn->ka, sizeof q), std::memcpy(&b, qb->ka, sizeof b), std::memcpy(&k, kb->ka, sizeof k), std::memcpy(&a, att->ka, sizeof a), std::memcpy(&v, val->ka, sizeof v), std::memcpy(&d, o->ka, sizeof d);
    if (a.pos >= kMirrored) { *why = "attn: position beyond the mirrored cache"; return 0; }
    if (d.cols != a.nh * kHeadDim || d.rows != kDim || d.fmt != kQ8_0 || b.fmt != kQ8_0 || d.flags) { *why = "attn: heads are not whole or an unknown format"; return 0; }
    const auto put = [&](const char* kernel, const char* what, uint32_t groups, uint32_t block, const auto& ka) {
        static_assert(sizeof ka <= sizeof(Launch::ka));
        Launch x{kernel, groups, 1, block, uint32_t(sizeof ka), uint16_t(l), what, {}};
        std::memcpy(x.ka, &ka, sizeof ka), out.push_back(x);
    };
    attn::GateRows g{};
    if (gate) {
        DenseKA t;
        std::memcpy(&t, gate->ka, sizeof t);
        if (std::strcmp(gate->what, "gate") || t.fmt != kQ8_0 || t.cols != kDim || t.flags || t.M != 1u || t.y != v.gate || !gate_groups || t.rows > gate_groups * attn::kGateMost) { *why = "attn: gate rows do not fit"; return 0; }
        g = {t.w, t.x, t.y, t.rows, 0};
    } else gate_groups = 0;
    if (a.sparse) {
        if (a.sel) out.push_back(*qn);                          // the plain scan reads the normed query
        out.insert(out.end(), keep.begin(), keep.end());
        const uint32_t n = attn::selected_pools(a.pos);
        put("vj_hy41_sparse", "query norm+q_b+k_b+attend+values", attn::kSGroups + gate_groups, 256, attn::SparseKA{q.qa, q.qa_norm, q.kv, q.kv_norm, b.w, k.k_b, v.v_b, q.rope, a.sinks, a.sel, 0, q.cache, s.stmp, s.ssync, s.o, a.pos, a.nh, n, s.sepoch++, g, gate_groups, 0});
    } else {
        if (!keep.empty() || !s.v[l]) { *why = "attn: window layer without V"; return 0; }
        put("vj_hy41_window", "query norm+q_b+k_b+attend+values", attn::wgroups(a.nh) + gate_groups, 256, attn::WindowKA{q.qa, q.qa_norm, q.kv, q.kv_norm, b.w, k.k_b, v.v_b, q.rope, a.sinks, q.cache, s.v[l], s.tmp, s.sync, s.o, a.pos, a.nh, s.epoch++, gate_groups, g});
    }
    put("vj_hy41_out", "out", attn::kOutGroups, attn::kOutLanes, attn::OutKA{d.w, s.o, v.gate, d.y, {0, 0}, d.cols / 256u, 0});
    return end - at;
}
}  // namespace vegajet::hy41
