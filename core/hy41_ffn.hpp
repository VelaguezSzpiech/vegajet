// SPDX-License-Identifier: AGPL-3.0-only
// The MoE half of a layer in four launches (lane ffn), as launches of core/hy41_step.hpp:
// Whole router and routed_down on every card (split kWhole):
//   in    shared gate/up with SwiGLU, routed_down, router, choice of the 16 experts     vj_hy41_ffn_in
//   gu    gate and up of the 16 experts                                                 per format, lanes kexp and dsexp
//   down  weighted down of the 16 experts                                               per format
//   out   [routed_up | shared down] . [sum of the experts | shared inner], the partial of this card   vj_hy41_q8_row1_nb8
// Split kBalanced: first (this card's rows of router and routed_down) and pick (gather, choice; vj_hy41_pick) with the shared expert beside it
// replace `in`. The site before and after it runs on eight groups (vj_hy41_site).
#pragma once
#include "core/hy41_ffn_abi.hpp"
#include "core/hy41_dsexp_abi.hpp"
#include "core/hy41_step.hpp"
#include "core/hy41_q8_plan.hpp"
#include "ops/kernels/hy41/vj_hy41_exp_abi.hpp"

#include <algorithm>

namespace vegajet::hy41 {
// Weights of the fused kernels on one card. Q8 matrices are joined by the loader (kJoinShared, kJoinUpDown).
//   sh_gu    rows of the shared expert, gate r | up r alternating      up_down  row r = routed_up r | shared down r
//   experts  IQ4_XS, IQ3_S: units of vj_hy41_exp_abi.hpp (pack_gu, pack_down below), e_up unused; the other formats as in the file
struct FfnWeights { uint64_t sh_gu, routed_down, router, bias, e_gate, e_up, e_down, up_down; uint32_t router_bf16 = 0; };
// f32 unless noted. lz: [1536 sum of the experts | shared inner rows] in one piece. done: u32, 0 before the first step.
struct FfnBuffers { uint64_t cur, logits, ids, w, slots, u, lz, a, partial, done; };
struct FfnShape { uint32_t inter = kInterShare; };                   // shared and routed inner rows of this card
struct FfnGrid { uint32_t in = 240, gu_per_slot = 23, down = 180, out = 240, first = 180, shared = 120; };

constexpr bool packed_expert(uint32_t f) { return f == kIQ4_XS || f == kIQ3_S; }
inline uint64_t gu_stride(uint32_t gf, uint32_t uf) { return packed_expert(gf) ? expert_gate_stride(gf) + expert_gate_stride(uf) : expert_gate_stride(gf); }
// One expert of a card, gate and up rows as in the file (512 rows of 6 blocks each), to the units of the kernel.
inline void pack_gu(uint8_t* dst, const uint8_t* gate, const uint8_t* up, uint32_t fmt, uint32_t rows = kInterShare) {
    const size_t rb = row_bytes(fmt, kLatent);
    std::vector<uint8_t> raw(2 * rb);
    for (uint32_t r = 0; r < rows; ++r) {
        std::memcpy(raw.data(), gate + r * rb, rb), std::memcpy(raw.data() + rb, up + r * rb, rb);
        pack_exp_unit(dst + r * 2 * rb, raw.data(), kGuBlocks, fmt);
    }
}
inline void pack_down(uint8_t* dst, const uint8_t* down, uint32_t fmt) {
    const size_t rb = row_bytes(fmt, kInterShare);
    for (uint32_t r = 0; r < kLatent; ++r) pack_exp_unit(dst + r * rb, down + r * rb, kDownBlocks, fmt);
}

template <class KA> Launch ffn_launch(const char* kernel, const char* what, uint32_t l, uint32_t gx, uint32_t block, const KA& ka, uint32_t gy = 1) {
    static_assert(std::is_trivially_copyable_v<KA> && sizeof(KA) <= sizeof(Launch::ka));
    Launch x{};
    x.kernel = kernel, x.gx = gx, x.gy = gy, x.block = block, x.bytes = sizeof(KA), x.layer = uint16_t(l), x.what = what;
    std::memcpy(x.ka, &ka, sizeof ka);
    return x;
}
inline const char* gu_kernel(uint32_t gf, uint32_t uf) {
    return gf == kIQ4_XS && uf == gf ? "vj_hy41_gu_row1_iq4xs" : gf == kIQ3_S && uf == gf ? "vj_hy41_gu_row1_iq3s" : gf == kIQ2_S && uf == gf ? "vj_hy41_gu_row1_iq2s"
         : gf == kIQ2_S && uf == kIQ3_XXS ? "vj_hy41_gu_row1_iq2s_iq3xxs" : gf == kIQ2_XXS && uf == gf ? "vj_hy41_gu_row1_iq2xxs"
         : gf == kIQ3_XXS && uf == gf ? "vj_hy41_gu_row1_iq3xxs" : nullptr;
}
inline const char* down_kernel(uint32_t f) { return f == kIQ4_XS ? "vj_hy41_down_row1_iq4xs" : f == kIQ3_S ? "vj_hy41_down_row1_iq3s" : f == kIQ3_XXS ? "vj_hy41_down_row1_iq3xxs" : nullptr; }

// Balanced split (lane balance): this card holds router_n rows of the router from router_at and u_n rows of routed_down from u_at.
// mine: f32[router_n + u_n]. tx, rx: cells on and from the two peers in card order. tag: of the exchange that ends this half.
struct FfnGather { uint32_t card, tag; uint64_t mine, status, tx[2], rx[2]; Range router[kCards], u[kCards]; };

// Appends the launches of layer l >= 1; level[i] rises where a launch needs one before it (AQL barrier), launches of one level may run together.
//   whole:    in | gu | down | out                                  balanced: first | pick + shared | gu | down | out
// False: a grid does not fit or a format has no kernel. Then nothing is appended; nothing is replaced silently.
inline bool ffn_fast(std::vector<Launch>& list, std::vector<uint32_t>& level, uint32_t l, const FfnWeights& w, const FfnBuffers& b, float scale,
                     const FfnGather* gather = nullptr, const FfnGrid& g = {}, const FfnShape& s = {}) {
    const uint32_t gf = gate_fmt(l), uf = up_fmt(l), df = down_fmt(l);
    if (l == 0u || l >= kLayers || !gu_kernel(gf, uf) || !down_kernel(df) || s.inter != kInterShare) return false;   // other shares: the expert kernels fix 512
    const uint32_t gs = uint32_t(gu_stride(gf, uf)), us = packed_expert(gf) ? 0u : uint32_t(expert_gate_stride(uf)), ds = uint32_t(expert_down_stride(df));
    const uint64_t z = b.lz + kLatent * 4u;
    std::vector<Launch> x;
    std::vector<uint32_t> at;
    const auto add = [&](uint32_t lv, Launch n) { x.push_back(n), at.push_back(lv); };
    const auto dense = [&](uint32_t lv, const char* what, std::vector<Q8Mat> m, bool choose, uint32_t groups) {
        Q8Args q{};
        uint32_t n = 0;
        if (!q8_plan(m, kDim / 256u, groups, q, n)) return false;
        FfnInKA k{};
        std::copy(q.s, q.s + 3, k.s);
        k.nseg = q.nseg, k.abi = q.abi, k.bias = w.bias, k.ids = b.ids, k.w = b.w, k.slots = b.slots, k.gate = w.e_gate, k.up = w.e_up, k.down = w.e_down, k.done = b.done;
        k.gate_stride = gs, k.up_stride = us, k.down_stride = ds, k.scale = scale;
        k.router_groups = choose ? q.s[q.nseg - 1u].wg_end - (q.nseg > 1u ? q.s[q.nseg - 2u].wg_end : 0u) : 0u;
        add(lv, ffn_launch("vj_hy41_ffn_in", what, l, n, 192, k));
        return true;
    };
    const Q8Mat shared{2u * s.inter, 1, kQ8SwiGlu, kFmtQ8, w.sh_gu, b.cur, z};
    uint32_t lv = level.empty() ? 0u : level.back() + 1u;
    if (!gather) {
        if (!dense(lv, "ffn in", {shared, {kLatent, 1, kQ8Store, kFmtQ8, w.routed_down, b.cur, b.u}, {kExperts, 1, kQ8Store, w.router_bf16 ? kFmtBf16 : kFmtF32, w.router, b.cur, b.logits}}, true, g.in)) return false;
    } else {
        const FfnGather& e = *gather;
        const Range r = e.router[e.card], u = e.u[e.card];
        if (!dense(lv, "ffn first", {{u.count, 1, kQ8Store, kFmtQ8, w.routed_down, b.cur, e.mine + r.count * 4u}, {r.count, 1, kQ8Store, w.router_bf16 ? kFmtBf16 : kFmtF32, w.router, b.cur, e.mine}}, false, g.first)) return false;
        PickKA k{};
        for (uint32_t p = 0; p < 2u; ++p) k.tx[p] = e.tx[p], k.rx[p] = e.rx[p];
        for (uint32_t c = 0; c < kCards; ++c) {
            if (e.router[c].count + e.u[c].count > 3u * kPickThreads) return false;
            k.router_begin[c] = uint16_t(e.router[c].begin), k.router_count[c] = uint16_t(e.router[c].count), k.u_begin[c] = uint16_t(e.u[c].begin), k.u_count[c] = uint16_t(e.u[c].count);
        }
        k.status = e.status, k.mine = e.mine, k.u = b.u, k.bias = w.bias, k.ids = b.ids, k.w = b.w, k.slots = b.slots, k.gate = w.e_gate, k.up = w.e_up, k.down = w.e_down;
        k.gate_stride = gs, k.up_stride = us, k.down_stride = ds, k.scale = scale, k.card = e.card, k.tag = e.tag;
        add(++lv, ffn_launch("vj_hy41_pick", "gather and top 16", l, 1, kPickThreads, k));
        if (!dense(lv, "shared gate/up", {shared}, false, g.shared)) return false;
    }
    ++lv;
    if (packed_expert(gf)) {
        const uint32_t p = g.gu_per_slot;
        if ((kGuUnits + p - 1u) / p > kGuPart) return false;
        add(lv, ffn_launch(gu_kernel(gf, uf), "expert gate/up", l, p * kTopK, 192, GuArgs{w.e_gate, b.ids, b.u, b.a, gs, kExpertClamp, kGuUnits / p, kGuUnits % p, p, kExpAbi}));
    } else {
        add(lv, ffn_launch(gu_kernel(gf, uf), "expert gate/up", l, s.inter / 16u, 192, dsexp::GuM1Args{b.slots, b.u, b.a, kLatent, kTopK, s.inter, kExpertClamp, dsexp::kAbiMagic, 0}, kTopK));
    }
    ++lv;
    if (packed_expert(df)) {
        if ((kDownUnits + g.down - 1u) / g.down > kDownPart) return false;
        add(lv, ffn_launch(down_kernel(df), "expert down", l, g.down, 512, DownArgs{w.e_down, b.ids, b.w, b.a, b.lz, ds, kDownUnits / g.down, kDownUnits % g.down, kExpAbi}));
    } else {
        add(lv, ffn_launch(down_kernel(df), "expert down", l, kLatent / 4u, 512, dsexp::DownM1Args{b.slots, b.a, b.lz, kLatent, kTopK, 0, s.inter, dsexp::kAbiMagic, 0}));
    }
    Q8Args o{};
    uint32_t n = 0;
    if (!q8_plan({{kDim, 1, kQ8Store, kFmtQ8, w.up_down, b.lz, b.partial}}, (kLatent + s.inter) / 256u, g.out, o, n)) return false;
    add(++lv, ffn_launch("vj_hy41_q8_row1_nb8", "ffn out", l, n, 128, o));
    list.insert(list.end(), x.begin(), x.end()), level.insert(level.end(), at.begin(), at.end());
    return true;
}
// The fused form of a plain site launch (one row, mixes 8). tag: see SiteKA; the exchange tag fits when there is an exchange.
inline Launch site_fast(const Launch& plain, uint64_t sync, uint32_t tag) {
    SiteKA k{};
    std::memcpy(&k.s, plain.ka, sizeof k.s);
    k.sync = sync, k.tag = tag;
    return ffn_launch("vj_hy41_site", plain.what, plain.layer, kSiteGroups, kSiteThreads, k);
}
inline bool site_fits(const Launch& x) {
    HcSiteKA a;
    if (std::strcmp(x.kernel, "vj_hy41_hc_site") != 0) return false;
    std::memcpy(&a, x.ka, sizeof a);
    return a.mixes == 8u && a.M == 1u;
}
}  // namespace vegajet::hy41
