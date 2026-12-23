// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/vm_engine.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/ds41_verify_idx.hpp"
#include "ops/kernels/vj_ds41_dual_qkv_rms.hpp"
#include "ops/kernels/vj_ds41_hc_pre_v2.hpp"
#include "ops/kernels/vj_ds41_verify_attn_abi.hpp"
#include "ops/kernels/vj_ds41_verify_batch_boundary.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace vegajet::vmengine::ds41pf {

// Score is dead at the select barrier. Only score restarts at slot zero;
// iq, iw, sel and the mask retain the absolute token index across tiles.
inline constexpr uint32_t score_rows = 8;
template<class Emit>
bool score_tiles(uint32_t first, uint32_t count, Emit emit) {
    if (count < 2) return false;
    while (count) {
        // Both normal and raw indexers probe two affine rows, even at the end.
        const auto n = count == score_rows + 1 ? score_rows - 1 : std::min(count, score_rows);
        if (!emit(first, n)) return false;
        first += n;
        count -= n;
    }
    return true;
}
struct Workspace {
    uint64_t row, score, verify;
    uint32_t pitch(uint32_t m) const { return std::min<uint32_t>(m, vjburst::width); }
    uint64_t values(uint32_t m) const {
        return std::max(row * m + score * std::min(m, score_rows), verify * pitch(m));
    }
};
inline uint64_t score_va(const RankState& s, uint32_t slot, uint64_t stride) {
    return s.batch_values + s.wide_row_bytes * s.batch_M + slot * stride;
}

// W76 prefill turbo (opt-in VJ_DS41_PREFILL_TURBO=1; sub-levers VJ_DS41_TURBO_Q4 / VJ_DS41_TURBO_IDX default on
// under it, "0" disables one). Bit-identical drop-ins from vj_prefill_turbo.hsaco with the replaced kernels'
// explicit ABIs (tests/test_w76_prefill_turbo_cpu.cpp). Prefill trunk only: the M = 1 decode spine never reaches
// ds41pf. A missing object or symbol keeps the original kernel.
inline bool turbo_flag(const char* name, bool dflt) {
    const char* v = std::getenv(name);
    return v && *v ? std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 : dflt;
}
inline bool turbo_q4() {
    const bool on = turbo_flag("VJ_DS41_PREFILL_TURBO", false) && turbo_flag("VJ_DS41_TURBO_Q4", true);
    return on;
}
inline bool turbo_idx() {
    const bool on = turbo_flag("VJ_DS41_PREFILL_TURBO", false) && turbo_flag("VJ_DS41_TURBO_IDX", true);
    return on;
}
inline constexpr const char* kTurboQ4Symbol = "vj_prefill_q4_rt";
inline constexpr const char* kTurboIdxScoreSymbol = "vj_ds41_idx_score_i8_m";
// No verify layout, undo log, or verify-sized scratch here. All strides are
// physical token spans from this launch, not the last user of a recycled VA.
struct Rows {
    const RankState& s;
    size_t si;
    uint32_t first, count;
    // Synthetic batched split components (scalar raw M=1 decouplings) carry their own bound
    // template and operand spans instead of an entry in the decode standalone table.
    const RankState::StandaloneDispatch* sd_override = nullptr;
    const std::vector<uint8_t>* bytes_override = nullptr;
    // The output value is wider than its rows (split Engram projection): write them back to back, the gather after it knows the pitch.
    bool packed_out = false;
    const auto& sd() const { return sd_override ? *sd_override : s.standalone[si]; }
    const auto& bytes() const { return bytes_override ? *bytes_override : (*s.standalone_args)[si]; }
    template <class A> bool read(A& a) const {
        if (bytes().size() != sizeof a) return false;
        std::memcpy(&a, bytes().data(), sizeof a);
        return true;
    }
    bool bind(uint64_t& va, uint64_t need, uint32_t* stride = nullptr) const {
        if (!need || !s.batch_values || !va || va < s.values || first >= s.batch_M || count > s.batch_M - first)
            return false;
        for (auto [base, n] : sd().value_spans) {
            if (va != base) continue;
            if (n < need || (!stride && n != need) || n > UINT32_MAX || n > s.values_bytes ||
                base - s.values > s.values_bytes - n)
                return false;
            if (stride) *stride = uint32_t(n);
            va = s.batch_values + (base - s.values) * s.batch_M + first * n;
            return true;
        }
        return false;
    }
    bool rms(vjds41spec::RmsQuantArgs& a) const {
        const uint64_t n = a.cols;
        return n && !(n % 32) && n <= 8192 && a.mode <= 2 && a.w && bind(a.x, 4 * n) &&
               ((!a.out && a.mode == 1) || bind(a.out, 4 * n)) &&
               (a.mode == 2 || (bind(a.q, a.mode ? n : n / 2) && bind(a.sc, a.mode ? n / 8 : n / 4)));
    }
    bool pre(vjhcv2::VjDs41HcPreV2Args& a, vmling::Dispatch& out) const {
        const uint64_t n = a.dim;
        if (a.n != 1 || a.pre_in == a.pre || a.pre_in == a.post || a.pre_in == a.comb || !bind(a.x, 16 * n) ||
            !bind(a.pre_in, 16) || !bind(a.pre, 16) || !bind(a.post, 16) || !bind(a.comb, 64) ||
            (a.y && !bind(a.y, 4 * n)) || (a.ybf16 && !bind(a.ybf16, 2 * n)) || (a.yq8 && !bind(a.yq8, n)) ||
            (a.yq8s && !bind(a.yq8s, n / 8)) || (a.yq1 && !bind(a.yq1, n / 32 * 36)))
            return false;
        vmds41::HcPreFusedIn p{};
        p.x = a.x;
        p.hc_fn = a.hc_fn;
        p.hc_scale = a.hc_scale;
        p.hc_base = a.hc_base;
        p.pre_in = a.pre_in;
        p.norm_w = a.norm_w;
        p.pre = a.pre;
        p.post = a.post;
        p.comb = a.comb;
        p.y = a.y;
        p.ybf16 = a.ybf16;
        p.yq8 = a.yq8;
        p.yq8s = a.yq8s;
        p.yq1 = a.yq1;
        p.status = a.status;
        p.n = count;
        p.dim = a.dim;
        p.iters = a.iters;
        p.flags = a.flags;
        p.hc_eps = a.hc_eps;
        p.norm_eps = a.norm_eps;
        p.x_bytes = 16 * n * count;
        p.pre_in_bytes = p.pre_bytes = p.post_bytes = 16ull * count;
        p.comb_bytes = 64ull * count;
        p.y_bytes = 4 * n * count;
        p.ybf16_bytes = 2 * n * count;
        p.yq8_bytes = n * count;
        p.yq8s_bytes = n / 8 * count;
        p.yq1_bytes = n / 32 * 36 * count;
        p.force_legacy_fused = true;
        return vmds41::pack_hc_pre_fused(p, &out, nullptr);
    }
};

// Each z slice must own a distinct ring slot. The long rope kernel copies
// displaced rows to undo BEFORE overwriting them. The CSA kernel resolves
// future owners there. A packet barrier separates each pair and its successor.
inline bool attention(Rows src, Rows dst, uint32_t pos, vjds41verifyattn::RopeRingLongMArgs& rope,
                      vjds41verifyattn::CsaAttnMArgs& attn, uint32_t& heads) {
    using namespace vjds41verifyattn;
    auto& rr = rope.rope.ring;
    auto& q = rr.rope;
    auto& a = attn.csa;
    const auto& s = src.s;
    bool ultra = vmds41::csa_single_wavegroup(dst.sd().symbol) || dst.sd().symbol == "vj_ds41_sol_csa";
    const bool chain = src.sd().symbol == "vj_ds41_attn_chain" || src.sd().symbol == "vj_ds41_sol_chain";
    vjds41spec::AttnChainArgs ca{};
    if (chain) {
        if (!src.read(ca) || ca.ring.rope.n >= vjds41spec::kRopeMultiMax) return false;
        rr = ca.ring;
    } else if (src.sd().symbol != "vj_ds41_rope_ring_fused" || !src.read(rr))
        return false;
    if (!src.count || src.count > kSlots || src.first != dst.first || src.count != dst.count ||
        pos > UINT32_MAX - src.count || (!ultra && dst.sd().symbol != vmds41::kCsaAttnSymbol) || !dst.read(a) ||
        rr.m != 1 || rr.D != 512 || rr.ring_slots != kSlots || rr.fmt != vmds41::kFmtFp8E4m3 || !rr.ring_dst ||
        rr.ring_dst != a.win || (a.win & 3) || a.win_stride != kWinBytes || a.win_slots != kSlots ||
        a.window != kSlots || !(a.flags & vjds41spec::kMlaFlagBf16Out) || !s.ds41_moe_act_va ||
        s.ds41_moe_act_bytes < uint64_t(src.count) * kWinBytes || q.n > vjds41spec::kRopeMultiMax ||
        rr.ring_task >= q.n || q.dim[rr.ring_task] != 512 || q.rows[rr.ring_task] != 1 || q.sign[rr.ring_task] != 1)
        return false;
    uint32_t mask = 0;
    for (const auto& p : s.pos_patches)
        if (p.arg == src.si) {
            const auto base = chain ? offsetof(vjds41spec::AttnChainArgs, ring) : 0;
            const auto off = base + offsetof(vjds41spec::RopeMultiArgs, pos);
            if (p.offset == base + offsetof(vjds41spec::RopeRingFusedArgs, start_pos) && p.kind == 0) continue;
            if (p.offset < off || p.offset >= off + 4 * q.n || (p.offset - off) % 4 ||
                !(p.kind == 0 || (p.kind == 2 && p.div && p.div <= 16)))
                return false;
            const auto i = (p.offset - off) / 4;
            q.pos[i] = p.kind == 2 ? 1u - p.div : 0;
            mask |= 1u << i;
        }
    if (mask != (1u << q.n) - 1 || q.pos[rr.ring_task]) return false;
    heads = (a.flags & vjds41spec::kMlaHeadsMask) >> vjds41spec::kMlaHeadsShift;
    if (!heads) heads = a.heads;
    // The chain's GEMV rotates Q in its epilogue. Its dense replacement
    // emits unrotated Q, so reinsert precisely that task in the side grid.
    if (chain) {
        if (ca.qh != a.qh || ca.rows != heads * 512u) return false;
        const unsigned i = q.n++;
        q.x[i] = ca.qh;
        q.rows[i] = heads;
        q.dim[i] = 512;
        q.table[i] = q.table[rr.ring_task];
        q.sign[i] = 1;
        q.pos[i] = 0;
    }
    for (unsigned i = 0; i < q.n; i++) {
        if (!q.table[i] || q.dim[i] < 64 || !src.bind(q.x[i], 4ull * q.rows[i] * q.dim[i], &rope.rope.x_stride[i]))
            return false;
    }
    if (!heads || heads > a.heads || a.heads > 64 || !dst.bind(a.qh, heads * 2048, &attn.q_stride) ||
        (a.qh | attn.q_stride) % 16 || !dst.bind(a.oq, a.heads * 1024, &attn.out_stride) ||
        (a.oq | attn.out_stride) % 4)
        return false;
    if (a.n_sel) {
        const auto it = s.ds41_tok_state.find(a.sel);
        const auto va = s.ds41_tok_state_va.find(a.sel);
        if (it == s.ds41_tok_state.end() || va == s.ds41_tok_state_va.end() || !va->second ||
            it->second.second < 4ull * a.n_sel || it->second.second > UINT32_MAX)
            return false;
        attn.sel_stride = uint32_t(it->second.second);
        a.sel = va->second + uint64_t(src.first) * attn.sel_stride;
    }
    rr.start_pos = a.pos = pos;
    a.os = 0;
    attn.ultra_short = ultra;
    // MoE scratch is dead until the post-router flush. No staged host copy
    // targets this region (unlike the CSR and descriptor arenas).
    rope.undo = attn.undo = s.ds41_moe_act_va;
    return true;
}
inline uint32_t rope_grid(const vjds41spec::RopeRingFusedArgs& rr) {
    uint32_t rows = 0;
    for (unsigned i = 0; i < rr.rope.n; ++i)
        if (i != rr.ring_task) rows += rr.rope.rows[i];
    return ((rows + 7) / 8 + 1) * 256;
}

template <class A>
inline bool packet(std::vector<BatchDispatch>& out, uint64_t ko, uint32_t x, uint32_t y, uint32_t z, const A& args,
                   uint32_t wg = 256) {
    static_assert(sizeof args <= sizeof(BatchDispatch::kernarg));
    if (!ko || !x || !y || !z || x % wg) return false;
    auto& d = out.emplace_back();
    d.kernel_object = ko;
    d.grid_x = x;
    d.grid_y = y;
    d.grid_z = z;
    d.wg_x = wg;
    d.barrier = true;
    d.kernarg_bytes = sizeof args;
    std::memcpy(d.kernarg, &args, sizeof args);
    return true;
}
inline bool packed(std::vector<BatchDispatch>& out, uint64_t ko, const vmling::Dispatch& p) {
    if (!ko || p.args.empty() || p.args.size() > sizeof(BatchDispatch::kernarg)) return false;
    auto& d = out.emplace_back();
    d.kernel_object = ko;
    d.grid_x = p.grid_x;
    d.grid_y = p.grid_y;
    d.wg_x = p.wg_x;
    d.barrier = true;
    d.kernarg_bytes = uint32_t(p.args.size());
    std::memcpy(d.kernarg, p.args.data(), p.args.size());
    return true;
}
// GEMM has separate scalar arguments, not a by-value struct. Match the VM
// packer's explicit argument end (52 B for Q8/A8, 56 B for Sub4).
struct Gemm {
    uint64_t w, ws, x, xs, y;
    uint32_t rows, cols, m, mul;
};
struct Quant {
    uint64_t x, q, sc;
    uint32_t m, cols, sub4;
};
static_assert(sizeof(Gemm) == 56 && offsetof(Quant, sub4) == 32);
inline bool quant(std::vector<BatchDispatch>& out, const Rows& r, Quant q) {
    if (!q.q || !q.sc || !q.cols || q.cols % 32 || q.cols > 8192 || !r.bind(q.x, 4ull * q.cols) ||
        !packet(out, r.s.batch_k.quant_batch, ((q.m * (q.cols / 32) + 7) / 8) * 256, 1, 1, q))
        return false;
    out.back().kernarg_bytes = 36;
    return true;
}
// W76: move an already packed vj_vm_gemm_q4_kernel batch packet (56 B ABI, xd_mul = 2) onto vj_prefill_q4_rt.
// Same kernarg bytes and bits; the grid becomes ceil(M / 16) token tiles (fastest axis) x rows / 8 row blocks.
// q4rt == 0 (turbo off, object absent) or an unsupported shape leaves the packet untouched.
inline void retile_q4(BatchDispatch& bd, uint64_t q4rt, uint32_t rows, uint32_t m) {
    if (!q4rt || m < 16 || !rows || rows % 8 || bd.kernarg_bytes != 56) return;
    bd.kernel_object = q4rt;
    bd.grid_x = ((m + 15) / 16) * 256;
    bd.grid_y = rows / 8;
    bd.grid_z = 1;
}
inline bool dense(std::vector<BatchDispatch>& out, const Rows& r, Gemm g, uint32_t fmt, bool fused = false,
                  uint64_t q4rt = 0) {
    const auto& bk = r.s.batch_k;
    const bool a4 = fmt == vmds41::kTrunkW4A4, a8 = fmt == vmds41::kTrunkW4A8;
    if ((!a4 && !a8 && fmt != vmds41::kTrunkQ8) || !g.w || !g.ws || !g.rows || !g.cols || g.cols % 32 ||
        g.cols > 8192)
        return false;
    uint32_t wider = 0;
    if (!r.bind(g.y, 4ull * g.rows, r.packed_out && !r.first ? &wider : nullptr)) return false;
    const uint64_t codes = a4 ? g.cols / 2 : g.cols, scales = a4 ? g.cols / 4 : g.cols / 8;
    if (fused) {
        if (!r.s.ds41_moe_act_va || (codes + scales) * g.m > r.s.ds41_moe_act_bytes) return false;
        const auto src = g.x;
        g.x = r.s.ds41_moe_act_va;
        g.xs = g.x + codes * g.m;
        if (!quant(out, r, {src, g.x, g.xs, g.m, g.cols, uint32_t(a4)})) return false;
    } else if (!r.bind(g.x, codes) || !r.bind(g.xs, scales))
        return false;
    // DS41 uses signed, symmetric nibbles, not the affine wd/wm image of
    // vj_prefill_w4a8_64x128. The signed LDS implementation tiles 64x32.
    const bool lds = a8 && g.m >= 16 && bk.gemm_w4a8_lds;
    // W76: vj_prefill_q4_rt keeps vj_vm_gemm_q4_kernel's 56 B ABI and bits but tiles 8 rows x 16 tokens with the
    // token tile as the fastest grid axis, so each W4 weight row is fetched from HBM once per chunk instead of
    // ceil(M / 4) times (wq_b / wo_b / indexer q_b: ~1 GB/layer/rank at M = 256 -> ~16 MB).
    // q4rt is resolved by project() only under turbo_q4(); 0 keeps vj_vm_gemm_q4_kernel.
    const bool rt = a4 && q4rt && g.m >= 16 && g.rows % 8 == 0;
    const auto ko = lds ? bk.gemm_w4a8_lds : a8 ? bk.gemm_w4a8 : rt ? q4rt : a4 ? bk.gemm_q4 : bk.gemm_q8;
    const uint32_t x = lds ? 64 : 8, y = lds ? 32 : 4;
    g.mul = 2;
    if (rt) return packet(out, ko, ((g.m + 15) / 16) * 256, g.rows / 8, 1, g);
    if (!packet(out, ko, ((g.rows + x - 1) / x) * 256, (g.m + y - 1) / y, 1, g)) return false;
    if (!a4) out.back().kernarg_bytes = 52;
    return true;
}

template <class Lookup>
bool project(const Rows& r, const std::string& tag, Lookup ko, std::vector<BatchDispatch>& out) {
    const auto m = r.count;
    using namespace vmds41;
    using namespace vjds41spec;
    const uint64_t q4rt = turbo_q4() ? ko(kTurboQ4Symbol) : 0;
    if (tag == kTagEngram) {
        // Three pointer arguments followed by count, dimension and epsilon.
        // The HC and KV planes must both be compact; QK is shared across M.
        if (r.sd().symbol != "vj_ds41_engram" || r.bytes().size() != 36) return false;
        EngramIn a{};
        const auto* p = r.bytes().data();
        std::memcpy(&a.hc, p, 8);
        std::memcpy(&a.ekv, p + 8, 8);
        std::memcpy(&a.qk, p + 16, 8);
        std::memcpy(&a.n_tokens, p + 24, 4);
        std::memcpy(&a.dim, p + 28, 4);
        std::memcpy(&a.eps, p + 32, 4);
        if (a.n_tokens != 1 || !r.bind(a.hc, 16ull * a.dim) || !r.bind(a.ekv, 20ull * a.dim)) return false;
        a.hc_mult = 4;
        a.n_tokens = m;
        a.qk_bytes = 16ull * a.dim;
        a.hc_bytes = a.qk_bytes * m;
        a.ekv_bytes = 20ull * a.dim * m;
        vmling::Dispatch d;
        return pack_engram(a, &d, nullptr) && packed(out, r.sd().kernel_object, d);
    }
    if (tag == kTagTrunkGemvDual || tag == kTagDualQkvRms) {
        vjds41trunk_b::DualQkvRmsArgs d{};
        auto& a = d.gemv;
        if (!(tag == kTagTrunkGemvDual ? r.read(a) : r.read(d))) return false;
        const uint32_t fmt = a.flags ? a.flags : kTrunkQ8;
        if (!dense(out, r, {a.w_a, a.ws_a, a.x, a.xs, a.y_a, a.rows_a, a.cols, m, 0}, fmt, false, q4rt) ||
            !dense(out, r, {a.w_b, a.ws_b, a.x, a.xs, a.y_b, a.rows_b, a.cols, m, 0}, fmt, false, q4rt))
            return false;
        if (tag == kTagTrunkGemvDual) return true;
        RmsQuantPairArgs pair{{a.y_a, d.q_gamma, d.qn, d.qq, d.qs, a.rows_a, d.q_mode, d.eps, 0, 0},
                              {a.y_b, d.kv_gamma, d.kvn, 0, 0, a.rows_b, 2, d.eps, 0, 0}};
        return r.rms(pair.q) && r.rms(pair.kv) && packet(out, ko("vj_ds41_verify_rms_pair"), 512, m, 1, pair);
    }
    if (tag == kTagTrunkGemv) {
        if (r.bytes().size() != 64 && r.bytes().size() != 80) return false;
        Gemm g{};
        std::memcpy(&g, r.bytes().data(), sizeof g);
        const uint32_t fmt = g.m, flags = g.mul;
        g.m = m;
        return flags == kTrunkFuseQ && dense(out, r, g, fmt, true, q4rt);
    }
    if (tag == kTagRmsQuantPair) {
        RmsQuantPairArgs a{};
        return r.read(a) && r.rms(a.q) && r.rms(a.kv) && packet(out, ko("vj_ds41_verify_rms_pair"), 512, m, 1, a);
    }
    if (tag == kTagRmsQuant || tag == kTagQuantF32) {
        RmsQuantArgs a{};
        if (!r.read(a)) return false;
        if (a.mode <= 2) return r.rms(a) && packet(out, ko("vj_ds41_verify_rms"), 256, m, 1, a);
        const bool sub = a.mode == 3;
        return (sub || a.mode == 4) && r.bind(a.q, sub ? a.cols / 2 : a.cols) &&
               r.bind(a.sc, sub ? a.cols / 4 : a.cols / 8) && quant(out, r, {a.x, a.q, a.sc, m, a.cols, uint32_t(sub)});
    }
    if (tag == kTagHcPreFused) {
        vjhcv2::VjDs41HcPreV2Args a{};
        if (r.bytes().size() == 144) {
            std::memcpy(&a, r.bytes().data(), 120);
            std::memcpy(&a.n, r.bytes().data() + 120, 24);
        } else if (!r.read(a))
            return false;
        vmling::Dispatch p;
        return r.pre(a, p) && packed(out, ko("vj_ds41_hc_pre_fused"), p);
    }
    if (tag == kTagRouterLogits && r.sd().symbol == "vj_ds41_router_logits") {
        vjds41batch::RouterLogitsMArgs a{};
        auto& g = a.logits;
        uint32_t stride = 0;
        if (!r.read(g) || !r.bind(g.x, 4ull * g.dim) || !r.bind(g.y, 4ull * g.rows, &stride) || stride % 4)
            return false;
        a.logits_stride = stride / 4;
        a.M = m;
        return packet(out, ko(vjds41batch::kLogits), r.sd().grid_x, m, 1, a);
    }
    if (tag == kTagRouter && r.sd().symbol == "vj_ds41_router_top6_136_kernel" && r.bytes().size() == 48) {
        vjds41batch::RouterTop6Args a{};
        std::memcpy(&a, r.bytes().data(), 48);
        uint32_t stride = 0;
        if (a.M != 1 || a.slot_stride != 6 || !r.bind(a.logits, 136 * 4, &stride) || stride % 4 || !r.bind(a.ids, 24) ||
            !r.bind(a.weights, 24))
            return false;
        a.M = int32_t(m);
        a.logits_stride = stride / 4;
        return packet(out, ko(vjds41batch::kTop6), m * 64, 1, 1, a, 64);
    }
    return false;
}
// Extract only the FP32 partial variant. Half image input is NOT the same
// thing as an FP16 wire. The latter is selected by the batch AR descriptor.
struct PostAr {
    uint64_t partial, rx, peers[3], flag, flags[3], counters, post, comb, hc, dst, out, status;
    uint32_t n, dim, tile, splits, me, nranks, wire, opts, epoch, pad;
};
static_assert(sizeof(PostAr) == 168 && offsetof(PostAr, epoch) == 160);
template <class Lookup>
bool boundary(const Rows& r, bool mega, Lookup ko, std::vector<BatchDispatch>& out, uint64_t& partial, uint32_t& dim) {
    vjds41spec::HcBoundaryArgs h{};
    if (mega) {
        if (!r.read(h) || h.flags & vjds41spec::kHcBoundaryWireF16) return false;
    } else {
        PostAr a{};
        if (!r.read(a) || a.wire || a.opts || a.n != 1 || a.splits != 1 || a.out || a.dst) return false;
        h.partial = a.partial;
        h.ar_post = a.post;
        h.ar_comb = a.comb;
        h.hc = a.hc;
        h.dim = a.dim;
        h.rx = a.rx;
        h.flag = a.flag;
        h.nranks = a.nranks;
        h.me = a.me;
    }
    if (h.nranks != 3 || h.rx != r.s.rx || h.flag != r.s.flag || h.me >= 3 || !h.dim || h.dim > 5120 || h.dim % 32)
        return false;
    dim = h.dim;
    vmds41::HcPostIn p{};
    p.f = h.partial;
    p.res = h.hc;
    p.post = h.ar_post;
    p.comb = h.ar_comb;
    p.dim = dim;
    p.n = r.count;
    if (!r.bind(p.f, 4ull * dim) || !r.bind(p.res, 16ull * dim) || !r.bind(p.post, 16) || !r.bind(p.comb, 64))
        return false;
    partial = p.f;
    p.y = p.res;
    p.f_bytes = 4ull * dim * r.count;
    p.res_bytes = p.y_bytes = 4 * p.f_bytes;
    vmling::Dispatch post;
    if (!vmds41::pack_hc_post(p, &post, nullptr) || !packed(out, ko("vj_ds41_hc_post"), post)) return false;
    if (!mega) return true;
    vjhcv2::VjDs41HcPreV2Args a{h.hc,       h.hc_fn, h.hc_scale, h.hc_base, h.pre_in, h.norm_w,  h.pre_out, h.post_out,
                                h.comb_out, h.y,     h.ybf16,    h.yq8,     h.yq8s,   h.yq1,     h.status,  0,
                                1,          h.dim,   h.iters,    h.flags,   h.hc_eps, h.norm_eps};
    vmling::Dispatch pre;
    return r.pre(a, pre) && packed(out, ko("vj_ds41_hc_pre_fused"), pre);
}

// Probe two consecutive scalar images to obtain affine physical strides.
// vjidx::pack normally checks every verify row; here the caller constructs
// both probes from the SAME template with affine rebasing, no verify layout.
template <class Probe, class Lookup>
bool index(const Rows& r, uint32_t pos, Probe probe, Lookup ko, std::vector<BatchDispatch>& out) {
    const auto op = vjidx::classify(r.sd().symbol);
    if (op == vjidx::Unknown || r.sd().wg_x != 256 || r.sd().grid_y != 1 || r.count < 2 || pos > UINT32_MAX - r.count)
        return false;
    uint32_t ratio = 0;
    uint64_t append = 0;
    for (const auto& p : r.s.pos_patches)
        if (p.arg == r.si) {
            if (ratio || !p.div) return false;
            if (op == vjidx::Fp4 && p.kind == 3 && p.offset == 8 && p.stride)
                append = p.stride;
            else if (op == vjidx::Pool && p.kind == 0 && p.offset == 40) {
            } else if ((op == vjidx::Score || op == vjidx::Select) && p.kind == 1 &&
                       p.offset == (op == vjidx::Score ? 32u : 24u)) {
            } else
                return false;
            ratio = p.div;
        }
    vjidx::Args a{};
    uint32_t y = 0;
    if (!vjidx::pack(op, 2, pos, ratio, append, probe, a, y)) return false;
    // W76: tiled int8 indexer score (16 queries x 128 positions per WG, grid sized to the pass's largest visible
    // length instead of the context capacity). param[3] carries the row count; the original ignores it.
    const bool mx4 = vjidx::ikey_mx4(r.sd().symbol);  // VJ_DS41_IKEY_MXFP4: the int8 turbo score reads fp32 keys
    if (op == vjidx::Score && ratio && a.param[1] == 32 && a.param[2] == 128 && turbo_idx() && !mx4)
        if (const uint64_t k = ko(kTurboIdxScoreSymbol)) {
            const uint32_t vis = std::max<uint32_t>((pos + r.count) / ratio, 1u);
            a.param[3] = r.count;
            return packet(out, k, ((vis + 127) / 128) * 256, (r.count + 15) / 16, 1, a);
        }
    // Pool ratio > 1 is an ordered, single-WG state machine. Prefill commits
    // all rows, so no verify rollback copies are necessary, even after wrap.
    if (op == vjidx::Pool) a.param[0] = r.count;
    if (y != 1) y = r.count;
    const auto gx = op == vjidx::Score ? vjidx::score_grid(r.sd().grid_x, pos, r.count, ratio) : r.sd().grid_x;
    return packet(out, ko(vjidx::batched_symbol(op, false, mx4)), gx, y, 1, a);
}
} // namespace vegajet::vmengine::ds41pf
