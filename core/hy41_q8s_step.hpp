// SPDX-License-Identifier: AGPL-3.0-only
// Drop-in whole-step integration helper for the card-proven zero-extra-VRAM +q8s suite
// (attn_c2_c3.log MEASURED 79-93.5% of 862 GB/s, 0 spills, 0 flat, 0 v_fma_mix).
//
// Mirrors core/hy41_stack_step.hpp:
//   1. Synthetic / GPU-staged weights: call q8s_stage_in_place(...) once per card with a single
//      reusable 24 MiB scratch buffer (kQ8sStageScratchBytes) to repack enabled Q8_0 matrices
//      in-place (zero extra permanent weight VRAM).
//      Real model loading (core): call q8s_pack_native() / q8s_pack_native_swiglu() during
//      host streaming load (zero extra VRAM, zero GPU repack).
//   2. After StepBuilder or fused_arm() builds the launch vector (elements with .x=Launch,
//      .barrier=bool, .covers=uint32_t), call q8s_step_patch(list, card, layers, opts) to
//      rewrite enabled attention, Engram, and layer-0 dense launches atomically.
//   3. Call q8s_step_verify_spans(list, check_span) before first GPU dispatch to validate
//      every q8s weight/input/output/scratch address and byte extent against live allocations.
#pragma once
#include "core/hy41_q8_plan.hpp"
#include "core/hy41_q8s_switch.hpp"
#include <cstring>
#include <vector>

namespace vegajet::hy41 {

constexpr uint64_t kQ8sStageScratchBytes = 15360ull * q8_stride(1536u);  // 25,067,520 B (~23.9 MiB)
constexpr uint64_t kQ8sDenseDownTmpBytes = (kDim / 64u) * kQ8sTmp;       // 48 * 1024 = 49,152 B (zeroed)

struct Q8sStepOpts {
    bool stage_a = true;         // q_a+kv_a+gate(+index_k) -> vj_hy41_q8s_in4 (false if +stack owns Stage A)
    bool qb = true;              // q_b -> vj_hy41_q8s_one_f8x2
    bool kb = true;              // k_b -> vj_hy41_q8s_kb_loop (exact AbsorbKA, 41 VGPR)
    bool val = true;             // values -> vj_hy41_q8s_val (exact ValuesKA, 38 VGPR)
    bool out = true;             // out -> vj_hy41_q8s_one_l16 (win) / vj_hy41_q8s_one_l8 (spr)
    bool engram = true;          // engram_kv -> vj_hy41_q8s_one_l8 (whole 15360 or split 5120)
    bool dense0 = true;          // layer 0 dense_gate/up/down -> q8s_one_l4 (+SwiGLU if dense0_gu_w!=0) & l4_s3/l8
    uint64_t dense0_gu_w = 0;    // optional interleaved q8s SwiGLU weight VA for L0 d_gate|d_up (30.1 MiB)
    uint64_t dense0_down_tmp = 0;// optional 49,152 B zeroed scratch for wait-free K-split 3 L0 dense_down
};

namespace detail {

struct Q8MatRef {
    uint64_t w = 0, x = 0, y = 0;
    uint32_t rows = 0, cols = 0, mode = kQ8sStore;
};

inline bool extract_single_q8(const Launch& lx, Q8MatRef& out) {
    if (!lx.kernel || lx.gy != 1u) return false;
    if (!std::strcmp(lx.kernel, "vj_hy41_dense") && lx.bytes == sizeof(DenseKA)) {
        DenseKA d{};
        std::memcpy(&d, lx.ka, sizeof d);
        if (d.M != 1u || d.fmt != kQ8_0 || !d.w || !d.x || !d.y || !d.rows || !d.cols) return false;
        out = {d.w, d.x, d.y, d.rows, d.cols, (d.flags & kAddToOut) ? uint32_t(kQ8sAdd) : uint32_t(kQ8sStore)};
        return true;
    }
    if (lx.bytes == sizeof(Q8Args) &&
        (!std::strcmp(lx.kernel, "vj_hy41_q8_row1_nb8") || !std::strcmp(lx.kernel, "vj_hy41_q8_row1_nb12") ||
         !std::strcmp(lx.kernel, "vj_hy41_q8_row1_nb24") || !std::strcmp(lx.kernel, "vj_hy41_q8_short_q4") ||
         !std::strcmp(lx.kernel, "vj_hy41_q8_short_e8") || !std::strcmp(lx.kernel, "vj_hy41_q8_short_e4"))) {
        Q8Args a{};
        std::memcpy(&a, lx.ka, sizeof a);
        if (a.abi != kQ8Abi || a.nseg != 1u) return false;
        const Q8Seg& s = a.s[0];
        const uint32_t nb = s.shape & 255u, sub = (s.shape >> 8) & 255u;
        const uint32_t mode = (s.shape >> 16) & 255u, fmt = (s.shape >> 24) & 255u;
        if (fmt != kFmtQ8 || sub == 0u || (mode != kQ8Store && mode != kQ8Add) || !s.w || !s.x || !s.y || !s.rows)
            return false;
        out = {s.w, s.x, s.y, s.rows, (256u * nb) / sub, mode == kQ8Add ? uint32_t(kQ8sAdd) : uint32_t(kQ8sStore)};
        return true;
    }
    return false;
}

inline bool extract_multi_q8(const Launch& lx, std::vector<Q8MatRef>& segs) {
    if (!lx.kernel || lx.gy != 1u || lx.bytes != sizeof(Q8Args)) return false;
    if (std::strcmp(lx.kernel, "vj_hy41_q8_row1_nb12") && std::strcmp(lx.kernel, "vj_hy41_q8_attn_in_16") &&
        std::strcmp(lx.kernel, "vj_hy41_q8_attn_in_8"))
        return false;
    Q8Args a{};
    std::memcpy(&a, lx.ka, sizeof a);
    if (a.abi != kQ8Abi || a.nseg < 2u || a.nseg > kQ8MaxSeg) return false;
    for (uint32_t i = 0; i < a.nseg; ++i) {
        const Q8Seg& s = a.s[i];
        const uint32_t nb = s.shape & 255u, sub = (s.shape >> 8) & 255u;
        const uint32_t mode = (s.shape >> 16) & 255u, fmt = (s.shape >> 24) & 255u;
        if (fmt != kFmtQ8 || sub == 0u || mode != kQ8Store || !s.w || !s.x || !s.y || !s.rows) return false;
        segs.push_back({s.w, s.x, s.y, s.rows, (256u * nb) / sub, kQ8sStore});
    }
    return true;
}

inline bool build_in4(const std::vector<Q8MatRef>& segs, uint16_t layer, Launch& out) {
    if (segs.size() < 3u || segs.size() > 4u) return false;
    Q8sInKA a{};
    a.nseg = uint32_t(segs.size());
    for (uint32_t i = 0; i < kQ8sMaxSeg; ++i) a.wg_end[i] = 0xffffffffu;
    uint32_t wg = 0;
    for (size_t i = 0; i < segs.size(); ++i) {
        const auto& s = segs[i];
        if (s.cols != kDim || !s.w || !s.x || !s.y || !s.rows || (s.rows % 64u) || s.mode != kQ8sStore) return false;
        if (i == 0u) a.x = s.x;
        else if (s.x != a.x) return false;
        wg += s.rows / 64u;
        a.wg_end[i] = wg;
        a.w[i] = s.w;
        a.y[i] = s.y;
    }
    out = {};
    out.kernel = "vj_hy41_q8s_in4";
    out.gx = wg;
    out.gy = 1u;
    out.block = 256u;
    out.bytes = sizeof a;
    out.layer = layer;
    out.what = segs.size() == 4u ? "q_a+kv_a+gate+index_k" : "q_a+kv_a+gate";
    std::memcpy(out.ka, &a, sizeof a);
    return true;
}

inline bool build_one(const Q8MatRef& m, const Launch& base, const char* kernel, uint32_t waves, uint32_t split,
                      uint64_t tmp, Launch& out) {
    if (!m.w || !m.x || !m.y || !m.rows || !m.cols || (m.rows % 64u) || (m.cols % 64u)) return false;
    if (split > 1u && !tmp) return false;
    Q8sOneKA a{m.w, m.x, m.y, tmp, m.rows, m.cols, m.mode, 0u};
    out = base;
    out.kernel = kernel;
    out.gx = (m.rows / 64u) * split;
    out.gy = 1u;
    out.block = waves * 64u;
    out.bytes = sizeof a;
    std::memcpy(out.ka, &a, sizeof a);
    return true;
}

}  // namespace detail

// Emit in-place GPU repack launches (vj_hy41_q8_to_q8s -> vj_hy41_copy) through one reusable scratch buffer.
// `enqueue(const Launch&)` should submit with a barrier after each launch (zero extra permanent weight VRAM).
template <class EnqueueFn>
inline bool q8s_stage_in_place(const CardWeights& w, uint32_t card, uint32_t layers, uint64_t scratch_va,
                               uint64_t scratch_bytes, const Q8sStepOpts& opts, EnqueueFn enqueue,
                               uint32_t engram_rows = kEngramRows) {
    if (card >= kCards || layers == 0u || layers > kLayers || !scratch_va || (scratch_va & 63u)) return false;
    const auto repack_one = [&](uint64_t va, uint32_t rows, uint32_t cols, uint16_t l) -> bool {
        if (!va || (rows % 64u) || (cols % 64u)) return false;
        const uint64_t bytes = uint64_t(rows) * q8_stride(cols);
        if (bytes > scratch_bytes || (bytes & 3u)) return false;
        Launch r{};
        if (!q8s_repack_launch(va, scratch_va, rows, cols, l, r)) return false;
        if (!enqueue(r)) return false;
        CopyKA cp{va, scratch_va, uint32_t(bytes / 4u)};
        Launch c{};
        c.kernel = "vj_hy41_copy";
        c.gx = (cp.words + 255u) / 256u;
        c.gy = 1u;
        c.block = 256u;
        c.bytes = sizeof cp;
        c.layer = l;
        c.what = "copy q8s";
        std::memcpy(c.ka, &cp, sizeof cp);
        return enqueue(c);
    };
    for (uint32_t l = 0; l < layers; ++l) {
        const LayerWeights& L = w.layer[l];
        const bool sp = is_sparse(l);
        const Range v = value_cols(l, card);
        const uint32_t qb_rows = sp ? (heads(l) * kHeadDim) : v.count;
        const uint32_t kb_rows = sp ? (heads(l) * kKvRank) : (head_range(l, card).count * kKvRank);
        if (opts.stage_a) {
            if (!repack_one(L.q_a, kQRank, kDim, uint16_t(l))) return false;
            if (!repack_one(L.kv_a, kKvRow, kDim, uint16_t(l))) return false;
            if (!repack_one(L.gate, v.count, kDim, uint16_t(l))) return false;
            if (sp && !repack_one(L.ix_k, kIdxDim, kDim, uint16_t(l))) return false;
        }
        if (opts.qb && !repack_one(L.q_b, qb_rows, kQRank, uint16_t(l))) return false;
        if (opts.kb && !repack_one(L.k_b, kb_rows, kNope, uint16_t(l))) return false;
        if (opts.val && !repack_one(L.v_b, v.count, kKvRank, uint16_t(l))) return false;
        if (opts.out && !repack_one(L.out, kDim, v.count, uint16_t(l))) return false;
        if (opts.engram && has_engram(l) && !repack_one(L.en_kv, engram_rows, 1536u, uint16_t(l))) return false;
        if (opts.dense0 && l == 0u) {
            if (opts.dense0_gu_w) {
                Launch r{};
                if (!q8s_repack_swiglu_launch(L.d_gate, L.d_up, opts.dense0_gu_w, kDenseShare, kDim, 0u, r))
                    return false;
                if (!enqueue(r)) return false;
            } else {
                if (!repack_one(L.d_gate, kDenseShare, kDim, 0u)) return false;
                if (!repack_one(L.d_up, kDenseShare, kDim, 0u)) return false;
            }
            if (!repack_one(L.d_down, kDim, kDenseShare, 0u)) return false;
        }
    }
    return true;
}

// Atomically patch a StepBuilder / fused_arm() PlacedVec to use the card-proven +q8s kernels.
// Works on plain lists, +dense lists, or +q8exact lists, and composes cleanly with +stack (opts.stage_a=false).
// Returns false without mutating `list` if any expected launch is missing or malformed.
template <class PlacedVec>
inline bool q8s_step_patch(PlacedVec& list, uint32_t card, uint32_t layers, const Q8sStepOpts& opts = {}) {
    if (card >= kCards || layers == 0u || layers > kLayers) return false;

    std::vector<uint8_t> saw_a(layers, 0), saw_qb(layers, 0), saw_kb(layers, 0), saw_val(layers, 0), saw_out(layers, 0);
    std::vector<uint8_t> saw_ik(layers, 0), saw_eng(layers, 0), drop_idx(list.size(), 0);
    bool saw_d0_g = false, saw_d0_u = false, saw_d0_dn = false;

    PlacedVec out;
    out.reserve(list.size());

    for (size_t i = 0; i < list.size(); ++i) {
        if (drop_idx[i]) continue;
        auto item = list[i];
        const Launch& lx = item.x;
        const uint32_t l = lx.layer;
        if (l >= layers || !lx.what || !lx.kernel) {
            out.push_back(item);
            continue;
        }
        const bool sp = is_sparse(l);
        const Range h = head_range(l, card), v = value_cols(l, card);

        // 1. Stage A: q_a + kv_a + gate (+ index_k on sparse) -> vj_hy41_q8s_in4
        if (opts.stage_a && (!std::strcmp(lx.what, "q_a") || !std::strcmp(lx.what, "q_a+kv_a+gate") ||
                             !std::strcmp(lx.what, "q_a+kv_a+gate+index_k"))) {
            if (saw_a[l]) return false;
            std::vector<detail::Q8MatRef> segs;
            uint32_t extra_covers = 0;
            if (!std::strcmp(lx.what, "q_a")) {
                if (i + 2 >= list.size() || list[i + 1].x.layer != l || list[i + 2].x.layer != l ||
                    !list[i + 1].x.what || !list[i + 2].x.what ||
                    std::strcmp(list[i + 1].x.what, "kv_a") || std::strcmp(list[i + 2].x.what, "gate"))
                    return false;
                detail::Q8MatRef m0, m1, m2;
                if (!detail::extract_single_q8(lx, m0) || !detail::extract_single_q8(list[i + 1].x, m1) ||
                    !detail::extract_single_q8(list[i + 2].x, m2))
                    return false;
                segs = {m0, m1, m2};
                drop_idx[i + 1] = drop_idx[i + 2] = 1;
                extra_covers += list[i + 1].covers + list[i + 2].covers;
            } else {
                if (!detail::extract_multi_q8(lx, segs)) return false;
            }
            if (sp && segs.size() == 3u) {
                size_t j = i + 1;
                while (j < list.size() && list[j].x.layer == l &&
                       (!list[j].x.what || std::strcmp(list[j].x.what, "index k")))
                    ++j;
                if (j >= list.size() || list[j].x.layer != l) return false;
                detail::Q8MatRef mik;
                if (!detail::extract_single_q8(list[j].x, mik)) return false;
                segs.push_back(mik);
                drop_idx[j] = 1;
                extra_covers += list[j].covers;
            }
            if (segs.size() != (sp ? 4u : 3u)) return false;
            if (segs[0].rows != kQRank || segs[1].rows != kKvRow || segs[2].rows != v.count ||
                (sp && segs[3].rows != kIdxDim))
                return false;
            Launch nw{};
            if (!detail::build_in4(segs, uint16_t(l), nw)) return false;
            item.x = nw;
            item.covers += extra_covers;
            saw_a[l] = 1;
            if (sp) saw_ik[l] = 1;
            out.push_back(item);
            continue;
        }

        // 2. q_b -> vj_hy41_q8s_one_f8x2
        if (opts.qb && !std::strcmp(lx.what, "q_b")) {
            if (saw_qb[l]) return false;
            detail::Q8MatRef m;
            if (!detail::extract_single_q8(lx, m) || m.rows != h.count * kHeadDim || m.cols != kQRank) return false;
            Launch nw{};
            if (!detail::build_one(m, lx, "vj_hy41_q8s_one_f8x2", 8u, 1u, 0u, nw)) return false;
            item.x = nw;
            saw_qb[l] = 1;
            out.push_back(item);
            continue;
        }

        // 3. k_b -> vj_hy41_q8s_kb_loop (unchanged AbsorbKA)
        if (opts.kb && !std::strcmp(lx.what, "k_b")) {
            if (saw_kb[l] || lx.bytes != sizeof(AbsorbKA) || lx.gy != 1u) return false;
            if (std::strcmp(lx.kernel, "vj_hy41_absorb") && std::strcmp(lx.kernel, "vj_hy41_q8_k_exact_32") &&
                std::strcmp(lx.kernel, "vj_hy41_q8_ks16_64") && std::strcmp(lx.kernel, "vj_hy41_q8_ks16_32") &&
                std::strcmp(lx.kernel, "vj_hy41_q8_k8"))
                return false;
            AbsorbKA a{};
            std::memcpy(&a, lx.ka, sizeof a);
            if (a.nh != h.count || !a.q || !a.k_b || !a.rope || !a.qh) return false;
            item.x.kernel = "vj_hy41_q8s_kb_loop";
            item.x.gx = a.nh * 8u;
            item.x.block = 64u;
            saw_kb[l] = 1;
            out.push_back(item);
            continue;
        }

        // 4. values -> vj_hy41_q8s_val (unchanged ValuesKA)
        if (opts.val && !std::strcmp(lx.what, "values")) {
            if (saw_val[l] || lx.bytes != sizeof(ValuesKA) || lx.gy != 1u) return false;
            if (std::strcmp(lx.kernel, "vj_hy41_values") && std::strcmp(lx.kernel, "vj_hy41_q8_v_fast_32") &&
                std::strcmp(lx.kernel, "vj_hy41_q8_v16"))
                return false;
            ValuesKA a{};
            std::memcpy(&a, lx.ka, sizeof a);
            if (a.nh != h.count || !a.lat || !a.v_b || !a.gate || !a.o) return false;
            item.x.kernel = "vj_hy41_q8s_val";
            item.x.gx = a.nh * 4u;
            item.x.block = 256u;
            saw_val[l] = 1;
            out.push_back(item);
            continue;
        }

        // 5. out -> vj_hy41_q8s_one_l16 (win) / vj_hy41_q8s_one_l8 (spr)
        if (opts.out && !std::strcmp(lx.what, "out")) {
            if (saw_out[l]) return false;
            detail::Q8MatRef m;
            if (!detail::extract_single_q8(lx, m) || m.rows != kDim || m.cols != v.count) return false;
            Launch nw{};
            const bool wide = !sp;
            if (!detail::build_one(m, lx, wide ? "vj_hy41_q8s_one_l16" : "vj_hy41_q8s_one_l8", wide ? 16u : 8u, 1u, 0u,
                                   nw))
                return false;
            item.x = nw;
            saw_out[l] = 1;
            out.push_back(item);
            continue;
        }

        // 6. engram_kv -> vj_hy41_q8s_one_l8 (whole 15360 or split 5120)
        if (opts.engram && has_engram(l) && !std::strcmp(lx.what, "engram kv")) {
            if (saw_eng[l]) return false;
            detail::Q8MatRef m;
            if (!detail::extract_single_q8(lx, m) || m.cols != 1536u || (m.rows != kEngramRows && m.rows != kEngramShare))
                return false;
            Launch nw{};
            if (!detail::build_one(m, lx, "vj_hy41_q8s_one_l8", 8u, 1u, 0u, nw)) return false;
            item.x = nw;
            saw_eng[l] = 1;
            out.push_back(item);
            continue;
        }

        // 7. Layer-0 dense
        if (opts.dense0 && l == 0u && !std::strcmp(lx.what, "dense gate")) {
            if (saw_d0_g) return false;
            detail::Q8MatRef mg;
            if (!detail::extract_single_q8(lx, mg) || mg.rows != kDenseShare || mg.cols != kDim) return false;
            if (opts.dense0_gu_w) {
                if (i + 2 >= list.size() || list[i + 1].x.layer != 0u || list[i + 2].x.layer != 0u ||
                    !list[i + 1].x.what || !list[i + 2].x.what ||
                    std::strcmp(list[i + 1].x.what, "dense up") || std::strcmp(list[i + 2].x.what, "act") ||
                    list[i + 2].x.bytes != sizeof(ActKA))
                    return false;
                detail::Q8MatRef mu;
                if (!detail::extract_single_q8(list[i + 1].x, mu) || mu.rows != kDenseShare || mu.cols != kDim ||
                    mu.x != mg.x)
                    return false;
                ActKA act{};
                std::memcpy(&act, list[i + 2].x.ka, sizeof act);
                if (act.n != kDenseShare || act.g != mg.y || act.v != mu.y || !act.z) return false;
                Q8sOneKA a{opts.dense0_gu_w, mg.x, act.z, 0u, kDenseShare * 2u, kDim, kQ8sSwiGlu, 0u};
                item.x = {};
                item.x.kernel = "vj_hy41_q8s_one_l4";
                item.x.gx = kDenseShare / 32u;
                item.x.gy = 1u;
                item.x.block = 256u;
                item.x.bytes = sizeof a;
                item.x.layer = 0u;
                item.x.what = "dense_gate+up+act";
                std::memcpy(item.x.ka, &a, sizeof a);
                item.covers += list[i + 1].covers + list[i + 2].covers;
                drop_idx[i + 1] = drop_idx[i + 2] = 1;
                saw_d0_g = saw_d0_u = true;
            } else {
                Launch nw{};
                if (!detail::build_one(mg, lx, "vj_hy41_q8s_one_l4", 4u, 1u, 0u, nw)) return false;
                item.x = nw;
                saw_d0_g = true;
            }
            out.push_back(item);
            continue;
        }
        if (opts.dense0 && l == 0u && !std::strcmp(lx.what, "dense up")) {
            if (saw_d0_u) return false;
            detail::Q8MatRef mu;
            if (!detail::extract_single_q8(lx, mu) || mu.rows != kDenseShare || mu.cols != kDim) return false;
            Launch nw{};
            if (!detail::build_one(mu, lx, "vj_hy41_q8s_one_l4", 4u, 1u, 0u, nw)) return false;
            item.x = nw;
            saw_d0_u = true;
            out.push_back(item);
            continue;
        }
        if (opts.dense0 && l == 0u && !std::strcmp(lx.what, "dense down")) {
            if (saw_d0_dn) return false;
            detail::Q8MatRef md;
            if (!detail::extract_single_q8(lx, md) || md.rows != kDim || md.cols != kDenseShare) return false;
            Launch nw{};
            if (opts.dense0_down_tmp) {
                if (!detail::build_one(md, lx, "vj_hy41_q8s_one_l4_s3", 4u, 3u, opts.dense0_down_tmp, nw)) return false;
            } else {
                if (!detail::build_one(md, lx, "vj_hy41_q8s_one_l8", 8u, 1u, 0u, nw)) return false;
            }
            item.x = nw;
            saw_d0_dn = true;
            out.push_back(item);
            continue;
        }

        out.push_back(item);
    }

    for (uint32_t l = 0; l < layers; ++l) {
        if (opts.stage_a && !saw_a[l]) return false;
        if (opts.stage_a && is_sparse(l) && !saw_ik[l]) return false;
        if (opts.qb && !saw_qb[l]) return false;
        if (opts.kb && !saw_kb[l]) return false;
        if (opts.val && !saw_val[l]) return false;
        if (opts.out && !saw_out[l]) return false;
        if (opts.engram && has_engram(l) && !saw_eng[l]) return false;
    }
    if (opts.dense0 && (!saw_d0_g || !saw_d0_u || !saw_d0_dn)) return false;

    list = std::move(out);
    return true;
}


// Call AFTER beside_patch (and BEFORE any split/join patch): convert the remaining Stage A
// vj_hy41_q8s_in4 launches (q_a+kv_a(+index_k), optional early gate tiles) to the 32-row
// sub-tile kernel (2x groups, block 512, same Q8sInKA). All layers must be present.
template <class PlacedVec>
inline bool q8s_sub8_stage_a_patch(PlacedVec& list, uint32_t layers) {
    if (!layers || layers > kLayers) return false;
    PlacedVec out;
    out.reserve(list.size());
    std::vector<uint8_t> seen(layers, 0);
    for (const auto& item : list) {
        Launch x = item.x;
        if (x.kernel && !std::strcmp(x.kernel, "vj_hy41_q8s_in4") && x.what &&
            !std::strncmp(x.what, "q_a+kv_a", 8)) {
            if (x.layer >= layers || seen[x.layer] || x.gy != 1u || x.block != 256u || x.bytes != sizeof(Q8sInKA))
                return false;
            seen[x.layer] = 1;
            x.kernel = "vj_hy41_q8s_in_sub8";
            x.gx *= 2u;
            x.block = 512u;
        }
        out.push_back(item);
        out.back().x = x;
    }
    for (uint32_t l = 0; l < layers; ++l) if (!seen[l]) return false;
    list = std::move(out);
    return true;
}

// Verify EVERY address and exact byte extent of EVERY q8s kernel in `list` via caller-provided
// `check_span(uint64_t va, uint64_t bytes, const char* tag) -> bool`.
template <class PlacedVec, class SpanCheckFn>
inline bool q8s_step_verify_spans(const PlacedVec& list, SpanCheckFn check_span) {
    for (const auto& item : list) {
        const Launch& lx = item.x;
        if (!lx.kernel) return false;
        const bool sub8 = !std::strcmp(lx.kernel, "vj_hy41_q8s_in_sub8");
        if (!std::strcmp(lx.kernel, "vj_hy41_q8s_in4") || !std::strcmp(lx.kernel, "vj_hy41_q8s_in8") || sub8) {
            if (lx.bytes != sizeof(Q8sInKA)) return false;
            Q8sInKA a{};
            std::memcpy(&a, lx.ka, sizeof a);
            if (a.nseg == 0u || a.nseg > kQ8sMaxSeg) return false;
            if (!check_span(a.x, uint64_t(kDim) * 4u, "q8s_in.x")) return false;
            uint32_t prev = 0;
            for (uint32_t s = 0; s < a.nseg; ++s) {
                if (a.wg_end[s] <= prev) return false;
                const uint32_t rows = (a.wg_end[s] - prev) * 64u;
                prev = a.wg_end[s];
                if (!check_span(a.w[s], uint64_t(rows) * q8_stride(kDim), "q8s_in.w")) return false;
                if (!check_span(a.y[s], uint64_t(rows) * 4u, "q8s_in.y")) return false;
            }
            if (sub8 ? (lx.gx != 2u * prev || lx.block != 512u) : (lx.gx != prev)) return false;
        } else if (!std::strncmp(lx.kernel, "vj_hy41_q8s_one_", 16)) {
            if (lx.bytes != sizeof(Q8sOneKA)) return false;
            Q8sOneKA a{};
            std::memcpy(&a, lx.ka, sizeof a);
            if (!a.rows || !a.cols || (a.rows % 64u) || (a.cols % 64u)) return false;
            const uint32_t y_rows = (a.mode == kQ8sSwiGlu) ? (a.rows / 2u) : a.rows;
            if (!check_span(a.w, uint64_t(a.rows) * q8_stride(a.cols), "q8s_one.w")) return false;
            if (!check_span(a.x, uint64_t(a.cols) * 4u, "q8s_one.x")) return false;
            if (!check_span(a.y, uint64_t(y_rows) * 4u, "q8s_one.y")) return false;
            if (a.tmp && !check_span(a.tmp, uint64_t(a.rows / 64u) * kQ8sTmp, "q8s_one.tmp")) return false;
        } else if (!std::strcmp(lx.kernel, "vj_hy41_q8s_kb_loop") || !std::strcmp(lx.kernel, "vj_hy41_q8s_kb_flat")) {
            if (lx.bytes != sizeof(AbsorbKA)) return false;
            AbsorbKA a{};
            std::memcpy(&a, lx.ka, sizeof a);
            if (!a.nh || lx.gx != a.nh * 8u || lx.block != 64u) return false;
            if (!check_span(a.q, uint64_t(a.nh) * kHeadDim * 4u, "q8s_kb.q")) return false;
            if (!check_span(a.k_b, uint64_t(a.nh) * kKvRank * q8_stride(kNope), "q8s_kb.k_b")) return false;
            if (!check_span(a.rope, uint64_t(kRot) * 4u, "q8s_kb.rope")) return false;
            if (!check_span(a.qh, uint64_t(a.nh) * kKvRow * 4u, "q8s_kb.qh")) return false;
        } else if (!std::strcmp(lx.kernel, "vj_hy41_q8s_val")) {
            if (lx.bytes != sizeof(ValuesKA)) return false;
            ValuesKA a{};
            std::memcpy(&a, lx.ka, sizeof a);
            if (!a.nh || lx.gx != a.nh * 4u || lx.block != 256u) return false;
            if (!check_span(a.lat, uint64_t(a.nh) * kKvRank * 4u, "q8s_val.lat")) return false;
            if (!check_span(a.v_b, uint64_t(a.nh) * kHeadDim * q8_stride(kKvRank), "q8s_val.v_b")) return false;
            if (!check_span(a.gate, uint64_t(a.nh) * kHeadDim * 4u, "q8s_val.gate")) return false;
            if (!check_span(a.o, uint64_t(a.nh) * kHeadDim * 4u, "q8s_val.o")) return false;
        }
    }
    return true;
}

}  // namespace vegajet::hy41
