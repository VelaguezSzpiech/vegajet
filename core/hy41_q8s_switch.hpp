// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in host packers and single-token Launch builders for the zero-extra-VRAM q8s
// attention-matrix, Engram, and layer-0 dense suite (all kernel args <= 96 B, fit Launch::ka[256]).
// Every helper checks all preconditions and returns false without mutating `out` on mismatch.
#pragma once
#include "core/hy41_step.hpp"
#include "ops/kernels/hy41/vj_hy41_q8s_attn_abi.hpp"
#include <cstring>
#include <vector>

namespace vegajet::hy41 {

// Host packer: loader's native Q8_0 layout ([rows][int8 q[cols], fp16 d[cols/32]]) -> q8s (same bytes).
inline void q8s_pack_native(uint8_t* dst, const uint8_t* native_src, uint32_t rows, uint32_t cols) {
    const uint32_t tiles = rows / 64u, recs = cols / 64u;
    const size_t stride = size_t(cols) + size_t(cols / 16u);
    for (uint32_t t = 0; t < tiles; ++t) {
        for (uint32_t rec = 0; rec < recs; ++rec) {
            uint8_t* d = dst + (uint64_t(t) * recs + rec) * kQ8sRec;
            for (uint32_t r = 0; r < 64u; ++r) {
                const uint8_t* s = native_src + size_t(t * 64u + r) * stride;
                std::memcpy(d + r * 4u, s + cols + rec * 4u, 4);
                for (uint32_t p = 0; p < 4u; ++p)
                    std::memcpy(d + 256u + p * 1024u + r * 16u, s + rec * 64u + p * 16u, 16);
            }
        }
    }
}

// Host packer: native gate + up (out_rows x cols each) -> interleaved q8s kQ8sSwiGlu (2*out_rows x cols).
inline void q8s_pack_native_swiglu(uint8_t* dst, const uint8_t* native_gate, const uint8_t* native_up,
                                   uint32_t out_rows, uint32_t cols) {
    const uint32_t tiles = out_rows / 32u, recs = cols / 64u;
    const size_t stride = size_t(cols) + size_t(cols / 16u);
    for (uint32_t t = 0; t < tiles; ++t) {
        for (uint32_t rec = 0; rec < recs; ++rec) {
            uint8_t* d = dst + (uint64_t(t) * recs + rec) * kQ8sRec;
            for (uint32_t r = 0; r < 64u; ++r) {
                const uint8_t* base = (r & 1u) ? native_up : native_gate;
                const uint8_t* s = base + size_t(t * 32u + (r >> 1)) * stride;
                std::memcpy(d + r * 4u, s + cols + rec * 4u, 4);
                for (uint32_t p = 0; p < 4u; ++p)
                    std::memcpy(d + 256u + p * 1024u + r * 16u, s + rec * 64u + p * 16u, 16);
            }
        }
    }
}

// GPU repack launches (zero extra weight VRAM when staged through a 25 MiB scratch buffer).
inline bool q8s_repack_launch(uint64_t src, uint64_t dst, uint32_t rows, uint32_t cols, uint16_t layer, Launch& out) {
    if (!src || !dst || !rows || !cols || (rows % 64u) || (cols % 64u)) return false;
    Q8RepackKA a{src, dst, rows, cols};
    out = {};
    out.kernel = "vj_hy41_q8_to_q8s";
    out.gx = (rows / 64u) * (cols / 64u);
    out.gy = 1u;
    out.block = 256u;
    out.bytes = sizeof a;
    out.layer = layer;
    out.what = "repack q8s";
    std::memcpy(out.ka, &a, sizeof a);
    return true;
}

inline bool q8s_repack_swiglu_launch(uint64_t src_gate, uint64_t src_up, uint64_t dst,
                                     uint32_t out_rows, uint32_t cols, uint16_t layer, Launch& out) {
    if (!src_gate || !src_up || !dst || !out_rows || !cols || (out_rows % 32u) || (cols % 64u)) return false;
    Q8RepackSwiGluKA a{src_gate, src_up, dst, out_rows, cols};
    out = {};
    out.kernel = "vj_hy41_q8_to_q8s_swiglu";
    out.gx = (out_rows / 32u) * (cols / 64u);
    out.gy = 1u;
    out.block = 256u;
    out.bytes = sizeof a;
    out.layer = layer;
    out.what = "repack q8s swiglu";
    std::memcpy(out.ka, &a, sizeof a);
    return true;
}

// Stage A: fuse 2..4 q8s 3072-col projections sharing x (q_a, kv_a, gate, [index_k]). waves in {4, 8}.
inline bool q8s_attn_in_launch(const std::vector<const Launch*>& xs, Launch& out, uint32_t waves = 8u) {
    if (xs.size() < 2u || xs.size() > 4u || (waves != 4u && waves != 8u)) return false;
    Q8sInKA a{};
    a.nseg = uint32_t(xs.size());
    for (uint32_t i = 0; i < kQ8sMaxSeg; ++i) a.wg_end[i] = 0xffffffffu;
    uint32_t wg = 0;
    for (size_t i = 0; i < xs.size(); ++i) {
        const Launch* lx = xs[i];
        if (!lx || !lx->kernel || std::strcmp(lx->kernel, "vj_hy41_dense") != 0 ||
            lx->gy != 1u || lx->bytes != sizeof(DenseKA)) return false;
        DenseKA d{};
        std::memcpy(&d, lx->ka, sizeof d);
        if (d.M != 1u || d.flags != 0u || d.fmt != kQ8_0 || d.cols != 3072u ||
            !d.w || !d.x || !d.y || !d.rows || (d.rows % 64u)) return false;
        if (i == 0u) a.x = d.x;
        else if (d.x != a.x) return false;
        wg += d.rows / 64u;
        a.wg_end[i] = wg;
        a.w[i] = d.w;
        a.y[i] = d.y;
    }
    out = {};
    out.kernel = waves == 8u ? "vj_hy41_q8s_in8" : "vj_hy41_q8s_in4";
    out.gx = wg;
    out.gy = 1u;
    out.block = waves * 64u;
    out.bytes = sizeof a;
    out.layer = xs[0]->layer;
    out.what = xs.size() == 4u ? "q_a+kv_a+gate+index_k" : "q_a+kv_a+gate";
    std::memcpy(out.ka, &a, sizeof a);
    return true;
}

// Single q8s matrix launch (q_b, out, engram_kv, dense_down).
// form: 0=l4, 1=l8, 2=l16, 3=l8_s2, 4=l4_s3, 5=l4_s5, 6=f8x2, 7=f4x2_s2, 8=f2x2_s4, 9=f4x2_s3, 10=f8x3.
inline bool q8s_one_launch(const Launch& plain, Launch& out, uint32_t form, uint64_t tmp = 0u) {
    if (!plain.kernel || std::strcmp(plain.kernel, "vj_hy41_dense") != 0 ||
        plain.gy != 1u || plain.bytes != sizeof(DenseKA) || form > 10u) return false;
    DenseKA d{};
    std::memcpy(&d, plain.ka, sizeof d);
    if (d.M != 1u || d.fmt != kQ8_0 || !d.w || !d.x || !d.y || !d.rows || !d.cols ||
        (d.rows % 64u) || (d.cols % 64u)) return false;
    static const char* const kNames[11] = {
        "vj_hy41_q8s_one_l4",      "vj_hy41_q8s_one_l8",      "vj_hy41_q8s_one_l16",
        "vj_hy41_q8s_one_l8_s2",   "vj_hy41_q8s_one_l4_s3",   "vj_hy41_q8s_one_l4_s5",
        "vj_hy41_q8s_one_f8x2",    "vj_hy41_q8s_one_f4x2_s2", "vj_hy41_q8s_one_f2x2_s4",
        "vj_hy41_q8s_one_f4x2_s3", "vj_hy41_q8s_one_f8x3"
    };
    static const uint32_t kW[11] = {4, 8, 16, 8, 4, 4, 8, 4, 2, 4, 8};
    static const uint32_t kS[11] = {1, 1,  1, 2, 3, 5, 1, 2, 4, 3, 1};
    static const uint32_t kF[11] = {0, 0,  0, 0, 0, 0, 2, 2, 2, 2, 3};
    const uint32_t S = kS[form], W = kW[form], F = kF[form];
    if (S > 1u && !tmp) return false;
    if (F > 0u && (d.cols / 64u) != W * S * F) return false;
    Q8sOneKA a{d.w, d.x, d.y, tmp, d.rows, d.cols, (d.flags & kAddToOut) ? uint32_t(kQ8sAdd) : uint32_t(kQ8sStore), 0u};
    out = plain;
    out.kernel = kNames[form];
    out.gx = (d.rows / 64u) * S;
    out.gy = 1u;
    out.block = W * 64u;
    out.bytes = sizeof a;
    std::memcpy(out.ka, &a, sizeof a);
    return true;
}

// Drop-in AbsorbKA k_b + RoPE. flat=true -> vj_hy41_q8s_kb_flat (64 VGPR); false -> kb_loop (48 VGPR).
inline bool q8s_attn_kb_launch(const Launch& plain_kb, Launch& out, bool flat = true) {
    if (!plain_kb.kernel || std::strcmp(plain_kb.kernel, "vj_hy41_absorb") != 0 ||
        plain_kb.gy != 1u || plain_kb.bytes != sizeof(AbsorbKA)) return false;
    AbsorbKA a{};
    std::memcpy(&a, plain_kb.ka, sizeof a);
    if (!a.nh || a.nh > 32u || !a.q || !a.k_b || !a.rope || !a.qh) return false;
    out = plain_kb;
    out.kernel = flat ? "vj_hy41_q8s_kb_flat" : "vj_hy41_q8s_kb_loop";
    out.gx = a.nh * 8u;
    out.block = 64u;
    return true;
}

// Drop-in ValuesKA v_b * sigmoid(gate). tmp == 0 -> vj_hy41_q8s_val (4 waves); tmp != 0 -> val_s2 (2-way split).
inline bool q8s_attn_val_launch(const Launch& plain_v, Launch& out, uint64_t tmp = 0u) {
    if (!plain_v.kernel || std::strcmp(plain_v.kernel, "vj_hy41_values") != 0 ||
        plain_v.gy != 1u || plain_v.bytes != sizeof(ValuesKA)) return false;
    ValuesKA a{};
    std::memcpy(&a, plain_v.ka, sizeof a);
    if (!a.nh || a.nh > 32u || !a.lat || !a.v_b || !a.gate || !a.o) return false;
    out = plain_v;
    if (!tmp) {
        out.kernel = "vj_hy41_q8s_val";
        out.gx = a.nh * 4u;
        out.block = 256u;
        return true;
    }
    Q8sValSplitKA s{a, tmp};
    out.kernel = "vj_hy41_q8s_val_s2";
    out.gx = a.nh * 8u;
    out.block = 128u;
    out.bytes = sizeof s;
    std::memcpy(out.ka, &s, sizeof s);
    return true;
}

// Fused layer-0 dense_gate + dense_up + act -> 1 launch (kQ8sSwiGlu on interleaved q8s weights `w_gu`).
inline bool q8s_dense_gu_launch(const Launch& plain_gate, const Launch& plain_up, const Launch& plain_act,
                                uint64_t w_gu, Launch& out, uint32_t waves = 8u) {
    if (!w_gu || (waves != 4u && waves != 8u)) return false;
    if (!plain_gate.kernel || std::strcmp(plain_gate.kernel, "vj_hy41_dense") != 0 ||
        !plain_up.kernel || std::strcmp(plain_up.kernel, "vj_hy41_dense") != 0 ||
        !plain_act.kernel || std::strcmp(plain_act.kernel, "vj_hy41_act") != 0) return false;
    DenseKA g{}, u{}; ActKA act{};
    std::memcpy(&g, plain_gate.ka, sizeof g);
    std::memcpy(&u, plain_up.ka, sizeof u);
    std::memcpy(&act, plain_act.ka, sizeof act);
    if (g.M != 1u || u.M != 1u || g.fmt != kQ8_0 || u.fmt != kQ8_0 ||
        g.rows != u.rows || g.cols != u.cols || g.x != u.x ||
        act.n != g.rows || act.g != g.y || act.v != u.y || !act.z ||
        (g.rows % 32u) || (g.cols % 64u)) return false;
    Q8sOneKA a{w_gu, g.x, act.z, 0u, g.rows * 2u, g.cols, kQ8sSwiGlu, 0u};
    out = {};
    out.kernel = waves == 8u ? "vj_hy41_q8s_one_l8" : "vj_hy41_q8s_one_l4";
    out.gx = g.rows / 32u;
    out.gy = 1u;
    out.block = waves * 64u;
    out.bytes = sizeof a;
    out.layer = plain_gate.layer;
    out.what = "dense_gate+up+act";
    std::memcpy(out.ka, &a, sizeof a);
    return true;
}

}  // namespace vegajet::hy41
