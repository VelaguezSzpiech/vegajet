// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in single-token launch rewrites for the Hy4.1 Flash attention-matrix stream.
// Zero weight repacking, zero extra VRAM. Every helper returns false without modifying
// `out` if any precondition fails (no silent fallback).
// Measured card winners (q8/work/cards/attn_stream1.log, card 0, VRAM code + VRAM kernarg):
//   BIT-EXACT suite (-365 us on top of step9 +q480, -550 us vs step8 base):
//     - Stage A win:  vj_hy41_q8_row1_nb12 at g=180 (q_a+kv_a+gate)
//     - Stage A spr:  q8_attn_in_launch(..., variant=0 -> vj_hy41_q8_attn_in_16, 4 segs incl index_k)
//     - Stage B q_b:  q8_attn_qb_launch(..., depth=4 -> vj_hy41_q8_short_q4)
//     - Stage B k_b:  q8_attn_kb_launch(..., variant=0 -> vj_hy41_q8_k_exact_32)
//   NATIVE FAST suite (-638 us on top of step9 +q480, -815 us vs step8 base, <=1.33e-7 vs double):
//     - Stage B k_b:  q8_attn_kb_launch(..., variant=3 win / 2 spr -> ks16_64 / ks16_32)
//     - Stage D1 val: q8_attn_values_launch(..., variant=3 -> vj_hy41_q8_v_fast_32)
#pragma once
#include "core/hy41_step.hpp"
#include "core/hy41_q8_plan.hpp"
#include <cstring>
#include <vector>

namespace vegajet::hy41 {

struct Q8QKArgs { uint64_t qr, q_b, k_b, rope, q, qh; };
static_assert(sizeof(Q8QKArgs) == 48 && sizeof(Q8QKArgs) <= sizeof(Launch::ka));

// Stage A: fuse 2..4 Q8_0 3072-col projections sharing the same input `x` (q_a, kv_a, gate, [index_k]).
// variant: 0=attn_in_16 (R=16,b=192), 1=attn_in_32 (R=32,b=192),
//          2=attn_in_p2_16 (R=16,b=384), 3=attn_in_p2_32 (R=32,b=384).
// 100% bit-exact with vj_hy41_q8_row1_nb12.
inline bool q8_attn_in_launch(const std::vector<const Launch*>& xs, Launch& out, unsigned variant) {
    if (xs.size() < 2u || xs.size() > 4u || variant > 3u) return false;
    const unsigned R = (variant == 0u || variant == 2u) ? 16u : 32u;
    const unsigned block = variant < 2u ? 192u : 384u;
    static const char* const kNames[4] = {
        "vj_hy41_q8_attn_in_16", "vj_hy41_q8_attn_in_32",
        "vj_hy41_q8_attn_in_p2_16", "vj_hy41_q8_attn_in_p2_32"
    };
    Q8Args args{};
    args.abi = kQ8Abi;
    args.nseg = uint32_t(xs.size());
    uint64_t x0 = 0;
    uint32_t wg = 0;
    for (size_t i = 0; i < xs.size(); ++i) {
        const Launch* lx = xs[i];
        if (!lx || !lx->kernel || std::strcmp(lx->kernel, "vj_hy41_dense") != 0 ||
            lx->gy != 1u || lx->bytes != sizeof(DenseKA)) return false;
        DenseKA d{};
        std::memcpy(&d, lx->ka, sizeof d);
        if (d.M != 1u || d.flags != 0u || d.fmt != kQ8_0 || d.cols != 3072u ||
            !d.w || !d.x || !d.y || !d.rows || (d.rows % R) != 0u) return false;
        if (i == 0u) x0 = d.x;
        else if (d.x != x0) return false;
        wg += d.rows / R;
        args.s[i] = Q8Seg{d.w, d.x, d.y, d.rows, wg, R, 0u, 12u | (1u << 8), 0u};
    }
    out = {};
    out.kernel = kNames[variant];
    out.gx = wg;
    out.gy = 1u;
    out.block = block;
    out.bytes = sizeof args;
    out.layer = xs[0]->layer;
    out.what = xs.size() == 4u ? "q_a+kv_a+gate+index_k" : xs.size() == 3u ? "q_a+kv_a+gate" : "q_a+kv_a";
    std::memcpy(out.ka, &args, sizeof args);
    return true;
}

// Stage B (q_b): fixed-tile short Q8_0 (1024 cols), bit-exact with vj_hy41_q8_row1_nb8.
// depth: 4 (tile=16, g=rows/16) or 8 (tile=32, g=rows/32).
inline bool q8_attn_qb_launch(const Launch& plain_qb, Launch& out, unsigned depth = 4u) {
    if (!plain_qb.kernel || std::strcmp(plain_qb.kernel, "vj_hy41_dense") != 0 ||
        plain_qb.gy != 1u || plain_qb.bytes != sizeof(DenseKA) || (depth != 4u && depth != 8u)) return false;
    DenseKA d{};
    std::memcpy(&d, plain_qb.ka, sizeof d);
    const unsigned tile = 4u * depth;
    if (d.M != 1u || d.flags != 0u || d.fmt != kQ8_0 || d.cols != 1024u ||
        !d.w || !d.x || !d.y || !d.rows || (d.rows % tile) != 0u) return false;
    Q8Args args{};
    unsigned g = 0u;
    if (!q8_plan({{d.rows, 1u, kQ8Store, kFmtQ8, d.w, d.x, d.y}}, 4u, d.rows / tile, args, g) || g != d.rows / tile)
        return false;
    out = plain_qb;
    out.kernel = depth == 4u ? "vj_hy41_q8_short_q4" : "vj_hy41_q8_short_q8";
    out.gx = g;
    out.gy = 1u;
    out.block = 256u;
    out.bytes = sizeof args;
    std::memcpy(out.ka, &args, sizeof args);
    return true;
}

// Stage B (k_b): coalesced bit-exact or stationary-q native absorb + rope.
// variant: 0=k_exact_32 (bit-exact vs absorb), 1=k_exact_64 (bit-exact vs absorb),
//          2=ks16_32 (<=1e-6 vs double), 3=ks16_64 (<=1e-6 vs double).
inline bool q8_attn_kb_launch(const Launch& plain_kb, Launch& out, unsigned variant = 0u) {
    if (!plain_kb.kernel || std::strcmp(plain_kb.kernel, "vj_hy41_absorb") != 0 ||
        plain_kb.gy != 1u || plain_kb.bytes != sizeof(AbsorbKA) || plain_kb.block != 1024u || variant > 3u) return false;
    AbsorbKA a{};
    std::memcpy(&a, plain_kb.ka, sizeof a);
    if (!a.nh || a.nh > 32u || plain_kb.gx != a.nh || !a.q || !a.k_b || !a.rope || !a.qh) return false;
    static const char* const kNames[4] = {
        "vj_hy41_q8_k_exact_32", "vj_hy41_q8_k_exact_64",
        "vj_hy41_q8_ks16_32",    "vj_hy41_q8_ks16_64"
    };
    const unsigned gph = (variant == 0u || variant == 2u) ? 16u : 8u;
    out = plain_kb;
    out.kernel = kNames[variant];
    out.gx = a.nh * gph;
    out.block = 256u;
    return true;
}

// Stage B (fused q_b + k_b + rope in one launch, nh groups).
// variant: 0=qk_256, 1=qk_512, 2=qk_1024, 3=qk_p256, 4=qk_p512.
inline bool q8_attn_qk_launch(const Launch& plain_qb, const Launch& plain_kb, Launch& out, unsigned variant = 4u) {
    if (!plain_qb.kernel || std::strcmp(plain_qb.kernel, "vj_hy41_dense") != 0 ||
        !plain_kb.kernel || std::strcmp(plain_kb.kernel, "vj_hy41_absorb") != 0 ||
        plain_qb.gy != 1u || plain_kb.gy != 1u || plain_qb.bytes != sizeof(DenseKA) ||
        plain_kb.bytes != sizeof(AbsorbKA) || plain_qb.layer != plain_kb.layer || variant > 4u) return false;
    DenseKA q{}; AbsorbKA k{};
    std::memcpy(&q, plain_qb.ka, sizeof q);
    std::memcpy(&k, plain_kb.ka, sizeof k);
    if (q.M != 1u || q.flags != 0u || q.fmt != kQ8_0 || q.cols != 1024u || !k.nh || k.nh > 32u ||
        q.rows != k.nh * 256u || q.y != k.q || !q.w || !q.x || !k.k_b || !k.rope || !k.qh) return false;
    static const char* const kNames[5] = {
        "vj_hy41_q8_qk_256", "vj_hy41_q8_qk_512", "vj_hy41_q8_qk_1024",
        "vj_hy41_q8_qk_p256", "vj_hy41_q8_qk_p512"
    };
    static const unsigned kBlocks[5] = {256u, 512u, 1024u, 256u, 512u};
    Q8QKArgs a{q.x, q.w, k.k_b, k.rope, k.q, k.qh};
    out = {};
    out.kernel = kNames[variant];
    out.gx = k.nh;
    out.gy = 1u;
    out.block = kBlocks[variant];
    out.bytes = sizeof a;
    out.layer = plain_qb.layer;
    out.what = "q_b+k_b";
    std::memcpy(out.ka, &a, sizeof a);
    return true;
}

// Stage D1 (values): stationary-lat native values*sigmoid(gate).
// variant: 0=v_exact_16 (bit-exact vs values), 1=v_exact_32 (bit-exact vs values),
//          2=v_fast_16 (<=1e-6 vs double), 3=v_fast_32 (<=1e-6 vs double).
inline bool q8_attn_values_launch(const Launch& plain_v, Launch& out, unsigned variant = 0u) {
    if (!plain_v.kernel || std::strcmp(plain_v.kernel, "vj_hy41_values") != 0 ||
        plain_v.gy != 1u || plain_v.bytes != sizeof(ValuesKA) || plain_v.block != 256u || variant > 3u) return false;
    ValuesKA a{};
    std::memcpy(&a, plain_v.ka, sizeof a);
    if (!a.nh || a.nh > 32u || plain_v.gx != a.nh * 64u || !a.lat || !a.v_b || !a.gate || !a.o) return false;
    static const char* const kNames[4] = {
        "vj_hy41_q8_v_exact_16", "vj_hy41_q8_v_exact_32",
        "vj_hy41_q8_v_fast_16",  "vj_hy41_q8_v_fast_32"
    };
    const unsigned gph = (variant == 0u || variant == 2u) ? 16u : 8u;
    out = plain_v;
    out.kernel = kNames[variant];
    out.gx = a.nh * gph;
    out.block = 256u;
    return true;
}

// Stage D2 (out): even-row fixed-tile attn_output, bit-exact with vj_hy41_q8_row1_nb24 / nb12.
// depth_w in {8, 12, 16} for cols > 3072 (nb <= 24); depth_s in {8, 16} for cols <= 3072 (nb <= 12).
inline bool q8_attn_out_launch(const Launch& plain_out, Launch& out, unsigned depth_w = 12u, unsigned depth_s = 16u) {
    if (!plain_out.kernel || std::strcmp(plain_out.kernel, "vj_hy41_dense") != 0 ||
        plain_out.gy != 1u || plain_out.bytes != sizeof(DenseKA)) return false;
    DenseKA d{};
    std::memcpy(&d, plain_out.ka, sizeof d);
    if (d.M != 1u || d.flags != 0u || d.fmt != kQ8_0 || (d.cols % 256u) != 0u ||
        !d.w || !d.x || !d.y || !d.rows) return false;
    const unsigned nb = d.cols / 256u;
    const bool wide = nb > 12u;
    if (nb == 0u || nb > 24u) return false;
    const unsigned D = wide ? depth_w : depth_s;
    if (wide && D != 8u && D != 12u && D != 16u) return false;
    if (!wide && D != 8u && D != 16u) return false;
    if ((d.rows % D) != 0u) return false;
    Q8Args args{};
    args.abi = kQ8Abi;
    args.nseg = 1u;
    args.s[0] = Q8Seg{d.w, d.x, d.y, d.rows, d.rows / D, D, 0u, nb | (1u << 8), 0u};
    out = plain_out;
    out.kernel = wide ? (D == 8u ? "vj_hy41_q8_out_w8" : D == 12u ? "vj_hy41_q8_out_w12" : "vj_hy41_q8_out_w16")
                      : (D == 8u ? "vj_hy41_q8_out_s8" : "vj_hy41_q8_out_s16");
    out.gx = d.rows / D;
    out.gy = 1u;
    out.block = wide ? 384u : 192u;
    out.bytes = sizeof args;
    std::memcpy(out.ka, &args, sizeof args);
    return true;
}

}  // namespace vegajet::hy41
