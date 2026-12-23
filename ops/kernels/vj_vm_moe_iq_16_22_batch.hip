// SPDX-License-Identifier: AGPL-3.0-only
// Opus AC: Hy4-Flash routed experts for M = 1..8 tokens in ONE launch, each unique expert's weights read once.
//
//   vj_vm_moe_iq_16_22_batch   grid <= 2 WGs/CU (all resident; 30.5 KiB LDS), 256 threads.
//     0  route   every WG, wave w -> tokens w, w + 4: vj_hy4_straight route() (sigmoid + bias top-16 of 512, DPP max,
//                ballot tie break, normalised weights) into LDS; WG 0 also publishes ids / weights. Then the expert
//                dedup over M x 16 selections, whole-workgroup: one 512-bit bitmap + prefix popcount, ascending
//                expert order, identical in every WG (Opus AF's ~4-8 ms serial thread-0 scan removed).
//     1  gate/up units (unique expert u, row pair): IQ2_XXS gate + up decoded once per (u, block), dotted with every
//                token that routed to u, clamped SwiGLU -> ea[m][slot][512].         grid counter
//     2  down    units (u, row pair): IQ2_S decoded once per unit, dotted with every routed token's quantized ea
//                -> ed[m][slot][drows].                                               grid counter
//     3  combine lm[m][i] = sum_j fmaf(w[m][j], ed[m][j][i], .), j in selection order (vj_hy4_ffn_post combine()).
//   Per token every value is the M = 1 chain of vj_vm_moe_iq_16_22 (opus-x: int8 activations per 32-block, dot8,
//   quad-merged gate/up, xred8 / xred32 butterflies, act_mul_f32) and of route() / combine(): bit-identical.
//   No buffer_wbinvl1: everything another WG wrote is read with GLC loads.
#include "vj_hy4_batch_dev.hiph"
#include "core/ggml_iq_tables.hpp"
#include "vj_vm_router.hpp"

using namespace vjb;
using vegajet::vm::SwigluClamp;
using vegajet::vm::GeGluActivation;

namespace {
namespace iqt = vegajet::ggml_tables;

// ---- verbatim arithmetic of vj_vm_moe_iq.hip (namespace vegajet::moeiq) -------------------------------------------
DEV uint32_t byte_mask4(uint32_t n) {
    return ((n & 1u) ? 0x000000FFu : 0u) | ((n & 2u) ? 0x0000FF00u : 0u) | ((n & 4u) ? 0x00FF0000u : 0u) |
           ((n & 8u) ? 0xFF000000u : 0u);
}
DEV uint32_t ksigns(uint32_t e) { return e | ((static_cast<uint32_t>(__builtin_popcount(e)) & 1u) << 7); }
DEV uint64_t sign_entry(uint32_t s8) {
    return static_cast<uint64_t>(byte_mask4(s8 & 15u)) | (static_cast<uint64_t>(byte_mask4((s8 >> 4) & 15u)) << 32);
}
DEV uint32_t apply_signs(uint32_t g4, uint32_t sm) { return (g4 ^ sm) + (sm & 0x01010101u); }
DEV float q8_inv(float amax) { return amax > 0.0f ? 127.0f / amax : 0.0f; }
DEV float q8_scale8(float amax) { return (amax / 127.0f) * 0.125f; }
DEV uint32_t q8_byte(float v, float inv) {
    const float r = fmaxf(-127.0f, fminf(127.0f, rintf(v * inv)));
    return static_cast<uint32_t>(static_cast<int32_t>(r)) & 255u;
}
DEV uint32_t q8_pack4(float a, float b, float c, float d, float inv) {
    return q8_byte(a, inv) | (q8_byte(b, inv) << 8) | (q8_byte(c, inv) << 16) | (q8_byte(d, inv) << 24);
}
DEV float absmax4(float a, float b, float c, float d) { return fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d))); }
DEV int32_t dot8(uint32_t wlo, uint32_t whi, uint32_t xlo, uint32_t xhi) {
    return __builtin_amdgcn_sdot4(static_cast<int>(whi), static_cast<int>(xhi),
                                  __builtin_amdgcn_sdot4(static_cast<int>(wlo), static_cast<int>(xlo), 0, false), false);
}
DEV int32_t mul_odd(int32_t dot, uint32_t s4) {
    const uint32_t o = (s4 << 1) | 1u;
    int32_t r;
    asm("v_mul_i32_i24 %0, %1, %2" : "=v"(r) : "v"(dot), "v"(o));
    return r;
}
DEV float h2f(uint32_t h) { return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(h))); }
DEV float q8_fma(uint32_t h, int32_t t, float xs8, float acc) { return fmaf(h2f(h), static_cast<float>(t) * xs8, acc); }
struct DenseIq2sLane { uint32_t ka, kb, kc, sh_q, sh_h, sh_s; };
DEV DenseIq2sLane dense_iq2s_lane(uint32_t i, uint32_t l) {
    return {l < 2u ? 4u * i : 32u + 4u * (i >> 2), 4u * i, l < 2u ? 0u : 2u + (i & 6u),
            8u * l, 8u * (i & 3u) + 2u * l, 8u * (i & 1u) + 4u * (l >> 1)};
}
DEV uint32_t dense_iq2s_idx(const DenseIq2sLane& L, uint32_t qsw, uint32_t qhw) {
    return ((qsw >> L.sh_q) & 255u) | (((qhw >> L.sh_h) & 3u) << 8);
}
DEV uint32_t dense_iq2s_sign(const DenseIq2sLane& L, uint32_t sgw) { return (sgw >> L.sh_q) & 255u; }
DEV uint32_t dense_iq2s_scale(const DenseIq2sLane& L, uint32_t scw) { return (scw >> L.sh_s) & 15u; }
DEV float xred32(float v) {
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
    return v;
}
DEV float xred8(float v) {
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
    return v;
}
template <uint32_t C> DEV uint32_t quad_bcast(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), C * 0x55u, 0xF, 0xF, true));
}
DEV float act_mul_f32(float g, float u, uint32_t flags, float eps) {
    if (flags & SwigluClamp) { g = fminf(g, eps); u = fmaxf(-eps, fminf(u, eps)); }
    const float a = (flags & GeGluActivation) ? 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g)))
                                              : g / (1.0f + __expf(-g));
    return a * u;
}
// ---- vj_hy4_straight route() pieces ---------------------------------------------------------------------------------
DEV float dpp_max(float v) {
#define VJ_DPP(ctrl) __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), ctrl, 0xf, 0xf, false))
    v = fmaxf(v, VJ_DPP(0xb1));
    v = fmaxf(v, VJ_DPP(0x4e));
    v = fmaxf(v, VJ_DPP(0x141));
    v = fmaxf(v, VJ_DPP(0x140));
#undef VJ_DPP
    auto rl = [&](int l) { return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), l)); };
    return fmaxf(fmaxf(rl(0), rl(16)), fmaxf(rl(32), rl(48)));
}

// ---- LDS (30.5 KiB: two workgroups per CU) --------------------------------------------------------------------------
__shared__ uint64_t s_tab[1024u + 256u];   // phase 1: IQ2_XXS grid [256] + signs [128]; phase 2: IQ2_S grid + signs
__shared__ uint32_t s_q[4096];             // phase 1: x codes [M][cols/4]; phase 2: ea codes [wave][8][128]
__shared__ float s_sc[512];                // phase 1: x scales [M][cols/32]; phase 2: ea scales [wave][8][16]
__shared__ uint32_t s_ids[kMaxM * 16], s_uniq[kMoeMaxUnique], s_mask[kMoeMaxUnique], s_slot[kMoeMaxUnique], s_nu;
__shared__ uint32_t s_bm[kMoeDedupWords], s_bad;  // dedup: 512-bit expert bitmap + out-of-range flag (68 B)
__shared__ float s_wts[kMaxM * 16];

// route() for token m on one wave, result into LDS (and global for WG 0)
template <class D>
DEV void route_token(const D& d, uint32_t m, uint32_t lane, bool publish) {
    Input x(d.logits + uint64_t(m) * d.logits_st);
    const bool has_bias = d.bias != 0;
    Input br(has_bias ? d.bias : d.logits);
    float prob[8], score[8];
    using F = float __attribute__((ext_vector_type(4)));
    F z[2], bias[2];
#pragma unroll
    for (unsigned q = 0; q < 2; ++q) {
        z[q] = __builtin_bit_cast(F, x.vec(2 * lane + q));
        bias[q] = has_bias ? __builtin_bit_cast(F, __builtin_amdgcn_raw_buffer_load_b128(br.r, (2 * lane + q) * 16, 0, 0))
                           : F{0.f, 0.f, 0.f, 0.f};
    }
#pragma unroll
    for (unsigned q = 0; q < 2; ++q) {
#pragma unroll
        for (unsigned b = 0; b < 4; ++b) {
            unsigned i = q * 4 + b;
            prob[i] = math::router_sigmoid(z[q][b]);
            score[i] = prob[i] + bias[q][b];
        }
    }
    unsigned id = 0;
    float weight = 0, denom = 0;
#pragma nounroll
    for (unsigned j = 0; j < 16; ++j) {
        float best = score[0], value = prob[0];
        unsigned idx = 0;
#pragma unroll
        for (unsigned i = 1; i < 8; ++i) {
            bool take = score[i] > best;
            value = take ? prob[i] : value;
            idx = take ? i : idx;
            best = take ? score[i] : best;
        }
        float mx = dpp_max(best);
        int win = __ffsll(__ballot(best == mx)) - 1;
        float v = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(value), win));
        unsigned e = __builtin_amdgcn_readlane(lane * 8 + idx, win);
        denom += v;
        if (lane == j) { weight = v; id = e; }
#pragma unroll
        for (unsigned i = 0; i < 8; ++i)
            if (lane * 8 + i == e) score[i] = -INFINITY;
    }
    if (lane < 16) {
        weight /= fmaxf(denom, math::kRouterNormClamp);
        if (d.route_eps != 0 && d.route_eps != 1) weight *= d.route_eps;
        s_ids[m * 16 + lane] = id;
        s_wts[m * 16 + lane] = weight;
        if (publish) {
            reinterpret_cast<unsigned*>(d.ids + uint64_t(m) * d.ids_st)[lane] = id;
            fp(d.wts + uint64_t(m) * d.wts_st)[lane] = weight;
        }
    }
}

DEV uint64_t plane(uint64_t base, uint64_t stride, uint32_t id) { return u64s(base + uint64_t(id) * stride); }
// Expert plane view: 2 SGPRs (global_load saddr + 32-bit lane offset, glc slc) instead of a 4-SGPR buffer descriptor.
struct GW {
    const uint8_t __attribute__((address_space(1)))* p;
    DEV explicit GW(uint64_t a) : p(reinterpret_cast<const uint8_t __attribute__((address_space(1)))*>(a)) {}
    DEV uint32_t b(uint32_t o) const { return __builtin_nontemporal_load(p + o); }
    DEV uint32_t h(uint32_t o) const {
        return __builtin_nontemporal_load(reinterpret_cast<const uint16_t __attribute__((address_space(1)))*>(p + o));
    }
    DEV uint32_t w(uint32_t o) const {
        return __builtin_nontemporal_load(reinterpret_cast<const uint32_t __attribute__((address_space(1)))*>(p + o));
    }
};
DEV uint32_t slot_of(uint32_t u, uint32_t m) { return (s_slot[u] >> (4u * m)) & 15u; }

// ---- expert dedup, whole workgroup ---------------------------------------------------------------------------------
// The M x 16 selections are gathered into one 512-bit expert bitmap in LDS (atomicOr, one per selection), then a
// prefix popcount over the 16 words numbers the unique experts in ascending id order. That replaces the serial
// thread-0 scan (M*16 dependent LDS probes each walking up to M*16 entries -- ~4.3 K dependent `ds_read_b32` at
// M = 6, i.e. ~100 us of pure latency per launch while 59 of 60 CUs idle) with two LDS sweeps of at most 128 lanes.
//
// The row order becomes ascending instead of first-occurrence. Nothing downstream can see that: gu_unit /
// stage_ea / down_unit resolve an expert through (uniq[u], mask[u], slot[u]) and write ea[m][slot] / ed[m][slot],
// and the phase-3 combine sums ed[m][j] against s_wts[m][j] in selection order j. So the order only changes which
// (WG, wave) runs which (unique expert, row pair) unit. test/dedup_parity.cpp proves the two tables equivalent.
//
// Publishes s_nu = the number of unique experts, or 0 if any selection is out of range (uniform refusal), plus
// s_uniq / s_mask / s_slot. Both barriers inside are reached by every thread of the workgroup, and the caller's
// own barrier before it reads s_nu orders the result.
DEV void dedup_parallel(uint32_t M, uint32_t experts) {
    const uint32_t t = threadIdx.x, N = M * 16u;
    if (t < kMoeDedupWords) s_bm[t] = 0u;
    if (t < kMoeMaxUnique) { s_mask[t] = 0u; s_slot[t] = 0u; }
    if (t == 0u) s_bad = 0u;
    __syncthreads();
    if (t < N) {
        const uint32_t e = s_ids[t];
        if (e < experts) atomicOr(&s_bm[e >> 5u], 1u << (e & 31u));
        else atomicOr(&s_bad, 1u);
    }
    __syncthreads();
    // One word per lane: rank = the popcount of every lower word, then scatter this word's set bits at it.
    uint32_t n = 0u;
    if (t < kMoeDedupWords) {
        uint32_t rank = 0u, tot = 0u;
        for (uint32_t w = 0; w < kMoeDedupWords; ++w) {
            const uint32_t c = static_cast<uint32_t>(__builtin_popcount(s_bm[w]));
            if (w < t) rank += c;
            tot += c;
        }
        uint32_t v = s_bm[t];
        while (v) {
            s_uniq[rank++] = (t << 5u) | (static_cast<uint32_t>(__builtin_ffs(static_cast<int>(v))) - 1u);
            v &= v - 1u;
        }
        if (t == 0u) s_nu = s_bad ? 0u : tot;
    }
    // mask / slot of this lane's selection, at its ascending rank. One lane per (expert, token) pair, so the
    // 4-bit slot field it ors into is still zero and no read-modify-write of another lane's field is possible.
    if (t < N) {
        const uint32_t e = s_ids[t];
        if (e < experts) {
            const uint32_t w = e >> 5u, b = e & 31u;
            uint32_t u = 0u;
            for (uint32_t q = 0; q < w; ++q) u += static_cast<uint32_t>(__builtin_popcount(s_bm[q]));
            u += static_cast<uint32_t>(__builtin_popcount(s_bm[w] & ((1u << b) - 1u)));
            const uint32_t m = t >> 4u, j = t & 15u;
            atomicOr(&s_mask[u], 1u << m);
            atomicOr(&s_slot[u], j << (4u * m));
        }
    }
}

// ---- phase 1: one (unique expert, row pair) unit of gate + up, all routed tokens ----------------------------------
template <class D>
DEV void gu_unit(const D& d, uint32_t M, uint32_t u, uint32_t rp, uint32_t lane) {
    const uint32_t q = lane >> 5, i = (lane >> 2) & 7u, l = lane & 3u, lsub = 4u * i + l, l7 = 7u * l;
    const bool odd = (l & 1u) != 0u;
    const uint32_t nb = d.cols / 256u, id = s_uniq[u], mask = u32s(s_mask[u]);
    GW gsc(plane(d.g_sc, d.g_ss, id)), gsg(plane(d.g_sg, d.g_gs, id)), gix(plane(d.g_ix, d.g_is, id));
    GW usc(plane(d.u_sc, d.u_ss, id)), usg(plane(d.u_sg, d.u_gs, id)), uix(plane(d.u_ix, d.u_is, id));
    const uint32_t row = min(2u * rp + q, d.rows - 1u);
    const uint2* grid = reinterpret_cast<const uint2*>(s_tab);
    const uint2* sgn = reinterpret_cast<const uint2*>(s_tab + 256u);
    constexpr uint32_t ML = kMaxM;
    float acc[ML];
#pragma unroll
    for (uint32_t m = 0; m < ML; ++m) acc[m] = 0.f;
#pragma nounroll
    for (uint32_t c = 0; c < nb; ++c) {
        const uint32_t blk = row * nb + c;
        const uint32_t gi0 = gix.b(blk * 32u + lsub), gi1 = uix.b(blk * 32u + lsub);
        const uint32_t a10 = gsg.w(blk * 32u + 4u * i), a11 = usg.w(blk * 32u + 4u * i);
        const uint32_t h0 = gsc.h(blk * 2u), h1 = usc.h(blk * 2u);
        // token-invariant decode: signed int8 weights of this lane's 8-weight group, gate and up
        const uint2 gr0 = grid[gi0], sm0 = sgn[__builtin_amdgcn_ubfe(a10, l7, 7u)];
        const uint2 gr1 = grid[gi1], sm1 = sgn[__builtin_amdgcn_ubfe(a11, l7, 7u)];
        const uint32_t wg0 = apply_signs(gr0.x, sm0.x), wg1 = apply_signs(gr0.y, sm0.y);
        const uint32_t wu0 = apply_signs(gr1.x, sm1.x), wu1 = apply_signs(gr1.y, sm1.y);
        const uint32_t a1 = odd ? a11 : a10, h = odd ? h1 : h0;
#pragma unroll
        for (uint32_t m = 0; m < ML; ++m) {
            if (m < M && ((mask >> m) & 1u)) {
                const uint2 xq = reinterpret_cast<const uint2*>(s_q + m * 384u)[c * 32u + lsub];
                const float xs = s_sc[m * 48u + c * 8u + i];
                const int32_t dg = dot8(wg0, wg1, xq.x, xq.y), du = dot8(wu0, wu1, xq.x, xq.y);
                int32_t p = odd ? du : dg;
                const int32_t r = odd ? dg : du;
                p += __builtin_amdgcn_update_dpp(0, r, 0xB1, 0xF, 0xF, false);
                p += __builtin_amdgcn_update_dpp(0, p, 0x4E, 0xF, 0xF, false);
                acc[m] = q8_fma(h, mul_odd(p, a1 >> 28), xs, acc[m]);
            }
        }
    }
    const uint32_t r = 2u * rp + q;
#pragma unroll
    for (uint32_t m = 0; m < ML; ++m) {
        if (m < M && ((mask >> m) & 1u)) {
            const float v = xred8(acc[m]);
            const float vg = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x00, 0xF, 0xF, true));
            const float vu = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x55, 0xF, 0xF, true));
            const float a = act_mul_f32(vg, vu, d.aflags, d.aeps);
            if (!(lane & 31u) && r < d.rows)
                fp(d.ea + uint64_t(m) * d.ea_st + uint64_t(slot_of(u, m)) * d.rows * 4u)[r] = a;
        }
    }
}

// ---- phase 2: quantize the ea rows of expert u's tokens into this wave's LDS (vj_vm_moe_iq quant8, per 32-block) ---
template <class D>
DEV void stage_ea(const D& d, uint32_t M, uint32_t u, uint32_t wave, uint32_t lane) {
    const uint32_t mask = u32s(s_mask[u]);
    uint32_t* wq = s_q + wave * 1024u;
    float* ws = s_sc + wave * 128u;
    // One token at a time: the ea rows are L2-resident (just written by phase 1) and each body
    // needs two float4 in flight, so unrolling the token loop only multiplies live registers.
#pragma unroll 1
    for (uint32_t m = 0; m < M; ++m) {
        if ((mask >> m) & 1u) {
            Input x(d.ea + uint64_t(m) * d.ea_st + uint64_t(slot_of(u, m)) * d.rows * 4u);
            const float4 a = __builtin_bit_cast(float4, x.vec(2u * lane)), b = __builtin_bit_cast(float4, x.vec(2u * lane + 1u));
            float mx = fmaxf(absmax4(a.x, a.y, a.z, a.w), absmax4(b.x, b.y, b.z, b.w));
            mx = fmaxf(mx, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(mx), 0xB1, 0xF, 0xF, true)));
            mx = fmaxf(mx, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(mx), 0x4E, 0xF, 0xF, true)));
            const float inv = q8_inv(mx);
            wq[m * 128u + 2u * lane] = q8_pack4(a.x, a.y, a.z, a.w, inv);
            wq[m * 128u + 2u * lane + 1u] = q8_pack4(b.x, b.y, b.z, b.w, inv);
            if (!(lane & 3u)) ws[m * 16u + lane / 4u] = q8_scale8(mx);
        }
    }
    __builtin_amdgcn_wave_barrier();
}
// one (unique expert, row pair) unit of IQ2_S down (cols = 512 = 2 blocks), all routed tokens
template <class D>
DEV void down_unit(const D& d, uint32_t M, uint32_t u, uint32_t rp, uint32_t wave, uint32_t lane,
                   const DenseIq2sLane& DL) {
    const uint32_t q = lane >> 5, i = (lane >> 2) & 7u, l = lane & 3u, lc = l & 1u;
    const uint32_t id = s_uniq[u], mask = u32s(s_mask[u]);
    GW dsc(plane(d.d_sc, d.d_ss, id)), dsg(plane(d.d_sg, d.d_gs, id)), dix(plane(d.d_ix, d.d_is, id));
    const uint32_t bl = 2u * min(2u * rp + q, d.drows - 1u) + lc;
    const uint32_t a = dix.w(bl * 40u + DL.ka), b = dsg.w(bl * 32u + DL.kb), c = dsc.h(bl * 10u + DL.kc);
    const uint2* grid = reinterpret_cast<const uint2*>(s_tab);
    const uint2* sgn = reinterpret_cast<const uint2*>(s_tab + 1024u);
    uint32_t w[2][2], h[2], s4[2];
    {
        const uint32_t qsw = quad_bcast<0>(a), qhw = quad_bcast<2>(a), sgw = quad_bcast<0>(b);
        h[0] = quad_bcast<0>(c);
        s4[0] = dense_iq2s_scale(DL, quad_bcast<2>(c));
        const uint2 gr = grid[dense_iq2s_idx(DL, qsw, qhw)], sm = sgn[dense_iq2s_sign(DL, sgw)];
        w[0][0] = apply_signs(gr.x, sm.x); w[0][1] = apply_signs(gr.y, sm.y);
    }
    {
        const uint32_t qsw = quad_bcast<1>(a), qhw = quad_bcast<3>(a), sgw = quad_bcast<1>(b);
        h[1] = quad_bcast<1>(c);
        s4[1] = dense_iq2s_scale(DL, quad_bcast<3>(c));
        const uint2 gr = grid[dense_iq2s_idx(DL, qsw, qhw)], sm = sgn[dense_iq2s_sign(DL, sgw)];
        w[1][0] = apply_signs(gr.x, sm.x); w[1][1] = apply_signs(gr.y, sm.y);
    }
    const uint32_t* wq = s_q + wave * 1024u;
    const float* ws = s_sc + wave * 128u;
    const uint32_t r = 2u * rp + q, xw = 4u * i + l;  // this lane's 8 x of block c: words 2 (32 c + xw) + {0, 1}
    // The decoded IQ2_S weight words (w[2][2], h[2], s4[2]) are token-invariant and stay resident;
    // only this token's accumulator is per-iteration, so the token loop is rolled. Each token still
    // runs the M = 1 dot8 / xred32 chain unchanged, and rolling keeps the m6 instantiation inside
    // the 64 VGPR gate instead of holding six accumulators and six LDS reads live.
#pragma unroll 1
    for (uint32_t m = 0; m < M; ++m) {
        if ((mask >> m) & 1u) {
            float acc = 0.0f;
#pragma unroll
            for (uint32_t cc = 0; cc < 2u; ++cc) {
                const uint2 xq = reinterpret_cast<const uint2*>(wq + m * 128u)[32u * cc + xw];
                const int32_t dot = dot8(w[cc][0], w[cc][1], xq.x, xq.y);
                acc = q8_fma(h[cc], mul_odd(dot, s4[cc]), ws[m * 16u + 8u * cc + i], acc);
            }
            const float v = xred32(acc);
            if (!(lane & 31u) && r < d.drows)
                fp(d.ed + uint64_t(m) * d.ed_st + uint64_t(slot_of(u, m)) * d.drows * 4u)[r] = v;
        }
    }
}

// Fresh view of the descriptor per unit: its plane bases / strides are re-read by s_load (scalar cache hits) instead
// of 36 SGPRs held live across the unit loops (SGPR spills otherwise). It returns the constant-memory reference the
// kernel reads its kernarg through, not a generic one: clang 19 (/opt/rocm 6.4.1, the shipping compiler) refuses to
// bind a generic reference to an address_space(4) object, and keeping the address space is also what makes these
// reads s_load rather than flat_load.
using MoeCK = __attribute__((address_space(4))) const MoeBatchDesc;
DEV MoeCK& opaque(const MoeBatchDesc* p) {
    uint64_t a = reinterpret_cast<uint64_t>(p);
    asm volatile("" : "+s"(a));
    return *reinterpret_cast<MoeCK*>(a);
}
// grid counter: every WG arrives once, then waits for all (bounded); counters reset by the last WG to finish
DEV void grid_sync(uint32_t* ctr, uint32_t nwg, uint32_t* status) {
    release_add(ctr, 1u);
    wait_ge(ctr, nwg, status);
}
}  // namespace

// DeepSeek-H: the body is a plain function, not a template on the token count. The MT = 6 arm existed only to be
// measured (16172 B / 73 VGPR against 16420 B / 45 VGPR: 1.5 % of code for 62 % more registers, because
// `#pragma unroll .. if (m < M)` already costs two predicated token bodies at M = 6) and was never shipped, so the
// generic entry point stays the only instantiation and `Meff` is just M.
__device__ __forceinline__ void moe_body(const MoeBatchDesc* __restrict__ desc, uint32_t M,
                                         uint32_t* __restrict__ status) {
    using CK = MoeCK;
    const CK& d = *reinterpret_cast<CK*>(reinterpret_cast<uint64_t>(desc));
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x, lane = tid & 63u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t Meff = M;  // the only entry point is the generic M in 1..kMaxM one
    // Uniform shape checks (every WG decides the same, so no WG can wait on one that returned).
    if (M == 0u || M > kMaxM || d.k != 16u || d.rows != 512u || d.cols % 256u != 0u || d.cols / 256u < 1u ||
        d.cols > 1536u || d.drows == 0u || d.drows > 4096u || d.experts == 0u || d.experts > 512u || nwg > 1024u ||
        d.sync == 0u) {
        refuse(status);
        return;
    }
    uint32_t* sync = reinterpret_cast<uint32_t*>(d.sync);  // [0] phase-1 arrivals, [1] phase-2 arrivals, [2] exits
    // ---- tables (IQ2_XXS) + route + dedup ---------------------------------------------------------------------------
    s_tab[tid] = iqt::iq2xxs_grid[tid];
    if (tid < 128u) s_tab[256u + tid] = sign_entry(ksigns(tid));
#pragma unroll 1
    for (uint32_t m = wave; m < Meff; m += 4u) route_token(d, m, lane, wg == 0u);
    __syncthreads();
    dedup_parallel(Meff, d.experts);  // whole workgroup: 512-bit bitmap + prefix popcount (s_nu / s_uniq / s_mask / s_slot)
    // ---- x of every token: int8 per 32-block (vj_vm_moe_iq_16_22 stage()) ------------------------------------------
    const uint32_t nf = d.cols / 4u;
#pragma unroll 1
    for (uint32_t m = 0; m < Meff; ++m) {
        Input x(d.x + uint64_t(m) * d.x_st);
        for (uint32_t f0 = 0; f0 < nf; f0 += 256u) {
            const uint32_t f = f0 + tid;
            if (f0 + (tid & ~63u) < nf) {  // whole waves (nf % 64 == 0)
                const float4 v = __builtin_bit_cast(float4, x.vec(f));
                float mx = absmax4(v.x, v.y, v.z, v.w);
                mx = fmaxf(mx, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(mx), 0xB1, 0xF, 0xF, true)));
                mx = fmaxf(mx, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(mx), 0x4E, 0xF, 0xF, true)));
                mx = fmaxf(mx, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(mx), 0x101F)));
                s_q[m * 384u + f] = q8_pack4(v.x, v.y, v.z, v.w, q8_inv(mx));
                if ((tid & 7u) == 0u) s_sc[m * 48u + (f >> 3)] = q8_scale8(mx);
            }
        }
    }
    __syncthreads();
    const uint32_t U = u32s(s_nu);
    if (U == 0u) {  // an expert id out of range: uniform refusal before any counter
        refuse(status);
        return;
    }
    // ---- phase 1: gate + up + SwiGLU, units u-major, contiguous per wave ---------------------------------------------
    {
        const uint32_t upe = d.rows / 2u, units = U * upe;
        const uint32_t ub = range_bound(units, 4u * nwg, 4u * wg + wave), ue = range_bound(units, 4u * nwg, 4u * wg + wave + 1u);
#pragma nounroll
        for (uint32_t x = ub; x < ue; ++x) {
            const uint32_t u = x / upe;
            gu_unit(opaque(desc), Meff, u, x - u * upe, lane);
        }
    }
    grid_sync(sync + 0, nwg, status);
    // ---- phase 2: IQ2_S down ------------------------------------------------------------------------------------------
#pragma unroll
    for (uint32_t k = 0; k < 4u; ++k) s_tab[tid + 256u * k] = iqt::iq2s_grid[tid + 256u * k];
    s_tab[1024u + tid] = sign_entry(tid);
    __syncthreads();
    {
        const DenseIq2sLane DL = dense_iq2s_lane((lane >> 2) & 7u, lane & 3u);
        const uint32_t upd = (d.drows + 1u) / 2u, units = U * upd;
        const uint32_t ub = range_bound(units, 4u * nwg, 4u * wg + wave), ue = range_bound(units, 4u * nwg, 4u * wg + wave + 1u);
        uint32_t cur = ~0u;
#pragma nounroll
        for (uint32_t x = ub; x < ue; ++x) {
            const uint32_t u = x / upd;
            if (u != cur) { stage_ea(opaque(desc), Meff, u, wave, lane); cur = u; }
            down_unit(opaque(desc), Meff, u, x - u * upd, wave, lane, DL);
        }
    }
    grid_sync(sync + 1, nwg, status);
    // ---- phase 3: combine (selection order) ---------------------------------------------------------------------------
    for (uint32_t idx = wg * 256u + tid; idx < Meff * d.drows; idx += nwg * 256u) {
        const uint32_t m = idx / d.drows, i = idx - m * d.drows;
        Input ed(d.ed + uint64_t(m) * d.ed_st);
        float v = 0;
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) v = fmaf(s_wts[m * 16 + j], ed.f(j * d.drows + i), v);
        fp(d.lm + uint64_t(m) * d.lm_st)[i] = v;
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (tid == 0u && release_add_ret(sync + 2, 1u) == nwg - 1u) {
        __hip_atomic_store(sync + 0, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(sync + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(sync + 2, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// Generic entry point: any M in 1..kMaxM.
extern "C" __global__ __launch_bounds__(256, 2) void vj_vm_moe_iq_16_22_batch(const MoeBatchDesc* __restrict__ desc,
                                                                              uint32_t M, uint32_t /*pos0*/,
                                                                              uint32_t* __restrict__ status) {
    moe_body(desc, M, status);
}
