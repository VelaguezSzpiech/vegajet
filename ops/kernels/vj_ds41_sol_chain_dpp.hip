// SPDX-License-Identifier: AGPL-3.0-only
#ifdef VJ_SOL_DUAL_CHAIN
#include "vj_ds41_rope_ring_device.hpp"
#else
#define VJ_SOL_CHAIN
#include "vj_ds41_attn_chain.hip"
#include "vj_ds41_raw_sol.hpp"
#define sol_chain_quad sol_chain_quad_repo
#include "vj_ds41_sol_dot.hiph"
#include "vj_ds41_lane_dpp.hiph"
#undef sol_chain_quad
#endif

namespace vjds41trunk_b {
#ifdef VJ_SOL_DUAL_CHAIN
// Baseline stripe geometry, kept bit-exact with the CPU replay lane order:
// lane l owns block l, and lanes 0..7 append block l+32 for each of 4 rows.
// Omitting the old inline-asm scheduling barrier lets the scheduler overlap
// the 4 dwordx4 row loads 2-deep (alternating register banks, vmcnt(1) waits)
// without changing any dot8/FMA order.
VJ_TB_DEV void sol_chain_quad(TrunkSrd w, TrunkSrd ws, const uint4* q, const float* scale, unsigned row,
                              unsigned lane, float (&dot)[4]) {
    const auto stripe = [&](unsigned j, bool first) {
        const unsigned i = row * 40 + j;
        const auto get = [&](unsigned k) { return tb_fetch<kW4A4>(w, ws, 16 * i, 2 * i, k); };
        const auto a = get(0), b = get(40), c = get(80), d = get(120);
        const auto acc = [&](TrunkBlock v, unsigned n) {
            dot[n] = tb_accumulate<kW4A4>(v, q, nullptr, scale, nullptr, j, first ? 0.f : dot[n]);
        };
        acc(a, 0);
        acc(b, 1);
        acc(c, 2);
        acc(d, 3);
    };
    stripe(lane, true);
    if (lane < 8) stripe(lane + 32, false);
}

#else
struct ChainTail { float d, scale; };

// Full 24-head grid: the WG base is a multiple of 8 groups. On the
// distributed grid the first group is arbitrary. Keep 160*g in shift/adds.
template<bool Aligned>
VJ_TB_DEV ChainTail sol_chain_quad(TrunkSrd w, TrunkSrd ws, TrunkSrd x, TrunkSrd xs,
                                   unsigned g0, unsigned hw, unsigned lane, float (&dot)[4]) {
    unsigned g = Aligned ? hw : g0 + hw;
#if !VJ_TB_CPU
    unsigned five;
    asm("v_lshl_add_u32 %0, %1, 2, %1" : "=v"(five) : "v"(g));
#else
    unsigned five = 5 * g;
#endif
    const unsigned base = (Aligned ? g0 * 160u : 0u) + (five << 5);
    const unsigned i = base + lane;
    const auto get = [&](unsigned k) { return tb_fetch<kW4A4>(w, ws, 16 * i, 2 * i, k); };
    // Pack the four 8-block tails into a single full-width fifth load.
    // Lane 8*r+j owns block 32+j of row r. Keep the two FMA operands
    // separate: adding a rounded tail product would change Q bits.
    const unsigned j = 32 + (lane & 7);
    const unsigned ti = i + 32 + ((lane & 24) << 2);
    const auto tail = tb_fetch<kW4A4>(w, ws, 16 * ti, 2 * ti, 0);
    const auto qt = tb_ld128_cached(x, j * 16);
    const float st = tb_u2f(tb_ld32_cached(xs, j * 8));
    const auto a = get(0), b = get(40), c = get(80), d = get(120);
    const uint4 q = tb_ld128_cached(x, lane * 16);
    const float scale = tb_u2f(tb_ld32_cached(xs, lane * 8));
#if !VJ_TB_CPU
    // Keep the four independent full stripes in flight together.
    asm volatile("" :: "v"(a.lo.x), "v"(b.lo.x), "v"(c.lo.x), "v"(d.lo.x),
                       "v"(a.scale), "v"(b.scale), "v"(c.scale), "v"(d.scale));
#endif
    int dt = tb_dot8(tail.lo.x, qt.x, 0);
    dt = tb_dot8(tail.lo.y, qt.y, dt);
    dt = tb_dot8(tail.lo.z, qt.z, dt);
    dt = tb_dot8(tail.lo.w, qt.w, dt);
    const auto acc = [&](TrunkBlock v) {
        return tb_accumulate<kW4A4>(v, &q, nullptr, &scale, nullptr, 0, 0.f);
    };
    dot[0] = acc(a); dot[1] = acc(b); dot[2] = acc(c); dot[3] = acc(d);
    return {float(dt), tb_f16(tail.scale) * st};
}
#if !VJ_TB_CPU
template<unsigned Row>
VJ_TB_DEV void sol_append_tail(ChainTail tail, unsigned lane, float& dot) {
    constexpr int mask = 0x1f | (Row << 13);
    const float d = Row == 1 ? vjlane::xr<8>(tail.d) : Row ? tb_swz32<mask>(tail.d) : tail.d;
    const float s = Row == 1 ? vjlane::xr<8>(tail.scale) : Row ? tb_swz32<mask>(tail.scale) : tail.scale;
    if (lane < 8) dot = fmaf(d, s, dot);
}

// Preserve the full XOR tree: within a 16-lane row rotate by 8 is
// XOR 8; the two quad permutations implement XOR 2 and XOR 1.
VJ_TB_DEV float sol_chain_sum(float v) {
    v += tb_swz32<0x401f>(v);
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 15, 15, true));
    v += vjlane::xr<4>(v);
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 15, 15, true));
    return v;
}
#endif
#endif

// One sincos per adjacent pair; identical rope_pair operands to the original
// two per-row chain_rotate calls (documents bit-exact even/odd outputs).
VJ_TB_DEV void sol_chain_rotate_pair(float x0, float x1, uint32_t pos, float freq, float& o0, float& o1) {
    const float angle = static_cast<float>(pos) * freq;
    float s, c;
    vj_csa::sincosf_local(angle, &s, &c);
    vj_csa::rope_pair(x0, x1, c, s, 1, &o0, &o1);
}

#if !VJ_TB_CPU
// 128-thread ring path as before, but the 32 independent tail-pair angles are
// evaluated one-per-lane across wave 1 instead of two serial sincos per lane,
// then distributed with wave64 shuffles. Store/quant math is the exact shared
// rope_ring_store helper; no extra LDS or barrier is introduced.
VJ_TB_DEV void sol_chain_rope_ring(const vjds41spec::RopeRingFusedArgs& a, unsigned wg, unsigned wgs) {
    if (wg + 1u != wgs) {
        vj_csa::attn_chain_side_pair(a, wg * blockDim.x + threadIdx.x);
        return;
    }
    const unsigned tid = threadIdx.x;
    if (tid >= 128u) return;
    csa_gf32* src = reinterpret_cast<csa_gf32*>(a.rope.x[a.ring_task]);
    const unsigned d = tid * 4u;
    float x[4];
#pragma unroll
    for (unsigned j = 0; j < 4u; ++j) x[j] = src[d + j];
    const unsigned lane = tid & 63u;
    const bool wave1 = (tid & 64u) != 0u;
    float ss = 0.0f, cc = 0.0f;
#ifdef VJ_SOL_DUAL_CHAIN
    if (wave1 && lane < 32u) {
        csa_gcf32* tab = reinterpret_cast<csa_gcf32*>(a.rope.table[a.ring_task]);
        const float angle = static_cast<float>(a.start_pos) * tab[lane];
#else
    // Consume the independent source and frequency loads together before
    // divergent sincos, avoiding repeated waits on the source after rejoin.
    csa_gcf32* tab = reinterpret_cast<csa_gcf32*>(a.rope.table[a.ring_task]);
    const float freq = wave1 && lane < 32u ? tab[lane] : 0.f;
    asm volatile("" :: "v"(x[0]), "v"(x[1]), "v"(x[2]), "v"(x[3]), "v"(freq));
    if (wave1 && lane < 32u) {
        const float angle = static_cast<float>(a.start_pos) * freq;
#endif
        vj_csa::sincosf_local(angle, &ss, &cc);
    }
    float s0 = 0.0f, c0 = 0.0f, s1 = 0.0f, c1 = 0.0f;
    if (wave1) {
        const unsigned base = (lane >= 48u) ? 2u * (lane - 48u) : 0u;
        s0 = __shfl(ss, static_cast<int>(base), 64);
        c0 = __shfl(cc, static_cast<int>(base), 64);
        s1 = __shfl(ss, static_cast<int>(base + 1u), 64);
        c1 = __shfl(cc, static_cast<int>(base + 1u), 64);
    }
    if (d >= 448u) {
        float o0, o1, o2, o3;
        // The fused forms the compiler chose for vj_ds41_sol_chain, spelled out: a + b*c alone may fuse either product.
        o0 = fmaf(x[0], c0, -(x[1] * s0)); o1 = fmaf(x[1], c0, x[0] * s0);
        o2 = fmaf(x[2], c1, -(x[3] * s1)); o3 = fmaf(x[2], s1, x[3] * c1);
        x[0] = o0; x[1] = o1; x[2] = o2; x[3] = o3;
        src[d] = o0; src[d + 1u] = o1; src[d + 2u] = o2; src[d + 3u] = o3;
    }
    float amax = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 4u; ++j) {
        x[j] = vj_csa::bf16_round(x[j]);
        const float m = vj_csa::absf(x[j]);
        amax = m > amax ? m : amax;
    }
    { const float m = vjlane::xr<1>(amax); amax = m > amax ? m : amax; }
    { const float m = vjlane::xr<2>(amax); amax = m > amax ? m : amax; }
    { const float m = vjlane::xr<4>(amax); amax = m > amax ? m : amax; }
    vj_csa::rope_ring_store(a.ring_dst + uint64_t(a.start_pos & 127u) * 528u, tid, x, amax);
}
} // namespace vjds41trunk_b

namespace vjds41trunk_b {
#ifdef VJ_SOL_DUAL_CHAIN
VJ_TB_DEV void sol_chain_tile(const vjds41spec::AttnChainArgs& a, unsigned g0) {
    const unsigned t = threadIdx.x, g1 = a.rows >> 2;
#else
extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_sol_chain(vjds41spec::AttnChainArgs a) {
    const vjsol::Drain drain;
#endif
#ifndef VJ_SOL_DUAL_CHAIN
    const unsigned wg = blockIdx.x, t = threadIdx.x;
    const unsigned q_wgs = (a.rows > kMaxWgs * 32u) ? 384u : kMaxWgs;
    if (wg >= q_wgs) {
        sol_chain_rope_ring(a.ring, wg - q_wgs, gridDim.x - q_wgs);
        return;
    }
    // Spread all 4-row row groups uniformly over q_wgs (360 for <=22 heads, 384 for 24 heads).
    // At 24 heads (a.rows=12288, G=3072, q_wgs=384), g1 - g0 == 8 exactly (zero loop, zero spills).
    const unsigned G = a.rows >> 2;
    const unsigned p = (q_wgs == 384u) ? wg : (((wg % 60u) * 6u) + (wg / 60u));
    const unsigned g0 = (q_wgs == 384u) ? (p * 8u) : ((p * G) / 360u);
    const unsigned g1 = (q_wgs == 384u) ? ((p + 1u) * 8u) : (((p + 1u) * G) / 360u);
#else
    __shared__ uint4 q[40];
    __shared__ float s[40];
    if (t < 40) {
        q[t] = tb_ld128_cached(tb_make_srd(a.x), t * 16);
        s[t] = tb_u2f(tb_ld32_cached(tb_make_srd(a.xs), t * 8));
    }
    __syncthreads();
#endif
    const unsigned hw = t >> 5;
    const unsigned g = g0 + hw;
    if (g >= g1) return;
#ifdef VJ_SOL_DUAL_CHAIN
    const auto tab = reinterpret_cast<csa_gcf32*>(a.ring.rope.table[a.ring.ring_task]);
#endif
    const unsigned r = g * 4u;
    {
        float dot[4];
#ifdef VJ_SOL_DUAL_CHAIN
        sol_chain_quad(tb_make_srd(a.w), tb_make_srd(a.ws), q, s, r, t & 31, dot);
#pragma unroll
        for (int j = 0; j < 4; ++j) dot[j] = tb_half_sum(dot[j]);
#else
        const auto w = tb_make_srd(a.w), ws = tb_make_srd(a.ws);
        const auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
        const auto tail = q_wgs == 384u ? sol_chain_quad<true>(w, ws, x, xs, g0, hw, t & 31, dot)
                                        : sol_chain_quad<false>(w, ws, x, xs, g0, hw, t & 31, dot);
        // All 32 lanes of each active half must participate in the swizzles.
        // XOR 8*r brings row r's tail to lanes 0..7, before the usual tree.
        sol_append_tail<0>(tail, t & 31, dot[0]);
        sol_append_tail<1>(tail, t & 31, dot[1]);
        sol_append_tail<2>(tail, t & 31, dot[2]);
        sol_append_tail<3>(tail, t & 31, dot[3]);
#pragma unroll
        for (int j = 0; j < 4; ++j) dot[j] = sol_chain_sum(dot[j]);
#endif
        if (!(t & 31)) {
            if ((r & 511u) >= 448u) {
                const uint32_t ti = ((r & 511u) - 448u) >> 1u;
#ifdef VJ_SOL_DUAL_CHAIN
                // Share one sincos body without dynamically indexing dot[].
#pragma nounroll
                for (unsigned i = 0; i < 2; ++i) {
                    float even, odd;
                    sol_chain_rotate_pair(i ? dot[2] : dot[0], i ? dot[3] : dot[1],
                                          a.ring.start_pos, tab[ti + i], even, odd);
                    tb_store_f32(a.qh, r + 2 * i, even);
                    tb_store_f32(a.qh, r + 2 * i + 1, odd);
                }
#else
                // One or two adjacent half-wave leaders are active. Read the
                // immutable table through SMEM; at ti=30 there is no next pair.
                const unsigned first = __builtin_amdgcn_readfirstlane(ti);
                const unsigned next = first == 30 ? first : first + 2;
                using ConstFloat = const float __attribute__((address_space(4)));
                const auto freq = reinterpret_cast<ConstFloat*>(a.ring.rope.table[a.ring.ring_task]);
                const float a0 = freq[first], a1 = freq[first + 1];
                const float b0 = freq[next], b1 = freq[next + 1];
                asm volatile("" :: "s"(a0), "s"(a1), "s"(b0), "s"(b1));
                const float f0 = ti == first ? a0 : b0;
                const float f1 = ti == first ? a1 : b1;
                float o0, o1, o2, o3;
                sol_chain_rotate_pair(dot[0], dot[1], a.ring.start_pos, f0, o0, o1);
                sol_chain_rotate_pair(dot[2], dot[3], a.ring.start_pos, f1, o2, o3);
                tb_store_f32(a.qh, r, o0);
                tb_store_f32(a.qh, r + 1u, o1);
                tb_store_f32(a.qh, r + 2u, o2);
                tb_store_f32(a.qh, r + 3u, o3);
#endif
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    tb_store_f32(a.qh, r + j, dot[j]);
            }
        }
    }
}
#endif
} // namespace vjds41trunk_b
