// SPDX-License-Identifier: AGPL-3.0-only
// Prequantized DualArgs. Three Wave64s share one activation image, even
// when their weight and destination descriptors belong to different GEMVs.
#include "vj_ds41_verify_sol_v2.hpp"
#ifndef VJ_PAIR_HELPERS_ONLY
#define VJ_DENSE_HELPERS_ONLY
#include "vj_ds41_verify_dense_v3.hip"
#undef VJ_DENSE_HELPERS_ONLY
#endif

namespace vjpair {
using namespace vjdensev3;
struct Route {
    bool second;
    unsigned start;
};
VJ_TB_DEV Route route(unsigned wave, unsigned na, unsigned nb) {
    // Zip eight-row packets until the smaller projection runs out. Excess
    // waves in the last WG stay in the barrier protocol but never store.
    unsigned a = (na + 7) / 8, b = (nb + 7) / 8, p = a < b ? a : b;
    if (wave < 2 * p) return {bool(wave & 1), (wave / 2) * 8};
    return {b > a, (wave - p) * 8};
}

template <unsigned M> struct Tile {
    // A wide W4 stripe overlaps its only weight fetch with staging. A
    // second tuple would compete with twelve accumulators for VGPRs.
    static constexpr unsigned span = M > 6 ? 8 : 32;
    uint4 lo[M][span], hi[M][span];
    float sc[M][span];
};
template <unsigned M, unsigned F> VJ_TB_DEV void stage(Tile<M>& s, const DualArgs& a, unsigned t, unsigned base) {
    constexpr unsigned span = Tile<M>::span;
    static_assert(M * span <= vjsol::threads);
    // Keep every wave busy between the first weight fetch and its use.
    // Whole 16-lane groups preserve the contiguous LDS write phases.
    if constexpr (M * span < vjsol::threads) {
        constexpr unsigned producers = M == 4 ? 48 : 32;
        if (t % 64 >= producers) return;
        t = (t / 64) * producers + t % 64;
        if (t >= M * span) return;
    }
    unsigned m = t / span, k = t % span;
    unsigned src = m < a.M ? m : 0;
    unsigned b = base + k < a.cols / 32 ? base + k : base;
    auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
    unsigned off = src * a.x_tok_bytes + b * 32;
    auto lo = tb_ld128_cached(x, off), hi = tb_ld128_cached(x, off + 16);
    auto sc = tb_ld32_cached(xs, src * a.xs_tok_bytes + b * 4);
    s.lo[m][k] = F == vjdensev3::kQ8 ? lo : tb_perm_x16_for_w4(lo);
    s.hi[m][k] = F == vjdensev3::kQ8 ? hi : tb_perm_x16_for_w4(hi);
    s.sc[m][k] = tb_u2f(sc);
}
template <unsigned F> VJ_TB_DEV TrunkBlock fetch(TrunkSrd w, TrunkSrd ws, unsigned block) {
    return tb_fetch<F>(w, ws, block * (F == vjdensev3::kQ8 ? 32 : 16), block * 2, 0);
}
template <unsigned M, unsigned F>
VJ_TB_DEV void stream(const Tile<M>& s, TrunkBlock cur, TrunkSrd w, TrunkSrd ws, unsigned block, unsigned lane,
                      unsigned left, float (&acc)[M]) {
#pragma unroll
    for (unsigned i = 0; i < Tile<M>::span; i += 8) {
        if (i >= left) break;
        TrunkBlock next{};
        if (i + 8 < Tile<M>::span) {
            next = fetch<F>(w, ws, block + (i + 8 < left ? i + 8 : 0));
#if !VJ_TB_CPU
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        consume<M, F>(cur, s, lane + i, acc);
        cur = next;
    }
}
VJ_TB_DEV DualArgs panel(DualArgs a, unsigned y) {
    unsigned start = 6 * y;
    a.x += start * a.x_tok_bytes;
    a.xs += start * a.xs_tok_bytes;
    a.y_a += start * a.y_a_tok_bytes;
    a.y_b += start * a.y_b_tok_bytes;
    a.M = start ? a.M - 6 : 6;
    return a;
}
#if !VJ_TB_CPU && !defined(VJ_PAIR_HELPERS_ONLY)
template <unsigned M, unsigned F> VJ_TB_DEV void run(const DualArgs& a) {
    __shared__ Tile<M> s;
    if (a.format != F || !a.M || a.M > M || a.flags || a.cols % 256 || !a.rows_a || gridDim.x != vjsol::stream_grid(a))
        return;
    unsigned wave = blockIdx.x * 3 + __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    auto r = route(wave, a.rows_a, a.rows_b);
    unsigned n = r.second ? a.rows_b : a.rows_a;
    auto w = tb_make_srd(r.second ? a.w_b : a.w_a), ws = tb_make_srd(r.second ? a.ws_b : a.ws_a);
    unsigned tid = threadIdx.x;
    asm volatile("" : "+v"(tid));
    unsigned rr = r.start + (tid / 8 % 8);
    unsigned blocks = a.cols / 32, offset = (rr < n ? rr : 0) * blocks + tid % 8;
    float acc[M]{};
#pragma nounroll
    for (unsigned base = 0; base < blocks; base += Tile<M>::span) {
        if (base) __syncthreads();
        auto first = fetch<F>(w, ws, offset + base);
        unsigned t = threadIdx.x;
        asm volatile("" : "+v"(t));
        stage<M, F>(s, a, t, base);
        __syncthreads();
        stream<M, F>(s, first, w, ws, offset + base, threadIdx.x % 8, blocks - base, acc);
    }
    unsigned row = r.start + (threadIdx.x / 8 % 8), lane = threadIdx.x % 8;
    if (row >= n) return;
#pragma unroll
    for (unsigned m = 0; m < M; ++m) {
        float y = acc[m];
        y += tb_swz32<0x101F>(y);
        y += tb_swz32<0x081F>(y);
        y += tb_swz32<0x041F>(y);
        if (!lane && m < a.M)
            tb_store_f32(r.second ? a.y_b : a.y_a, row + m * ((r.second ? a.y_b_tok_bytes : a.y_a_tok_bytes) / 4), y);
    }
}
// Wide Q8: split only the token dimension, never the ordered K sum.
// This pays a second weight pass for a larger grid and no scratch.
template <unsigned M, unsigned F> VJ_TB_DEV void launch(DualArgs a) {
    if constexpr (M == 12 && F == vjdensev3::kQ8) {
        if (gridDim.y != 2 || a.M <= 6 || a.M > 12) return;
        run<6, F>(panel(a, blockIdx.y));
    } else
        run<M, F>(a);
}
#define ENTRY(M, NAME, F)                                                                                              \
    extern "C" __global__ __launch_bounds__(192, 6)                                                                    \
        __attribute__((amdgpu_num_vgpr(40))) void vj_verify_dense_pair_m##M##_##NAME(DualArgs a) {                     \
        launch<M, vjdensev3::F>(a);                                                                                    \
        __builtin_amdgcn_s_waitcnt(0);                                                                                 \
    }
#define BOTH(M) ENTRY(M, q8, kQ8) ENTRY(M, w4a8, kW4A8)
BOTH(VJ_PAIR_M)
#undef BOTH
#undef ENTRY

#if VJ_PAIR_M == 6
// M5/6 streaming variant of the wide v5 schedule. Unlike the zipped pair
// kernels, keep the v5 grid: 24 rows per WG, separate A/B tails, no split Y.
// One half wave per token. A 32-block panel doubles Q8's staging depth
// and cuts W4A8 LDS from 12096 to 6912 B. Issue two weight octets at once.
template <unsigned F> VJ_TB_DEV void turbo(const DualArgs& a) {
    constexpr bool q8 = F == vjdensev3::kQ8;
    constexpr unsigned span = 32;
    struct Slice {
        uint4 lo[6][span], hi[6][span];
        float sc[6][span];
    };
    static_assert(sizeof(Slice) <= 16384);
    __shared__ Slice tile;
    const unsigned split = (a.rows_a + 23) / 24, blocks = a.cols / 32;
    if (a.format != F || a.flags || a.M < 5 || a.M > 6 || a.cols % (q8 ? 512 : 1024) ||
        gridDim.x != split + (a.rows_b + 23) / 24) return;
    const bool second = blockIdx.x >= split;
    const unsigned first = (second ? blockIdx.x - split : blockIdx.x) * 24;
    const unsigned n = second ? a.rows_b : a.rows_a;
    const auto w = tb_make_srd(second ? a.w_b : a.w_a), ws = tb_make_srd(second ? a.ws_b : a.ws_a);
    const auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
    float acc[6]{};
#pragma nounroll
    for (unsigned base = 0; base < blocks; base += span) {
        if (base) __syncthreads();
        unsigned tid = threadIdx.x;
        asm volatile("" : "+v"(tid));
        const unsigned row = first + threadIdx.x / 8, lane = threadIdx.x & 7;
        const unsigned rb = first * blocks + __umul24(threadIdx.x / 8, blocks) + lane + base;
        const unsigned even = 2 * tb_uni32(tid >> 6), m = tid >> 5, k = tid & 31;
        const unsigned px = even * a.x_tok_bytes + ((tid & 32) ? a.x_tok_bytes : 0);
        const unsigned ps = even * a.xs_tok_bytes + ((tid & 32) ? a.xs_tok_bytes : 0);
        // Missing sixth token borrows slot zero; its result is never published.
        if (base + k < blocks) {
            const unsigned xo = (m < a.M ? px : 0) + (base + k) * 32;
            const unsigned so = (m < a.M ? ps : 0) + (base + k) * 4;
            const auto l = tb_ld128_cached(x, xo), h = tb_ld128_cached(x, xo + 16);
            const auto s = tb_ld32_cached(xs, so);
            tile.lo[m][k] = q8 ? l : tb_perm_x16_for_w4(l);
            tile.hi[m][k] = q8 ? h : tb_perm_x16_for_w4(h);
            tile.sc[m][k] = tb_u2f(s);
        }
        __syncthreads();
        if (row < n) {
            // Host K admission guarantees a whole pair of octets per iteration.
#pragma nounroll
            for (unsigned j = 0; j < span && base + j < blocks; j += 16) {
                auto a0 = fetch<F>(w, ws, rb + j), a1 = fetch<F>(w, ws, rb + j + 8);
                weight_ready<F>(a0, a1);
                consume<6, F>(a0, tile, lane + j, acc);
                consume<6, F>(a1, tile, lane + j + 8, acc);
            }
        }
    }
    const unsigned row = first + threadIdx.x / 8;
    if (row >= n) return;
#pragma unroll
    for (unsigned m = 0; m < 6; ++m) {
        float y = acc[m];
        y += tb_swz32<0x101F>(y);
        y += tb_swz32<0x081F>(y);
        y += tb_swz32<0x041F>(y);
        if (!(threadIdx.x & 7) && m < a.M)
            tb_store_f32(second ? a.y_b : a.y_a, row + m * ((second ? a.y_b_tok_bytes : a.y_a_tok_bytes) / 4), y);
    }
}
extern "C" __global__ __launch_bounds__(192, 6) __attribute__((amdgpu_num_vgpr(40)))
void vj_verify_dense_turbo_m6_q8(DualArgs a) {
    turbo<vjdensev3::kQ8>(a);
    __builtin_amdgcn_s_waitcnt(0);
}
extern "C" __global__ __launch_bounds__(192, 6) __attribute__((amdgpu_num_vgpr(40)))
void vj_verify_dense_turbo_m6_w4a8(DualArgs a) {
    turbo<vjdensev3::kW4A8>(a);
    __builtin_amdgcn_s_waitcnt(0);
}
#endif
#endif
} // namespace vjpair
