// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vj_ds41_verify_short.hpp"

// HC pre stays ordered. Post embeds this dense descriptor after ArArgs in
// BatchDispatch::kernarg, so template copies own every byte, including on hits.
namespace vjtm {
inline constexpr const char* kPreSymbol = "vj_ds41_verify_trunk_mega_pre";
inline constexpr const char* kPostSymbol = "vj_ds41_verify_trunk_mega_post";
using Pre = vjshort::Args;
using Post = vjsol::DualArgs;
static_assert(sizeof(Pre) == 272 && sizeof(Post) == 104);
} // namespace vjtm

#ifdef __HIPCC__
#define VJ_DENSE_HELPERS_ONLY
#include "vj_ds41_verify_dense_v3.hip"
#undef VJ_DENSE_HELPERS_ONLY
#endif
#if defined(__HIPCC__) || defined(VJ_TM_CPU_TEST)
namespace vjtm {
// Each of the final WG's three waves owns every third (token, bank).
// Pass the row operation in so CPU emulation exercises the same addressing.
template <class Run>
VJ_TB_DEV void continuation(const Pre& f, unsigned wave, Run run) {
    for (unsigned i = wave; i < 2 * f.dense.M; i += 3) {
        // Select the descriptor first so both banks share one RMS body.
        run((i & 1) ? vjmicro::at(f.rms.rows[1], i / 2) : vjmicro::at(f.rms.rows[0], i / 2));
    }
}

// Same nibble permutation, stride-eight ordered FMAs and 4/2/1 tree as
// v5 (including m12). Only the issue grouping of independent loads changes.
template <bool Q8, unsigned Depth, bool Pair = false>
VJ_TB_DEV float strip(const Post& a, bool second, unsigned row, unsigned m, unsigned base, float acc,
                      unsigned octet_lane, float* other = nullptr) {
    static_assert(Depth % 2 == 0 && !(Pair && Q8));
    using namespace vjds41trunk_b;
    auto w = tb_make_srd(second ? a.w_b : a.w_a);
    auto ws = tb_make_srd(second ? a.ws_b : a.ws_a);
    auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
    const unsigned blocks = Q8 ? 160u : a.cols / 32u;
#pragma unroll
    for (unsigned j = 0; j < Depth; j += 2) {
        unsigned lane = octet_lane;
#if !VJ_TB_CPU
        asm volatile("" : "+v"(lane) : "v"(acc));
#endif
        uint4 weight[2], low[2], high[2]{};
        unsigned sw[2], sx[2], sy[2];
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            unsigned b = base + (j + i) * 8 + lane;
            unsigned index = row * blocks + b;
            weight[i] = tb_ld128_stream(w, index * 16);
            sw[i] = tb_ld16_stream(ws, index * 2);
            unsigned off = m * a.x_tok_bytes + b * (Q8 ? 32u : 16u);
            low[i] = tb_ld128_cached(x, off);
            if constexpr (Q8) high[i] = tb_ld128_cached(x, off + 16);
            sx[i] = tb_ld32_cached(xs, m * a.xs_tok_bytes + b * (Q8 ? 4u : 8u));
            if constexpr (Pair) {
                high[i] = tb_ld128_cached(x, off + a.x_tok_bytes);
                sy[i] = tb_ld32_cached(xs, (m + 1) * a.xs_tok_bytes + b * 8);
            }
        }
#if !VJ_TB_CPU
        // Force one issue group before unpacking either block.
        using Vec = unsigned __attribute__((ext_vector_type(4)));
        if constexpr (Pair) asm volatile("" : "+v"(sy[0]), "+v"(sy[1]));
        asm volatile(""
                     : "+v"(sw[0]), "+v"(sw[1]), "+v"(sx[0]), "+v"(sx[1])
                     : "v"(__builtin_bit_cast(Vec, weight[0])), "v"(__builtin_bit_cast(Vec, weight[1])),
                       "v"(__builtin_bit_cast(Vec, low[0])), "v"(__builtin_bit_cast(Vec, low[1])),
                       "v"(__builtin_bit_cast(Vec, high[0])), "v"(__builtin_bit_cast(Vec, high[1])));
        __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            uint4 v = weight[i], lo = low[i];
            float scale = tb_f16(sw[i]), s = tb_u2f(sx[i]);
            int d = 0;
            if constexpr (Q8) {
                using vjdensev3::unpack4;
                lo = tb_perm_x16_for_w4(lo);
                uint4 hi = tb_perm_x16_for_w4(high[i]);
                d = tb_dot4(unpack4<0>(v.x), lo.x, d);
                d = tb_dot4(unpack4<4>(v.x), lo.y, d);
                d = tb_dot4(unpack4<0>(v.y), lo.z, d);
                d = tb_dot4(unpack4<4>(v.y), lo.w, d);
                d = tb_dot4(unpack4<0>(v.z), hi.x, d);
                d = tb_dot4(unpack4<4>(v.z), hi.y, d);
                d = tb_dot4(unpack4<0>(v.w), hi.z, d);
                d = tb_dot4(unpack4<4>(v.w), hi.w, d);
            } else {
                d = tb_dot8(v.x, lo.x, d);
                d = tb_dot8(v.y, lo.y, d);
                d = tb_dot8(v.z, lo.z, d);
                d = tb_dot8(v.w, lo.w, d);
            }
            acc = fmaf(float(d), scale * s, acc);
            if constexpr (Pair) {
                uint4 hi = high[i];
                int e = tb_dot8(v.x, hi.x, 0);
                e = tb_dot8(v.y, hi.y, e);
                e = tb_dot8(v.z, hi.z, e);
                e = tb_dot8(v.w, hi.w, e);
                *other = fmaf(float(e), scale * tb_u2f(sy[i]), *other);
            }
        }
    }
    return acc;
}

// Full K slices only: pre has 160 blocks; post has 64, 96 or 128.
// A single pair of packed weights feeds every token before advancing K.
template <unsigned M, unsigned F>
VJ_TB_DEV void stage(vjdensev3::Stage<M, F>& s, const Post& a, unsigned base, unsigned t) {
    using namespace vjdensev3;
    constexpr unsigned width = kBlocks<F>;
    unsigned m = t / width, k = t % width;
    if (m >= M) return;
    unsigned src = m < a.M ? m : 0;
    stage_quantized<M, F>(s, tb_make_srd(a.x), tb_make_srd(a.xs), src * a.x_tok_bytes,
                          src * a.xs_tok_bytes, m, k, base + k);
}

template <unsigned M, unsigned F>
VJ_TB_DEV void product(const vjdensev3::Stage<M, F>& s, vjdensev3::TrunkSrd w, vjdensev3::TrunkSrd ws,
                       unsigned block, unsigned lane, float (&acc)[M]) {
    using namespace vjdensev3;
#pragma nounroll
    for (unsigned i = 0; i < kBlocks<F>; i += 16) {
        auto first = tb_fetch<F>(w, ws, (block + i) * 16, (block + i) * 2, 0);
        auto next = tb_fetch<F>(w, ws, (block + i) * 16, (block + i) * 2, 8);
#if !VJ_TB_CPU
        weight_ready<F>(first, next);
#endif
#pragma nounroll
        for (unsigned j = 0; j < 16; j += 8) {
            consume<M, F>(first, s, lane + i + j, acc);
            first = next;
        }
    }
}

#if !VJ_TB_CPU
template <unsigned M, unsigned F, class Store>
VJ_TB_DEV void project(const Post& a, vjdensev3::Stage<M, F>& s, bool second, unsigned row, Store store) {
    using namespace vjdensev3;
    const unsigned blocks = a.cols / 32, lane = threadIdx.x % 8;
    const bool valid = row < (second ? a.rows_b : a.rows_a);
    auto w = tb_make_srd(second ? a.w_b : a.w_a), ws = tb_make_srd(second ? a.ws_b : a.ws_a);
    float acc[M]{};
#pragma nounroll
    for (unsigned base = 0; base < blocks; base += kBlocks<F>) {
        if (base) __syncthreads();
        stage<M, F>(s, a, base, threadIdx.x);
        __syncthreads();
        if (valid) product<M, F>(s, w, ws, row * blocks + base + lane, lane, acc);
    }
    // Post aliases the stage with its outgoing FP32 tile.
    if constexpr (F == vjdensev3::kW4A4) __syncthreads();
    if (valid) {
#pragma unroll
        for (unsigned m = 0; m < M; ++m)
            if (m < a.M) store(m, acc[m]);
    }
}

VJ_TB_DEV float reduce(float y) {
    y += vjdensev3::tb_swz32<0x101F>(y);
    y += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(y), 0x4e, 15, 15, false));
    return y + __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(y), 0xb1, 15, 15, false));
}
#endif
} // namespace vjtm
#endif
