// SPDX-License-Identifier: AGPL-3.0-only
// Barrier-once M<=6 verify trunk GEMV (see vj_ds41_verify_dense_v6.hpp).
#include "vj_ds41_verify_dense_v6.hpp"
#ifndef VJ_DV6_V3_INCLUDED // a CPU test that already pulled in v5/v3 helpers
#define VJ_DENSE_HELPERS_ONLY
#include "vj_ds41_verify_dense_v3.hip"
#undef VJ_DENSE_HELPERS_ONLY
#endif

namespace vjdv6 {
using namespace vjdensev3;

// Whole-K activation image, [token][block] like the v3/v5 Stage banks.
template <uint32_t F> struct Image {
    static constexpr uint32_t blocks = Geo<F>::max_blocks;
    uint4 lo[kMaxM][blocks];
    uint4 hi[F == vjdensev3::kW4A4 ? 1u : kMaxM][F == vjdensev3::kW4A4 ? 1u : blocks];
    float sc[kMaxM][blocks];
};
static_assert(sizeof(Image<vjdensev3::kW4A8>) == 34560 && sizeof(Image<vjdensev3::kW4A4>) == 15376);
template <uint32_t F> inline constexpr uint32_t tokens = kMaxM / Geo<F>::split;
template <uint32_t F> inline constexpr uint32_t kDepthOf = Geo<F>::depth;

// One wave per token (two tokens per wave when the WG has fewer than six
// waves); lanes take blocks lane, lane + 64, ... Every load is issued before
// the first LDS write. Values are exactly v5's stage(): W4A4 16 B codes and
// the first float of the 8-byte scale pair; W4A8 two 16 B halves in the
// tb_perm_x16_for_w4 order and the float scale. Dead tokens replicate token 0.
template <uint32_t F> VJ_TB_DEV void stage(Image<F>& s, const DualArgs& a, uint32_t wave, uint32_t lane) {
    constexpr uint32_t waves = Geo<F>::threads / 64u;
    constexpr uint32_t tok_iters = (kMaxM + waves - 1u) / waves;
    constexpr uint32_t blk_iters = (Image<F>::blocks + 63u) / 64u;
    const uint32_t blocks = a.cols / 32u;
    const auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
    uint4 lo[tok_iters][blk_iters], hi[tok_iters][blk_iters];
    uint32_t sc[tok_iters][blk_iters];
#if !VJ_TB_CPU
#pragma unroll
#endif
    for (uint32_t ti = 0; ti < tok_iters; ++ti) {
        const uint32_t m = wave + ti * waves, src = m < a.M ? m : 0u;
#if !VJ_TB_CPU
#pragma unroll
#endif
        for (uint32_t bi = 0; bi < blk_iters; ++bi) {
            const uint32_t b = lane + bi * 64u;
            if (m >= kMaxM || b >= blocks) continue;
            if constexpr (F == vjdensev3::kW4A4) {
                lo[ti][bi] = tb_ld128_cached(x, src * a.x_tok_bytes + b * 16u);
                sc[ti][bi] = tb_ld32_cached(xs, src * a.xs_tok_bytes + b * 8u);
            } else {
                lo[ti][bi] = tb_ld128_cached(x, src * a.x_tok_bytes + b * 32u);
                hi[ti][bi] = tb_ld128_cached(x, src * a.x_tok_bytes + b * 32u + 16u);
                sc[ti][bi] = tb_ld32_cached(xs, src * a.xs_tok_bytes + b * 4u);
            }
        }
    }
#if !VJ_TB_CPU
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
#endif
    for (uint32_t ti = 0; ti < tok_iters; ++ti) {
        const uint32_t m = wave + ti * waves;
#if !VJ_TB_CPU
#pragma unroll
#endif
        for (uint32_t bi = 0; bi < blk_iters; ++bi) {
            const uint32_t b = lane + bi * 64u;
            if (m >= kMaxM || b >= blocks) continue;
            s.sc[m][b] = tb_u2f(sc[ti][bi]);
            if constexpr (F == vjdensev3::kW4A4) {
                s.lo[m][b] = lo[ti][bi];
            } else {
                s.lo[m][b] = tb_perm_x16_for_w4(lo[ti][bi]);
                s.hi[m][b] = tb_perm_x16_for_w4(hi[ti][bi]);
            }
        }
    }
}

// vjdensev3::consume restricted to tokens [m0, m0 + T): same unpack, same
// integer dot order, same fmaf(float(d), f16(scale) * sc, acc) per token.
//
// Scheduling links (GPU only, no instruction emitted): the LDS image is
// read-only after the barrier, so LLVM is free to hoist every activation read
// of the unrolled ring and to sink each token's dots toward the row epilogue,
// keeping unpacked weights alive across slots (85 VGPRs + spills at depth 4).
// Each token's LDS index is therefore threaded through an empty asm that
// "uses" the FMA result from two tokens earlier: reads for token t may
// overlap the dots of token t-1 but not run ahead of token t-2, and no FMA can
// sink past the read it gates. Arithmetic and operand order are untouched.
VJ_TB_DEV uint32_t bits(float f) {
#if VJ_TB_CPU
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
#else
    return __float_as_uint(f);
#endif
}
struct Link {
    uint32_t back2, back1;
};
template <uint32_t F, uint32_t T>
VJ_TB_DEV void consume_tok(const TrunkBlock& w, const Image<F>& s, uint32_t m0, uint32_t b, float (&acc)[T],
                           Link& k) {
    uint4 wl = w.lo;
#if !VJ_TB_CPU
    asm volatile("" : "+v"(wl.x), "+v"(wl.y), "+v"(wl.z), "+v"(wl.w) : "v"(k.back2));
#endif
    const float scale = tb_f16(w.scale);
    uint4 even = wl, odd = w.hi;
    if constexpr (F == vjdensev3::kW4A8) {
        even = make_uint4(unpack4<0>(wl.x), unpack4<0>(wl.y), unpack4<0>(wl.z), unpack4<0>(wl.w));
        odd = make_uint4(unpack4<4>(wl.x), unpack4<4>(wl.y), unpack4<4>(wl.z), unpack4<4>(wl.w));
    }
#if !VJ_TB_CPU
#pragma unroll
#endif
    for (uint32_t j = 0; j < T; ++j) {
        const uint32_t m = m0 + j;
        uint32_t i = b;
#if !VJ_TB_CPU
        asm volatile("" : "+v"(i) : "v"(k.back2));
#endif
        const uint4 x = s.lo[m][i];
        int32_t d;
        if constexpr (F == vjdensev3::kW4A4) {
            d = tb_dot8(even.x, x.x, 0);
            d = tb_dot8(even.y, x.y, d);
            d = tb_dot8(even.z, x.z, d);
            d = tb_dot8(even.w, x.w, d);
        } else {
            const uint4 y = s.hi[m][i];
            d = tb_dot4(even.x, x.x, 0);
            d = tb_dot4(odd.x, x.y, d);
            d = tb_dot4(even.y, x.z, d);
            d = tb_dot4(odd.y, x.w, d);
            d = tb_dot4(even.z, y.x, d);
            d = tb_dot4(odd.z, y.y, d);
            d = tb_dot4(even.w, y.z, d);
            d = tb_dot4(odd.w, y.w, d);
        }
        acc[j] = fmaf(float(d), scale * s.sc[m][i], acc[j]);
        k.back2 = k.back1;
        k.back1 = bits(acc[j]);
#if !VJ_TB_CPU
        __builtin_amdgcn_sched_barrier(0);
#endif
    }
}

// Thread -> work map. W4A8: lane = row*16 + half*8 + l (half owns tokens
// 3*half..3*half+2); W4A4: lane = row*8 + l. l stays in the low three lane
// bits so the xor-4/2/1 swizzle tree is v5's.
struct Lane {
    uint32_t grow, l, m0;
};
template <uint32_t F> VJ_TB_DEV Lane lane_of(uint32_t wg, uint32_t tid) {
    constexpr uint32_t split = Geo<F>::split;
    return {wg * rows_per_wg<F> + tid / (kLanes * split), tid % kLanes, (tid / kLanes) % split * tokens<F>};
}
struct Row {
    TrunkSrd w, ws;
    uint32_t row;
    bool second, valid;
};
// wave_grow is the wave's first global row (wave-uniform), so the buffer
// descriptors stay in SGPRs; supported() keeps the A/B split on a wave edge.
template <uint32_t F> VJ_TB_DEV Row row_of(const DualArgs& a, uint32_t wave_grow, uint32_t grow) {
    const bool second = tb_uni32(wave_grow) >= a.rows_a;
    const uint32_t row = second ? grow - a.rows_a : grow;
    return {tb_make_srd(second ? a.w_b : a.w_a), tb_make_srd(second ? a.ws_b : a.ws_a), row, second,
            row < (second ? a.rows_b : a.rows_a)};
}

// Rolling depth-block prefetch over the lane's chain l, l+8, ... The first
// blocks are issued by prefetch() before staging (they drain at the
// staging barrier together with the activation loads); stream() then keeps
// depth blocks in flight with no barrier.
template <uint32_t F, uint32_t P0, uint32_t P1>
VJ_TB_DEV void prefetch(const Row& r, uint32_t blocks, uint32_t l, TrunkBlock (&q)[kDepthOf<F>]) {
    const uint32_t roff = (r.row * blocks + l) * 16u, soff = (r.row * blocks + l) * 2u;
#if !VJ_TB_CPU
#pragma unroll
#endif
    for (uint32_t p = P0; p < P1; ++p) q[p] = tb_fetch<F>(r.w, r.ws, roff, soff, p * kLanes);
}
template <uint32_t F>
VJ_TB_DEV void stream(const Image<F>& s, const Row& r, uint32_t blocks, uint32_t l, uint32_t m0, TrunkBlock (&q)[kDepthOf<F>],
                      float (&acc)[tokens<F>]) {
    const uint32_t n = blocks / kLanes;
    const uint32_t roff = (r.row * blocks + l) * 16u, soff = (r.row * blocks + l) * 2u;
    // Steady state: consume slot p, then refill it with block j0 + depth + p.
    // No branch inside the body (a conditional refill splits the slots into
    // separate blocks and the scheduler then batches every LDS read).
    // supported() guarantees n >= 2 * depth: the steady body runs at least
    // once, so there is no zero-trip copy of the drain.
    uint32_t j0 = 0;
    Link k{0u, 0u};
#if !VJ_TB_CPU
#pragma nounroll
#endif
    do {
#if !VJ_TB_CPU
#pragma unroll
#endif
        for (uint32_t p = 0; p < kDepthOf<F>; ++p) {
            consume_tok<F, tokens<F>>(q[p], s, m0, l + (j0 + p) * kLanes, acc, k);
            q[p] = tb_fetch<F>(r.w, r.ws, roff, soff, (j0 + kDepthOf<F> + p) * kLanes);
#if !VJ_TB_CPU
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        j0 += kDepthOf<F>;
    } while (j0 + kDepthOf<F> < n);
    // Drain: the last depth blocks are already in flight.
#if !VJ_TB_CPU
#pragma unroll
#endif
    for (uint32_t p = 0; p < kDepthOf<F>; ++p) {
        consume_tok<F, tokens<F>>(q[p], s, m0, l + (j0 + p) * kLanes, acc, k);
#if !VJ_TB_CPU
        __builtin_amdgcn_sched_barrier(0);
#endif
    }
}

#if !VJ_TB_CPU
template <uint32_t F> VJ_TB_DEV void run(const DualArgs& a) {
    __shared__ Image<F> image;
    const uint32_t blocks = a.cols / 32u, tid = threadIdx.x;
    if (a.format != F || a.flags || a.M < 1u || a.M > kMaxM || blocks % (kLanes * kDepthOf<F>) || blocks < 2u * kLanes * kDepthOf<F> ||
        blocks > Image<F>::blocks || blockDim.x != Geo<F>::threads || gridDim.x != grid(a))
        return;
    const uint32_t wave = tb_uni32(tid / 64u), lane = tid % 64u;
    const Lane ln = lane_of<F>(blockIdx.x, tid);
    const Row r = row_of<F>(a, lane_of<F>(blockIdx.x, wave * 64u).grow, ln.grow);
    TrunkBlock q[kDepthOf<F>]{};
    // Half the ring is issued before the activation loads, half after the
    // LDS writes: the staging burst (up to 27 VGPRs for W4A8) never shares
    // the register file with every weight slot. Both halves are still
    // in flight while the barrier waits on the staging stores.
    constexpr uint32_t half = kDepthOf<F> / 2u;
    if (r.valid) prefetch<F, 0, half>(r, blocks, ln.l, q);
    stage<F>(image, a, wave, lane);
    if (r.valid) prefetch<F, half, kDepthOf<F>>(r, blocks, ln.l, q);
    __syncthreads();
    if (!r.valid) return;
    float acc[tokens<F>]{};
    stream<F>(image, r, blocks, ln.l, ln.m0, q, acc);
#pragma unroll
    for (uint32_t j = 0; j < tokens<F>; ++j) {
        float y = acc[j];
        y += tb_swz32<0x101F>(y);
        y += tb_swz32<0x081F>(y);
        y += tb_swz32<0x041F>(y);
        const uint32_t m = ln.m0 + j;
        if (!ln.l && m < a.M)
            tb_store_f32(r.second ? a.y_b : a.y_a, r.row + m * ((r.second ? a.y_b_tok_bytes : a.y_a_tok_bytes) / 4u), y);
    }
}
extern "C" __global__ __launch_bounds__(512, 1) __attribute__((amdgpu_num_vgpr(64)))
void vj_verify_dense_v6_m6_w4a8(DualArgs a) {
    run<vjdensev3::kW4A8>(a);
    __builtin_amdgcn_s_waitcnt(0);
}
extern "C" __global__ __launch_bounds__(256, 4) __attribute__((amdgpu_num_vgpr(64)))
void vj_verify_dense_v6_m6_w4a4(DualArgs a) {
    run<vjdensev3::kW4A4>(a);
    __builtin_amdgcn_s_waitcnt(0);
}
#endif
} // namespace vjdv6
