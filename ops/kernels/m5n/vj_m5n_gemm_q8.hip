// SPDX-License-Identifier: AGPL-3.0-only
// Wave 4: High-throughput 128-thread 4x2 micro-tile <=32x32 Q8 GEMM (5 KB LDS, VGPR-prefetched BK=64,
// zero X/W vmcnt(0) stall, zero per-k2 lgkmcnt(0) stall, 0 bank conflicts, strictly <=32x32 tiles)
// + 6.5 KB LDS VGPR-prefetched Split-K=4 BF16/F32 Router GEMM on gfx906 (MI50).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#include "ops/kernels/vj_wave_reduce.hiph"
#include "ops/kernels/m5n/m5n_dev.hiph"
#include "ops/kernels/m5n/vj_m5n_gemm_q8_abi.hpp"

namespace vegajet::m5n {

#define Q8_DEV __device__ __forceinline__

namespace {

enum EpilogueMode : uint32_t {
    kEpiFp32 = 0u,
    kEpiCrelu2Q8 = 1u,
    kEpiSplitQ8 = 2u,
};

Q8_DEV __amdgpu_buffer_rsrc_t mk_rsrc(const void* ptr) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(ptr), static_cast<short>(0), 0x7fffffff, 0x00027000);
}

template <int AUX>
Q8_DEV uint4 rld128s(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, voff, soff, AUX));
}
template <int AUX>
Q8_DEV uint2 rld64s(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff) {
    return __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(r, voff, soff, AUX));
}
template <int AUX>
Q8_DEV uint32_t rld32s(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, voff, soff, AUX);
}
template <int AUX>
Q8_DEV uint32_t rld16s(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, voff, soff, AUX);
}
template <int AUX>
Q8_DEV uint32_t rld32(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, off, 0, AUX);
}
Q8_DEV void rst32(__amdgpu_buffer_rsrc_t r, uint32_t off, uint32_t v) {
    __builtin_amdgcn_raw_buffer_store_b32(v, r, off, 0, 0);
}

Q8_DEV float f16f(uint16_t bits) { return __half2float(__ushort_as_half(bits)); }
Q8_DEV int32_t dot4(uint32_t a, uint32_t b, int32_t c) { return ::m5n::sdot4(a, b, c); }

// M5N_GEMM_WIDE (vj_m5n_gemm_q8_wide.hip): LDS rows of 20 words, so that every 16 bytes are aligned and one ds_read_b128
// replaces two 8-byte reads. The dot products are integer sums and the float sums keep their order: the same results.
#ifdef M5N_GEMM_WIDE
#define M5N_GEMM_RS 20u
Q8_DEV uint4 lds16(const uint32_t* p) { return *static_cast<const uint4*>(__builtin_assume_aligned(p, 16)); }
// The thread number as a value the compiler cannot see through: what is computed from it stays inside the loop and holds no
// register across it (the kernel needs all 48).
Q8_DEV uint32_t fresh(uint32_t v) {
#ifndef M5N_EMU
    asm volatile("" : "+v"(v));
    __builtin_assume(v < 128u);  // restore launch bound after the opaque identity
#endif
    return v;
}
#else
#define M5N_GEMM_RS 18u
#endif

// Single-buffered BK=64 LDS tile: 32*18*4*2 + 32*2*4*2 = 5,120 B -> 10+ WGs/CU = 20 waves/CU (5 waves/SIMD)!
struct TileBuf32 {
    uint32_t w[32u * M5N_GEMM_RS];  // 2,304 B (wide: 2,560)
    uint32_t x[32u * M5N_GEMM_RS];  // 2,304 B (wide: 2,560)
    float wd[32u * 2u];     //   256 B
    float xd[32u * 2u];     //   256 B
};

// 128-thread (2-wave) 4x2 micro-tile 32x32 Q8 GEMM (8 outputs/thread, strictly <=32x32 tile!).
// Every thread loads 16B of W AND 16B of X with zero divergence; next BK=64 tile prefetches into VGPRs
// during current tile's 128 v_dot4_i32_i8 ops (100% HBM-compute overlap, 0 X/W wait, 0 bank conflicts!).
template <EpilogueMode EPI, bool SPLIT_K, int W_AUX>
Q8_DEV void gemm_q8_32x32_128t_core(const GemmQ8KA& a) {
    constexpr uint32_t BT = 32u, BN = 32u, NB = 2u, RS = M5N_GEMM_RS;
    constexpr uint32_t OOB = 0x80000000u;  // OOB + any soff < 0x7fffffff stays >= 0x80000000 > num_records (0x7fffffff)
#ifdef M5N_GEMM_WIDE
    alignas(16) __shared__ TileBuf32 sb;
#else
    __shared__ TileBuf32 sb;
#endif

    const uint32_t tid = threadIdx.x;
    const uint32_t m0 = blockIdx.x * BT;
    const uint32_t n0 = blockIdx.y * BN;
    if (m0 >= a.M || n0 >= a.N) return;

    // Bit 31 is per matrix, never part of grid.z or SkReduceKA.sk. N32 weights
    // use [N/32][K/16][32][16] bytes and [N/32][K/32][32] halves.
    const bool n32 = (a.sk & 0x80000000u) != 0;
    const uint32_t nblocks = a.K >> 5;
    uint32_t blk_begin = 0u, blk_end = nblocks;
    if constexpr (SPLIT_K) {
        const uint32_t sk = a.sk & 0x7fffffffu;
        const uint32_t nt64 = (nblocks + 1u) >> 1;
        const uint32_t t_per = (nt64 + sk - 1u) / sk;
        const uint32_t t0 = blockIdx.z * t_per;
        const uint32_t t1 = (t0 + t_per < nt64) ? (t0 + t_per) : nt64;
        blk_begin = t0 * 2u;
        blk_end = (t1 * 2u < nblocks) ? (t1 * 2u) : nblocks;
        if (blk_begin >= blk_end) return;
    }

    const __amdgpu_buffer_rsrc_t rw = mk_rsrc(a.wq);
    const __amdgpu_buffer_rsrc_t rws = mk_rsrc(a.wd);
    const __amdgpu_buffer_rsrc_t rx = mk_rsrc(a.xq);
    const __amdgpu_buffer_rsrc_t rxs = mk_rsrc(a.xs);

    // Keep the original LDS mapping. A wave gathers four 256-byte runs in
    // N32 order. All Nano dimensions/strides fit the u24 address operands.
    const uint32_t w_step = n32 ? 1024u : 32u;  // bytes per Q8 block across the tile
    const uint32_t d_step = n32 ? 64u : 2u;
    const auto lane_id = [&]() {
#ifdef M5N_GEMM_WIDE
        return fresh(threadIdx.x);
#else
        return tid;
#endif
    };
    const auto w_at = [&]() {
        const uint32_t t = lane_id(), r = t >> 2;
        return n0 + r < a.N ? n0 * a.K + __umul24(r, n32 ? 16u : a.K)
                               + __umul24(t & 3u, w_step >> 1) : OOB;
    };
    const auto x_at = [&]() {
        const uint32_t t = lane_id(), r = m0 + (t >> 2);
        return r < a.M ? __umul24(r, a.x_ld) + (t & 3u) * 16u : OOB;
    };
    // Wave 0 loads both wd planes in one ushort instruction, already in
    // LDS order. Wave 1 loads pairs of xd. No layout branch in the loop.
    const auto sc_at = [&]() {
        const uint32_t t = lane_id();
        if (t < 64u) {
            const uint32_t r = t >> 1;
            return n0 + r < a.N ? n0 * (nblocks * 2u) + __umul24(r, n32 ? 2u : nblocks * 2u)
                                    + (t & 1u) * d_step : OOB;
        }
        const uint32_t r = m0 + t - 64u;
        return r < a.M ? __umul24(r, (a.x_ld >> 5) * 4u) : OOB;
    };
    const auto load_sc = [&](uint2& v, uint32_t off, uint32_t b) {
        // Leave the unused component intact: resetting it here drains VMEM before MMA.
        if (tid < 64u) v.x = rld16s<W_AUX>(rws, off, b * d_step);
        else if (tid < 96u) v = rld64s<0>(rxs, off, b * 4u);
    };

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    const uint32_t cnt_blks = blk_end - blk_begin;
    const uint32_t full_tiles = cnt_blks >> 1;
    const uint32_t tail_blk = cnt_blks & 1u;

    auto store_tile = [&](const uint4& vw, const uint4& vx, const uint2& vsc) {
#ifdef M5N_GEMM_WIDE
        const uint32_t tid = fresh(threadIdx.x);
#endif
        const uint32_t dst_off = (tid >> 2) * RS + (tid & 3u) * 4u;
        *reinterpret_cast<uint2*>(sb.w + dst_off + 0u) = make_uint2(vw.x, vw.y);
        *reinterpret_cast<uint2*>(sb.w + dst_off + 2u) = make_uint2(vw.z, vw.w);
        *reinterpret_cast<uint2*>(sb.x + dst_off + 0u) = make_uint2(vx.x, vx.y);
        *reinterpret_cast<uint2*>(sb.x + dst_off + 2u) = make_uint2(vx.z, vx.w);
        if (tid < 64u) {
            sb.wd[tid] = f16f(static_cast<uint16_t>(vsc.x));
        } else if (tid < 96u) {
            const uint32_t r = tid - 64u;
            sb.xd[r * 2u + 0u] = __uint_as_float(vsc.x);
            sb.xd[r * 2u + 1u] = __uint_as_float(vsc.y);
        }
    };

    auto mma_block = [&](uint32_t b) {
#ifdef M5N_GEMM_WIDE
        const uint32_t tid = fresh(threadIdx.x);
#endif
        const uint32_t tx = tid & 7u;
        const uint32_t ty = tid >> 3;
        const uint32_t w_row = tx * RS + b * 8u;
        const uint32_t x_row = ty * RS + b * 8u;
        int32_t d00 = 0, d01 = 0, d02 = 0, d03 = 0;
        int32_t d10 = 0, d11 = 0, d12 = 0, d13 = 0;
#ifdef M5N_GEMM_WIDE
#pragma unroll 1
        for (uint32_t k4 = 0u; k4 < 2u; ++k4) {
            const uint32_t *xp = sb.x + x_row + k4 * 4u, *wp = sb.w + w_row + k4 * 4u;
            const uint4 x0 = lds16(xp), x1 = lds16(xp + 16u * RS);
            const auto col = [&](const uint4& w, int32_t& d0, int32_t& d1) {
                d0 = dot4(w.x, x0.x, d0); d1 = dot4(w.x, x1.x, d1);
                d0 = dot4(w.y, x0.y, d0); d1 = dot4(w.y, x1.y, d1);
                d0 = dot4(w.z, x0.z, d0); d1 = dot4(w.z, x1.z, d1);
                d0 = dot4(w.w, x0.w, d0); d1 = dot4(w.w, x1.w, d1);
            };
            const uint4 w0 = lds16(wp), w1 = lds16(wp + 8u * RS);
            col(w0, d00, d10);
            __builtin_amdgcn_sched_barrier(0);
            const uint4 w2 = lds16(wp + 16u * RS);
            col(w1, d01, d11);
            __builtin_amdgcn_sched_barrier(0);
            const uint4 w3 = lds16(wp + 24u * RS);
            col(w2, d02, d12);
            __builtin_amdgcn_sched_barrier(0);
            col(w3, d03, d13);
            __builtin_amdgcn_sched_barrier(0);
        }
#else
#pragma unroll 1
        for (uint32_t k2 = 0u; k2 < 4u; ++k2) {
            const uint32_t ko = k2 * 2u;
            const uint2 x0 = *reinterpret_cast<const uint2*>(sb.x + x_row + 0u * RS + ko);
            const uint2 x1 = *reinterpret_cast<const uint2*>(sb.x + x_row + 16u * RS + ko);
            const uint2 w0 = *reinterpret_cast<const uint2*>(sb.w + w_row + 0u * RS + ko);
            const uint2 w1 = *reinterpret_cast<const uint2*>(sb.w + w_row + 8u * RS + ko);
            d00 = dot4(w0.x, x0.x, d00); d01 = dot4(w1.x, x0.x, d01);
            d10 = dot4(w0.x, x1.x, d10); d11 = dot4(w1.x, x1.x, d11);
            d00 = dot4(w0.y, x0.y, d00); d01 = dot4(w1.y, x0.y, d01);
            d10 = dot4(w0.y, x1.y, d10); d11 = dot4(w1.y, x1.y, d11);
            __builtin_amdgcn_sched_barrier(0);
            const uint2 w2 = *reinterpret_cast<const uint2*>(sb.w + w_row + 16u * RS + ko);
            const uint2 w3 = *reinterpret_cast<const uint2*>(sb.w + w_row + 24u * RS + ko);
            d02 = dot4(w2.x, x0.x, d02); d03 = dot4(w3.x, x0.x, d03);
            d12 = dot4(w2.x, x1.x, d12); d13 = dot4(w3.x, x1.x, d13);
            d02 = dot4(w2.y, x0.y, d02); d03 = dot4(w3.y, x0.y, d03);
            d12 = dot4(w2.y, x1.y, d12); d13 = dot4(w3.y, x1.y, d13);
            __builtin_amdgcn_sched_barrier(0);
        }
#endif
        const float xd0 = sb.xd[ty * NB + b];
        const float xd1 = sb.xd[(ty + 16u) * NB + b];
        const float wd0 = sb.wd[(tx + 0u) * NB + b];
        const float wd1 = sb.wd[(tx + 8u) * NB + b];
        a00 = fmaf(wd0 * xd0, static_cast<float>(d00), a00);
        a10 = fmaf(wd0 * xd1, static_cast<float>(d10), a10);
        a01 = fmaf(wd1 * xd0, static_cast<float>(d01), a01);
        a11 = fmaf(wd1 * xd1, static_cast<float>(d11), a11);
        const float wd2 = sb.wd[(tx + 16u) * NB + b];
        const float wd3 = sb.wd[(tx + 24u) * NB + b];
        a02 = fmaf(wd2 * xd0, static_cast<float>(d02), a02);
        a12 = fmaf(wd2 * xd1, static_cast<float>(d12), a12);
        a03 = fmaf(wd3 * xd0, static_cast<float>(d03), a03);
        a13 = fmaf(wd3 * xd1, static_cast<float>(d13), a13);
    };

    if (full_tiles > 0u) {
        // Prologue: issue first tile's W, X, wd/xd loads back-to-back (0 wait between W and X!).
        const uint32_t koff0 = blk_begin << 5;
        const uint32_t sc0 = sc_at();
        uint4 vw = rld128s<W_AUX>(rw, w_at(), blk_begin * w_step);
        uint4 vx = rld128s<0>(rx, x_at(), koff0);
        uint2 vsc = make_uint2(0u, 0u);
        load_sc(vsc, sc0, blk_begin);
        store_tile(vw, vx, vsc);
        __syncthreads();

#pragma unroll 1
        for (uint32_t kt = 0u; kt < full_tiles; ++kt) {
            const bool has_nxt = (kt + 1u) < full_tiles;
            if (has_nxt) {
                const uint32_t b_nxt = blk_begin + (kt + 1u) * 2u;
                const uint32_t koff = b_nxt << 5;
                const uint32_t sc1 = sc_at();
                vw = rld128s<W_AUX>(rw, w_at(), b_nxt * w_step);
                vx = rld128s<0>(rx, x_at(), koff);
                load_sc(vsc, sc1, b_nxt);
            }
            __builtin_amdgcn_sched_barrier(0);

            // Compute both 32-element Q8 blocks of tile kt from LDS while next tile streams from HBM!
#pragma unroll 1
            for (uint32_t b = 0u; b < NB; ++b) {
                mma_block(b);
                __builtin_amdgcn_sched_barrier(0);
            }

            if (has_nxt) {
                __syncthreads();
                store_tile(vw, vx, vsc);
                __syncthreads();
            }
        }
    }

    // Odd trailing 32-element block (e.g. hs = 1376 -> 43 blocks, shdown_latup = 1632 -> 51 blocks).
    if (tail_blk) {
        __syncthreads();
        const uint32_t b0 = blk_begin + full_tiles * 2u;
        const uint32_t koff = b0 << 5;
        const uint32_t t_lr = tid >> 2;
        const uint32_t t_lc = tid & 3u;
        const bool c_ok = t_lc < 2u;
        const uint4 vw = rld128s<W_AUX>(rw, c_ok ? w_at() : OOB, b0 * w_step);
        const uint4 vx = rld128s<0>(rx, c_ok ? x_at() : OOB, koff);
        uint32_t vsc0 = 0u;
        const bool wd_tail = tid < 64u && !(tid & 1u);
        const bool xd_tail = tid >= 64u && tid < 96u;
        if (wd_tail) vsc0 = rld16s<W_AUX>(rws, sc_at(), b0 * d_step);
        else if (xd_tail) vsc0 = rld32s<0>(rxs, sc_at(), b0 * 4u);
        if (c_ok) {
            const uint32_t dst_off = t_lr * RS + t_lc * 4u;
            *reinterpret_cast<uint2*>(sb.w + dst_off + 0u) = make_uint2(vw.x, vw.y);
            *reinterpret_cast<uint2*>(sb.w + dst_off + 2u) = make_uint2(vw.z, vw.w);
            *reinterpret_cast<uint2*>(sb.x + dst_off + 0u) = make_uint2(vx.x, vx.y);
            *reinterpret_cast<uint2*>(sb.x + dst_off + 2u) = make_uint2(vx.z, vx.w);
        }
        if (wd_tail) sb.wd[tid] = f16f(static_cast<uint16_t>(vsc0));
        else if (xd_tail) sb.xd[(tid - 64u) * 2u] = __uint_as_float(vsc0);
        __syncthreads();
        mma_block(0u);
    }
    __builtin_amdgcn_sched_barrier(0);

    const uint32_t tx = tid & 7u;
    const uint32_t ty = tid >> 3;

    // ---- Epilogue ----
    if constexpr (SPLIT_K) {
        const __amdgpu_buffer_rsrc_t ry = mk_rsrc(a.out_q);
        const uint32_t sk_off = blockIdx.z * a.M * a.N;
        const uint32_t tok0 = m0 + ty, tok1 = m0 + ty + 16u;
        if (tok0 < a.M) {
            const uint32_t base = (sk_off + __umul24(tok0, a.N) + n0 + tx) * 4u;
            if (n0 + tx + 0u < a.N) rst32(ry, base + 0u, __float_as_uint(a00));
            if (n0 + tx + 8u < a.N) rst32(ry, base + 32u, __float_as_uint(a01));
            if (n0 + tx + 16u < a.N) rst32(ry, base + 64u, __float_as_uint(a02));
            if (n0 + tx + 24u < a.N) rst32(ry, base + 96u, __float_as_uint(a03));
        }
        if (tok1 < a.M) {
            const uint32_t base = (sk_off + __umul24(tok1, a.N) + n0 + tx) * 4u;
            if (n0 + tx + 0u < a.N) rst32(ry, base + 0u, __float_as_uint(a10));
            if (n0 + tx + 8u < a.N) rst32(ry, base + 32u, __float_as_uint(a11));
            if (n0 + tx + 16u < a.N) rst32(ry, base + 64u, __float_as_uint(a12));
            if (n0 + tx + 24u < a.N) rst32(ry, base + 96u, __float_as_uint(a13));
        }
    } else if constexpr (EPI == kEpiFp32) {
        const __amdgpu_buffer_rsrc_t ry = mk_rsrc(a.out_q);
        const uint32_t tok0 = m0 + ty, tok1 = m0 + ty + 16u;
        if (tok0 < a.M) {
            const uint32_t base = (__umul24(tok0, a.y_ld) + n0 + tx) * 4u;
            if (n0 + tx + 0u < a.N) rst32(ry, base + 0u, __float_as_uint(a00));
            if (n0 + tx + 8u < a.N) rst32(ry, base + 32u, __float_as_uint(a01));
            if (n0 + tx + 16u < a.N) rst32(ry, base + 64u, __float_as_uint(a02));
            if (n0 + tx + 24u < a.N) rst32(ry, base + 96u, __float_as_uint(a03));
        }
        if (tok1 < a.M) {
            const uint32_t base = (__umul24(tok1, a.y_ld) + n0 + tx) * 4u;
            if (n0 + tx + 0u < a.N) rst32(ry, base + 0u, __float_as_uint(a10));
            if (n0 + tx + 8u < a.N) rst32(ry, base + 32u, __float_as_uint(a11));
            if (n0 + tx + 16u < a.N) rst32(ry, base + 64u, __float_as_uint(a12));
            if (n0 + tx + 24u < a.N) rst32(ry, base + 96u, __float_as_uint(a13));
        }
    } else {
        __syncthreads();
        float* epi = reinterpret_cast<float*>(&sb);
        auto act = [](float v) {
            if constexpr (EPI == kEpiCrelu2Q8) return ::m5n::crelu2(v);
            else return v;
        };
        epi[ty * 33u + tx + 0u] = act(a00);
        epi[ty * 33u + tx + 8u] = act(a01);
        epi[ty * 33u + tx + 16u] = act(a02);
        epi[ty * 33u + tx + 24u] = act(a03);
        epi[(ty + 16u) * 33u + tx + 0u] = act(a10);
        epi[(ty + 16u) * 33u + tx + 8u] = act(a11);
        epi[(ty + 16u) * 33u + tx + 16u] = act(a12);
        epi[(ty + 16u) * 33u + tx + 24u] = act(a13);
        __syncthreads();

        const __amdgpu_buffer_rsrc_t rq = mk_rsrc(a.out_q);
        const __amdgpu_buffer_rsrc_t rs = mk_rsrc(a.out_s);
        const uint32_t hw = tid >> 5;   // 0..3 (4 half-waves)
        const uint32_t lane = tid & 31u;
        const uint32_t src_col = (EPI == kEpiSplitQ8) ? ::m5n::split_src(lane) : lane;
        const uint32_t blk_n = blockIdx.y;

        for (uint32_t t = hw; t < BT; t += 4u) {
            const uint32_t tok = m0 + t;
            if (tok >= a.M) continue;
            const float v = (n0 + src_col < a.N) ? epi[t * 33u + src_col] : 0.0f;
            const float amax = vjred::max32_dpp(fabsf(v));
            const float sc = amax * (1.0f / 127.0f);
            const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            uint32_t w = static_cast<uint32_t>(static_cast<int>(rintf(v * inv))) & 255u;
            w |= __shfl_xor(w << 8, 1, 64);
            w |= __shfl_xor(w << 16, 2, 64);
            if ((lane & 3u) == 0u) rst32(rq, __umul24(tok, a.y_ld) + n0 + lane, w);
            if (lane == 0u) rst32(rs, (__umul24(tok, a.y_ld >> 5) + blk_n) * 4u, __float_as_uint(sc));
        }
    }
}

template <EpilogueMode EPI>
Q8_DEV void sk_reduce_core(const SkReduceKA& a) {
    const uint32_t tid = threadIdx.x, t = blockIdx.y;
    const uint32_t blk_n = blockIdx.x * 4u + (tid >> 5);
    const uint32_t n0 = blk_n * 32u;
    if (n0 >= a.N || t >= a.M) return;

    const uint32_t lane = tid & 31u;
    const uint32_t src_col = n0 + ((EPI == kEpiSplitQ8) ? ::m5n::split_src(lane) : lane);
    const __amdgpu_buffer_rsrc_t rp = mk_rsrc(a.part);
    const uint32_t plane = a.M * a.N;

    float sum = 0.0f;
    if (src_col < a.N) {
#pragma unroll 1
        for (uint32_t s = 0u; s < a.sk; ++s) {
            sum += __uint_as_float(rld32<0>(rp, (s * plane + t * a.N + src_col) * 4u));
        }
    }

    if constexpr (EPI == kEpiFp32) {
        if (src_col < a.N)
            rst32(mk_rsrc(a.out_q), (t * a.y_ld + src_col) * 4u, __float_as_uint(sum));
    } else {
        const float v = (EPI == kEpiCrelu2Q8) ? ::m5n::crelu2(sum) : sum;
        const float amax = vjred::max32_dpp(fabsf(v));
        const float sc = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        uint32_t w = static_cast<uint32_t>(static_cast<int>(rintf(v * inv))) & 255u;
        w |= __shfl_xor(w << 8, 1, 64);
        w |= __shfl_xor(w << 16, 2, 64);
        if ((lane & 3u) == 0u) rst32(mk_rsrc(a.out_q), t * a.y_ld + n0 + lane, w);
        if (lane == 0u) rst32(mk_rsrc(a.out_s), (t * (a.y_ld >> 5) + blk_n) * 4u, __float_as_uint(sc));
    }
}

// Single-buffered 6.5 KB LDS VGPR-prefetched Split-K=4 Router GEMM (5+ waves/SIMD, 0 lgkmcnt(0) stalls!).
template <bool BF16>
Q8_DEV void router_gemm_sk4_pp_core(const RouterGemmKA& a) {
    constexpr uint32_t BT = 32u, BN = 16u, BK = 32u, SK = 4u;
    constexpr uint32_t OOB = 0x80000000u;
#ifdef M5N_GEMM_WIDE
    constexpr uint32_t RR = 36u;  // rows of whole 16-byte units; 8 lanes in different rows still use 32 different banks
    alignas(16) __shared__ float sm_x[BT * RR];
    alignas(16) __shared__ float sm_w[BN * RR];
#else
    constexpr uint32_t RR = 34u;
    __shared__ float sm_x[BT * 34u];   // 4,352 B
    __shared__ float sm_w[BN * 34u];   // 2,176 B -> total 6,528 B (9 WGs/CU = 18 waves/CU = 4.5+ waves/SIMD!)
#endif

    const uint32_t tid = threadIdx.x;
    const uint32_t m0 = blockIdx.x * BT;
    const uint32_t n0 = blockIdx.y * BN;
    const uint32_t sk = blockIdx.z;
    if (m0 >= a.M || n0 >= a.N) return;

    const uint32_t k_per = a.K / SK;
    const uint32_t k_begin = sk * k_per;
    const uint32_t k_tiles = k_per / BK;

    const __amdgpu_buffer_rsrc_t rw = mk_rsrc(a.w);
    const __amdgpu_buffer_rsrc_t rx = mk_rsrc(a.x);
    const __amdgpu_buffer_rsrc_t rp = mk_rsrc(a.part);

    const uint32_t x_lr = tid >> 2, x_lc = tid & 3u;
    const uint32_t x_row_base = ((m0 + x_lr) < a.M) ? ((m0 + x_lr) * a.K + k_begin + x_lc * 8u) * 4u : OOB;

    const uint32_t w_lr = tid >> 3, w_lc = tid & 7u;
    const uint32_t w_byte_base = ((n0 + w_lr) < a.N) ? (((n0 + w_lr) * a.K + k_begin + w_lc * 4u) * (BF16 ? 2u : 4u)) : OOB;

    const uint32_t tx = tid & 15u, ty = tid >> 4;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // Prologue: load tile 0.
    uint4 nx0 = rld128s<0>(rx, x_row_base, 0u);
    uint4 nx1 = rld128s<0>(rx, x_row_base + 16u, 0u);
    uint2 nwb{}; uint4 nwf{};
    if constexpr (BF16) nwb = rld64s<3>(rw, w_byte_base, 0u);
    else nwf = rld128s<3>(rw, w_byte_base, 0u);

    const uint32_t sx_off = x_lr * RR + x_lc * 8u;
    const uint32_t sw_off = w_lr * RR + w_lc * 4u;
    *reinterpret_cast<float2*>(sm_x + sx_off + 0u) = make_float2(__uint_as_float(nx0.x), __uint_as_float(nx0.y));
    *reinterpret_cast<float2*>(sm_x + sx_off + 2u) = make_float2(__uint_as_float(nx0.z), __uint_as_float(nx0.w));
    *reinterpret_cast<float2*>(sm_x + sx_off + 4u) = make_float2(__uint_as_float(nx1.x), __uint_as_float(nx1.y));
    *reinterpret_cast<float2*>(sm_x + sx_off + 6u) = make_float2(__uint_as_float(nx1.z), __uint_as_float(nx1.w));
    if constexpr (BF16) {
        *reinterpret_cast<float2*>(sm_w + sw_off + 0u) = make_float2(__uint_as_float(nwb.x << 16), __uint_as_float(nwb.x & 0xffff0000u));
        *reinterpret_cast<float2*>(sm_w + sw_off + 2u) = make_float2(__uint_as_float(nwb.y << 16), __uint_as_float(nwb.y & 0xffff0000u));
    } else {
        *reinterpret_cast<float2*>(sm_w + sw_off + 0u) = make_float2(__uint_as_float(nwf.x), __uint_as_float(nwf.y));
        *reinterpret_cast<float2*>(sm_w + sw_off + 2u) = make_float2(__uint_as_float(nwf.z), __uint_as_float(nwf.w));
    }
    __syncthreads();

#pragma unroll 1
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        const bool has_nxt = (kt + 1u) < k_tiles;
        if (has_nxt) {
            const uint32_t xsoff = (kt + 1u) * (BK * 4u);
            nx0 = rld128s<0>(rx, x_row_base, xsoff);
            nx1 = rld128s<0>(rx, x_row_base + 16u, xsoff);
            if constexpr (BF16) nwb = rld64s<3>(rw, w_byte_base, (kt + 1u) * (BK * 2u));
            else nwf = rld128s<3>(rw, w_byte_base, xsoff);
        }
        __builtin_amdgcn_sched_barrier(0);

        const uint32_t w_row = tx * RR;
        const uint32_t x_row = ty * RR;
#ifdef M5N_GEMM_WIDE
#pragma unroll 1
        for (uint32_t k4 = 0u; k4 < 32u; k4 += 4u) {
            const auto rd = [](const float* q) { return *static_cast<const float4*>(__builtin_assume_aligned(q, 16)); };
            const float *wp = sm_w + w_row + k4, *xp = sm_x + x_row + k4;
            const float4 wv = rd(wp), xv0 = rd(xp), xv1 = rd(xp + 8u * RR), xv2 = rd(xp + 16u * RR), xv3 = rd(xp + 24u * RR);
            // The order of the 8-byte version: columns 1, 0, 3, 2.
            const auto add = [&](const float4& x, float acc) {
                return fmaf(wv.z, x.z, fmaf(wv.w, x.w, fmaf(wv.x, x.x, fmaf(wv.y, x.y, acc))));
            };
            acc0 = add(xv0, acc0);
            acc1 = add(xv1, acc1);
            acc2 = add(xv2, acc2);
            acc3 = add(xv3, acc3);
            __builtin_amdgcn_sched_barrier(0);
        }
#else
#pragma unroll 1
        for (uint32_t k2 = 0u; k2 < 16u; ++k2) {
            const uint32_t ko = k2 * 2u;
            const float2 wv = *reinterpret_cast<const float2*>(sm_w + w_row + ko);
            const float2 xv0 = *reinterpret_cast<const float2*>(sm_x + x_row + 0u * RR + ko);
            const float2 xv1 = *reinterpret_cast<const float2*>(sm_x + x_row + 8u * RR + ko);
            const float2 xv2 = *reinterpret_cast<const float2*>(sm_x + x_row + 16u * RR + ko);
            const float2 xv3 = *reinterpret_cast<const float2*>(sm_x + x_row + 24u * RR + ko);
            acc0 = fmaf(wv.x, xv0.x, fmaf(wv.y, xv0.y, acc0));
            acc1 = fmaf(wv.x, xv1.x, fmaf(wv.y, xv1.y, acc1));
            acc2 = fmaf(wv.x, xv2.x, fmaf(wv.y, xv2.y, acc2));
            acc3 = fmaf(wv.x, xv3.x, fmaf(wv.y, xv3.y, acc3));
            __builtin_amdgcn_sched_barrier(0);
        }
#endif

        if (has_nxt) {
            __syncthreads();
            *reinterpret_cast<float2*>(sm_x + sx_off + 0u) = make_float2(__uint_as_float(nx0.x), __uint_as_float(nx0.y));
            *reinterpret_cast<float2*>(sm_x + sx_off + 2u) = make_float2(__uint_as_float(nx0.z), __uint_as_float(nx0.w));
            *reinterpret_cast<float2*>(sm_x + sx_off + 4u) = make_float2(__uint_as_float(nx1.x), __uint_as_float(nx1.y));
            *reinterpret_cast<float2*>(sm_x + sx_off + 6u) = make_float2(__uint_as_float(nx1.z), __uint_as_float(nx1.w));
            if constexpr (BF16) {
                *reinterpret_cast<float2*>(sm_w + sw_off + 0u) = make_float2(__uint_as_float(nwb.x << 16), __uint_as_float(nwb.x & 0xffff0000u));
                *reinterpret_cast<float2*>(sm_w + sw_off + 2u) = make_float2(__uint_as_float(nwb.y << 16), __uint_as_float(nwb.y & 0xffff0000u));
            } else {
                *reinterpret_cast<float2*>(sm_w + sw_off + 0u) = make_float2(__uint_as_float(nwf.x), __uint_as_float(nwf.y));
                *reinterpret_cast<float2*>(sm_w + sw_off + 2u) = make_float2(__uint_as_float(nwf.z), __uint_as_float(nwf.w));
            }
            __syncthreads();
        }
    }

    if (n0 + tx < a.N) {
        const uint32_t sk_base = sk * a.M * a.N;
        if (m0 + ty + 0u < a.M) rst32(rp, (sk_base + (m0 + ty + 0u) * a.N + n0 + tx) * 4u, __float_as_uint(acc0));
        if (m0 + ty + 8u < a.M) rst32(rp, (sk_base + (m0 + ty + 8u) * a.N + n0 + tx) * 4u, __float_as_uint(acc1));
        if (m0 + ty + 16u < a.M) rst32(rp, (sk_base + (m0 + ty + 16u) * a.N + n0 + tx) * 4u, __float_as_uint(acc2));
        if (m0 + ty + 24u < a.M) rst32(rp, (sk_base + (m0 + ty + 24u) * a.N + n0 + tx) * 4u, __float_as_uint(acc3));
    }
}

}  // namespace

#ifdef M5N_N32_ONLY
#ifdef M5N_GEMM_WIDE

extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_gemm_q8_wide(const GemmQ8KA a) { gemm_q8_32x32_128t_core<kEpiFp32, false, 3>(a); }
extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_gemm_q8_wide_sk(const GemmQ8KA a) { gemm_q8_32x32_128t_core<kEpiFp32, true, 3>(a); }
#else

extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_gemm_q8_32x32(const GemmQ8KA a) { gemm_q8_32x32_128t_core<kEpiFp32, false, 3>(a); }
extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_gemm_q8_32x32_crelu2_q8(const GemmQ8KA a) { gemm_q8_32x32_128t_core<kEpiCrelu2Q8, false, 3>(a); }
extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_gemm_q8_32x32_splitq8(const GemmQ8KA a) { gemm_q8_32x32_128t_core<kEpiSplitQ8, false, 3>(a); }
extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_gemm_q8_32x32_sk(const GemmQ8KA a) { gemm_q8_32x32_128t_core<kEpiFp32, true, 3>(a); }
#endif
#else
#ifdef M5N_GEMM_WIDE
extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_gemm_q8_wide(const GemmQ8KA a) { gemm_q8_32x32_128t_core<kEpiFp32, false, 3>(a); }

extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_gemm_q8_wide_sk(const GemmQ8KA a) { gemm_q8_32x32_128t_core<kEpiFp32, true, 3>(a); }

extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_router_gemm_wide(const RouterGemmKA a) { router_gemm_sk4_pp_core<true>(a); }
#else
// ---- Streaming W (aux=3, optimal for M <= 32, 128 threads = 2 waves/WG, 5 waves/SIMD <= 48 VGPR!) ----
extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_gemm_q8_32x32(const GemmQ8KA a) { gemm_q8_32x32_128t_core<kEpiFp32, false, 3>(a); }

extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_gemm_q8_32x32_crelu2_q8(const GemmQ8KA a) { gemm_q8_32x32_128t_core<kEpiCrelu2Q8, false, 3>(a); }

extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_gemm_q8_32x32_splitq8(const GemmQ8KA a) { gemm_q8_32x32_128t_core<kEpiSplitQ8, false, 3>(a); }

// ---- L2-cached W (aux=0) ----
extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_gemm_q8_32x32_l2(const GemmQ8KA a) { gemm_q8_32x32_128t_core<kEpiFp32, false, 0>(a); }

extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_gemm_q8_32x32_crelu2_q8_l2(const GemmQ8KA a) { gemm_q8_32x32_128t_core<kEpiCrelu2Q8, false, 0>(a); }

extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_gemm_q8_32x32_splitq8_l2(const GemmQ8KA a) { gemm_q8_32x32_128t_core<kEpiSplitQ8, false, 0>(a); }

// ---- Split-K 32x32 ----
extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_gemm_q8_32x32_sk(const GemmQ8KA a) { gemm_q8_32x32_128t_core<kEpiFp32, true, 3>(a); }

extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_gemm_q8_32x32_sk_l2(const GemmQ8KA a) { gemm_q8_32x32_128t_core<kEpiFp32, true, 0>(a); }

// ---- Split-K Reductions (0 LDS, 0 barriers, L2-resident!) ----
extern "C" __global__ __launch_bounds__(128, 6)
void vj_m5n_sk_reduce_fp32(const SkReduceKA a) { sk_reduce_core<kEpiFp32>(a); }

extern "C" __global__ __launch_bounds__(128, 6)
void vj_m5n_sk_reduce_crelu2_q8(const SkReduceKA a) { sk_reduce_core<kEpiCrelu2Q8>(a); }

extern "C" __global__ __launch_bounds__(128, 6)
void vj_m5n_sk_reduce_splitq8(const SkReduceKA a) { sk_reduce_core<kEpiSplitQ8>(a); }

// ---- VGPR-Prefetched Split-K=4 Router GEMM ----
extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_router_gemm_bf16_sk4(const RouterGemmKA a) { router_gemm_sk4_pp_core<true>(a); }

extern "C" __global__ __launch_bounds__(128, 5)
void vj_m5n_router_gemm_f32_sk4(const RouterGemmKA a) { router_gemm_sk4_pp_core<false>(a); }
#endif

#endif
}  // namespace vegajet::m5n
