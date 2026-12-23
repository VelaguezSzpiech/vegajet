// SPDX-License-Identifier: AGPL-3.0-only
// DS4.1 GSQ-RCO IQ1_M dense projection kernels (gfx906):
//   * vj_ds41_iq1m_dense_q5k     : Q5_K x Q8_32 DP4A GEMV (attn_q_b, attn_output_a grouped, attn_output_b,
//                                  ffn_down_shexp, engram_kv, output LM head; M=1..N via blockIdx.y)
//   * vj_ds41_iq1m_dense_q5k_gu  : Fused Q5_K Gate + Up + Clamped SwiGLU (shared expert, M=1..N)
//   * vj_ds41_iq1m_dense_q8_0    : Q8_0 x Q8_32 DP4A GEMV (attn_q_a, attn_kv, M=1..N)
//   * vj_ds41_iq1m_dense_bf16    : BF16 x FP32 GEMV (ffn_gate_inp router, indexer.*, compressor.*, M=1..N)
//
// All 4 kernels: <= 40 VGPRs (6 waves/SIMD = 24 waves/CU), 0 B spills, 0 flat loads (AS1 global ptrs),
// 0 v_mul_lo_u32 inside inner loops, 0 s_bfe_i64, bit-exact weight decode against ggml.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "ops/kernels/vj_ds41_iq1m_dense_abi.hpp"

using namespace vegajet::ds41_iq1m_dense_abi;

namespace {

template <typename T>
__device__ __forceinline__ T __attribute__((address_space(1)))* as_global(uint64_t p) {
    return reinterpret_cast<T __attribute__((address_space(1)))*>(p);
}

using GBytePtr = const uint8_t __attribute__((address_space(1)))*;

__device__ __forceinline__ float ld_f16(GBytePtr __restrict__ p) {
    const uint16_t h = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
}

__device__ __forceinline__ uint32_t ld_u32(GBytePtr __restrict__ p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float sum32(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ float clamped_swiglu(float g, float u, float c) {
    if (c > 0.0f) {
        g = fminf(c, g); // 1214: the gate is limited from above only
        u = fminf(c, fmaxf(-c, u));
    }
    const float sig = 1.0f / (1.0f + __expf(-g));
    return (g * sig) * u;
}

// Q5_K (176 B / 256 weights): [0..1] d, [2..3] dmin, [4..15] scales[12], [16..47] qh[32], [48..175] qs[128].
// Evaluates 8 weights for lane t = 4*ib + l (ib in 0..7 = sub-block, l in 0..3 = group of 8).
__device__ __forceinline__ float eval_q5k_blk8(GBytePtr __restrict__ blk,
                                               uint32_t ib, uint32_t l,
                                               uint32_t x_lo, uint32_t x_hi,
                                               float xs, int32_t s8, float acc) {
    const float d = ld_f16(blk);
    const float dmin = ld_f16(blk + 2u);
    uint32_t sc, m;
    if (ib < 4u) {
        sc = blk[4u + ib] & 63u;
        m = blk[8u + ib] & 63u;
    } else {
        const uint32_t b_hi = blk[8u + ib];
        sc = (b_hi & 0xFu) | ((blk[ib] >> 6) << 4);
        m = (b_hi >> 4) | ((blk[4u + ib] >> 6) << 4);
    }
    const uint32_t qs_off = 48u + ((ib >> 1) << 5) + (l << 3);
    const uint32_t qh_off = 16u + (l << 3);
    const uint32_t nsh = (ib & 1u) << 2;

    const uint32_t q_lo = ld_u32(blk + qs_off);
    const uint32_t h_lo = ld_u32(blk + qh_off);
    const uint32_t w_lo = ((q_lo >> nsh) & 0x0F0F0F0Fu) | (((h_lo >> ib) & 0x01010101u) << 4);
    int32_t dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(w_lo), static_cast<int32_t>(x_lo), 0, false);

    const uint32_t q_hi = ld_u32(blk + qs_off + 4u);
    const uint32_t h_hi = ld_u32(blk + qh_off + 4u);
    const uint32_t w_hi = ((q_hi >> nsh) & 0x0F0F0F0Fu) | (((h_hi >> ib) & 0x01010101u) << 4);
    dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(w_hi), static_cast<int32_t>(x_hi), dot, false);

    const float term = fmaf(d * static_cast<float>(sc), static_cast<float>(dot),
                            -(dmin * static_cast<float>(m) * static_cast<float>(s8)));
    return fmaf(xs, term, acc);
}

} // namespace

// =================================================================================================
// 1. Q5_K x Q8_32 DP4A GEMV (supports ungrouped & grouped attn_output_a, M=1..N, add_to_out).
// =================================================================================================
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_iq1m_dense_q5k(DenseQuantArgs a) {
    if (a.abi != kDenseAbiMagic) return;
    const uint32_t ng = a.n_groups ? a.n_groups : 1u;
    const uint32_t y_id = blockIdx.y;
    const uint32_t tok = y_id / ng;
    const uint32_t grp = y_id - tok * ng;
    if (tok >= a.m_tokens) return;

    const uint32_t row_base = blockIdx.x << 3;
    if (row_base >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t half_w = lane >> 5;
    const uint32_t row_w0 = row_base + (wave_id << 1);
    const uint32_t row = row_w0 + half_w;
    if (row >= a.rows) return;

    const uint32_t t = lane & 31u;
    const uint32_t ib = t >> 2;
    const uint32_t l = t & 3u;

    const uint32_t nblk = a.cols >> 8;
    const uint32_t row_bytes = nblk * 176u;
    const uint64_t grp_w_off = static_cast<uint64_t>(grp) * a.rows * row_bytes;
    const uint64_t wave_off = grp_w_off + static_cast<uint64_t>(row_w0) * row_bytes;
    GBytePtr __restrict__ wp_base = as_global<const uint8_t>(a.w_ptr + wave_off);

    const uint64_t xq_tok_off = static_cast<uint64_t>(tok) * a.x_q_stride + static_cast<uint64_t>(grp) * a.cols;
    const uint64_t xs_tok_off = static_cast<uint64_t>(tok) * a.x_s_stride + static_cast<uint64_t>(grp) * (a.cols >> 5);
    const uint64_t s8_tok_off = static_cast<uint64_t>(tok) * a.x_sum8_stride + static_cast<uint64_t>(grp) * (a.cols >> 3);

    const auto* __restrict__ xq_ptr = as_global<const uint32_t>(a.x_q + xq_tok_off);
    const auto* __restrict__ xs_ptr = as_global<const float>(a.x_s) + xs_tok_off;
    const auto* __restrict__ s8_ptr = as_global<const int16_t>(a.x_sum8) + s8_tok_off;

    float acc = 0.0f;
    uint32_t blk_off = half_w ? row_bytes : 0u;

    #pragma nounroll
    for (uint32_t b = 0u; b < nblk; ++b) {
        const uint32_t x_off = (b << 6) | (t << 1);
        const uint32_t x_lo = xq_ptr[x_off];
        const uint32_t x_hi = xq_ptr[x_off + 1u];
        const float xs = xs_ptr[(b << 3) | ib];
        const int32_t s8 = static_cast<int32_t>(s8_ptr[(b << 5) | t]);
        acc = eval_q5k_blk8(wp_base + blk_off, ib, l, x_lo, x_hi, xs, s8, acc);
        blk_off += 176u;
    }

    acc = sum32(acc);
    if (t == 0u) {
        auto* __restrict__ out = as_global<float>(a.y_out) +
                                 static_cast<uint64_t>(tok) * a.y_stride +
                                 static_cast<uint64_t>(grp) * a.rows;
        out[row] = a.add_to_out ? (out[row] + acc) : acc;
    }
}

// =================================================================================================
// 2. Fused Q5_K Shared-Expert Gate + Up + Clamped SwiGLU (M=1..N).
// =================================================================================================
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_iq1m_dense_q5k_gu(DenseQ5kGuArgs a) {
    if (a.abi != kDenseAbiMagic) return;
    const uint32_t tok = blockIdx.y;
    if (tok >= a.m_tokens) return;

    const uint32_t row_base = blockIdx.x << 3;
    if (row_base >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t half_w = lane >> 5;
    const uint32_t row_w0 = row_base + (wave_id << 1);
    const uint32_t row = row_w0 + half_w;
    if (row >= a.rows) return;

    const uint32_t t = lane & 31u;
    const uint32_t ib = t >> 2;
    const uint32_t l = t & 3u;

    const uint32_t nblk = a.cols >> 8;
    const uint32_t row_bytes = nblk * 176u;
    const uint64_t wave_off = static_cast<uint64_t>(row_w0) * row_bytes;
    GBytePtr __restrict__ gp_base = as_global<const uint8_t>(a.gate_ptr + wave_off);
    GBytePtr __restrict__ up_base = as_global<const uint8_t>(a.up_ptr + wave_off);

    const auto* __restrict__ xq_ptr = as_global<const uint32_t>(a.x_q + static_cast<uint64_t>(tok) * a.x_q_stride);
    const auto* __restrict__ xs_ptr = as_global<const float>(a.x_s) + static_cast<uint64_t>(tok) * a.x_s_stride;
    const auto* __restrict__ s8_ptr = as_global<const int16_t>(a.x_sum8) + static_cast<uint64_t>(tok) * a.x_sum8_stride;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    uint32_t blk_off = half_w ? row_bytes : 0u;

    #pragma nounroll
    for (uint32_t b = 0u; b < nblk; ++b) {
        const uint32_t x_off = (b << 6) | (t << 1);
        const uint32_t x_lo = xq_ptr[x_off];
        const uint32_t x_hi = xq_ptr[x_off + 1u];
        const float xs = xs_ptr[(b << 3) | ib];
        const int32_t s8 = static_cast<int32_t>(s8_ptr[(b << 5) | t]);
        acc_g = eval_q5k_blk8(gp_base + blk_off, ib, l, x_lo, x_hi, xs, s8, acc_g);
        __builtin_amdgcn_sched_barrier(0);
        acc_u = eval_q5k_blk8(up_base + blk_off, ib, l, x_lo, x_hi, xs, s8, acc_u);
        blk_off += 176u;
    }

    acc_g = sum32(acc_g);
    acc_u = sum32(acc_u);
    if (t == 0u) {
        auto* __restrict__ out = as_global<float>(a.y_out) + static_cast<uint64_t>(tok) * a.y_stride;
        out[row] = clamped_swiglu(acc_g, acc_u, a.clamp);
    }
}

// =================================================================================================
// 3. Q8_0 x Q8_32 DP4A GEMV (attn_q_a, attn_kv, M=1..N; 34 B per 32 weights -> 272 B per 256).
// =================================================================================================
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_iq1m_dense_q8_0(DenseQuantArgs a) {
    if (a.abi != kDenseAbiMagic) return;
    const uint32_t tok = blockIdx.y;
    if (tok >= a.m_tokens) return;

    const uint32_t row_base = blockIdx.x << 3;
    if (row_base >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t half_w = lane >> 5;
    const uint32_t row_w0 = row_base + (wave_id << 1);
    const uint32_t row = row_w0 + half_w;
    if (row >= a.rows) return;

    const uint32_t t = lane & 31u;
    const uint32_t ib = t >> 2;
    const uint32_t l = t & 3u;

    const uint32_t nblk256 = a.cols >> 8;
    const uint32_t row_bytes = nblk256 * 272u; // 8 * 34 B per 256 weights
    const uint64_t wave_off = static_cast<uint64_t>(row_w0) * row_bytes;
    GBytePtr __restrict__ wp_base = as_global<const uint8_t>(a.w_ptr + wave_off);

    const auto* __restrict__ xq_ptr = as_global<const uint32_t>(a.x_q + static_cast<uint64_t>(tok) * a.x_q_stride);
    const auto* __restrict__ xs_ptr = as_global<const float>(a.x_s) + static_cast<uint64_t>(tok) * a.x_s_stride;

    float acc = 0.0f;
    // ib * 34 = (ib << 5) + (ib << 1) (no mul!)
    const uint32_t lane_sub_off = (ib << 5) + (ib << 1);
    uint32_t blk_off = (half_w ? row_bytes : 0u) + lane_sub_off;

    #pragma nounroll
    for (uint32_t b = 0u; b < nblk256; ++b) {
        GBytePtr b32 = wp_base + blk_off;
        const float d = ld_f16(b32);
        const uint32_t w_lo = ld_u32(b32 + 2u + (l << 3));
        const uint32_t w_hi = ld_u32(b32 + 6u + (l << 3));
        const uint32_t x_off = (b << 6) | (t << 1);
        const uint32_t x_lo = xq_ptr[x_off];
        const uint32_t x_hi = xq_ptr[x_off + 1u];
        int32_t dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(w_lo), static_cast<int32_t>(x_lo), 0, false);
        dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(w_hi), static_cast<int32_t>(x_hi), dot, false);
        acc = fmaf(d * xs_ptr[(b << 3) | ib], static_cast<float>(dot), acc);
        blk_off += 272u;
    }

    acc = sum32(acc);
    if (t == 0u) {
        auto* __restrict__ out = as_global<float>(a.y_out) + static_cast<uint64_t>(tok) * a.y_stride;
        out[row] = a.add_to_out ? (out[row] + acc) : acc;
    }
}

// =================================================================================================
// 4. BF16 x FP32 GEMV (ffn_gate_inp router, indexer.*, compressor.*, M=1..N).
// =================================================================================================
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_iq1m_dense_bf16(DenseBf16Args a) {
    if (a.abi != kDenseAbiMagic) return;
    const uint32_t tok = blockIdx.y;
    if (tok >= a.m_tokens) return;

    // pad0=64 opts the 384-row router into four rows per group.
    const bool wide=a.pad0==64 && a.rows==384 && a.cols==5120 && a.m_tokens==1;
    const unsigned span=wide?64:32;
    const uint32_t row_base = blockIdx.x << (wide?2:3);
    if (row_base >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t half_w = wide ? 0 : lane >> 5;
    const uint32_t row_w0 = row_base + (wide ? wave_id : wave_id << 1);
    const uint32_t row = row_w0 + half_w;
    if (row >= a.rows) return;

    const uint32_t t = lane & (span-1);
    const uint32_t row_u32 = a.cols >> 1; // 2 BF16 per u32
    const uint64_t wave_off = static_cast<uint64_t>(row_w0) * row_u32;
    const auto* __restrict__ wp = as_global<const uint32_t>(a.w_ptr) + wave_off + (half_w ? row_u32 : 0u);
    const auto* __restrict__ xp = as_global<const float>(a.x_f32) + static_cast<uint64_t>(tok) * a.x_stride;

    float acc = 0.0f;
    // The router and compressor have 80 pairs/lane. Keep all eight
    // stripes independent until the first FMA, then consume in lane order.
    uint32_t k = t;
    for (; k + 7u*span < row_u32; k += 8u*span) {
        uint32_t w[8];
        float x[16];
        #pragma unroll
        for (unsigned j=0;j<8;++j) {
            const unsigned p=k+span*j;
            w[j]=wp[p];
            x[2*j]=xp[2*p]; x[2*j+1]=xp[2*p+1];
        }
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (unsigned j=0;j<8;++j) {
            acc=fmaf(__builtin_bit_cast(float,w[j]<<16),x[2*j],acc);
            acc=fmaf(__builtin_bit_cast(float,w[j]&0xffff0000u),x[2*j+1],acc);
        }
    }
    for (; k < row_u32; k += span) {
        const uint32_t w2 = wp[k];
        const float w0 = __builtin_bit_cast(float, (w2 & 0xFFFFu) << 16);
        const float w1 = __builtin_bit_cast(float, w2 & 0xFFFF0000u);
        const uint32_t xk = k << 1;
        acc = fmaf(w0, xp[xk], acc);
        acc = fmaf(w1, xp[xk + 1u], acc);
    }

    acc = sum32(acc);
    if (wide) acc+=__shfl_xor(acc,32);
    if (t == 0u) {
        auto* __restrict__ out = as_global<float>(a.y_out) + static_cast<uint64_t>(tok) * a.y_stride;
        out[row] = a.add_to_out ? (out[row] + acc) : acc;
    }
}
