// SPDX-License-Identifier: AGPL-3.0-only
// DS4.1 GSQ-RCO IQ1_M exact FP32-activation reference dense projection kernels (gfx906):
//   * vj_ds41_iq1m_dense_q5k_f32    : Q5_K x FP32 GEMV (grouped or ungrouped, M=1..N)
//   * vj_ds41_iq1m_dense_q5k_gu_f32 : Fused Q5_K x FP32 Gate + Up + Clamped SwiGLU (shared expert)
//   * vj_ds41_iq1m_dense_q8_0_f32   : Q8_0 x FP32 GEMV (M=1..N)
//
// Per COMMON.md UPDATE 13 Item B: zero activation quantization error (relL2 < 1e-6 vs FP32 ggml),
// <= 40 VGPRs, zero LDS (at least 6 waves/SIMD), 0 spills, 0 flat loads, 0 v_mul_lo_u32, 0 s_bfe_i64.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "ops/kernels/vj_ds41_iq1m_dense_abi.hpp"
#include "ops/kernels/vj_ds41_iq1m_q5_header.hpp"
#ifndef VJ_DENSE_HOST_CHECK
#include "vj_ds41_lane_dpp.hiph"
#endif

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

// As in the IQ M1 kernel, select and sign-extend the byte inside CVT.
template<unsigned J>
__device__ __forceinline__ float q8_byte(uint32_t w) {
#ifdef VJ_DENSE_HOST_CHECK
    return float(int8_t(w >> (8*J)));
#else
    float y;
    if constexpr (J==0) asm("v_cvt_f32_i32_sdwa %0, sext(%1) src0_sel:BYTE_0" : "=v"(y) : "v"(w));
    if constexpr (J==1) asm("v_cvt_f32_i32_sdwa %0, sext(%1) src0_sel:BYTE_1" : "=v"(y) : "v"(w));
    if constexpr (J==2) asm("v_cvt_f32_i32_sdwa %0, sext(%1) src0_sel:BYTE_2" : "=v"(y) : "v"(w));
    if constexpr (J==3) asm("v_cvt_f32_i32_sdwa %0, sext(%1) src0_sel:BYTE_3" : "=v"(y) : "v"(w));
    return y;
#endif
}

struct X8 { float v[8]; };
__device__ __forceinline__ X8 load_x(const float __attribute__((address_space(1)))* xp,
                                     uint32_t b, uint32_t t) {
    X8 x;
    __builtin_memcpy(&x, xp + b * 256u + t * 8u, sizeof(x));
    return x;
}

#ifdef VJ_DENSE_HOST_CHECK
// Original 32-lane path retained only as an independent CPU parity oracle.
__device__ __forceinline__ float eval_q5k_blk8_f32(GBytePtr __restrict__ base, uint32_t off,
                                                   const X8& x,
                                                   uint32_t ib, uint32_t l,
                                                   float acc) {
    // Like vj_ling_kq_moe, issue the entire header before choosing low/high
    // fields. memcpy avoids aliasing the packed model through a vector type.
    Q5Header h;
    __builtin_memcpy(&h, base + off, sizeof(h));
    // Offsets span just the wave's two rows, not the tensor. Keep the
    // uniform 64-bit address in SGPRs for all three loads.
    const uint32_t qs_off = off + 48u + ((ib >> 1) << 5) + (l << 3);
    const uint32_t qh_off = off + 16u + (l << 3);
    const uint32_t nsh = (ib & 1u) << 2;

    const uint32_t h_lo = ld_u32(base + qh_off);
    const uint32_t h_hi = ld_u32(base + qh_off + 4u);
    __builtin_amdgcn_sched_barrier(0);
    const uint32_t q_lo = ld_u32(base + qs_off);
    const uint32_t q_hi = ld_u32(base + qs_off + 4u);
#ifdef __HIP_DEVICE_COMPILE__
    // Schedule all five independent reads together. No hardware wait:
    // LLVM retains the load dependencies and emits its own waitcnts.
    __builtin_amdgcn_sched_barrier(0);
#endif
    // Consume the youngest load first; both high-bit words are ready
    // when LLVM releases the low nibbles.
    const uint32_t lo = (q_lo >> nsh) & 0x0F0F0F0Fu;
    const uint32_t hi = (q_hi >> nsh) & 0x0F0F0F0Fu;
    __builtin_amdgcn_sched_barrier(0);
    const auto f = q5_factors(h, ib);
    const uint32_t w_lo = lo | (((h_lo >> ib) & 0x01010101u) << 4);
    const uint32_t w_hi = hi | (((h_hi >> ib) & 0x01010101u) << 4);

    float dot = 0.0f;
    float sx = 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float xj = x.v[j];
        dot = fmaf(static_cast<float>((w_lo >> (j << 3)) & 0x1Fu), xj, dot);
        sx += xj;
    }
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float xj = x.v[4u + j];
        dot = fmaf(static_cast<float>((w_hi >> (j << 3)) & 0x1Fu), xj, dot);
        sx += xj;
    }
    const float term = fmaf(f.scale, dot, -(f.minimum * sx));
    return acc + term;
}

#endif

// A lane keeps the two original xor-4 partners separate until their
// turn in the reduction. Both read the very same qs and qh words.
__device__ __forceinline__ Q5Header pack_pair(Q5Header h, uint32_t ib) {
    // Two fields stay in byte positions 0 and 1 until CVT. In the
    // upper four groups bits 6:7 become bits 4:5 of each byte.
    const unsigned shift = (ib & 2) * 8;
    const unsigned start = shift + ((ib & 4) >> 1);
    const unsigned ext = ib < 4 ? 0u : 0x0f0fu;
    const unsigned base = 0x3f3fu ^ ext;
    const unsigned e = h.extra >> shift;
    const unsigned sc = ((h.scales >> start) & base) | (e & ext);
    const unsigned mn = ((h.mins >> start) & base) | ((e >> 4) & ext);
    return {h.halves,sc,mn,0};
}

template<unsigned Nibble>
__device__ __forceinline__ Q5Factors paired_factors(Q5Header h) {
    Q5Factors f;
    f.scale = float(__builtin_bit_cast(_Float16, uint16_t(h.halves))) * uint8_t(h.scales >> (8*Nibble));
    f.minimum = float(__builtin_bit_cast(_Float16, uint16_t(h.halves >> 16))) * uint8_t(h.mins >> (8*Nibble));
    return f;
}

// Each active row has complete 16-lane segments. Pair transfers
// additionally require both segments of the 32-lane row to be live.
template<unsigned D>
__device__ __forceinline__ float q5_peer(float x) {
#ifdef VJ_DENSE_HOST_CHECK
    return __shfl_xor(x,D);
#else
    return vjlane::xr<D>(x);
#endif
}

template<unsigned Nibble, bool Pair = false>
__device__ __forceinline__ float nibble_dot(Q5Header h, uint32_t ib, const X8& x,
        uint32_t q0, uint32_t q1, uint32_t h0, uint32_t h1, float acc) {
    const auto f = paired_factors<Nibble>(h);
    const auto codes = [=](uint32_t q, uint32_t hi) {
        return ((q >> (4 * Nibble)) & 0x0f0f0f0fu) |
               (((hi >> (ib + Nibble)) & 0x01010101u) << 4);
    };
    const uint32_t lo = codes(q0,h0), hi = codes(q1,h1);
    float dot = 0.f, sx = 0.f;
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        const uint32_t v = j < 4 ? lo : hi;
        dot = fmaf(float((v >> (8*(j&3))) & 255u), x.v[j], dot);
        sx += x.v[j];
    }
    const float term = fmaf(f.scale, dot, -(f.minimum * sx));
    if constexpr (Pair) return (acc + term) + q5_peer<16>(term);
    return acc + term;
}

__device__ __forceinline__ Q5Header load_header(GBytePtr p) {
    Q5Header h;
    __builtin_memcpy(&h, p, sizeof(h));
    return h;
}

template<bool Relay = false, bool Full = false>
__device__ __forceinline__ float nibble_row(GBytePtr wp_base, uint32_t off,
        const float __attribute__((address_space(1)))* xp, uint32_t nblk, uint32_t t) {
    constexpr unsigned stride = Full ? 2 : 1;
    const uint32_t ib = (t >> 2) << 1;
    const uint32_t l = t & 3u;
    float even = 0.f, odd = 0.f;
    struct Tuple { Q5Header header; unsigned h0,h1,q0,q1; };
    const auto fetch = [&](unsigned pos) {
        const auto high = wp_base + (pos + 16 + l*8);
        const auto low = wp_base + (pos + 48 + t*8);
        return Tuple{load_header(wp_base + pos), ld_u32(high), ld_u32(high + 4),
                     ld_u32(low), ld_u32(low + 4)};
    };
    Tuple next;
    const auto step = [&](uint32_t b, bool more) {
        auto [h,h0,h1,q0,q1] = next;
        const X8 x0 = load_x(xp, b, ib*4 + l);
        __builtin_amdgcn_sched_barrier(0);
        h = pack_pair(h, ib);
        __builtin_amdgcn_sched_barrier(0);
        even = nibble_dot<0,Full>(h, ib, x0, q0, q1, h0, h1, even);
        __builtin_amdgcn_sched_barrier(0);
        const X8 x1 = load_x(xp, b, ib*4 + l + 4);
        __builtin_amdgcn_sched_barrier(0);
        // Reuse the dead X0 registers. X1 precedes the next tuple in
        // the VM queue, so the odd dot need not wait for that tuple.
        off += Full ? 352 : 176;
        if (more) next = fetch(off);
        __builtin_amdgcn_sched_barrier(0);
        odd = nibble_dot<1,Full>(h, ib, x1, q0, q1, h0, h1, odd);
    };
    #pragma nounroll
    for (uint32_t b=0; b<nblk; b+=stride*(Relay ? 2 : 1)) {
        next=fetch(off);
        step(b,Relay);
        if constexpr (Relay) step(b+stride,false);
    }
    even += q5_peer<8>(even); odd += q5_peer<8>(odd);
    even += q5_peer<4>(even); odd += q5_peer<4>(odd);
    float acc = even + odd;
    acc += q5_peer<2>(acc);
    acc += q5_peer<1>(acc);
    return acc;
}
} // namespace

// =================================================================================================
// 1. Q5_K x FP32 GEMV (grouped or ungrouped, M=1..N, add_to_out).
// =================================================================================================
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_iq1m_dense_q5k_f32(DenseF32Args a) {
    if (a.abi != kDenseAbiMagic) return;
    const uint32_t ng = a.n_groups ? a.n_groups : 1u;
    const uint32_t y_id = blockIdx.y;
    const uint32_t tok = y_id / ng;
    const uint32_t grp = y_id - tok * ng;
    if (tok >= a.m_tokens) return;

    const bool paired=a.cols==2048 || a.cols==3072 || a.cols==4096;
    const uint32_t row_base = blockIdx.x << (paired ? 3 : 4);
    if (row_base >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t row_w0 = row_base + (wave_id << (paired ? 1 : 2));
    const uint32_t row = row_w0 + (lane >> (paired ? 5 : 4));
    if (row >= a.rows) return;
    const uint32_t t = lane & 15u;

    const uint32_t nblk = a.cols >> 8;
    const uint32_t row_bytes = nblk * 176u;
    const uint64_t grp_w_off = static_cast<uint64_t>(grp) * a.rows * row_bytes;
    const uint64_t wave_off = grp_w_off + static_cast<uint64_t>(row_w0) * row_bytes;
    GBytePtr __restrict__ wp_base = as_global<const uint8_t>(a.w_ptr + wave_off);

    const auto* __restrict__ xp = as_global<const float>(a.x_f32) +
                                  static_cast<uint64_t>(tok) * a.x_stride +
                                  static_cast<uint64_t>(grp) * a.cols;

    const uint32_t off = (lane & 16u ? row_bytes : 0u) + (lane & 32u ? 2*row_bytes : 0u);
    // A half wave holds two consecutive blocks of one row. The first
    // segment accumulates both terms in order, then owns output. Relay
    // adds a second pair, so the selected widths have four-block tiles.
    const unsigned pair_off=(lane&32 ? row_bytes : 0)+(lane&16 ? 176 : 0);
    const float acc = paired ? nibble_row<true,true>(wp_base,pair_off,xp+(lane&16 ? 256 : 0),nblk,t)
                             : nibble_row(wp_base,off,xp,nblk,t);
    if (!(lane & (paired ? 31u : 15u))) {
        auto* __restrict__ out = as_global<float>(a.y_out) +
                                 static_cast<uint64_t>(tok) * a.y_stride +
                                 static_cast<uint64_t>(grp) * a.rows;
        out[row] = a.add_to_out ? (out[row] + acc) : acc;
    }
}

// =================================================================================================
// 2. Fused Q5_K x FP32 Shared-Expert Gate + Up + Clamped SwiGLU (M=1..N).
// =================================================================================================
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_iq1m_dense_q5k_gu_f32(DenseQ5kGuF32Args a) {
    if (a.abi != kDenseAbiMagic) return;
    const uint32_t tok = blockIdx.y;
    if (tok >= a.m_tokens) return;

    // pad0=4 denotes the opt-in four-row grid. Each 32-lane half
    // owns a projection; its high segment takes the next K block.
    if (a.pad0==4 && a.cols==5120) {
        constexpr unsigned blocks=5120/256;
        const unsigned row=blockIdx.x*4+__builtin_amdgcn_readfirstlane(threadIdx.x>>6);
        if (row>=a.rows) return;
        const unsigned lane=threadIdx.x&63, partner=(lane>>4)&1;
        const auto w=as_global<const uint8_t>((lane<32 ? a.gate_ptr : a.up_ptr) +
                                              uint64_t(row)*blocks*176);
        const auto x=as_global<const float>(a.x_f32)+uint64_t(tok)*a.x_stride;
        const float g=nibble_row<false,true>(w,partner*176,x+partner*256,blocks,lane&15);
        const float u=__shfl_xor(g,32);
        if (!lane) as_global<float>(a.y_out)[uint64_t(tok)*a.y_stride+row]=clamped_swiglu(g,u,a.clamp);
        return;
    }

    const uint32_t row_base = blockIdx.x << 3;
    if (row_base >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t half_w = lane >> 5;
    const uint32_t row_w0 = row_base + (wave_id << 1);
    const uint32_t row = row_w0 + half_w;
    if (row >= a.rows) return;
    const uint32_t nblk = a.cols >> 8;
    const uint32_t row_bytes = nblk * 176u;
    const uint64_t wave_off = static_cast<uint64_t>(row_w0) * row_bytes;
    // Gate and up share a half wave. Even at an odd row tail both
    // sixteen-lane segments take the same branch.
    const auto w = as_global<const uint8_t>(((lane & 16) ? a.up_ptr : a.gate_ptr) +
                                           wave_off + (half_w ? row_bytes : 0u));
    const auto* xp = as_global<const float>(a.x_f32) + static_cast<uint64_t>(tok) * a.x_stride;
    const float gate = nibble_row(w, 0, xp, nblk, lane & 15u);
    const float up = __shfl_xor(gate, 16);
    if (!(lane & 31u)) {
        auto* out = as_global<float>(a.y_out) + static_cast<uint64_t>(tok) * a.y_stride;
        out[row] = clamped_swiglu(gate, up, a.clamp);
    }
}

// =================================================================================================
// 3. Q8_0 x FP32 GEMV (attn_q_a, attn_kv, M=1..N; 34 B per 32 weights -> 272 B per 256).
// =================================================================================================
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_iq1m_dense_q8_0_f32(DenseF32Args a) {
    if (a.abi != kDenseAbiMagic) return;
    const uint32_t tok = blockIdx.y;
    if (tok >= a.m_tokens) return;

    const bool full = a.n_groups==0x80000001u && a.cols==5120;
    const uint32_t row_base = blockIdx.x << (full ? 2 : 3);
    if (row_base >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t half_w = lane >> 5;
    const uint32_t row_w0 = row_base + (wave_id << (full ? 0 : 1));
    const uint32_t row = row_w0 + (full ? 0 : half_w);
    const bool active = (row < a.rows);

    const uint32_t t = lane & 31u;
    const uint32_t ib = t >> 2;
    const uint32_t l = t & 3u;

    const uint32_t nblk256 = a.cols >> 8;
    const uint32_t row_bytes = nblk256 * 272u;
    const uint64_t wave_off = static_cast<uint64_t>(row_w0) * row_bytes;
    GBytePtr __restrict__ wp_base = as_global<const uint8_t>(a.w_ptr + wave_off);
    const auto* __restrict__ xp = as_global<const float>(a.x_f32) + static_cast<uint64_t>(tok) * a.x_stride;

    float acc = 0.0f;
    const uint32_t lane_sub_off = (ib << 5) + (ib << 1); // ib * 34 (no mul)
    uint32_t blk_off = (half_w ? row_bytes : 0u) + lane_sub_off;

    struct Lane { X8 x; float d; uint32_t lo, hi; };
    const auto load = [&](uint32_t b, uint32_t off) {
        const auto p = wp_base + off;
        return Lane{load_x(xp, b, t), ld_f16(p), ld_u32(p + 2u + (l << 3)),
                    ld_u32(p + 6u + (l << 3))};
    };
    const auto dot8 = [&](const Lane& v) {
        float dot = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < 8; j += 4) {
            const uint32_t w = j ? v.hi : v.lo;
            dot = fmaf(q8_byte<0>(w), v.x.v[j], dot);
            dot = fmaf(q8_byte<1>(w), v.x.v[j+1], dot);
            dot = fmaf(q8_byte<2>(w), v.x.v[j+2], dot);
            dot = fmaf(q8_byte<3>(w), v.x.v[j+3], dot);
        }
        return dot;
    };
    const auto consume = [&](const Lane& v) { acc=fmaf(v.d,dot8(v),acc); };
    if (full) {
        if (!active) return;
        // Each low half owns the accumulator. Bring back both operands
        // of the second FMA, not a separately rounded product.
        const auto pair = [&](const Lane& v) {
            float dot=dot8(v);
            float other=__shfl_xor(dot,32), scale=__shfl_xor(v.d,32);
            acc=fmaf(scale,other,fmaf(v.d,dot,acc));
        };
        #pragma nounroll
        for (unsigned first=0;first<20;first+=4) {
            const unsigned b=first+half_w;
            const unsigned off=lane_sub_off+272*b;
            const auto v0=load(b,off), v1=load(b+2,off+544);
            __builtin_amdgcn_sched_barrier(0);
            pair(v0);
            pair(v1);
        }
    } else if (active && nblk256==20) {
        // Four cold weight reads in flight, with two X8 register slots.
        // Leave the last two scales in half bits until their inputs arrive.
        struct Weight { uint16_t scale; uint32_t lo, hi; };
        const auto fetch = [&](unsigned off) {
            const auto p=wp_base+off;
            const auto q=p+2+(l<<3);
            return Weight{uint16_t(p[0] | (uint16_t(p[1])<<8)),ld_u32(q),ld_u32(q+4)};
        };
        const auto activate = [&](unsigned b, Weight w) {
            return Lane{load_x(xp,b,t),float(__builtin_bit_cast(_Float16,w.scale)),w.lo,w.hi};
        };
        #pragma nounroll
        for (unsigned b=0;b<20;b+=4,blk_off+=4*272u) {
            const auto first=load(b,blk_off), second=load(b+1,blk_off+272);
            const auto w2=fetch(blk_off+544), w3=fetch(blk_off+816);
            __builtin_amdgcn_sched_barrier(0);
            consume(first);
            __builtin_amdgcn_sched_barrier(0);
            const auto third=activate(b+2,w2);
            __builtin_amdgcn_sched_barrier(0);
            consume(second);
            __builtin_amdgcn_sched_barrier(0);
            const auto fourth=activate(b+3,w3);
            __builtin_amdgcn_sched_barrier(0);
            consume(third);
            consume(fourth);
        }
    } else if (active) {
        uint32_t b = 0;
        #pragma nounroll
        for (; b + 2 < nblk256; b += 3) {
            const Lane first = load(b, blk_off);
            const Lane second = load(b + 1, blk_off + 272u);
            const auto p = wp_base + blk_off + 544u;
            const float d = ld_f16(p);
            const uint32_t lo = ld_u32(p + 2u + (l << 3));
            const uint32_t hi = ld_u32(p + 6u + (l << 3));
            __builtin_amdgcn_sched_barrier(0);
            consume(first);
            __builtin_amdgcn_sched_barrier(0);
            const Lane third{load_x(xp, b + 2, t), d, lo, hi};
            __builtin_amdgcn_sched_barrier(0);
            consume(second);
            consume(third);
            blk_off += 816u;
        }
        #pragma nounroll
        for (; b < nblk256; ++b, blk_off += 272u) consume(load(b, blk_off));
    }

    if (active) {
        acc = sum32(acc);
        if (t == 0u && (!full || !half_w)) {
            auto* __restrict__ out = as_global<float>(a.y_out) + static_cast<uint64_t>(tok) * a.y_stride;
            out[row] = a.add_to_out ? (out[row] + acc) : acc;
        }
    }
}
