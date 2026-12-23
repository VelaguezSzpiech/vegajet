// SPDX-License-Identifier: AGPL-3.0-only
// vj_ds41_rms_quant_pair_fast -- opt-in (VJ_DS41_RMS_PAIR_FAST=1) vectorised 2-WG RMSNorm + quant pair.
//
// Same 128 B RmsQuantPairArgs ABI and exact bit-level arithmetic as vj_ds41_rms_quant_pair
// (ops/kernels/vj_ds41_rms_quant.hip):
//   * blockIdx.x == 0 runs q (1280 cols, mode 0 Sub4 int4 or mode 1 Q8 with separate fp32 scales),
//   * blockIdx.x == 1 runs kv (512 cols, mode 2 fp32 out only).
// The kernel uses 512 threads per work-group (8 waves = 64 eight-lane quant groups):
//   * only wave 0 (64 lanes) runs the legacy wave64 RMS sum (4x unrolled loads, identical per-lane fmaf order and
//     identical 32/16/8/4/2/1 xor butterfly), then broadcasts inv through 4 B LDS;
//   * every 8-lane group owns one 32-element quant block with float4 x / w loads and float4 fp32 stores,
//     exact block max, exact code rounding and exact Sub4 nibble / Q8 byte layout;
//   * <= 40 VGPR, 0 spills, 0 LDS-direct dwords, no inline asm, no __umul24.
#pragma once
#include <stdint.h>
#include <stddef.h>

#include "ops/kernels/vj_ds41_spec_abi.hpp"

#if defined(VJ_DS41_RMS_QUANT_FAST_CPU_EMU)
#include <math.h>
#define VJ_RQF_DEV inline
#else
#include <hip/hip_runtime.h>
#define VJ_RQF_DEV __device__ __forceinline__
#endif

namespace vjrmqfast {

constexpr uint32_t kThreads = 512u;
constexpr uint32_t kGroups = kThreads / 8u;  // 64 eight-lane quant groups

#if defined(VJ_DS41_RMS_QUANT_FAST_CPU_EMU)

inline int32_t rne_i32(float v) { return static_cast<int32_t>(nearbyintf(v)); }

inline void row_cpu(const vjds41spec::RmsQuantArgs& a) {
    const uint32_t cols = a.cols, mode = a.mode;
    if (cols == 0u || (cols & 31u) != 0u || mode > 2u) return;
    const float* x = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.x));
    const float* w = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.w));
    float* out = reinterpret_cast<float*>(static_cast<uintptr_t>(a.out));
    int8_t* q = reinterpret_cast<int8_t*>(static_cast<uintptr_t>(a.q));
    float* sc = reinterpret_cast<float*>(static_cast<uintptr_t>(a.sc));
    float lanes[64];
    for (uint32_t l = 0; l < 64u; ++l) {
        float ss = 0.0f;
        uint32_t c = l;
        for (; c + 192u < cols; c += 256u) {
            const float v0 = x[c], v1 = x[c + 64u], v2 = x[c + 128u], v3 = x[c + 192u];
            ss = fmaf(v0, v0, ss); ss = fmaf(v1, v1, ss);
            ss = fmaf(v2, v2, ss); ss = fmaf(v3, v3, ss);
        }
        for (; c < cols; c += 64u) ss = fmaf(x[c], x[c], ss);
        lanes[l] = ss;
    }
    for (uint32_t mask = 32u; mask != 0u; mask >>= 1u) {
        float tmp[64];
        for (uint32_t i = 0; i < 64u; ++i) tmp[i] = lanes[i] + lanes[i ^ mask];
        for (uint32_t i = 0; i < 64u; ++i) lanes[i] = tmp[i];
    }
    const float inv = 1.0f / sqrtf(lanes[0] / static_cast<float>(cols) + a.eps);
    const uint32_t nb = cols >> 5;
    for (uint32_t b = 0; b < nb; ++b) {
        float v[32];
        for (uint32_t s = 0; s < 32u; ++s) {
            const uint32_t c = (b << 5) + s;
            v[s] = (x[c] * inv) * w[c];
            if (out) out[c] = v[s];
        }
        if (mode == 2u) continue;
        float mx = 0.0f;
        for (uint32_t s = 0; s < 32u; ++s) mx = fmaxf(mx, fabsf(v[s]));
        if (mode == 1u) {
            const float d = mx * (1.0f / 127.0f);
            const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
            for (uint32_t s = 0; s < 32u; ++s) {
                int32_t code = rne_i32(v[s] * id);
                code = code > 127 ? 127 : (code < -127 ? -127 : code);
                q[(b << 5) + s] = static_cast<int8_t>(code);
            }
            if (sc) sc[b] = d;
        } else {
            const float d = mx * (1.0f / 7.0f);
            const float id = mx > 0.0f ? 7.0f / mx : 0.0f;
            int32_t code[32];
            for (uint32_t s = 0; s < 32u; ++s) {
                int32_t cd = rne_i32(v[s] * id);
                cd = cd > 7 ? 7 : (cd < -8 ? -8 : cd);
                code[s] = cd;
            }
            for (uint32_t s = 0; s < 32u; s += 2u) {
                const uint32_t lo = static_cast<uint32_t>(code[s]) & 0xFu;
                const uint32_t hi = static_cast<uint32_t>(code[s + 1u]) & 0xFu;
                q[(b << 4) + (s >> 1)] = static_cast<int8_t>(lo | (hi << 4));
            }
            int32_t sum = 0;
            for (uint32_t s = 0; s < 32u; ++s) sum += code[s];
            if (sc) {
                sc[2u * b] = d;
                sc[2u * b + 1u] = d * static_cast<float>(sum);
            }
        }
    }
}

inline void pair_cpu(const vjds41spec::RmsQuantPairArgs& a) {
    row_cpu(a.q);
    row_cpu(a.kv);
}

#else  // device

using U4 = uint32_t __attribute__((ext_vector_type(4)));
using RQCF = const float __attribute__((address_space(1)))*;
using RQF = float __attribute__((address_space(1)))*;
using RQI8 = int8_t __attribute__((address_space(1)))*;
using RQU8 = uint8_t __attribute__((address_space(1)))*;
using RQU16 = uint16_t __attribute__((address_space(1)))*;
using RQU32 = uint32_t __attribute__((address_space(1)))*;
using U4C = const U4 __attribute__((address_space(1)))*;
using U4P = U4 __attribute__((address_space(1)))*;

template <bool kGlc>
VJ_RQF_DEV float4 ld_f4(RQCF p) {
    if (kGlc) {
        const U4 w = __builtin_nontemporal_load(reinterpret_cast<U4C>(reinterpret_cast<uint64_t>(p)));
        return __builtin_bit_cast(float4, w);
    }
    const U4 w = *reinterpret_cast<U4C>(p);
    return __builtin_bit_cast(float4, w);
}

VJ_RQF_DEV void st_f4(RQF p, float4 v) {
    const U4 w = __builtin_bit_cast(U4, v);
    *reinterpret_cast<U4P>(p) = w;
}

template <uint32_t Threads = kThreads>
VJ_RQF_DEV void rms_quant_row_fast(const vjds41spec::RmsQuantArgs& a) {
    static_assert(Threads >= 64 && Threads % 64 == 0);
    const uint32_t cols = a.cols, mode = a.mode;
    if (cols == 0u || (cols & 31u) != 0u || mode > 2u) return;
    const RQCF x = reinterpret_cast<RQCF>(a.x);
    const RQCF w = reinterpret_cast<RQCF>(a.w);
    const RQF out = reinterpret_cast<RQF>(a.out);
    const RQI8 q = reinterpret_cast<RQI8>(a.q);
    const RQF sc = reinterpret_cast<RQF>(a.sc);
    const uint32_t tid = threadIdx.x;
    __shared__ float s_inv[1];

    // One 64-lane wave owns the legacy RMS sum (per-lane stride-64 fmaf order preserved).
    if (tid < 64u) {
        const uint32_t lane = tid;
        float ss = 0.0f;
        uint32_t c = lane;
        for (; c + 192u < cols; c += 256u) {
            const float v0 = x[c], v1 = x[c + 64u], v2 = x[c + 128u], v3 = x[c + 192u];
            ss = fmaf(v0, v0, ss); ss = fmaf(v1, v1, ss);
            ss = fmaf(v2, v2, ss); ss = fmaf(v3, v3, ss);
        }
        for (; c < cols; c += 64u) ss = fmaf(x[c], x[c], ss);
        ss += __shfl_xor(ss, 32, 64);
        ss += __shfl_xor(ss, 16, 64);
        ss += __shfl_xor(ss, 8, 64);
        ss += __shfl_xor(ss, 4, 64);
        ss += __shfl_xor(ss, 2, 64);
        ss += __shfl_xor(ss, 1, 64);
        if (tid == 0u) s_inv[0] = rsqrtf(ss / static_cast<float>(cols) + a.eps);
    }
    __syncthreads();
    const float inv = s_inv[0];

    const uint32_t grp = tid >> 3;
    const uint32_t j = tid & 7u;
    const uint32_t nb = cols >> 5;
    for (uint32_t b = grp; b < nb; b += Threads / 8u) {
        const uint32_t c = (b << 5) + (j << 2);
        const float4 xv = ld_f4<true>(x + c);
        const float4 wv = ld_f4<false>(w + c);
        float4 v;
        v.x = (xv.x * inv) * wv.x;
        v.y = (xv.y * inv) * wv.y;
        v.z = (xv.z * inv) * wv.z;
        v.w = (xv.w * inv) * wv.w;
        if (out) st_f4(out + c, v);
        if (mode == 2u) continue;
        float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        mx = fmaxf(mx, __shfl_xor(mx, 1, 32));
        mx = fmaxf(mx, __shfl_xor(mx, 2, 32));
        mx = fmaxf(mx, __shfl_xor(mx, 4, 32));
        if (mode == 1u) {
            const float d = mx * (1.0f / 127.0f);
            const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
            int32_t c0 = __float2int_rn(v.x * id), c1 = __float2int_rn(v.y * id);
            int32_t c2 = __float2int_rn(v.z * id), c3 = __float2int_rn(v.w * id);
            c0 = c0 > 127 ? 127 : (c0 < -127 ? -127 : c0);
            c1 = c1 > 127 ? 127 : (c1 < -127 ? -127 : c1);
            c2 = c2 > 127 ? 127 : (c2 < -127 ? -127 : c2);
            c3 = c3 > 127 ? 127 : (c3 < -127 ? -127 : c3);
            const uint32_t pack = static_cast<uint32_t>(static_cast<uint8_t>(c0)) |
                                  (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8) |
                                  (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16) |
                                  (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24);
            *reinterpret_cast<RQU32>(reinterpret_cast<uint64_t>(q + c)) = pack;
            if (j == 0u && sc) sc[b] = d;
        } else {
            const float d = mx * (1.0f / 7.0f);
            const float id = mx > 0.0f ? 7.0f / mx : 0.0f;
            int32_t c0 = __float2int_rn(v.x * id), c1 = __float2int_rn(v.y * id);
            int32_t c2 = __float2int_rn(v.z * id), c3 = __float2int_rn(v.w * id);
            c0 = c0 > 7 ? 7 : (c0 < -8 ? -8 : c0);
            c1 = c1 > 7 ? 7 : (c1 < -8 ? -8 : c1);
            c2 = c2 > 7 ? 7 : (c2 < -8 ? -8 : c2);
            c3 = c3 > 7 ? 7 : (c3 < -8 ? -8 : c3);
            const uint32_t byte0 = (static_cast<uint32_t>(c0) & 0xFu) | ((static_cast<uint32_t>(c1) & 0xFu) << 4);
            const uint32_t byte1 = (static_cast<uint32_t>(c2) & 0xFu) | ((static_cast<uint32_t>(c3) & 0xFu) << 4);
            *reinterpret_cast<RQU16>(reinterpret_cast<uint64_t>(q + (b << 4) + (j << 1))) =
                static_cast<uint16_t>(byte0 | (byte1 << 8));
            int32_t sum = c0 + c1 + c2 + c3;
            sum += __shfl_xor(sum, 1, 32);
            sum += __shfl_xor(sum, 2, 32);
            sum += __shfl_xor(sum, 4, 32);
            if (j == 0u && sc) {
                sc[2u * b] = d;
                sc[2u * b + 1u] = d * static_cast<float>(sum);
            }
        }
    }
}

#ifndef VJ_DS41_RMS_QUANT_FAST_ROW_ONLY
extern "C" __global__ __launch_bounds__(kThreads)
void vj_ds41_rms_quant_pair_fast(const vjds41spec::RmsQuantPairArgs a) {
    const uint32_t b = blockIdx.x;
    if (b == 0u) rms_quant_row_fast(a.q);
    else if (b == 1u) rms_quant_row_fast(a.kv);
}
#endif

#endif  // VJ_DS41_RMS_QUANT_FAST_CPU_EMU

}  // namespace vjrmqfast
