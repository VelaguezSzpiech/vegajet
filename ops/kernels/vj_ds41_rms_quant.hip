// SPDX-License-Identifier: AGPL-3.0-only
// DS41 tiny standalone RMSF32 kernel (+ optional Sub4 int4 / Canonical Q8_1 quantisation).
//
// One work-group of 256 threads (4 waves = 8 half-waves of 32 lanes) owns one fp32 row:
//   * each 64-lane wave computes the VM's exact RMS sum (c = lane; c < cols; c += 64, fmaf)
//     and rsqrtf(wave_sum(ss) / cols + eps) with the VM's wave_sum butterfly order;
//   * each 32-lane half-wave owns blocks b = hw; b < nb; b += 8, with sub = tid & 31,
//     and writes the same v = (x * inv) * weight as vj_universal_vm.hip's rms_f32;
//   * mode 0: Sub4Activation layout -- packed signed int4 codes (low nibble = even column) and
//             float2{scale, scale * sum(codes)} at sc[2b], sc[2b+1] (quant_block(true));
//   * mode 1: CanonicalQ8_1 layout -- int8 codes and one fp32 scale at sc[b] (quant_block(false));
//   * mode 2: fp32 output only.
// No LDS, no flat accesses (global address space pointers), <= 32 VGPR, 0 spills.
//
// The same source builds for the host with -DVJ_DS41_RMS_QUANT_CPU_EMU for the CPU parity gate
// (tests/test_ds41_rms_quant_cpu.cpp); vj_ds41_rms_quant_cpu replays the identical per-block math.
#pragma once

#include <stdint.h>
#include <stddef.h>

#include "ops/kernels/vj_ds41_spec_abi.hpp"

#if defined(VJ_DS41_RMS_QUANT_CPU_EMU)
#include <math.h>
#define VJ_RQ_DEV inline
#define VJ_RQ_CPU 1
#else
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define VJ_RQ_DEV __device__ __forceinline__
#define VJ_RQ_CPU 0
#endif

namespace vjrmsq {

constexpr uint32_t kThreads = 256u;

// A Wave64 advances by two 32-column blocks. Issue four x/gamma pairs
// together on b=0,1 mod 8 and reuse them over the next three iterations.
template <class Ptr>
VJ_RQ_DEV float panel_value(float (&panel)[4], Ptr x, Ptr w, unsigned b, unsigned c, float inv) {
    if (!(b & 6u)) {
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
#if VJ_RQ_CPU
            const float xv = x[c + j * 64];
#else
            const float xv = __builtin_nontemporal_load(x + c + j * 64);
#endif
            panel[j] = (xv * inv) * w[c + j * 64];
        }
    }
    float v = panel[0];
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) panel[j] = panel[j + 1];
    return v;
}

#if !VJ_RQ_CPU
__device__ __forceinline__ float wave_sum(float x) {
    x += __shfl_xor(x, 32, 64);
    x += __shfl_xor(x, 16, 64);
    x += __shfl_xor(x, 8, 64);
    x += __shfl_xor(x, 4, 64);
    x += __shfl_xor(x, 2, 64);
    x += __shfl_xor(x, 1, 64);
    return x;
}
template <int P>
__device__ __forceinline__ float swz32(float x) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), P));
}
__device__ __forceinline__ float warp32_max(float x) {
    x = fmaxf(x, swz32<0x401F>(x));
    x = fmaxf(x, swz32<0x201F>(x));
    x = fmaxf(x, swz32<0x101F>(x));
    x = fmaxf(x, swz32<0x081F>(x));
    return fmaxf(x, swz32<0x041F>(x));
}
using RQCF = const float __attribute__((address_space(1)))*;
using RQF = float __attribute__((address_space(1)))*;
using RQI8 = int8_t __attribute__((address_space(1)))*;

// One 256-thread work-group (4 waves = 8 half-waves of 32 lanes) owns one fp32 row.
// A last-arrival caller reads a row written by other CUs in this dispatch.
// HalfWaves (MICRO_ROWS_ONLY) lets a narrower work-group own the same (group, groups) slice:
// each Wave64 computes the full-row sum itself and each 32-column block's math is
// independent, so the block-to-half-wave assignment does not change any output bit.
template <bool CoherentInput = false, uint32_t HalfWaves = 8u, bool LocalGroup = false, bool Panel256 = false>
__device__ __forceinline__ void rms_quant_row(const vjds41spec::RmsQuantArgs& a, uint32_t group = 0u,
                                              uint32_t groups = 1u) {
    const uint32_t cols = a.cols;
    const uint32_t mode = a.mode;
    if (cols == 0u || (cols & 31u) != 0u || mode > 2u) return;
    const RQCF x = reinterpret_cast<RQCF>(a.x);
    const RQCF w = reinterpret_cast<RQCF>(a.w);
    const RQF out = reinterpret_cast<RQF>(a.out);
    const RQI8 q = reinterpret_cast<RQI8>(a.q);
    const RQF sc = reinterpret_cast<RQF>(a.sc);

    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 31u;
    const uint32_t hw = LocalGroup ? (tid >> 5) % HalfWaves : tid >> 5;
    const uint32_t lane = tid & 63u;
    const uint32_t nb = cols >> 5;

    float ss = 0.0f;
    uint32_t first = lane;
#ifdef VJ_DS41_MICRO_ROWS_ONLY
    // The MEGA last wave owns full 256-column panels, including Q's tail.
    static_assert(!Panel256 || (CoherentInput && HalfWaves == 2 && LocalGroup));
    if constexpr (Panel256) {
        if (cols % 256 || group || groups != 1) return;
    }
    constexpr unsigned depth = Panel256 ? 4 : 8;
    for (; first < (cols & ~(64 * depth - 1)); first += 64 * depth) {
#pragma unroll
        for (unsigned j = 0; j < depth; ++j) {
            const float xv = x[first + 64*j];
            ss = fmaf(xv, xv, ss);
        }
    }
#else
    static_assert(!Panel256);
#endif
    if constexpr (!Panel256) {
        for (uint32_t c = first; c < cols; c += 64u) {
            const float xv = CoherentInput ? __builtin_nontemporal_load(x + c) : x[c];
            ss = fmaf(xv, xv, ss);
        }
    }
    const float inv = rsqrtf(wave_sum(ss) / static_cast<float>(cols) + a.eps);

    float panel[4];
#ifdef VJ_DS41_MICRO_ROWS_ONLY
    for (uint32_t b = hw + group * HalfWaves; b < nb; b += groups * HalfWaves) {
#else
    for (uint32_t b = hw; b < nb; b += 8u) {
#endif
        const uint32_t c = (b << 5) + sub;
        float v;
        if constexpr (Panel256) {
            v = panel_value(panel, x, w, b, c, inv);
        } else {
            const float xv = c < cols ? (CoherentInput ? __builtin_nontemporal_load(x + c) : x[c]) : 0.0f;
            const float wv = c < cols ? w[c] : 0.0f;
            v = c < cols ? (xv * inv) * wv : 0.0f;
        }
        if (out && c < cols) out[c] = v;
        if (mode == 2u) continue;
        const float mx = warp32_max(fabsf(v));
        if (mode == 1u) {
            const float d = mx * (1.0f / 127.0f);
            const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
            if (c < cols) {
                int32_t code = __float2int_rn(v * id);
                code = code > 127 ? 127 : (code < -127 ? -127 : code);
                q[c] = static_cast<int8_t>(code);
            }
            if (sub == 0u) sc[b] = d;
        } else {
            const float d = mx * (1.0f / 7.0f);
            const float id = mx > 0.0f ? 7.0f / mx : 0.0f;
            int32_t code = 0;
            if (c < cols) {
                code = __float2int_rn(v * id);
                code = code > 7 ? 7 : (code < -8 ? -8 : code);
            }
            const uint32_t odd = __shfl_down(static_cast<uint32_t>(code) & 0xFu, 1u, 32u);
            float sum = static_cast<float>(code);
            sum += __shfl_xor(sum, 16, 32u);
            sum += __shfl_xor(sum, 8, 32u);
            sum += __shfl_xor(sum, 4, 32u);
            sum += __shfl_xor(sum, 2, 32u);
            sum += __shfl_xor(sum, 1, 32u);
            if ((sub & 1u) == 0u)
                q[b * 16u + (sub >> 1)] =
                    static_cast<int8_t>((static_cast<uint32_t>(code) & 0xFu) | (odd << 4));
            if (sub == 0u) {
                sc[2u * b] = d;
                sc[2u * b + 1u] = d * sum;
            }
        }
    }
}

#ifndef VJ_DS41_RMS_QUANT_ROW_ONLY
#ifndef VJ_DS41_MICRO_ROWS_ONLY
// grid = 1 work-group of 256 threads (1 block). Kernarg = by-value vjds41spec::RmsQuantArgs (64 B).
extern "C" __global__ __launch_bounds__(kThreads, 1)
void vj_ds41_rms_quant(const vjds41spec::RmsQuantArgs a) {
    rms_quant_row(a);
}

// grid = 2 work-groups of 256 threads (blockIdx.x 0/1). Kernarg = by-value vjds41spec::RmsQuantPairArgs (128 B):
// block 0 runs q (attn_q_a_norm, mode 0/1) and block 1 runs kv (attn_kv_norm, mode 2). Zero data dependency; both
// rows run simultaneously on two CUs in one launch.
extern "C" __global__ __launch_bounds__(kThreads, 1)
void vj_ds41_rms_quant_pair(const vjds41spec::RmsQuantPairArgs a) {
    const uint32_t b = blockIdx.x;
    if (b == 0u) rms_quant_row(a.q);
    else if (b == 1u) rms_quant_row(a.kv);
}
// Separate symbols so hosts with older objects fall back to per-token launches.
__device__ __forceinline__ void verify_rms(vjds41spec::RmsQuantArgs a) {
    const uint32_t base = blockIdx.y * a.cols;
    a.x += base * 4u;
    if (a.out) a.out += base * 4u;
    if (a.mode != 2u) {
        a.q += a.mode ? base : base / 2u;
        a.sc += (base / 32u) * (a.mode ? 4u : 8u);
    }
    rms_quant_row(a);
}
extern "C" __global__ __launch_bounds__(kThreads, 1)
void vj_ds41_verify_rms(const vjds41spec::RmsQuantArgs a) {
    verify_rms(a);
}
extern "C" __global__ __launch_bounds__(kThreads, 1)
void vj_ds41_verify_rms_pair(const vjds41spec::RmsQuantPairArgs a) {
    if (blockIdx.x == 0u) verify_rms(a.q);
    else if (blockIdx.x == 1u) verify_rms(a.kv);
}
#endif
// Auxiliary standalone quantiser for the DS41 WOA_TP3 trunk path (same 64 B RmsQuantArgs ABI):
//   mode 0/1/2: the RmsF32 (+ optional Sub4 / Q8 quant) row math above, so the q_a / kv norms can run as
//               standalone launches instead of a bytecode vj_vm_mla_block;
//   mode 3: pure Sub4 packed int4 {codes, float2 scale+sum} from an fp32 row (no norm);
//   mode 4: pure Canonical Q8 int8 codes + fp32 scale per 32 from an fp32 row (no norm).
// Pure modes ignore a.w / a.out / a.eps: x is the fp32 input row and q / sc are the quant image.
__device__ __forceinline__ void quant_aux_row(const vjds41spec::RmsQuantArgs& a) {
    const uint32_t cols = a.cols;
    const uint32_t mode = a.mode;
    if (cols == 0u || (cols & 31u) != 0u || mode > 4u) return;
    const RQCF x = reinterpret_cast<RQCF>(a.x);
    const RQCF w = reinterpret_cast<RQCF>(a.w);
    const RQF out = reinterpret_cast<RQF>(a.out);
    const RQI8 q = reinterpret_cast<RQI8>(a.q);
    const RQF sc = reinterpret_cast<RQF>(a.sc);

    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 31u;
    const uint32_t hw = tid >> 5;
    const uint32_t lane = tid & 63u;
    const uint32_t nb = cols >> 5;

    if (mode >= 3u) {
        const bool sub4 = mode == 3u;
        for (uint32_t b = hw; b < nb; b += 8u) {
            const uint32_t c = (b << 5) + sub;
            const float v = c < cols ? x[c] : 0.0f;
            const float mx = warp32_max(fabsf(v));
            if (!sub4) {
                const float d = mx / 127.0f;
                const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
                if (c < cols) {
                    int32_t code = __float2int_rn(v * id);
                    code = code > 127 ? 127 : (code < -127 ? -127 : code);
                    q[c] = static_cast<int8_t>(code);
                }
                if (sub == 0u) sc[b] = d;
            } else {
                const float d = mx * (1.0f / 7.0f);
                const float id = mx > 0.0f ? 7.0f / mx : 0.0f;
                int32_t code = 0;
                if (c < cols) {
                    code = __float2int_rn(v * id);
                    code = code > 7 ? 7 : (code < -8 ? -8 : code);
                }
                const uint32_t odd = __shfl_down(static_cast<uint32_t>(code) & 0xFu, 1u, 32u);
                float sum = static_cast<float>(code);
                sum += __shfl_xor(sum, 16, 32u);
                sum += __shfl_xor(sum, 8, 32u);
                sum += __shfl_xor(sum, 4, 32u);
                sum += __shfl_xor(sum, 2, 32u);
                sum += __shfl_xor(sum, 1, 32u);
                if ((sub & 1u) == 0u)
                    q[b * 16u + (sub >> 1)] =
                        static_cast<int8_t>((static_cast<uint32_t>(code) & 0xFu) | (odd << 4));
                if (sub == 0u) {
                    sc[2u * b] = d;
                    sc[2u * b + 1u] = d * sum;
                }
            }
        }
        return;
    }

    float ss = 0.0f;
    for (uint32_t c = lane; c < cols; c += 64u) {
        const float xv = x[c];
        ss = fmaf(xv, xv, ss);
    }
    const float inv = rsqrtf(wave_sum(ss) / static_cast<float>(cols) + a.eps);
    for (uint32_t b = hw; b < nb; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        const float xv = c < cols ? x[c] : 0.0f;
        const float wv = c < cols ? w[c] : 0.0f;
        const float v = c < cols ? (xv * inv) * wv : 0.0f;
        if (out && c < cols) out[c] = v;
        if (mode == 2u) continue;
        const float mx = warp32_max(fabsf(v));
        if (mode == 1u) {
            const float d = mx * (1.0f / 127.0f);
            const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
            if (c < cols) {
                int32_t code = __float2int_rn(v * id);
                code = code > 127 ? 127 : (code < -127 ? -127 : code);
                q[c] = static_cast<int8_t>(code);
            }
            if (sub == 0u) sc[b] = d;
        } else {
            const float d = mx * (1.0f / 7.0f);
            const float id = mx > 0.0f ? 7.0f / mx : 0.0f;
            int32_t code = 0;
            if (c < cols) {
                code = __float2int_rn(v * id);
                code = code > 7 ? 7 : (code < -8 ? -8 : code);
            }
            const uint32_t odd = __shfl_down(static_cast<uint32_t>(code) & 0xFu, 1u, 32u);
            float sum = static_cast<float>(code);
            sum += __shfl_xor(sum, 16, 32u);
            sum += __shfl_xor(sum, 8, 32u);
            sum += __shfl_xor(sum, 4, 32u);
            sum += __shfl_xor(sum, 2, 32u);
            sum += __shfl_xor(sum, 1, 32u);
            if ((sub & 1u) == 0u)
                q[b * 16u + (sub >> 1)] =
                    static_cast<int8_t>((static_cast<uint32_t>(code) & 0xFu) | (odd << 4));
            if (sub == 0u) {
                sc[2u * b] = d;
                sc[2u * b + 1u] = d * sum;
            }
        }
    }
}

#ifndef VJ_DS41_MICRO_ROWS_ONLY
extern "C" __global__ __launch_bounds__(kThreads, 1)
void vj_ds41_quant_aux(const vjds41spec::RmsQuantArgs a) {
    quant_aux_row(a);
}
#endif
#endif  // !VJ_DS41_RMS_QUANT_ROW_ONLY
#else  // VJ_DS41_RMS_QUANT_CPU_EMU: identical block math, replaying the warp/block reductions

inline int32_t rne_local(float v) { return static_cast<int32_t>(nearbyintf(v)); }
inline float rsqrt_local(float v) { return 1.0f / sqrtf(v); }

inline void vj_ds41_rms_quant_cpu(const vjds41spec::RmsQuantArgs& a) {
    const uint32_t cols = a.cols;
    const uint32_t mode = a.mode;
    if (cols == 0u || (cols & 31u) != 0u || mode > 2u) return;
    const float* x = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.x));
    const float* w = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.w));
    float* out = reinterpret_cast<float*>(static_cast<uintptr_t>(a.out));
    int8_t* q = reinterpret_cast<int8_t*>(static_cast<uintptr_t>(a.q));
    float* sc = reinterpret_cast<float*>(static_cast<uintptr_t>(a.sc));

    // 64-lane wave_sum(ss): each lane accumulates its stride-64 slice, then the xor butterfly order.
    float lanes[64];
    for (uint32_t l = 0; l < 64u; ++l) {
        float ss = 0.0f;
        for (uint32_t c = l; c < cols; c += 64u) {
            const float xv = x[c];
            ss = fmaf(xv, xv, ss);
        }
        lanes[l] = ss;
    }
    for (uint32_t mask = 32u; mask != 0u; mask >>= 1) {
        float tmp[64];
        for (uint32_t i = 0; i < 64u; ++i) tmp[i] = lanes[i] + lanes[i ^ mask];
        for (uint32_t i = 0; i < 64u; ++i) lanes[i] = tmp[i];
    }
    const float inv = rsqrt_local(lanes[0] / static_cast<float>(cols) + a.eps);
    const uint32_t nb = cols >> 5;
    for (uint32_t b = 0; b < nb; ++b) {
        float v[32];
        for (uint32_t sub = 0; sub < 32u; ++sub) {
            const uint32_t c = (b << 5) + sub;
            const float xv = c < cols ? x[c] : 0.0f;
            const float wv = c < cols ? w[c] : 0.0f;
            const float vv = c < cols ? (xv * inv) * wv : 0.0f;
            v[sub] = vv;
            if (out && c < cols) out[c] = vv;
        }
        if (mode == 2u) continue;
        float mx[32];
        for (uint32_t i = 0; i < 32u; ++i) mx[i] = fabsf(v[i]);
        for (uint32_t mask = 16u; mask != 0u; mask >>= 1) {
            float tmp[32];
            for (uint32_t i = 0; i < 32u; ++i) tmp[i] = fmaxf(mx[i], mx[i ^ mask]);
            for (uint32_t i = 0; i < 32u; ++i) mx[i] = tmp[i];
        }
        if (mode == 1u) {
            const float d = mx[0] * (1.0f / 127.0f);
            const float id = mx[0] > 0.0f ? 127.0f / mx[0] : 0.0f;
            for (uint32_t sub = 0; sub < 32u; ++sub) {
                const uint32_t c = (b << 5) + sub;
                if (c < cols) {
                    int32_t code = rne_local(v[sub] * id);
                    code = code > 127 ? 127 : (code < -127 ? -127 : code);
                    q[c] = static_cast<int8_t>(code);
                }
            }
            if (sc) sc[b] = d;
        } else {
            const float d = mx[0] * (1.0f / 7.0f);
            const float id = mx[0] > 0.0f ? 7.0f / mx[0] : 0.0f;
            int32_t code[32];
            for (uint32_t sub = 0; sub < 32u; ++sub) {
                const uint32_t c = (b << 5) + sub;
                int32_t cd = 0;
                if (c < cols) {
                    cd = rne_local(v[sub] * id);
                    cd = cd > 7 ? 7 : (cd < -8 ? -8 : cd);
                }
                code[sub] = cd;
            }
            float sum_lane[32];
            for (uint32_t i = 0; i < 32u; ++i) sum_lane[i] = static_cast<float>(code[i]);
            for (uint32_t mask = 16u; mask != 0u; mask >>= 1) {
                float tmp[32];
                for (uint32_t i = 0; i < 32u; ++i) tmp[i] = sum_lane[i] + sum_lane[i ^ mask];
                for (uint32_t i = 0; i < 32u; ++i) sum_lane[i] = tmp[i];
            }
            for (uint32_t sub = 0; sub < 32u; sub += 2u) {
                const uint32_t odd = static_cast<uint32_t>(code[sub + 1u]) & 0xFu;
                const uint32_t even = static_cast<uint32_t>(code[sub]) & 0xFu;
                q[b * 16u + (sub >> 1)] = static_cast<int8_t>(even | (odd << 4));
            }
            if (sc) {
                sc[2u * b] = d;
                sc[2u * b + 1u] = d * sum_lane[0];
            }
        }
    }
}

inline void vj_ds41_rms_quant_pair_cpu(const vjds41spec::RmsQuantPairArgs& a) {
    vj_ds41_rms_quant_cpu(a.q);
    vj_ds41_rms_quant_cpu(a.kv);
}
#endif

}  // namespace vjrmsq
