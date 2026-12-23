// SPDX-License-Identifier: AGPL-3.0-only
// DS41 Recipe-D 136-expert fused router (VJ_DS41_ROUTER_136_ULTRA=1, gfx906).
//
// Replaces the two-launch recipe
//   vj_ds41_router_logits        (240-WG fr -> lg GEMV)
//   vj_router_sqrtsf_topp_r3k6   (3-wave + LDS R3/K6 selector)
// with one gfx906 launch that computes the 136 logits rows with the legacy kernel's
// exact arithmetic order, publishes them with an agent fence + disjoint self-resetting
// arrival counter, and lets only the last arrival run a zero-LDS Wave64 DPP bitonic
// Top-6 over the 136 experts (3 coalesced candidates per lane, 6 keys/lane in flight).
//
// The kernel applies only to the Recipe-D shape: rows == 136, top_k == 6, top_p <= 0,
// max_experts == 0.  CPU replay helpers below mirror the device order exactly; tests
// cover bit-exact logits, Top-6 ids/weights against vj_router_sqrtsf_topp_r3k6 and a
// multi-WG arrival-order simulation.
//
// ISA contract: <= 36 VGPR, 0 B private scratch, < 24576 B .text, no LDS-direct dword
// loads, no flat_load/flat_store, no s_bfe_i64, no inline-asm buffer_load / vmcnt(>0).
#ifndef VJ_DS41_ROUTER_136_ULTRA_HIP
#define VJ_DS41_ROUTER_136_ULTRA_HIP

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "ops/kernels/vj_ds41_spec_abi.hpp"

#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define VJ_U_HD __host__ __device__ __forceinline__
#else
#define VJ_U_HD inline
#endif

#include "vj_router_r3k6.h"

namespace vegajet {
namespace ds41r136 {

inline constexpr uint32_t kRows = 136u;
inline constexpr uint32_t kTopK = 6u;
inline constexpr uint32_t kWgs = kRows;       // one work-group per output row
inline constexpr uint32_t kBf16Threads = 64u; // one wave per bf16 row (exact legacy reduction)
inline constexpr uint32_t kF32Threads = 256u; // four waves per fp32 fast row (exact legacy reduction)

}  // namespace ds41r136
}  // namespace vegajet

#if defined(__HIP__) || defined(__HIPCC__)

namespace vegajet {
namespace ds41r136 {
namespace dev {

template <typename T>
using GPtr = T __attribute__((address_space(1)))*;

using U4 = uint32_t __attribute__((ext_vector_type(4)));

VJ_U_HD void mark_status(uint64_t status_va) {
    if (status_va)
        (void)__hip_atomic_fetch_or(reinterpret_cast<GPtr<uint32_t>>(status_va), 1u, __ATOMIC_RELAXED,
                                    __HIP_MEMORY_SCOPE_AGENT);
}

// Exact legacy wave64 xor reduction order.
VJ_U_HD float wave_sum64(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

VJ_U_HD float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
VJ_U_HD float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

VJ_U_HD float4 ld_f4_nt(const GPtr<const float> p, uint32_t group) {
    const U4 w = __builtin_nontemporal_load(reinterpret_cast<GPtr<const U4>>(p) + group);
    return __builtin_bit_cast(float4, w);
}

// Agent-coherent scalar L2 load (the last arrival reads the full published row).
VJ_U_HD float ld_l2_f32(const GPtr<const float> p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// ---- logits: exact vj_ds41_router_logits arithmetic and reduction order --------------------

// Lossless BF16 image: one wave per row, lane owns c = lane + 64*t 128-bit weight groups.
VJ_U_HD void logits_bf16_row(const vjds41spec::RouterLogitsR3K6Args& a, uint32_t row, uint32_t lane) {
    const GPtr<const U4> wp128 = reinterpret_cast<GPtr<const U4>>(a.logits.w);
    const GPtr<const float> x = reinterpret_cast<GPtr<const float>>(a.logits.x);
    const uint32_t n8 = a.logits.dim >> 3;
    const size_t row_grp = static_cast<size_t>(row) * static_cast<size_t>(n8);
    float acc = 0.0f;
    for (uint32_t c = lane; c < n8; c += 64u) {
        const U4 wv = __builtin_nontemporal_load(wp128 + row_grp + c);
        const float4 x0 = ld_f4_nt(x, c * 2u);
        const float4 x1 = ld_f4_nt(x, c * 2u + 1u);
        acc = fmaf(bf16_lo(wv.x), x0.x, acc);
        acc = fmaf(bf16_hi(wv.x), x0.y, acc);
        acc = fmaf(bf16_lo(wv.y), x0.z, acc);
        acc = fmaf(bf16_hi(wv.y), x0.w, acc);
        acc = fmaf(bf16_lo(wv.z), x1.x, acc);
        acc = fmaf(bf16_hi(wv.z), x1.y, acc);
        acc = fmaf(bf16_lo(wv.w), x1.z, acc);
        acc = fmaf(bf16_hi(wv.w), x1.w, acc);
    }
    acc = wave_sum64(acc);
    if (lane == 0u) reinterpret_cast<GPtr<float>>(a.logits.y)[row] = acc;
}

// FP32 fast order, dim >= 256: one 256-thread WG (4 waves) per row, legacy reduction order.
VJ_U_HD void logits_f32_fast_wg(const vjds41spec::RouterLogitsR3K6Args& a, uint32_t row, uint32_t tid,
                                uint32_t lane, uint32_t wave, float* sp) {
    const GPtr<const U4> wp4 = reinterpret_cast<GPtr<const U4>>(a.logits.w);
    const GPtr<const U4> xp4 = reinterpret_cast<GPtr<const U4>>(a.logits.x);
    const uint32_t n4 = a.logits.dim >> 2;
    const GPtr<const U4> wr4 = wp4 + static_cast<size_t>(row) * static_cast<size_t>(n4);
    float acc = 0.0f;
    for (uint32_t c = tid; c < n4; c += kF32Threads) {
        const U4 wv = __builtin_nontemporal_load(wr4 + c);
        const U4 xv = __builtin_nontemporal_load(xp4 + c);
        const float4 w4 = __builtin_bit_cast(float4, wv);
        const float4 x4 = __builtin_bit_cast(float4, xv);
        acc = fmaf(w4.x, x4.x, acc);
        acc = fmaf(w4.y, x4.y, acc);
        acc = fmaf(w4.z, x4.z, acc);
        acc = fmaf(w4.w, x4.w, acc);
    }
    acc = wave_sum64(acc);
    if (lane == 0u) sp[wave] = acc;
    __syncthreads();
    if (tid == 0u) reinterpret_cast<GPtr<float>>(a.logits.y)[row] = (sp[0] + sp[1] + sp[2] + sp[3]);
}

// FP32 fast order for the small-dim fallback (dim < 256): exact float2 wave path.
VJ_U_HD void logits_f32_fast_wave(const vjds41spec::RouterLogitsR3K6Args& a, uint32_t row, uint32_t lane) {
    const uint32_t n2 = a.logits.dim >> 1;
    const GPtr<const float> w = reinterpret_cast<GPtr<const float>>(a.logits.w);
    const GPtr<const float> x = reinterpret_cast<GPtr<const float>>(a.logits.x);
    const GPtr<const float> wr = w + static_cast<size_t>(row) * static_cast<size_t>(a.logits.dim);
    float acc = 0.0f;
#pragma unroll 1
    for (uint32_t c = lane; c < n2; c += 64u) {
        const float w0 = wr[c * 2u];
        const float x0 = x[c * 2u];
        acc = fmaf(w0, x0, acc);
        const float w1 = wr[c * 2u + 1u];
        const float x1 = x[c * 2u + 1u];
        acc = fmaf(w1, x1, acc);
    }
    acc = wave_sum64(acc);
    if (lane == 0u) reinterpret_cast<GPtr<float>>(a.logits.y)[row] = acc;
}

// FP32 non-fast order: serial ascending-column FMA chain (identical to legacy gemv_f32).
VJ_U_HD void logits_f32_serial_row(const vjds41spec::RouterLogitsR3K6Args& a, uint32_t row) {
    const GPtr<const float> w = reinterpret_cast<GPtr<const float>>(a.logits.w);
    const GPtr<const float> x = reinterpret_cast<GPtr<const float>>(a.logits.x);
    const GPtr<const float> wr = w + static_cast<size_t>(row) * static_cast<size_t>(a.logits.dim);
    float sum = 0.0f;
#pragma unroll 1
    for (uint32_t c = 0u; c < a.logits.dim; ++c) sum = fmaf(wr[c], x[c], sum);
    reinterpret_cast<GPtr<float>>(a.logits.y)[row] = sum;
}

// ---- zero-LDS Wave64 DPP bitonic Top-6 over 136 experts (3 coalesced candidates/lane) -----

template <int A, int B>
VJ_U_HD void sort_cex(uint64_t* k) {
    const uint64_t a = k[A], b = k[B];
    const bool swap = (a < b);
    k[A] = swap ? b : a;
    k[B] = swap ? a : b;
}

VJ_U_HD void sort_keys6(uint64_t* k) {
    sort_cex<0, 5>(k);
    sort_cex<1, 3>(k);
    sort_cex<2, 4>(k);
    sort_cex<1, 2>(k);
    sort_cex<3, 4>(k);
    sort_cex<0, 3>(k);
    sort_cex<2, 5>(k);
    sort_cex<0, 1>(k);
    sort_cex<2, 3>(k);
    sort_cex<4, 5>(k);
    sort_cex<1, 2>(k);
    sort_cex<3, 4>(k);
}

template <uint32_t M>
VJ_U_HD uint32_t lane_xor32(uint32_t v) {
    if constexpr (M == 1u) {
        return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0xB1, 0xF, 0xF, true));
    } else if constexpr (M == 2u) {
        return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0x4E, 0xF, 0xF, true));
    } else if constexpr (M < 32u) {
        return static_cast<uint32_t>(
            __builtin_amdgcn_ds_swizzle(static_cast<int>(v), static_cast<int>((M << 10) | 0x1Fu)));
    } else {
        return static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), 32, 64));
    }
}

template <uint32_t M>
VJ_U_HD uint64_t key_xor(uint64_t k) {
    const uint32_t lo = static_cast<uint32_t>(k);
    const uint32_t hi = static_cast<uint32_t>(k >> 32);
    const uint32_t plo = lane_xor32<M>(lo);
    const uint32_t phi = lane_xor32<M>(hi);
    return (static_cast<uint64_t>(phi) << 32) | static_cast<uint64_t>(plo);
}

template <uint32_t M>
VJ_U_HD void merge_stage(uint64_t* k) {
    uint64_t p[kTopK];
#pragma unroll
    for (int c = 0; c < static_cast<int>(kTopK); ++c) p[c] = key_xor<M>(k[c]);
#pragma unroll
    for (int c = 0; c < static_cast<int>(kTopK); ++c) {
        const uint64_t b = p[kTopK - 1 - c];
        if (k[c] < b) k[c] = b;
    }
    sort_keys6(k);
}

VJ_U_HD void topk_wave(const vjds41spec::RouterLogitsR3K6Args& a, uint32_t lane) {
    const uint32_t rows = a.logits.rows;
    const GPtr<const float> lg = reinterpret_cast<GPtr<const float>>(a.logits.y);
    const GPtr<const float> bias = reinterpret_cast<GPtr<const float>>(a.bias);

    uint64_t key[kTopK];
#pragma unroll
    for (int j = 0; j < static_cast<int>(kTopK); ++j) key[j] = 0ull;

    // R = ceil(136/64) = 3 candidates per lane in coalesced c*64+lane layout.
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const uint32_t g = static_cast<uint32_t>(c * 64) + lane;
        if (g < rows) {
            const float z = ld_l2_f32(lg + g) / a.gate_temp;
            const float sigma = vj_sqrtsoftplus(z);
            const float sel = sigma + __builtin_nontemporal_load(bias + g);
            key[c] = vj_r3k6::key(sel, g);
        }
    }
    sort_keys6(key);

    merge_stage<1u>(key);
    merge_stage<2u>(key);
    merge_stage<4u>(key);
    merge_stage<8u>(key);
    merge_stage<16u>(key);
    merge_stage<32u>(key);

    if (lane == 0u) {
        int32_t ids[kTopK];
        float raw[kTopK];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < static_cast<int>(kTopK); ++j) {
            const uint32_t idx = vj_r3k6::expert(key[j]);
            ids[j] = static_cast<int32_t>(idx);
            const float z = ld_l2_f32(lg + idx) / a.gate_temp;
            const float s = vj_sqrtsoftplus(z);
            raw[j] = s;
            sum += s;
        }
        const float denom = sum + 1e-20f;
        GPtr<int32_t> idp = reinterpret_cast<GPtr<int32_t>>(a.ids);
        GPtr<float> wtp = reinterpret_cast<GPtr<float>>(a.wt);
#pragma unroll
        for (int j = 0; j < static_cast<int>(kTopK); ++j) {
            idp[j] = ids[j];
            wtp[j] = (raw[j] / denom) * a.route_scale;
        }
        reinterpret_cast<GPtr<int32_t>>(a.k_eff)[0] = static_cast<int32_t>(kTopK);
    }
}

VJ_U_HD void body(const vjds41spec::RouterLogitsR3K6Args& a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wg = blockIdx.x;
    const uint32_t lane = tid & 63u;
    const uint32_t wave = tid >> 6;
    const auto& g = a.logits;
    const bool fmt_ok = (g.w_fmt == 1u) ? (blockDim.x == kBf16Threads) : (g.w_fmt == 0u && blockDim.x == kF32Threads);
    if (g.rows != kRows || !g.dim || g.dim > 5120u || (g.dim & 31u) != 0u || !fmt_ok ||
        a.top_k != static_cast<int32_t>(kTopK) || a.top_p > 0.0f ||
        !g.x || !g.w || !g.y || !a.bias || !a.ids || !a.wt || !a.k_eff || !a.count ||
        gridDim.x != kWgs || gridDim.y != 1u || blockIdx.y != 0u) {
        if (tid == 0u) mark_status(g.status);
        return;
    }

    __shared__ float s_sp[4];
    __shared__ uint32_t s_last;

    const uint32_t row = wg;
    if (g.w_fmt == 1u) {
        logits_bf16_row(a, row, lane);
    } else if ((g.flags & 1u) != 0u) {
        if (g.dim >= 256u) logits_f32_fast_wg(a, row, tid, lane, wave, s_sp);
        else if (wave == 0u) logits_f32_fast_wave(a, row, lane);
    } else if (tid == 0u) {
        logits_f32_serial_row(a, row);
    }

    // Publish this row at agent scope, then arrive on the disjoint self-resetting counter.
    // No work-group ever waits on another; only the last arrival computes Top-6, resets 0.
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        GPtr<uint32_t> cnt = reinterpret_cast<GPtr<uint32_t>>(a.count);
        const uint32_t old = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (old == gridDim.x - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (__builtin_amdgcn_readfirstlane(s_last) == 0u) return;

    __threadfence();
    if (wave == 0u) topk_wave(a, lane);
    if (tid == 0u) {
        GPtr<uint32_t> cnt = reinterpret_cast<GPtr<uint32_t>>(a.count);
        __hip_atomic_store(cnt, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

}  // namespace dev
}  // namespace ds41r136
}  // namespace vegajet

extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_router_136_ultra(const vjds41spec::RouterLogitsR3K6Args a) {
    vegajet::ds41r136::dev::body(a);
}

#undef VJ_U_HD
#else  // host C++ replay (same per-row arithmetic and DPP lane schedule)

namespace vegajet {
namespace ds41r136 {

inline float u_bf16_to_f32(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

inline void u_wave_reduce64(const float in[64], float* out) {
    float a[64];
    for (uint32_t l = 0u; l < 64u; ++l) a[l] = in[l];
    for (uint32_t off = 32u; off != 0u; off >>= 1) {
        float b[64];
        for (uint32_t l = 0u; l < 64u; ++l) b[l] = a[l] + a[l ^ off];
        for (uint32_t l = 0u; l < 64u; ++l) a[l] = b[l];
    }
    *out = a[0];
}

inline float u_row_bf16(const float* x, const uint16_t* w16, uint32_t row, uint32_t dim) {
    const uint32_t n8 = dim >> 3;
    const uint64_t base = static_cast<uint64_t>(row) * dim;
    float lanes[64] = {};
    for (uint32_t l = 0u; l < 64u; ++l) {
        float acc = 0.0f;
        for (uint32_t c = l; c < n8; c += 64u) {
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t idx = c * 8u + k;
                acc = fmaf(u_bf16_to_f32(w16[base + idx]), x[idx], acc);
            }
        }
        lanes[l] = acc;
    }
    float out = 0.0f;
    u_wave_reduce64(lanes, &out);
    return out;
}

inline float u_row_f32_fast_wg(const float* x, const float* w32, uint32_t row, uint32_t dim) {
    const uint32_t n4 = dim >> 2;
    const float* wr = w32 + static_cast<uint64_t>(row) * dim;
    float tvals[256] = {};
    for (uint32_t t = 0u; t < 256u; ++t) {
        float acc = 0.0f;
        for (uint32_t c = t; c < n4; c += 256u) {
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t idx = c * 4u + k;
                acc = fmaf(wr[idx], x[idx], acc);
            }
        }
        tvals[t] = acc;
    }
    float sp[4];
    for (uint32_t wv = 0u; wv < 4u; ++wv) {
        float lanes[64];
        for (uint32_t l = 0u; l < 64u; ++l) lanes[l] = tvals[wv * 64u + l];
        u_wave_reduce64(lanes, &sp[wv]);
    }
    return (sp[0] + sp[1] + sp[2] + sp[3]);
}

inline float u_row_f32_fast_wave(const float* x, const float* w32, uint32_t row, uint32_t dim) {
    const uint32_t n2 = dim >> 1;
    const float* wr = w32 + static_cast<uint64_t>(row) * dim;
    float lanes[64] = {};
    for (uint32_t l = 0u; l < 64u; ++l) {
        float acc = 0.0f;
        for (uint32_t c = l; c < n2; c += 64u) {
            acc = fmaf(wr[c * 2u], x[c * 2u], acc);
            acc = fmaf(wr[c * 2u + 1u], x[c * 2u + 1u], acc);
        }
        lanes[l] = acc;
    }
    float out = 0.0f;
    u_wave_reduce64(lanes, &out);
    return out;
}

inline float u_row_f32_serial(const float* x, const float* w32, uint32_t row, uint32_t dim) {
    const float* wr = w32 + static_cast<uint64_t>(row) * dim;
    float sum = 0.0f;
    for (uint32_t c = 0u; c < dim; ++c) sum = fmaf(wr[c], x[c], sum);
    return sum;
}

inline bool u_args_valid(const vjds41spec::RouterLogitsR3K6Args& a) {
    const auto& g = a.logits;
    return g.rows == kRows && g.dim && g.dim <= 5120u && (g.dim & 31u) == 0u && g.w_fmt <= 1u &&
           a.top_k == static_cast<int32_t>(kTopK) && !(a.top_p > 0.0f) &&
           g.x && g.w && g.y && a.bias && a.ids && a.wt && a.k_eff && a.count;
}

inline float u_row_value(const vjds41spec::RouterLogitsR3K6Args& a, uint32_t row) {
    const auto& g = a.logits;
    const float* x = reinterpret_cast<const float*>(static_cast<uintptr_t>(g.x));
    if (g.w_fmt == 1u) {
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(g.w));
        return u_row_bf16(x, w16, row, g.dim);
    }
    const float* w32 = reinterpret_cast<const float*>(static_cast<uintptr_t>(g.w));
    if ((g.flags & 1u) != 0u) {
        return g.dim >= 256u ? u_row_f32_fast_wg(x, w32, row, g.dim)
                             : u_row_f32_fast_wave(x, w32, row, g.dim);
    }
    return u_row_f32_serial(x, w32, row, g.dim);
}

template <int A, int B>
inline void u_cex(uint64_t* k) {
    const uint64_t a = k[A], b = k[B];
    const bool swap = (a < b);
    k[A] = swap ? b : a;
    k[B] = swap ? a : b;
}

inline void u_sort_keys6(uint64_t* k) {
    u_cex<0, 5>(k);
    u_cex<1, 3>(k);
    u_cex<2, 4>(k);
    u_cex<1, 2>(k);
    u_cex<3, 4>(k);
    u_cex<0, 3>(k);
    u_cex<2, 5>(k);
    u_cex<0, 1>(k);
    u_cex<2, 3>(k);
    u_cex<4, 5>(k);
    u_cex<1, 2>(k);
    u_cex<3, 4>(k);
}

// Replays the device Wave64 DPP merge (6 stages) using host lane arrays.
inline int u_select_from_logits(const float* lg, const float* bias, uint32_t rows, float gate_temp,
                                float route_scale, int32_t* out_ids, float* out_w, int32_t* out_keff) {
    if (rows != kRows || !lg || !bias || !out_ids || !out_w || !out_keff || gate_temp == 0.0f) return 0;
    uint64_t lane_k[64][kTopK];
    uint64_t next_k[64][kTopK];
    for (uint32_t l = 0u; l < 64u; ++l) {
        uint64_t key[kTopK];
        for (uint32_t j = 0u; j < kTopK; ++j) key[j] = 0ull;
        for (uint32_t c = 0u; c < 3u; ++c) {
            const uint32_t g = c * 64u + l;
            if (g < rows) {
                const float z = lg[g] / gate_temp;
                const float sigma = vj_sqrtsoftplus(z);
                const float sel = sigma + bias[g];
                key[c] = vj_r3k6::key(sel, g);
            }
        }
        u_sort_keys6(key);
        for (uint32_t j = 0u; j < kTopK; ++j) lane_k[l][j] = key[j];
    }
    for (uint32_t m = 1u; m < 64u; m <<= 1) {
        for (uint32_t l = 0u; l < 64u; ++l) {
            uint64_t key[kTopK];
            for (uint32_t c = 0u; c < kTopK; ++c) {
                const uint64_t a = lane_k[l][c];
                const uint64_t b = lane_k[l ^ m][kTopK - 1u - c];
                key[c] = (a < b) ? b : a;
            }
            u_sort_keys6(key);
            for (uint32_t c = 0u; c < kTopK; ++c) next_k[l][c] = key[c];
        }
        for (uint32_t l = 0u; l < 64u; ++l)
            for (uint32_t c = 0u; c < kTopK; ++c) lane_k[l][c] = next_k[l][c];
    }
    int32_t ids[kTopK];
    float raw[kTopK];
    float sum = 0.0f;
    for (uint32_t j = 0u; j < kTopK; ++j) {
        const uint32_t idx = vj_r3k6::expert(lane_k[0][j]);
        ids[j] = static_cast<int32_t>(idx);
        const float z = lg[idx] / gate_temp;
        const float s = vj_sqrtsoftplus(z);
        raw[j] = s;
        sum += s;
    }
    const float denom = sum + 1e-20f;
    for (uint32_t j = 0u; j < kTopK; ++j) {
        out_ids[j] = ids[j];
        out_w[j] = (raw[j] / denom) * route_scale;
    }
    *out_keff = static_cast<int32_t>(kTopK);
    return 1;
}

}  // namespace ds41r136
}  // namespace vegajet

extern "C" int vj_ds41_router_136_ultra_select_cpu(const float* logits, const float* bias, uint32_t rows,
                                                   float gate_temp, float route_scale, int32_t* out_ids,
                                                   float* out_w, int32_t* out_keff) {
    return vegajet::ds41r136::u_select_from_logits(logits, bias, rows, gate_temp, route_scale, out_ids,
                                                   out_w, out_keff);
}

extern "C" int vj_ds41_router_136_ultra_cpu_run(const vjds41spec::RouterLogitsR3K6Args& a) {
    using namespace vegajet::ds41r136;
    if (!u_args_valid(a)) return -1;
    float* lg = reinterpret_cast<float*>(static_cast<uintptr_t>(a.logits.y));
    for (uint32_t r = 0u; r < kRows; ++r) lg[r] = u_row_value(a, r);
    const float* bias = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.bias));
    int32_t* ids = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(a.ids));
    float* wt = reinterpret_cast<float*>(static_cast<uintptr_t>(a.wt));
    int32_t* keff = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(a.k_eff));
    return u_select_from_logits(lg, bias, kRows, a.gate_temp, a.route_scale, ids, wt, keff) ? 0 : -1;
}

// Multi-WG CPU simulation of the arrival protocol: each entry of wg_order names the work-group
// that publishes its row and bumps the counter next.  The final arrival runs the Top-6 and must
// reset the counter to zero before returning.  Returns the winning work-group index, or -1.
extern "C" int vj_ds41_router_136_ultra_arrival_cpu_run(const vjds41spec::RouterLogitsR3K6Args& a,
                                                         const uint32_t* wg_order, uint32_t order_n,
                                                         uint32_t* count_io, int32_t* winner_wg) {
    using namespace vegajet::ds41r136;
    if (!u_args_valid(a) || !wg_order || order_n != kWgs || !count_io || !winner_wg) return -1;
    bool seen[kWgs] = {};
    for (uint32_t i = 0u; i < order_n; ++i) {
        if (wg_order[i] >= kWgs || seen[wg_order[i]]) return -1;
        seen[wg_order[i]] = true;
    }
    float* lg = reinterpret_cast<float*>(static_cast<uintptr_t>(a.logits.y));
    // Rows are staged privately and become visible at the work-group's fence/arrival point.
    for (uint32_t r = 0u; r < kWgs; ++r) lg[r] = -123456.0f;
    const float* bias = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.bias));
    int32_t* ids = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(a.ids));
    float* wt = reinterpret_cast<float*>(static_cast<uintptr_t>(a.wt));
    int32_t* keff = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(a.k_eff));
    uint32_t count = *count_io;
    if (count != 0u) return -1;
    int32_t last = -1;
    for (uint32_t i = 0u; i < order_n; ++i) {
        const uint32_t wg = wg_order[i];
        const float row_val = u_row_value(a, wg);
        lg[wg] = row_val;  // release-fenced store becomes visible before arrival
        count += 1u;
        if (count == kWgs) {
            last = static_cast<int32_t>(wg);
            if (!u_select_from_logits(lg, bias, kRows, a.gate_temp, a.route_scale, ids, wt, keff)) {
                *count_io = count;
                return -1;
            }
            count = 0u;  // self-reset after the selector completes
        }
    }
    *count_io = count;
    *winner_wg = last;
    return count == 0u ? 0 : -1;
}

#undef VJ_U_HD
#endif  // __HIP__ || __HIPCC__

#endif  // VJ_DS41_ROUTER_136_ULTRA_HIP
