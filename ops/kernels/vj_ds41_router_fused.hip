// SPDX-License-Identifier: AGPL-3.0-only
// DS41 single-pass router: ffn_norm RMS + router GEMV + sqrtsoftplus/noaux_tc Top-K
// (VJ_DS41_ROUTER_FUSED=1, gfx906).
//
// One launch replaces the two-launch chain
//   vj_ds41_router_gemv  : RmsF32(fc, ffn_norm.weight) -> fr; GemvF32(fr, ffn_gate_inp.weight) -> lg
//   vj_router_r{R}k{3,6} : sqrtsoftplus + noaux_tc bias + top-k + norm_topk_prob * route_scale -> ids/wt
//
// Grid: one 256-thread work-group per router row (rows <= 384, dim <= 5120).  Every work-group
// stages the same normalized activation in LDS and computes its row with the exact coalesced
// 128-bit (8 x bf16 / 4 x fp32) accumulation and four-wave reduction order of
// vj_ds41_router_gemv.hip, so fr and lg are bit-identical to the unfused GEMV launch.  The
// logits are published to lg (one tiny global row image), each work-group performs an agent
// release and bumps a per-launch arrival counter, and the last work-group runs the wave64 DPP
// bitonic Top-6 selection (same key packing, tie-break, sqrtsoftplus and vj_router_weights
// arithmetic as vj_router_sqrtsoftplus_topp.hip).  Nothing waits on another work-group, so
// there is no co-residency assumption and no grid-barrier hang mode.
//
// ISA contract: <= 64 VGPR (tiled), 0 B private scratch, < 24576 B .text, no MUBUF->LDS dword
// loads, no flat_load/flat_store, no s_bfe_i64, no inline-asm buffer_load / manual vmcnt(>0).
#ifndef VJ_DS41_ROUTER_FUSED_HIP
#define VJ_DS41_ROUTER_FUSED_HIP

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "ops/kernels/vj_ds41_spec_abi.hpp"

#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define VJ_RF_HD __host__ __device__ __forceinline__
#define VJ_RF_DEV __device__ __forceinline__
#else
#define VJ_RF_HD inline
#endif

#include "ops/kernels/vj_router_math.h"

namespace vegajet {
namespace ds41rf {

// Shared host/device scalar arithmetic: bit-identical to ops/kernels/vj_ds41_router_gemv.hip.
VJ_RF_HD float rf_bf16_to_f32(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

VJ_RF_HD float rf_rms_inv(float sumsq, uint32_t dim, float eps) {
#if defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(sumsq / static_cast<float>(dim) + eps);
#else
    return 1.0f / sqrtf(sumsq / static_cast<float>(dim) + eps);
#endif
}

VJ_RF_HD float rf_norm_elem(float x, float inv, float gamma) {
    return (x * inv) * gamma;
}

VJ_RF_HD float rf_dot_fma(float w, float x, float acc) {
    return fmaf(w, x, acc);
}

// Selection key: IEEE-754 fp32 selection value mapped to monotone unsigned order (high word,
// -0 canonicalised to +0), ~expert_id in the low word -> one unsigned compare orders by
// (selection desc, expert id asc), exactly vj_router_sqrtsf_topp's key.
VJ_RF_HD uint64_t rf_make_key(float sel, uint32_t idx) {
    uint32_t b;
    __builtin_memcpy(&b, &sel, 4);
    if (b == 0x80000000u) b = 0u;
    const uint32_t ord = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(~idx);
}

VJ_RF_HD uint32_t rf_key_index(uint64_t key) {
    return ~static_cast<uint32_t>(key);
}

template <int A, int B>
VJ_RF_HD void rf_cex(uint64_t* k) {
    const uint64_t a = k[A];
    const uint64_t b = k[B];
    const bool swap = (a < b);
    k[A] = swap ? b : a;
    k[B] = swap ? a : b;
}

// Fixed descending sorting network for the router's Top-K shapes (K <= 6).
template <int K>
VJ_RF_HD void rf_sort_keys(uint64_t* k) {
    if constexpr (K == 3) {
        rf_cex<0, 1>(k);
        rf_cex<1, 2>(k);
        rf_cex<0, 1>(k);
    } else if constexpr (K == 6) {
        rf_cex<0, 5>(k);
        rf_cex<1, 3>(k);
        rf_cex<2, 4>(k);
        rf_cex<1, 2>(k);
        rf_cex<3, 4>(k);
        rf_cex<0, 3>(k);
        rf_cex<2, 5>(k);
        rf_cex<0, 1>(k);
        rf_cex<2, 3>(k);
        rf_cex<4, 5>(k);
        rf_cex<1, 2>(k);
        rf_cex<3, 4>(k);
    } else {
        VJ_UNROLL
        for (int i = 1; i < K; ++i) {
            VJ_UNROLL
            for (int j = i; j > 0; --j) {
                const uint64_t a = k[j - 1];
                const uint64_t b = k[j];
                const bool swap = (a < b);
                k[j - 1] = swap ? b : a;
                k[j] = swap ? a : b;
            }
        }
    }
}

// Insert one candidate into the lane's descending Top-K list (constant indices -> VGPRs).
template <int K>
VJ_RF_HD void rf_insert_key(uint64_t* k, uint64_t x) {
    VJ_UNROLL
    for (int j = 0; j < K; ++j) {
        const bool swap = (k[j] < x);
        const uint64_t old = k[j];
        k[j] = swap ? x : old;
        x = swap ? old : x;
    }
}

}  // namespace ds41rf
}  // namespace vegajet

#if defined(__HIP__) || defined(__HIPCC__)

namespace vegajet {
namespace ds41rf {
namespace dev {

template <typename T>
using GPtr = T __attribute__((address_space(1)))*;

using U4 = uint32_t __attribute__((ext_vector_type(4)));

constexpr uint32_t kThreads = 256u;
constexpr uint32_t kMaxGroups = 5u;        // ceil(5120 / (256 * 4)) fp32 groups
constexpr uint32_t kMaxGroupsBf16 = 3u;    // ceil(5120 / (256 * 8)) bf16 groups
constexpr uint32_t kMaxRows = 384u;
constexpr int kTopK = 6;

VJ_RF_DEV void mark_status(uint64_t status_va) {
    if (status_va) atomicOr(reinterpret_cast<GPtr<uint32_t>>(status_va), 1u);
}

VJ_RF_DEV float wave_sum64(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

VJ_RF_DEV float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
VJ_RF_DEV float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

VJ_RF_DEV float4 ld_f4_nt(const GPtr<const float> p, uint32_t group) {
    const U4 w = __builtin_nontemporal_load(reinterpret_cast<GPtr<const U4>>(p) + group);
    return __builtin_bit_cast(float4, w);
}

VJ_RF_DEV void st_f4_nt(GPtr<float> p, uint32_t group, float4 v) {
    const U4 w = __builtin_bit_cast(U4, v);
    __builtin_nontemporal_store(w, reinterpret_cast<GPtr<U4>>(p) + group);
}

template <bool kBf16>
VJ_RF_DEV void dot_rows(const uint64_t w_va, const float4* s_fr4, float* s_red, float* lg,
                        uint32_t dim, uint32_t rows, uint32_t wg, uint32_t nwg,
                        uint32_t tid, uint32_t lane, uint32_t wave) {
    const GPtr<const U4> wp128 = reinterpret_cast<GPtr<const U4>>(w_va);
    for (uint32_t r = wg; r < rows; r += nwg) {
        float acc = 0.0f;
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(dim);
        if constexpr (kBf16) {
            const uint32_t groups8 = dim >> 3;
            const size_t row_grp = row_off >> 3;
            VJ_UNROLL
            for (uint32_t p = 0; p < kMaxGroupsBf16; ++p) {
                const uint32_t g = tid + p * kThreads;
                if (g < groups8) {
                    const U4 wv = __builtin_nontemporal_load(wp128 + row_grp + g);
                    const float4 f0 = s_fr4[g * 2u + 0u];
                    const float4 f1 = s_fr4[g * 2u + 1u];
                    acc = rf_dot_fma(bf16_lo(wv.x), f0.x, acc);
                    acc = rf_dot_fma(bf16_hi(wv.x), f0.y, acc);
                    acc = rf_dot_fma(bf16_lo(wv.y), f0.z, acc);
                    acc = rf_dot_fma(bf16_hi(wv.y), f0.w, acc);
                    acc = rf_dot_fma(bf16_lo(wv.z), f1.x, acc);
                    acc = rf_dot_fma(bf16_hi(wv.z), f1.y, acc);
                    acc = rf_dot_fma(bf16_lo(wv.w), f1.z, acc);
                    acc = rf_dot_fma(bf16_hi(wv.w), f1.w, acc);
                }
            }
        } else {
            const uint32_t groups4 = dim >> 2;
            const size_t row_grp = row_off >> 2;
            VJ_UNROLL
            for (uint32_t p = 0; p < kMaxGroups; ++p) {
                const uint32_t g = tid + p * kThreads;
                if (g < groups4) {
                    const U4 wv = __builtin_nontemporal_load(wp128 + row_grp + g);
                    const float4 w4 = __builtin_bit_cast(float4, wv);
                    const float4 f = s_fr4[g];
                    acc = rf_dot_fma(w4.x, f.x, acc);
                    acc = rf_dot_fma(w4.y, f.y, acc);
                    acc = rf_dot_fma(w4.z, f.z, acc);
                    acc = rf_dot_fma(w4.w, f.w, acc);
                }
            }
        }
        acc = wave_sum64(acc);
        if (lane == 0u) s_red[wave] = acc;
        __syncthreads();
        if (tid == 0u) lg[r] = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
        if (r + nwg < rows) __syncthreads();
    }
}

// ---- wave64 DPP / bitonic Top-K merge (same code as vj_router_sqrtsoftplus_topp.hip) ----------
template <uint32_t M>
VJ_RF_DEV uint32_t lane_xor32(uint32_t v) {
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
VJ_RF_DEV uint64_t key_xor(uint64_t k) {
    const uint32_t lo = static_cast<uint32_t>(k);
    const uint32_t hi = static_cast<uint32_t>(k >> 32);
    const uint32_t plo = lane_xor32<M>(lo);
    const uint32_t phi = lane_xor32<M>(hi);
    return (static_cast<uint64_t>(phi) << 32) | static_cast<uint64_t>(plo);
}

template <uint32_t M, int K>
VJ_RF_DEV void merge_stage(uint64_t* k) {
    uint64_t p[K];
    VJ_UNROLL
    for (int c = 0; c < K; ++c) p[c] = key_xor<M>(k[c]);
    VJ_UNROLL
    for (int c = 0; c < K; ++c) {
        const uint64_t b = p[K - 1 - c];
        if (k[c] < b) k[c] = b;
    }
    rf_sort_keys<K>(k);
}

// Agent-coherent scalar load from L2 (the arrival release ensures every logit store reached L2).
VJ_RF_DEV float ld_l2_f32(const GPtr<const float> p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// One wave64 runs the exact sqrtsoftplus + noaux_tc Top-K selection over the prepared logits.
VJ_RF_DEV void topk_wave(const vjds41spec::RouterFusedArgs& a, uint32_t lane) {
    const uint32_t rows = a.rows;
    const uint32_t top_k = a.top_k;
    uint32_t cap = (a.max_experts > 0) ? static_cast<uint32_t>(a.max_experts) : top_k;
    if (cap > top_k) cap = top_k;
    const uint32_t kk = cap < static_cast<uint32_t>(kTopK) ? cap : static_cast<uint32_t>(kTopK);
    const GPtr<const float> lg = reinterpret_cast<GPtr<const float>>(a.lg);
    const GPtr<const float> bias = reinterpret_cast<GPtr<const float>>(a.bias);

    uint64_t key[kTopK];
    VJ_UNROLL
    for (int j = 0; j < kTopK; ++j) key[j] = 0ull;

    // R = ceil(rows / 64) <= 6; g = c * 64 + lane (coalesced expert layout, same as the standalone router).
    VJ_UNROLL
    for (int c = 0; c < static_cast<int>(kMaxRows / 64u); ++c) {
        const uint32_t g = static_cast<uint32_t>(c * 64) + lane;
        if (g < rows) {
            const float z = ld_l2_f32(lg + g) / a.gate_temp;
            const float sigma = vj_sqrtsoftplus(z);
            const float sel = sigma + __builtin_nontemporal_load(bias + g);
            rf_insert_key<kTopK>(key, rf_make_key(sel, g));
        }
    }
    rf_sort_keys<kTopK>(key);

    merge_stage<1u, kTopK>(key);
    merge_stage<2u, kTopK>(key);
    merge_stage<4u, kTopK>(key);
    merge_stage<8u, kTopK>(key);
    merge_stage<16u, kTopK>(key);
    merge_stage<32u, kTopK>(key);

    uint64_t my_key = key[0];
    if (lane == 1u) my_key = key[1];
    if (lane == 2u) my_key = key[2];
    if (lane == 3u) my_key = key[3];
    if (lane == 4u) my_key = key[4];
    if (lane == 5u) my_key = key[5];
    const uint32_t my_idx = rf_key_index(my_key);
    const bool my_live = (lane < kk) && (my_idx < rows);
    const uint32_t safe_idx = my_live ? my_idx : 0u;
    const float zwin = ld_l2_f32(lg + safe_idx) / a.gate_temp;
    const float sraw = vj_sqrtsoftplus(zwin);

    int win_idx[kTopK];
    float win_raw[kTopK];
    VJ_UNROLL
    for (int j = 0; j < kTopK; ++j) {
        const uint32_t ij = rf_key_index(key[j]);
        const bool jv = (static_cast<uint32_t>(j) < kk) && (ij < rows);
        win_idx[j] = jv ? static_cast<int>(ij) : -1;
        const float sj = __shfl(sraw, j, 64);
        win_raw[j] = jv ? sj : 0.0f;
    }

    int ids[kTopK];
    float ws[kTopK];
    (void)vj_router_weights<kTopK>(win_idx, win_raw, static_cast<int>(kk), a.route_scale, a.top_p,
                                   a.min_k, a.renorm_after_top_p, ids, ws);

    if (lane == 0u) {
        GPtr<int32_t> idp = reinterpret_cast<GPtr<int32_t>>(a.ids);
        GPtr<float> wtp = reinterpret_cast<GPtr<float>>(a.wt);
        VJ_UNROLL
        for (int j = 0; j < kTopK; ++j) {
            if (static_cast<uint32_t>(j) < top_k) {
                __builtin_nontemporal_store(ids[j], idp + j);
                __builtin_nontemporal_store(ws[j], wtp + j);
            }
        }
    }
}

VJ_RF_DEV void body(const vjds41spec::RouterFusedArgs& a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wg = blockIdx.x;
    const uint32_t nwg = gridDim.x;
    const uint32_t dim = a.dim;
    const uint32_t lane = tid & 63u;
    const uint32_t wave = tid >> 6;
    if (dim == 0u || dim > 5120u || (dim & 31u) != 0u || a.rows == 0u || a.rows > kMaxRows || a.w_fmt > 1u ||
        a.top_k == 0u || a.top_k > static_cast<uint32_t>(kTopK) || a.top_k > a.rows || a.slot_stride < a.top_k ||
        a.max_experts < 0 || a.max_experts > static_cast<int32_t>(kTopK) ||
        a.x == 0ull || a.gamma == 0ull || a.w == 0ull || a.bias == 0ull || a.fr == 0ull || a.lg == 0ull ||
        a.ids == 0ull || a.wt == 0ull || a.count == 0ull) {
        if (tid == 0u) mark_status(a.status);
        return;
    }

    __shared__ float4 s_fr4[1280];  // 5120 fp32
    __shared__ float s_red[4];
    __shared__ uint32_t s_last;

    const uint32_t rows = a.rows;
    const uint32_t groups = dim >> 2;
    const GPtr<const float> x = reinterpret_cast<GPtr<const float>>(a.x);
    const GPtr<const float> gamma = reinterpret_cast<GPtr<const float>>(a.gamma);
    GPtr<float> fr_out = reinterpret_cast<GPtr<float>>(a.fr);
    GPtr<float> lg = reinterpret_cast<GPtr<float>>(a.lg);

    // Phase 1: vectorised coalesced 128-bit loads -> RMS reduction -> normalise + gamma -> LDS.
    float ss = 0.0f;
    VJ_UNROLL
    for (uint32_t p = 0; p < kMaxGroups; ++p) {
        const uint32_t g = tid + p * kThreads;
        if (g < groups) {
            const float4 xv = ld_f4_nt(x, g);
            ss = rf_dot_fma(xv.x, xv.x, ss);
            ss = rf_dot_fma(xv.y, xv.y, ss);
            ss = rf_dot_fma(xv.z, xv.z, ss);
            ss = rf_dot_fma(xv.w, xv.w, ss);
        }
    }
    ss = wave_sum64(ss);
    if (lane == 0u) s_red[wave] = ss;
    __syncthreads();
    const float total = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    const float inv = rf_rms_inv(total, dim, 1e-20f);
    VJ_UNROLL
    for (uint32_t p = 0; p < kMaxGroups; ++p) {
        const uint32_t g = tid + p * kThreads;
        if (g < groups) {
            const float4 xv = ld_f4_nt(x, g);
            const float4 gv = ld_f4_nt(gamma, g);
            const float4 nv = make_float4(
                rf_norm_elem(xv.x, inv, gv.x),
                rf_norm_elem(xv.y, inv, gv.y),
                rf_norm_elem(xv.z, inv, gv.z),
                rf_norm_elem(xv.w, inv, gv.w));
            s_fr4[g] = nv;
            if (wg == 0u) st_f4_nt(fr_out, g, nv);
        }
    }
    __syncthreads();

    // Phase 2: one row per work-group, coalesced 4/8-column groups, exact router_gemv reduction order.
    if (a.w_fmt == 1u) dot_rows<true>(a.w, s_fr4, s_red, lg, dim, rows, wg, nwg, tid, lane, wave);
    else dot_rows<false>(a.w, s_fr4, s_red, lg, dim, rows, wg, nwg, tid, lane, wave);

    // Publish every row's logit at agent scope, then elect the last-arriving work-group (no spinning).
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (tid == 0u) {
        GPtr<uint32_t> cnt = reinterpret_cast<GPtr<uint32_t>>(a.count);
        const uint32_t old = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (old == nwg - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last != 0u) {
        if (tid == 0u) {
            __hip_atomic_store(reinterpret_cast<GPtr<uint32_t>>(a.count), 0u, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
        }
        if (wave == 0u) topk_wave(a, lane);
    }
}

}  // namespace dev
}  // namespace ds41rf
}  // namespace vegajet

extern "C" __global__ __launch_bounds__(256, 3)
void vj_ds41_router_fused(const vjds41spec::RouterFusedArgs a) {
    vegajet::ds41rf::dev::body(a);
}

#undef VJ_RF_HD
#undef VJ_RF_DEV
#endif  // __HIP__ || __HIPCC__

// ---------------------------------------------------------------------------
// Offline CPU replay of the exact fused kernel order (host C++ unit tests).
// ---------------------------------------------------------------------------
#if !defined(__HIP__) && !defined(__HIPCC__)
namespace vegajet {
namespace ds41rf {

inline void rf_wave_reduce64_host(const float in[256], float out[4]) {
    for (uint32_t w = 0; w < 4u; ++w) {
        float a[64];
        for (uint32_t l = 0; l < 64u; ++l) a[l] = in[w * 64u + l];
        for (uint32_t off = 32u; off != 0u; off >>= 1) {
            float b[64];
            for (uint32_t l = 0; l < 64u; ++l) b[l] = a[l] + a[l ^ off];
            for (uint32_t l = 0; l < 64u; ++l) a[l] = b[l];
        }
        out[w] = a[0];
    }
}

// Replicates vegajet::ds41rf::dev::body's GEMV/logit stage on the host.
inline void rf_gemv_host(const float* x, const float* gamma, const uint8_t* wimg, bool bf16,
                         uint32_t dim, uint32_t rows, float* fr, float* lg) {
    float acc[256] = {};
    const uint32_t groups4 = dim >> 2;
    for (uint32_t p = 0; p < 5u; ++p)
        for (uint32_t tid = 0; tid < 256u; ++tid) {
            const uint32_t g = tid + p * 256u;
            if (g < groups4)
                for (uint32_t k = 0; k < 4u; ++k) {
                    const uint32_t c = g * 4u + k;
                    acc[tid] = rf_dot_fma(x[c], x[c], acc[tid]);
                }
        }
    float wsum[4];
    rf_wave_reduce64_host(acc, wsum);
    const float total = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3]);
    const float inv = rf_rms_inv(total, dim, 1e-20f);
    for (uint32_t c = 0; c < dim; ++c) fr[c] = rf_norm_elem(x[c], inv, gamma[c]);

    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(wimg);
    const float* w32 = reinterpret_cast<const float*>(wimg);
    for (uint32_t r = 0; r < rows; ++r) {
        float a[256] = {};
        const uint64_t base = static_cast<uint64_t>(r) * dim;
        if (bf16) {
            const uint32_t groups8 = dim >> 3;
            for (uint32_t p = 0; p < 3u; ++p)
                for (uint32_t tid = 0; tid < 256u; ++tid) {
                    const uint32_t g = tid + p * 256u;
                    if (g >= groups8) continue;
                    float s = a[tid];
                    for (uint32_t k = 0; k < 8u; ++k) {
                        const uint32_t c = g * 8u + k;
                        s = rf_dot_fma(rf_bf16_to_f32(w16[base + c]), fr[c], s);
                    }
                    a[tid] = s;
                }
        } else {
            for (uint32_t p = 0; p < 5u; ++p)
                for (uint32_t tid = 0; tid < 256u; ++tid) {
                    const uint32_t g = tid + p * 256u;
                    if (g >= groups4) continue;
                    float s = a[tid];
                    for (uint32_t k = 0; k < 4u; ++k) {
                        const uint32_t c = g * 4u + k;
                        s = rf_dot_fma(w32[base + c], fr[c], s);
                    }
                    a[tid] = s;
                }
        }
        float row_sum[4];
        rf_wave_reduce64_host(a, row_sum);
        lg[r] = (row_sum[0] + row_sum[1]) + (row_sum[2] + row_sum[3]);
    }
}

// Replicates the last work-group's wave64 Top-6 selection and vj_router_weights arithmetic.
inline int rf_topk_host(const float* lg, const float* bias, uint32_t rows, uint32_t top_k, uint32_t slot_stride,
                        float gate_temp, float route_scale, float top_p, int min_k, int renorm_after_top_p,
                        int32_t* ids, float* ws, int max_experts = 0) {
    constexpr int K = 6;
    uint32_t cap = (max_experts > 0) ? static_cast<uint32_t>(max_experts) : top_k;
    if (cap > top_k) cap = top_k;
    const uint32_t kk = cap < static_cast<uint32_t>(K) ? cap : static_cast<uint32_t>(K);
    uint64_t lane_k[64][K];
    uint64_t next_k[64][K];
    for (int l = 0; l < 64; ++l) {
        uint64_t key[K];
        for (int j = 0; j < K; ++j) key[j] = 0ull;
        for (uint32_t c = 0; c < static_cast<uint32_t>(rows / 64u + 1u) && c < 6u; ++c) {
            const uint32_t g = c * 64u + static_cast<uint32_t>(l);
            if (g < rows) {
                const float z = lg[g] / gate_temp;
                const float sigma = vj_sqrtsoftplus(z);
                const float sel = sigma + bias[g];
                rf_insert_key<K>(key, rf_make_key(sel, g));
            }
        }
        rf_sort_keys<K>(key);
        for (int j = 0; j < K; ++j) lane_k[l][j] = key[j];
    }
    for (int m = 1; m < 64; m <<= 1) {
        for (int l = 0; l < 64; ++l) {
            uint64_t key[K];
            for (int c = 0; c < K; ++c) {
                const uint64_t a = lane_k[l][c];
                const uint64_t b = lane_k[l ^ m][K - 1 - c];
                key[c] = (a < b) ? b : a;
            }
            rf_sort_keys<K>(key);
            for (int c = 0; c < K; ++c) next_k[l][c] = key[c];
        }
        for (int l = 0; l < 64; ++l)
            for (int c = 0; c < K; ++c) lane_k[l][c] = next_k[l][c];
    }
    int win_idx[K];
    float win_raw[K];
    for (int j = 0; j < K; ++j) {
        const uint32_t ij = rf_key_index(lane_k[0][j]);
        const bool jv = (static_cast<uint32_t>(j) < kk) && (ij < rows);
        win_idx[j] = jv ? static_cast<int>(ij) : -1;
        float s = 0.0f;
        if (jv) {
            const float z = lg[ij] / gate_temp;
            s = vj_sqrtsoftplus(z);
        }
        win_raw[j] = jv ? s : 0.0f;
    }
    int out_ids[K];
    float out_ws[K];
    (void)vj_router_weights<K>(win_idx, win_raw, static_cast<int>(kk), route_scale, top_p, min_k,
                               renorm_after_top_p, out_ids, out_ws);
    for (uint32_t j = 0; j < top_k; ++j) {
        ids[j] = out_ids[j];
        ws[j] = out_ws[j];
    }
    (void)slot_stride;
    return static_cast<int>(kk);
}

}  // namespace ds41rf
}  // namespace vegajet

extern "C" int vj_ds41_router_fused_cpu_run_max_experts(const float* x, const float* gamma, const uint8_t* wimg,
                                                       int bf16, const float* bias, uint32_t dim, uint32_t rows,
                                                       uint32_t top_k, uint32_t slot_stride, float gate_temp,
                                                       float route_scale, float top_p, int min_k,
                                                       int renorm_after_top_p, int max_experts, float* fr,
                                                       float* lg, int32_t* ids, float* ws) {
    using namespace vegajet::ds41rf;
    if (!dim || dim > 5120u || (dim & 31u) || !rows || rows > 384u || !top_k || top_k > 6u || top_k > rows ||
        slot_stride < top_k || max_experts < 0 || max_experts > 6)
        return -1;
    rf_gemv_host(x, gamma, wimg, bf16 != 0, dim, rows, fr, lg);
    return rf_topk_host(lg, bias, rows, top_k, slot_stride, gate_temp, route_scale, top_p, min_k,
                        renorm_after_top_p, ids, ws, max_experts);
}

extern "C" int vj_ds41_router_fused_cpu_run(const float* x, const float* gamma, const uint8_t* wimg, int bf16,
                                            const float* bias, uint32_t dim, uint32_t rows, uint32_t top_k,
                                            uint32_t slot_stride, float gate_temp, float route_scale, float top_p,
                                            int min_k, int renorm_after_top_p, float* fr, float* lg, int32_t* ids,
                                            float* ws) {
    return vj_ds41_router_fused_cpu_run_max_experts(x, gamma, wimg, bf16, bias, dim, rows, top_k, slot_stride,
                                                    gate_temp, route_scale, top_p, min_k, renorm_after_top_p, 0, fr,
                                                    lg, ids, ws);
}
#endif  // host replay

#endif  // VJ_DS41_ROUTER_FUSED_HIP
