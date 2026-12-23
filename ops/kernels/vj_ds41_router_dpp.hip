// SPDX-License-Identifier: AGPL-3.0-only
// vj_ds41_router_dpp.hip -- gfx906 (wave64) DPP + bitonic Top-K router.
//
// Three instantiated shapes, selected by the host at dispatch:
//   vj_ds41_router_top6_kernel       : 384 experts, 6 experts/lane, top-6
//   vj_ds41_router_top3_kernel       : 128 experts, 2 experts/lane, top-3
//   vj_ds41_router_top6_136_kernel   : 136 experts, 3 experts/lane (lanes 0..7) / 2 (lanes 8..63), top-6
//
// Scoring / selection contract (the router numerics, not the surrounding model):
//   z_e     = logit_e / gate_temp
//   sigma_e = sqrt( softplus(z_e) )        softplus = (z > 20) ? z : log1p(exp(z))
//   key_e   = sigma_e + bias_e             noaux_tc: bias steers selection only
//   emit    = ids of the Top-K keys, weights = sigma_ids / (sum(sigma) + 1e-20) * route_scale
//   ties on the selection key are broken toward the lower expert index (bit-exact).
//
// Selection algorithm (replaces K serial wave-argmax loops / ds_bpermute storms):
//   * Every lane builds K packed 64-bit keys for the experts it owns. The high word is the
//     IEEE-754 fp32 selection key mapped to a monotone unsigned order (-0 canonicalised to
//     +0); the low word is ~expert_id, so one unsigned uint64 compare orders by
//     (key desc, id asc) with a single v_cmp_gt_u64.
//   * Each lane sorts its K keys with a fixed 3- or 6-element sorting network (all constant
//     indices -> VGPRs, 0 B private segment).
//   * Six cross-lane bitonic top-K merge stages (xor 1,2,4,8,16,32): partner lists are
//     exchanged word-for-word, each lane forms max(A[i], B[K-1-i]) (bitonic half-cleaner,
//     exact top-K of the union of two sorted K-lists), then re-sorts its K keys.
//     xor 1/2 use v_mov_b32_dpp quad perms (no LDS traffic), xor 4/8/16 use ds_swizzle_b32
//     XOR mode, xor 32 crosses the two 32-lane halves with __shfl_xor.
//   * After 6 stages every lane holds the identical sorted Top-K. The 384/6 and 136/6
//     kernels give lanes 0..K-1 one rank each (parallel rescore + v_readlane sum in the
//     same rank order); 128/3 keeps lane 0 recovery. Both reload the winning logits to
//     recompute the unbiased sigma bit-identically, normalise, scale and write.
//   * 136 experts: each lane owns c*64+lane for c in 0..2, so lanes 0..7 hold 3 experts
//     and lanes 8..63 hold 2; out-of-range slots use the dead key 0 (no LDS/barriers).
//
// ISA contract: 0 B scratch, 0 spills, no LDS, no flat_load/flat_store (all global accesses
// go through __builtin_nontemporal_load/store -> global_load/global_store), no inline-asm
// buffer_load_* or manual s_waitcnt vmcnt(>0).
//
// Offline CPU replay of the identical key/network arithmetic is compiled in when
// VJ_DS41_ROUTER_CPU_EMU is defined (see tests/test_ds41_router_dpp_136.cpp).

#if defined(VJ_DS41_VERIFY_ROUTER_V2_TOP6) || defined(VJ_DS41_ROUTER_CPU_EMU)
#include "ops/kernels/vj_ds41_verify_router_v2.hpp"
#endif

#if defined(VJ_DS41_ROUTER_CPU_EMU)
#include <math.h>
#include <stdint.h>
#include <string.h>
#else
#include <hip/hip_runtime.h>
#include <stdint.h>
#if defined(VJ_DS41_VERIFY_BATCH_TOP6)
#include "ops/kernels/vj_ds41_verify_batch_boundary.hpp"
#endif
#endif

#if defined(VJ_DS41_ROUTER_CPU_EMU)
#define VJ_RTR_DEV inline
#define VJ_RTR_UNROLL
#else
#define VJ_RTR_DEV __device__ __forceinline__
#define VJ_RTR_UNROLL _Pragma("unroll")
#endif

namespace vj_rtr {

// PyTorch F.softplus(beta=1, threshold=20) followed by sqrt: the router score.
VJ_RTR_DEV float sqrtsoftplus(float z) {
    const float sp = (z > 20.0f) ? z : log1pf(expf(z));
    return sqrtf(sp);
}

// Pack (selection key descending, expert id ascending) into one unsigned 64-bit key.
VJ_RTR_DEV uint64_t make_key(float sel, uint32_t idx) {
#if defined(VJ_DS41_ROUTER_CPU_EMU)
    uint32_t b = 0;
    memcpy(&b, &sel, sizeof(b));
#else
    uint32_t b = __float_as_uint(sel);
#endif
    if (b == 0x80000000u) b = 0u;  // canonicalise -0 so it ties with +0
    const uint32_t ord = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(~idx);
}

VJ_RTR_DEV uint32_t key_index(uint64_t key) {
    return ~static_cast<uint32_t>(key);
}

// One compare-exchange of a descending sort: larger key to the lower index.
template <int A, int B>
VJ_RTR_DEV void cex(uint64_t* k) {
    const uint64_t a = k[A];
    const uint64_t b = k[B];
    const bool swap = (a < b);
    k[A] = swap ? b : a;
    k[B] = swap ? a : b;
}

// Fixed sorting networks (every index compile-time -> registers, 0 B private segment).
template <int K>
struct SortNet;

template <>
struct SortNet<3> {
    VJ_RTR_DEV static void run(uint64_t* k) {
        cex<0, 1>(k);
        cex<1, 2>(k);
        cex<0, 1>(k);
    }
};

template <>
struct SortNet<6> {
    VJ_RTR_DEV static void run(uint64_t* k) {
        cex<0, 5>(k);
        cex<1, 3>(k);
        cex<2, 4>(k);
        cex<1, 2>(k);
        cex<3, 4>(k);
        cex<0, 3>(k);
        cex<2, 5>(k);
        cex<0, 1>(k);
        cex<2, 3>(k);
        cex<4, 5>(k);
        cex<1, 2>(k);
        cex<3, 4>(k);
    }
};

}  // namespace vj_rtr

#if !defined(VJ_DS41_ROUTER_CPU_EMU)

namespace vj_rtr {

// Wave64 lane exchange. DPP quad perms cover xor 1/2 with no LDS traffic; ds_swizzle XOR
// mode covers xor 4/8/16 (within the 32-lane half, which preserves bit 5 of the lane id);
// xor 32 crosses the two 32-lane halves with __shfl_xor.
template <uint32_t M>
VJ_RTR_DEV uint32_t lane_xor32(uint32_t v) {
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
VJ_RTR_DEV uint64_t key_xor(uint64_t k) {
    const uint32_t lo = static_cast<uint32_t>(k);
    const uint32_t hi = static_cast<uint32_t>(k >> 32);
    const uint32_t plo = lane_xor32<M>(lo);
    const uint32_t phi = lane_xor32<M>(hi);
    return (static_cast<uint64_t>(phi) << 32) | static_cast<uint64_t>(plo);
}

// One bitonic top-K merge stage between lane and lane ^ M. Both hold sorted Top-K lists;
// C[i] = max(A[i], B[K-1-i]) is the exact top-K of the union, then the fixed network sorts it.
template <uint32_t M, int K>
VJ_RTR_DEV void merge_stage(uint64_t* k) {
    // Pairwise half-cleaner: C[i] = max(A[i], B[K-1-i]). Processing (i, K-1-i)
    // together avoids materialising the full partner list (12 fewer live VGPRs
    // at K=6) while producing the identical bitonic top-K list.
    VJ_RTR_UNROLL
    for (int i = 0; i < K / 2; ++i) {
        const uint64_t a = k[i];
        const uint64_t b = k[K - 1 - i];
        const uint64_t pa = key_xor<M>(b);
        const uint64_t pb = key_xor<M>(a);
        k[i] = (a < pa) ? pa : a;
        k[K - 1 - i] = (b < pb) ? pb : b;
    }
    if constexpr (K % 2) {
        const int m = K / 2;
        const uint64_t a = k[m];
        const uint64_t pa = key_xor<M>(a);
        k[m] = (a < pa) ? pa : a;
    }
    SortNet<K>::run(k);
}

template <int R, int K, int N, bool PARALLEL_WINNERS = false, bool BITCAST_WINNERS = false,
          class Src, class Ids, class Weights>
VJ_RTR_DEV void router_wave(Src __restrict__ logits, Src __restrict__ bias,
                            Ids __restrict__ top_ids, Weights __restrict__ top_w,
                            int tok, int slot_stride, float gate_temp, float route_scale,
                            uint32_t lane, uint32_t logits_stride = N) {
    const auto row = logits + static_cast<size_t>(tok) * logits_stride;

    uint64_t k[K];
    VJ_RTR_UNROLL
    for (int c = 0; c < R; ++c) {
        const uint32_t g = static_cast<uint32_t>(c * 64) + lane;
        if constexpr (N % 64 != 0) {
            if (g >= static_cast<uint32_t>(N)) {
                k[c] = 0ull;  // dead padding key (strictly below every float)
                continue;
            }
        }
        const float z = __builtin_nontemporal_load(row + g) / gate_temp;
        const float sigma = sqrtsoftplus(z);
        const float sel = sigma + __builtin_nontemporal_load(bias + g);
        k[c] = make_key(sel, g);
    }
    VJ_RTR_UNROLL
    for (int c = R; c < K; ++c) k[c] = 0ull;  // dead padding key (strictly below every float)

    SortNet<K>::run(k);

    merge_stage<1u, K>(k);
    merge_stage<2u, K>(k);
    merge_stage<4u, K>(k);
    merge_stage<8u, K>(k);
    merge_stage<16u, K>(k);
    merge_stage<32u, K>(k);

    if constexpr (PARALLEL_WINNERS) {
        // Every lane holds the identical sorted Top-K after the six merge stages.
        // Lanes 0..K-1 each own one rank: select its key, recompute the unbiased
        // sigma in parallel (one sqrtsoftplus copy in the binary) and read the K
        // raw scores with v_readlane in rank order for the exact same sum.
        uint64_t mykey = 0ull;
        VJ_RTR_UNROLL
        for (int j = 0; j < K; ++j)
            if (lane == static_cast<uint32_t>(j)) mykey = k[j];
        const bool active = lane < static_cast<uint32_t>(K);
        int32_t my_id = -1;
        float my_raw = 0.0f;
        if (active) {
            my_id = static_cast<int32_t>(key_index(mykey));
            const float z = __builtin_nontemporal_load(row + my_id) / gate_temp;
            my_raw = sqrtsoftplus(z);
        }
        float sum = 0.0f;
        VJ_RTR_UNROLL
        for (int j = 0; j < K; ++j)
            sum += __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(my_raw), j));
        const float denom = sum + 1e-20f;
        if (active && static_cast<int>(lane) < slot_stride) {
            const auto orow = top_ids + static_cast<size_t>(tok) * static_cast<size_t>(slot_stride);
            const auto wrow = top_w + static_cast<size_t>(tok) * static_cast<size_t>(slot_stride);
            __builtin_nontemporal_store(my_id, orow + lane);
            __builtin_nontemporal_store((my_raw / denom) * route_scale, wrow + lane);
        }
    } else if (lane == 0u) {
        int32_t ids[K];
        float raw[K];
        float sum = 0.0f;
        VJ_RTR_UNROLL
        for (int j = 0; j < K; ++j) {
            const int32_t idx = static_cast<int32_t>(key_index(k[j]));
            ids[j] = idx;
            // Reload the winning logit and recompute the unbiased sigma: the identical
            // expression used for the selection key, so the weight is bit-exact.
            const float z = __builtin_nontemporal_load(row + idx) / gate_temp;
            const float s = sqrtsoftplus(z);
            raw[j] = s;
            sum += s;
        }
        const float denom = sum + 1e-20f;
        int32_t* orow = top_ids + static_cast<size_t>(tok) * static_cast<size_t>(slot_stride);
        float* wrow = top_w + static_cast<size_t>(tok) * static_cast<size_t>(slot_stride);
        VJ_RTR_UNROLL
        for (int j = 0; j < K; ++j) {
            __builtin_nontemporal_store(ids[j], orow + j);
            __builtin_nontemporal_store((raw[j] / denom) * route_scale, wrow + j);
        }
    }
}

}  // namespace vj_rtr

#if defined(VJ_DS41_ROUTER_DPP_BODY_ONLY)
// Only the shared wave routine is needed by the raw router object.
#elif defined(VJ_DS41_VERIFY_ROUTER_V2_TOP6)
extern "C" __global__ __launch_bounds__(64, 8)
void vj_ds41_verify_router_top6_v2(const vjds41routerv2::Top6Args a) {
    using namespace vjds41routerv2;
    const uint32_t tok = blockIdx.x, lane = threadIdx.x;
    if (tok >= a.M || a.M < kMinM || a.M > kMaxM || a.logits_stride != kLogitsStride || a.slot_stride < 6u) return;
    using Src = const float __attribute__((address_space(1)))*;
    using Ids = int32_t __attribute__((address_space(1)))*;
    using Weights = float __attribute__((address_space(1)))*;
    vj_rtr::router_wave<3, 6, kRows, true, true>(reinterpret_cast<Src>(a.logits),
        reinterpret_cast<Src>(a.bias), reinterpret_cast<Ids>(a.ids), reinterpret_cast<Weights>(a.weights),
        tok, a.slot_stride, a.gate_temp, a.route_scale, lane, kLogitsStride);
    if (lane == 0 && a.k_eff) __builtin_nontemporal_store(6, reinterpret_cast<Ids>(a.k_eff) + tok);
}
#elif defined(VJ_DS41_VERIFY_BATCH_TOP6)
extern "C" __global__ __launch_bounds__(64, 8)
void vj_ds41_verify_router_top6_136(const vjds41batch::RouterTop6Args a) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= a.M || a.logits_stride < 136u || a.slot_stride < 6) return;
    using Src = const float __attribute__((address_space(1)))*;
    using Ids = int32_t __attribute__((address_space(1)))*;
    using Weights = float __attribute__((address_space(1)))*;
    vj_rtr::router_wave<3, 6, 136, true>(reinterpret_cast<Src>(a.logits),
        reinterpret_cast<Src>(a.bias), reinterpret_cast<Ids>(a.ids),
        reinterpret_cast<Weights>(a.weights), tok, a.slot_stride, a.gate_temp, a.route_scale,
        static_cast<uint32_t>(threadIdx.x), a.logits_stride);
}
#else
extern "C" __global__ __launch_bounds__(64, 6)
void vj_ds41_router_top6_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                int32_t* __restrict__ top_ids, float* __restrict__ top_w,
                                int n_tokens, int slot_stride, float gate_temp, float route_scale) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= n_tokens) return;
    vj_rtr::router_wave<6, 6, 384, true>(logits, bias, top_ids, top_w, tok, slot_stride,
                                        gate_temp, route_scale, static_cast<uint32_t>(threadIdx.x));
}

extern "C" __global__ __launch_bounds__(64, 8)
void vj_ds41_router_top6_136_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                    int32_t* __restrict__ top_ids, float* __restrict__ top_w,
                                    int n_tokens, int slot_stride, float gate_temp, float route_scale) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= n_tokens) return;
    vj_rtr::router_wave<3, 6, 136, true>(logits, bias, top_ids, top_w, tok, slot_stride,
                                        gate_temp, route_scale, static_cast<uint32_t>(threadIdx.x));
}

extern "C" __global__ __launch_bounds__(64, 6)
void vj_ds41_router_top3_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                int32_t* __restrict__ top_ids, float* __restrict__ top_w,
                                int n_tokens, int slot_stride, float gate_temp, float route_scale) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= n_tokens) return;
    vj_rtr::router_wave<2, 3, 128>(logits, bias, top_ids, top_w, tok, slot_stride,
                                   gate_temp, route_scale, static_cast<uint32_t>(threadIdx.x));
}
#endif

#else  // VJ_DS41_ROUTER_CPU_EMU

// ---------------------------------------------------------------------------
// CPU replay of the exact waveform: same key packing, same fixed sorting networks, same
// six bitonic merge stages (partner = lane ^ M). Used by the offline parity harness.
// ---------------------------------------------------------------------------
template <int R, int K, int N>
static void router_wave_cpu(const float* __restrict__ logits, const float* __restrict__ bias,
                            int32_t* __restrict__ top_ids, float* __restrict__ top_w,
                            int tok, int slot_stride, float gate_temp, float route_scale, uint32_t logits_stride = N) {
    uint64_t lane_k[64][K];
    uint64_t next_k[64][K];

    for (int l = 0; l < 64; ++l) {
        uint64_t k[K];
        for (int c = 0; c < R; ++c) {
            const uint32_t g = static_cast<uint32_t>(c * 64 + l);
            if constexpr (N % 64 != 0) {
                if (g >= static_cast<uint32_t>(N)) {
                    k[c] = 0ull;
                    continue;
                }
            }
            const float z = logits[static_cast<size_t>(tok) * logits_stride + g] / gate_temp;
            const float sigma = vj_rtr::sqrtsoftplus(z);
            const float sel = sigma + bias[g];
            k[c] = vj_rtr::make_key(sel, g);
        }
        for (int c = R; c < K; ++c) k[c] = 0ull;
        vj_rtr::SortNet<K>::run(k);
        for (int c = 0; c < K; ++c) lane_k[l][c] = k[c];
    }

    for (int m = 1; m < 64; m <<= 1) {
        for (int l = 0; l < 64; ++l) {
            uint64_t k[K];
            for (int c = 0; c < K; ++c) {
                const uint64_t a = lane_k[l][c];
                const uint64_t b = lane_k[l ^ m][K - 1 - c];
                k[c] = (a < b) ? b : a;
            }
            vj_rtr::SortNet<K>::run(k);
            for (int c = 0; c < K; ++c) next_k[l][c] = k[c];
        }
        for (int l = 0; l < 64; ++l)
            for (int c = 0; c < K; ++c) lane_k[l][c] = next_k[l][c];
    }

    int32_t ids[K];
    float raw[K];
    float sum = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int32_t idx = static_cast<int32_t>(vj_rtr::key_index(lane_k[0][j]));
        ids[j] = idx;
        const float z = logits[static_cast<size_t>(tok) * logits_stride + idx] / gate_temp;
        const float s = vj_rtr::sqrtsoftplus(z);
        raw[j] = s;
        sum += s;
    }
    const float denom = sum + 1e-20f;
    int32_t* orow = top_ids + static_cast<size_t>(tok) * static_cast<size_t>(slot_stride);
    float* wrow = top_w + static_cast<size_t>(tok) * static_cast<size_t>(slot_stride);
    for (int j = 0; j < K; ++j) {
        orow[j] = ids[j];
        wrow[j] = (raw[j] / denom) * route_scale;
    }
}

extern "C" int vj_ds41_router_dpp_cpu_run(int n_experts, int top_k, const float* logits,
                                          const float* bias, int n_tokens, int slot_stride,
                                          float gate_temp, float route_scale, int32_t* out_ids,
                                          float* out_w) {
    if (n_experts == 384 && top_k == 6) {
        for (int t = 0; t < n_tokens; ++t)
            router_wave_cpu<6, 6, 384>(logits, bias, out_ids, out_w, t, slot_stride,
                                       gate_temp, route_scale);
        return 0;
    }
    if (n_experts == 128 && top_k == 3) {
        for (int t = 0; t < n_tokens; ++t)
            router_wave_cpu<2, 3, 128>(logits, bias, out_ids, out_w, t, slot_stride,
                                       gate_temp, route_scale);
        return 0;
    }
    if (n_experts == 136 && top_k == 6) {
        for (int t = 0; t < n_tokens; ++t)
            router_wave_cpu<3, 6, 136>(logits, bias, out_ids, out_w, t, slot_stride,
                                       gate_temp, route_scale);
        return 0;
    }
    return -1;
}

extern "C" int vj_ds41_verify_router_top6_136_cpu_run(const float* logits, const float* bias, int M,
                                                      int slot_stride, uint32_t logits_stride,
                                                      float gate_temp, float route_scale, int32_t* ids, float* weights) {
    if (M < 2 || M > 6 || slot_stride < 6 || logits_stride < 136u) return -1;
    for (int m = 0; m < M; ++m)
        router_wave_cpu<3, 6, 136>(logits, bias, ids, weights, m, slot_stride, gate_temp, route_scale, logits_stride);
    return 0;
}

[[maybe_unused]] static bool vj_ds41_verify_router_top6_v2_cpu_run(vjds41routerv2::Top6Args a) {
    using namespace vjds41routerv2;
    if (a.logits_stride != kLogitsStride || a.M < kMinM || a.M > kMaxM || a.slot_stride < 6u) return false;
    for (uint32_t m = 0; m < a.M; ++m) {
        router_wave_cpu<3, 6, kRows>(reinterpret_cast<const float*>(a.logits), reinterpret_cast<const float*>(a.bias),
            reinterpret_cast<int32_t*>(a.ids), reinterpret_cast<float*>(a.weights), m, a.slot_stride,
            a.gate_temp, a.route_scale, kLogitsStride);
        if (a.k_eff) reinterpret_cast<int32_t*>(a.k_eff)[m] = 6;
    }
    return true;
}
#endif  // VJ_DS41_ROUTER_CPU_EMU
