// vj_router_sqrtsoftplus_topp.hip
//
// DeepSeek-V4.1-Flash-1214 router for gfx906 (MI50, wave64):
//   sqrtsoftplus scoring  ->  noaux_tc bias selection  ->  norm_topk_prob renormalisation
//   ->  route_scale  ->  optional Nucleus Top-p tail-skip  ->  Top-K ids/weights
// plus the swiglu_limit=10.0 clamp helper for the vj_moe_dot8.hip SwiGLU sites.
//
// Scope (deliberate): this is the DS41 *delta only*. It does not touch, rebuild or
// replace the base 4-stream Sinkhorn mHC kernel (vj_hc_mix) or the gate GEMV -- the
// logits arrive pre-computed and this kernel applies the gate_temp divide itself, so the
// split is numerically transparent (MATH_SPEC.md sec 7).
//
// Design:
//   * R3/K6: one token row per workgroup, with three waves scoring its expert bands
//     in parallel. Wave-local Top-8 and a single LDS handoff feed the final Wave64 merge.
//   * Other shapes: one wave64 per token, 4 tokens per block. Register Top-K,
//     no scratch or LDS: each lane owns R = ceil(n_experts/64) experts
//     in coalesced c*64+lane order (R <= 6 -> up to 384 experts), packed as uint64
//     (key desc, id asc) keys. A fixed local sorting network plus six cross-lane DPP /
//     bitonic merge stages yields the identical global Top-K in every lane; winners are
//     re-scored in parallel on lanes 0..K-1 and feed the unchanged vj_router_weights().
//   * The selection key is sigma + bias; the emitted weight is the unbiased sigma
//     (noaux_tc, model.py:824-825).
//   * Nucleus Top-p is opt-in (top_p_threshold <= 0 disables it) and zero-fills the tail
//     so the downstream 8-slot unrolled MoE loop needs one predicate, not an ABI change.
//
// Build (offline, compile-only, no GPU):
//   /opt/rocm/bin/hipcc -offload-arch=gfx906 -O3 -c vj_router_sqrtsoftplus_topp.hip \
//       -o vj_router.obj
//
// Equations: MATH_SPEC.md. Shared math: vj_router_math.h. Audit: REPORT.md.

#include <hip/hip_runtime.h>

#include "vj_router_r3k6.h"

#ifdef VJ_ROUTER_FUSE_LOGITS
#define VJ_DS41_ROUTER_LOGITS_DEVICE_ONLY
#include "vj_ds41_router_gemv.hip"
#undef VJ_DS41_ROUTER_LOGITS_DEVICE_ONLY
#endif

// ---------------------------------------------------------------------------
// Wave64 DPP + bitonic Top-K selection on gfx906.
//
// Replaces the serial K-round shuffle argmax / retire loop (and its non-coalesced
// lane*R+c loads) with the same algorithm as ops/kernels/vj_ds41_router_dpp.hip,
// generalised to the non-specialized (R, K) variants below:
//   * lane l owns experts c*64 + l (coalesced 256 B loads per c, no float4 padding waste)
//     and packs (selection key descending, expert id ascending) into one uint64 key.
//   * a fixed sorting network sorts each lane's candidates; six cross-lane bitonic
//     merge stages (DPP quad perm for xor 1/2, ds_swizzle for xor 4/8/16, shfl for xor 32)
//     leave every lane with the identical sorted global Top-K.
//   * lanes 0..K-1 then recompute the unbiased sigma for one winning logit each in
//     parallel (one sqrtsoftplus copy in the binary, not K) and lane 0 runs the shared
//     vj_router_weights() arithmetic unchanged, so ids / weights / top-p stay bit-exact.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint64_t vj_rtr_make_key(float sel, uint32_t idx) {
    return vj_r3k6::key(sel, idx);
}

__device__ __noinline__ float vj_rtr_sqrtsoftplus_call(float a) {
    return vj_sqrtsoftplus(a);
}

__device__ __forceinline__ uint32_t vj_rtr_key_index(uint64_t key) {
    return vj_r3k6::expert(key);
}

template <int A, int B>
__device__ __forceinline__ void vj_rtr_cex(uint64_t* k) {
    const uint64_t a = k[A];
    const uint64_t b = k[B];
    const bool swap = (a < b);
    k[A] = swap ? b : a;
    k[B] = swap ? a : b;
}

template <int K>
__device__ __forceinline__ void vj_rtr_sort_keys(uint64_t* k) {
    if constexpr (K == 3) {
        vj_rtr_cex<0, 1>(k);
        vj_rtr_cex<1, 2>(k);
        vj_rtr_cex<0, 1>(k);
    } else if constexpr (K == 6) {
        vj_rtr_cex<0, 5>(k);
        vj_rtr_cex<1, 3>(k);
        vj_rtr_cex<2, 4>(k);
        vj_rtr_cex<1, 2>(k);
        vj_rtr_cex<3, 4>(k);
        vj_rtr_cex<0, 3>(k);
        vj_rtr_cex<2, 5>(k);
        vj_rtr_cex<0, 1>(k);
        vj_rtr_cex<2, 3>(k);
        vj_rtr_cex<4, 5>(k);
        vj_rtr_cex<1, 2>(k);
        vj_rtr_cex<3, 4>(k);
    } else {
        // Insertion network for the optional EXTRA_K shapes (all indices constant after unroll).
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

template <int K>
__device__ __forceinline__ void vj_rtr_insert_key(uint64_t* k, uint64_t x) {
    VJ_UNROLL
    for (int j = 0; j < K; ++j) {
        const bool swap = (k[j] < x);
        const uint64_t old = k[j];
        k[j] = swap ? x : old;
        x = swap ? old : x;
    }
}

template <uint32_t M>
__device__ __forceinline__ uint32_t vj_rtr_lane_xor32(uint32_t v) {
    if constexpr (M == 1u) {
        return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0xB1, 0xF, 0xF, true));
    } else if constexpr (M == 2u) {
        return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0x4E, 0xF, 0xF, true));
    } else if constexpr (M < 32u) {
        return static_cast<uint32_t>(
            __builtin_amdgcn_ds_swizzle(static_cast<int>(v), static_cast<int>((M << 10) | 0x1Fu)));
    } else {
        return static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), M, VJ_ROUTER_WAVE));
    }
}

template <uint32_t M>
__device__ __forceinline__ uint64_t vj_rtr_key_xor(uint64_t k) {
    const uint32_t lo = static_cast<uint32_t>(k);
    const uint32_t hi = static_cast<uint32_t>(k >> 32);
    const uint32_t plo = vj_rtr_lane_xor32<M>(lo);
    const uint32_t phi = vj_rtr_lane_xor32<M>(hi);
    return (static_cast<uint64_t>(phi) << 32) | static_cast<uint64_t>(plo);
}

template <uint32_t M, int K>
__device__ __forceinline__ void vj_rtr_merge_stage(uint64_t* k) {
    uint64_t p[K];
    VJ_UNROLL
    for (int c = 0; c < K; ++c) p[c] = vj_rtr_key_xor<M>(k[c]);
    VJ_UNROLL
    for (int c = 0; c < K; ++c) {
        const uint64_t b = p[K - 1 - c];
        if (k[c] < b) k[c] = b;
    }
    vj_rtr_sort_keys<K>(k);
}

// ---------------------------------------------------------------------------
// Per-wave body. Mirrors vj_router_wave_host() in vj_router_math.h line for line, with
// real lanes instead of a serial loop.
//   R = experts per lane (ceil(n_experts / 64))
//   K = top_k, compile-time so ids/weights stay in VGPRs with constant indices
// ---------------------------------------------------------------------------
template <int R, int K>
__device__ __forceinline__ void vj_router_body(
    const float* __restrict__ logits,    // [n_tokens, logits_stride]
    const float* __restrict__ bias,      // [n_experts]  noaux_tc e_score_correction_bias
    int32_t* __restrict__ top_ids,       // [n_tokens, slot_stride]
    float*   __restrict__ top_w,         // [n_tokens, slot_stride]
    int32_t* __restrict__ k_eff_out,     // [n_tokens]   emitted experts after top-p
    int n_tokens, int n_experts, int top_k, int slot_stride,
    float gate_temp, float route_scale,
    float top_p_threshold, int min_k, int renorm_after_top_p) {
    const int lane = static_cast<int>(threadIdx.x) & (VJ_ROUTER_WAVE - 1);
#ifdef VJ_DSPARK_V4_ROUTER_ROW
    // Each wave already has the scalar router descriptor of its token.
    const int tok = 0;
#else
    const int wave = static_cast<int>(threadIdx.x) / VJ_ROUTER_WAVE;
    const int tok = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) / VJ_ROUTER_WAVE) + wave;
#endif
    if (tok >= n_tokens) return;

    const float* lg = logits + vj_router_row_offset(n_experts, tok);
    const uint32_t n_exp_u = vj_router_experts(n_experts);
    const uint32_t lane_u = static_cast<uint32_t>(lane);

    // Per-lane candidate keys: coalesced expert layout g = c * 64 + lane.
    uint64_t key[K];
    VJ_UNROLL
    for (int c = 0; c < K; ++c) key[c] = 0ull;
    VJ_UNROLL
    for (int c = 0; c < R; ++c) {
        const uint32_t g = static_cast<uint32_t>(c * VJ_ROUTER_WAVE) + lane_u;
        const bool valid = (g < n_exp_u);
        const uint32_t gi = valid ? g : 0u;
        const float z = __builtin_nontemporal_load(lg + gi) / gate_temp;
        const float sigma = vj_rtr_sqrtsoftplus_call(z);
        const float sel = sigma + __builtin_nontemporal_load(bias + gi);
        const uint64_t kk = valid ? vj_rtr_make_key(sel, g) : 0ull;
        if constexpr (R <= K) {
            key[c] = kk;
        } else {
            vj_rtr_insert_key<K>(key, kk);
        }
    }
    if constexpr (R <= K) vj_rtr_sort_keys<K>(key);

    vj_rtr_merge_stage<1u, K>(key);
    vj_rtr_merge_stage<2u, K>(key);
    vj_rtr_merge_stage<4u, K>(key);
    vj_rtr_merge_stage<8u, K>(key);
    vj_rtr_merge_stage<16u, K>(key);
    vj_rtr_merge_stage<32u, K>(key);

    const int kk = (top_k < K) ? top_k : K;

    // Lane j < K recomputes the unbiased sigma of winner j in parallel; one sqrtsoftplus
    // copy in the binary. Constant-index extraction keeps key[] entirely in VGPRs.
    uint64_t my_key = key[0];
    if constexpr (K > 1) { if (lane_u == 1u) my_key = key[1]; }
    if constexpr (K > 2) { if (lane_u == 2u) my_key = key[2]; }
    if constexpr (K > 3) { if (lane_u == 3u) my_key = key[3]; }
    if constexpr (K > 4) { if (lane_u == 4u) my_key = key[4]; }
    if constexpr (K > 5) { if (lane_u == 5u) my_key = key[5]; }
    if constexpr (K > 6) { if (lane_u == 6u) my_key = key[6]; }
    if constexpr (K > 7) { if (lane_u == 7u) my_key = key[7]; }
    const uint32_t my_idx = vj_rtr_key_index(my_key);
    const bool my_live = (lane_u < static_cast<uint32_t>(kk)) && (my_idx < n_exp_u);
    const uint32_t safe_idx = my_live ? my_idx : 0u;
    const float zwin = __builtin_nontemporal_load(lg + safe_idx) / gate_temp;
    const float sraw = vj_rtr_sqrtsoftplus_call(zwin);

    int   win_idx[K];
    float win_raw[K];
    VJ_UNROLL
    for (int j = 0; j < K; ++j) {
        const uint32_t ij = vj_rtr_key_index(key[j]);
        const bool jv = (j < kk) && (ij < n_exp_u);
        win_idx[j] = jv ? static_cast<int>(ij) : -1;
        const float sj = __shfl(sraw, j, VJ_ROUTER_WAVE);
        win_raw[j] = jv ? sj : 0.0f;
    }

    int   ids[K];
    float ws[K];
    const int ke = vj_router_weights<K>(win_idx, win_raw, kk, route_scale, top_p_threshold,
                                        min_k, renorm_after_top_p, ids, ws);

    // Every lane holds identical ids/ws, so one lane writes. The remaining slots keep
    // id=-1/w=0 so an 8-slot downstream loop stays branch-free in shape.
    if (lane == 0) {
        int32_t* id_row = top_ids + static_cast<size_t>(tok) * static_cast<size_t>(slot_stride);
        float*   w_row = top_w + static_cast<size_t>(tok) * static_cast<size_t>(slot_stride);
        VJ_UNROLL
        for (int j = 0; j < K; ++j) {
            if (j < slot_stride) {
                id_row[j] = static_cast<int32_t>(ids[j]);
                w_row[j] = ws[j];
            }
        }
        k_eff_out[tok] = static_cast<int32_t>(ke);
    }
}

// ---------------------------------------------------------------------------
// Instantiated shapes.
//
// R covers every n_experts <= 384:  R1 64, R2 128, R3 160/192, R4 256, R5 320, R6 384.
// K covers the two top_k values this checkpoint uses: 3 (dspark/MTP, 128 experts) and
// 6 (backbone, 384 experts) -- model.py:142-149.
//
// Adding a shape is one instantiation + one dispatcher case. Define
// VJ_ROUTER_EXTRA_K to additionally build K in {1,2,4,5,7,8}; they are omitted by default
// so the code-object gate manifest only carries kernels this model can reach.
// ---------------------------------------------------------------------------

// ---- object split (gfx906 gate: every code object must stay < 24,576 B of .text) ---------------------------
// Default build carries all 12 (R,K) kernels (legacy single object, ~181 KB, FAILS the gate). Build one object per
// variant with -DVJ_ROUTER_ONLY_R=<1..6> -DVJ_ROUTER_ONLY_K=<3|6>  ->  vj_router_r<R>k<K>.hsaco. The host launcher of
// a variant object serves only that (R,K) and returns -2 for every other shape: the loader picks the object.
#ifndef VJ_ROUTER_ONLY_R
#define VJ_ROUTER_ONLY_R 0
#endif
#ifndef VJ_ROUTER_ONLY_K
#define VJ_ROUTER_ONLY_K 0
#endif
#define VJ_ROUTER_WANT(R, K) ((VJ_ROUTER_ONLY_R == 0 || VJ_ROUTER_ONLY_R == (R)) && (VJ_ROUTER_ONLY_K == 0 || VJ_ROUTER_ONLY_K == (K)))

#define VJ_ROUTER_KERNEL(R, K)                                                          \
    extern "C" __global__ __launch_bounds__(256, 5)                                     \
    void vj_router_sqrtsf_topp_r##R##k##K(                                              \
        const float* __restrict__ logits, const float* __restrict__ bias,               \
        int32_t* __restrict__ top_ids, float* __restrict__ top_w,                       \
        int32_t* __restrict__ k_eff_out, int n_tokens, int n_experts, int top_k,        \
        int slot_stride, float gate_temp, float route_scale, float top_p_threshold,     \
        int min_k, int renorm_after_top_p) {                                            \
        vj_router_body<R, K>(logits, bias, top_ids, top_w, k_eff_out, n_tokens,         \
                             n_experts, top_k, slot_stride, gate_temp, route_scale,     \
                             top_p_threshold, min_k, renorm_after_top_p);               \
    }

#if VJ_ROUTER_WANT(1, 3)
VJ_ROUTER_KERNEL(1, 3)
#endif
#if VJ_ROUTER_WANT(1, 6)
VJ_ROUTER_KERNEL(1, 6)
#endif
#if VJ_ROUTER_WANT(2, 3)
VJ_ROUTER_KERNEL(2, 3)
#endif
#if VJ_ROUTER_WANT(2, 6)
VJ_ROUTER_KERNEL(2, 6)
#endif
#if VJ_ROUTER_WANT(3, 3)
VJ_ROUTER_KERNEL(3, 3)
#endif
#if VJ_ROUTER_WANT(3, 6)
namespace {
struct R3K6Wave {
    using Value = uint64_t;

    template <unsigned Distance, unsigned AscendingBit>
    __device__ __forceinline__ static Value exchange(Value x) {
        const Value y = vj_rtr_key_xor<Distance>(x);
        const bool high = vj_r3k6::take_high<Distance, AscendingBit>(threadIdx.x);
        return ((x < y) == high) ? y : x;
    }

    template <unsigned Distance>
    __device__ __forceinline__ static Value peer_max(Value x) {
        const Value y = vj_rtr_key_xor<Distance>(x);
        return x < y ? y : x;
    }
};
}  // namespace

// Shared selector. The fused producer has a fourth wave: it participates in the
// handoff barrier but does not score experts or enter the final merge.
template <bool ExtraWave, typename CF, typename I, typename F>
__device__ __forceinline__ void vj_r3k6_select(
    CF __restrict__ logits, CF __restrict__ bias,
    I __restrict__ top_ids, F __restrict__ top_w,
    I __restrict__ k_eff_out, uint32_t tok, int n_experts, int top_k,
    int slot_stride, float gate_temp, float route_scale, float top_p_threshold,
    int min_k, int renorm_after_top_p, float* raw, uint64_t* lists) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (VJ_ROUTER_WAVE - 1);
    const uint32_t wave = tid / VJ_ROUTER_WAVE;
    const uint32_t n_exp = vj_router_experts(n_experts);
    if (!ExtraWave || __builtin_amdgcn_readfirstlane(wave) < 3u) {
        const bool live = tid < n_exp;
        const uint32_t safe = live ? tid : 0u;
        // Token offsets are not lane offsets: they can exceed 24/32 bits.
        const CF lg = logits + vj_router_row_offset(n_experts, tok);
        const float z = __builtin_nontemporal_load(lg + safe) / gate_temp;
        const float sel_bias = __builtin_nontemporal_load(bias + safe);
        const float sigma = vj_sqrtsoftplus(z);
        raw[tid] = sigma;
        const uint64_t local = live ? vj_r3k6::key(sigma + sel_bias, tid) : 0ull;
        const uint64_t best = vj_r3k6::shortlist<R3K6Wave>(local);
        if (lane < vj_r3k6::kKeep) lists[wave * vj_r3k6::kKeep + lane] = best;
    }
    __syncthreads();

    if (__builtin_amdgcn_readfirstlane(wave) == 0) {
        const uint64_t entry = lane < 3 * vj_r3k6::kKeep ? lists[lane] : 0ull;
        const uint64_t picked = vj_r3k6::finish<R3K6Wave>(entry);
        const uint32_t idx = vj_r3k6::expert(picked);
        const int kk = top_k < vj_r3k6::kTopK ? top_k : vj_r3k6::kTopK;
        const bool active = static_cast<int>(lane) < kk;
        const bool emit = active && idx < n_exp;
        const int my_id = emit ? static_cast<int>(idx) : -1;
        const float my_raw = emit ? raw[idx] : 0.0f;
        float win_raw[vj_r3k6::kTopK];
        VJ_UNROLL
        for (int j = 0; j < vj_r3k6::kTopK; ++j) {
            win_raw[j] = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(my_raw), j));
        }
        const float denom = vj_router_weight_denom<vj_r3k6::kTopK>(win_raw, kk);
        const float my_w = active ? vj_router_weight(my_raw, denom, route_scale) : 0.0f;
        const size_t out = static_cast<size_t>(tok) * static_cast<size_t>(slot_stride);
        if (!(top_p_threshold > 0.0f)) {
            if (lane < vj_r3k6::kTopK && static_cast<int>(lane) < slot_stride) {
                top_ids[out + lane] = my_id;
                top_w[out + lane] = my_w;
            }
            if (lane == 0) k_eff_out[tok] = kk;
        } else {
            int win_idx[vj_r3k6::kTopK];
            float win_w[vj_r3k6::kTopK];
            VJ_UNROLL
            for (int j = 0; j < vj_r3k6::kTopK; ++j) {
                win_idx[j] = __builtin_amdgcn_readlane(my_id, j);
                win_w[j] = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(my_w), j));
            }
            if (lane == 0) {
                int ids[vj_r3k6::kTopK];
                float ws[vj_r3k6::kTopK];
                const int ke = vj_router_finish_weights<vj_r3k6::kTopK>(win_idx, win_w, kk, route_scale,
                    top_p_threshold, min_k, renorm_after_top_p, ids, ws);
                VJ_UNROLL
                for (int j = 0; j < vj_r3k6::kTopK; ++j) {
                    if (j < slot_stride) {
                        top_ids[out + j] = ids[j];
                        top_w[out + j] = ws[j];
                    }
                }
                k_eff_out[tok] = ke;
            }
        }
    }
    // Let the compiler drain global writes before exit. No inter-WG rendezvous.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

#ifndef VJ_ROUTER_FUSE_LOGITS
// One independent WG per token, with exactly three scoring waves.
extern "C" __global__ __launch_bounds__(vj_r3k6::kThreads, 5)
void vj_router_sqrtsf_topp_r3k6(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int32_t* __restrict__ top_ids, float* __restrict__ top_w,
    int32_t* __restrict__ k_eff_out, int n_tokens, int n_experts, int top_k,
    int slot_stride, float gate_temp, float route_scale, float top_p_threshold,
    int min_k, int renorm_after_top_p) {
    const uint32_t tok = blockIdx.x;
    if (blockDim.x != vj_r3k6::kThreads || tok >= static_cast<uint32_t>(n_tokens)) return;
    __shared__ float raw[vj_r3k6::kThreads];
    __shared__ uint64_t lists[3 * vj_r3k6::kKeep];
    vj_r3k6_select<false>(logits, bias, top_ids, top_w, k_eff_out, tok, n_experts, top_k,
                         slot_stride, gate_temp, route_scale, top_p_threshold, min_k, renorm_after_top_p, raw, lists);
}
#else
// Launch the compact producer grid. Each WG releases its logits before arriving;
// only the last arrival reads the complete row and scores it. No WG ever spins.
extern "C" __global__ __launch_bounds__(256, 5)
#ifdef VJ_ROUTER_VERIFY_ROWS
void vj_ds41_verify_router_r3k6(vjds41spec::RouterLogitsR3K6Args a) {
    // Same x-grid and last-arrival protocol, independent row and counter per y slice.
    const uint32_t m = blockIdx.y;
    a.logits.x += m * a.logits.dim * 4u;
    a.logits.y += m * a.logits.rows * 4u;
    a.ids += m * vj_r3k6::kTopK * 4u;
    a.wt += m * vj_r3k6::kTopK * 4u;
    a.k_eff += m * 4u;
    a.count += m * 4u;
#else
void vj_ds41_router_logits_r3k6(vjds41spec::RouterLogitsR3K6Args a) {
#endif
    using namespace vegajet::ds41rg::dev;
    __shared__ float raw[vj_r3k6::kThreads];
    __shared__ uint64_t lists[3 * vj_r3k6::kKeep];
    __shared__ uint32_t last;
    const auto& g = a.logits;
    const uint32_t wgs = gridDim.x;
    if (blockDim.x != 256u || g.rows <= 128u || g.rows > vj_r3k6::kThreads || !g.dim || g.dim > 5120u ||
        (g.dim & 31u) || g.w_fmt > 1u || !g.x || !g.w || !g.y || !a.count || !a.bias || !a.ids || !a.wt || !a.k_eff ||
        wgs != vjds41spec::router_logits_r3k6_wgs(g.rows, g.dim, g.w_fmt == 1u, g.flags & 1u)) {
        if (threadIdx.x == 0u) mark_status(g.status);
        return;
    }
    router_logits_body(g);
    const auto count = reinterpret_cast<GPtr<uint32_t>>(a.count);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0u) {
        last = __hip_atomic_fetch_add(count, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u == wgs;
    }
    __syncthreads();
    if (!__builtin_amdgcn_readfirstlane(last)) return;
    // Each scoring wave acquires the release sequence. The selector's own LDS
    // barrier ensures all have acquired before lane 0 can reset the counter.
    (void)__hip_atomic_load(count, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    vj_r3k6_select<true>(reinterpret_cast<GPtr<const float>>(g.y), reinterpret_cast<GPtr<const float>>(a.bias),
                        reinterpret_cast<GPtr<int32_t>>(a.ids), reinterpret_cast<GPtr<float>>(a.wt),
                        reinterpret_cast<GPtr<int32_t>>(a.k_eff), 0u, g.rows, a.top_k, vj_r3k6::kTopK,
                        a.gate_temp, a.route_scale, a.top_p, a.min_k, a.renorm_after_top_p, raw, lists);
    if (threadIdx.x == 0u) __hip_atomic_store(count, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
#endif
#endif
#if VJ_ROUTER_WANT(4, 3)
VJ_ROUTER_KERNEL(4, 3)
#endif
#if VJ_ROUTER_WANT(4, 6)
VJ_ROUTER_KERNEL(4, 6)
#endif
#if VJ_ROUTER_WANT(5, 3)
VJ_ROUTER_KERNEL(5, 3)
#endif
#if VJ_ROUTER_WANT(5, 6)
VJ_ROUTER_KERNEL(5, 6)
#endif
#if VJ_ROUTER_WANT(6, 3)
VJ_ROUTER_KERNEL(6, 3)
#endif
#if VJ_ROUTER_WANT(6, 6)
VJ_ROUTER_KERNEL(6, 6)
#endif

#if defined(VJ_ROUTER_EXTRA_K)
VJ_ROUTER_KERNEL(1, 1) VJ_ROUTER_KERNEL(1, 2) VJ_ROUTER_KERNEL(1, 4) VJ_ROUTER_KERNEL(1, 5)
VJ_ROUTER_KERNEL(2, 1) VJ_ROUTER_KERNEL(2, 2) VJ_ROUTER_KERNEL(2, 4) VJ_ROUTER_KERNEL(2, 5)
VJ_ROUTER_KERNEL(3, 1) VJ_ROUTER_KERNEL(3, 2) VJ_ROUTER_KERNEL(3, 4) VJ_ROUTER_KERNEL(3, 5)
VJ_ROUTER_KERNEL(4, 1) VJ_ROUTER_KERNEL(4, 2) VJ_ROUTER_KERNEL(4, 4) VJ_ROUTER_KERNEL(4, 5)
VJ_ROUTER_KERNEL(5, 1) VJ_ROUTER_KERNEL(5, 2) VJ_ROUTER_KERNEL(5, 4) VJ_ROUTER_KERNEL(5, 5)
VJ_ROUTER_KERNEL(6, 1) VJ_ROUTER_KERNEL(6, 2) VJ_ROUTER_KERNEL(6, 4) VJ_ROUTER_KERNEL(6, 5)
#endif

#undef VJ_ROUTER_KERNEL

// ---------------------------------------------------------------------------
// Host-side launcher. Resolves (n_experts, top_k) to the instantiated kernel; returns
// non-zero on an unsupported shape rather than silently falling back to a slow path.
//
//   n_experts in [1, 384], top_k in {3, 6} (plus {1,2,4,5,7,8} with VJ_ROUTER_EXTRA_K)
// ---------------------------------------------------------------------------

#ifndef VJ_ROUTER_FUSE_LOGITS
#define VJ_ROUTER_CASE(R, K)                                                            \
    case (R) * 100 + (K):                                                               \
        hipLaunchKernelGGL(vj_router_sqrtsf_topp_r##R##k##K, grid, block, 0, stream,    \
                           logits, bias, top_ids, top_w, k_eff_out, n_tokens, n_experts, \
                           top_k, slot_stride, gate_temp, route_scale, top_p_threshold,  \
                           min_k, renorm_after_top_p);                                   \
        return 0;

extern "C" int vj_router_launch(const float* logits, const float* bias, int32_t* top_ids,
                                float* top_w, int32_t* k_eff_out, int n_tokens, int n_experts,
                                int top_k, int slot_stride, float gate_temp, float route_scale,
                                float top_p_threshold, int min_k, int renorm_after_top_p,
                                hipStream_t stream) {
    if (n_tokens <= 0) return 0;
    if (n_experts < 1 || n_experts > VJ_ROUTER_MAX_R * VJ_ROUTER_WAVE) return -1;
    if (top_k < 1 || top_k > n_experts) return -1;
    if (slot_stride < top_k) return -1;
    if (min_k < 1) min_k = 1;

    const int r = (n_experts + VJ_ROUTER_WAVE - 1) / VJ_ROUTER_WAVE;
    const bool r3k6 = r == 3 && top_k == 6;
    const dim3 block(r3k6 ? vj_r3k6::kThreads : 256, 1, 1);
    const dim3 grid(r3k6 ? n_tokens : (n_tokens - 1) / 4 + 1, 1, 1);

    switch (r * 100 + top_k) {
#if VJ_ROUTER_WANT(1, 3)
        VJ_ROUTER_CASE(1, 3)
#endif
#if VJ_ROUTER_WANT(1, 6)
        VJ_ROUTER_CASE(1, 6)
#endif
#if VJ_ROUTER_WANT(2, 3)
        VJ_ROUTER_CASE(2, 3)
#endif
#if VJ_ROUTER_WANT(2, 6)
        VJ_ROUTER_CASE(2, 6)
#endif
#if VJ_ROUTER_WANT(3, 3)
        VJ_ROUTER_CASE(3, 3)
#endif
#if VJ_ROUTER_WANT(3, 6)
        VJ_ROUTER_CASE(3, 6)
#endif
#if VJ_ROUTER_WANT(4, 3)
        VJ_ROUTER_CASE(4, 3)
#endif
#if VJ_ROUTER_WANT(4, 6)
        VJ_ROUTER_CASE(4, 6)
#endif
#if VJ_ROUTER_WANT(5, 3)
        VJ_ROUTER_CASE(5, 3)
#endif
#if VJ_ROUTER_WANT(5, 6)
        VJ_ROUTER_CASE(5, 6)
#endif
#if VJ_ROUTER_WANT(6, 3)
        VJ_ROUTER_CASE(6, 3)
#endif
#if VJ_ROUTER_WANT(6, 6)
        VJ_ROUTER_CASE(6, 6)
#endif
#if defined(VJ_ROUTER_EXTRA_K)
        VJ_ROUTER_CASE(1, 1) VJ_ROUTER_CASE(1, 2) VJ_ROUTER_CASE(1, 4) VJ_ROUTER_CASE(1, 5)
        VJ_ROUTER_CASE(2, 1) VJ_ROUTER_CASE(2, 2) VJ_ROUTER_CASE(2, 4) VJ_ROUTER_CASE(2, 5)
        VJ_ROUTER_CASE(3, 1) VJ_ROUTER_CASE(3, 2) VJ_ROUTER_CASE(3, 4) VJ_ROUTER_CASE(3, 5)
        VJ_ROUTER_CASE(4, 1) VJ_ROUTER_CASE(4, 2) VJ_ROUTER_CASE(4, 4) VJ_ROUTER_CASE(4, 5)
        VJ_ROUTER_CASE(5, 1) VJ_ROUTER_CASE(5, 2) VJ_ROUTER_CASE(5, 4) VJ_ROUTER_CASE(5, 5)
        VJ_ROUTER_CASE(6, 1) VJ_ROUTER_CASE(6, 2) VJ_ROUTER_CASE(6, 4) VJ_ROUTER_CASE(6, 5)
#endif
        default: return -2;   // shape not instantiated
    }
}

#undef VJ_ROUTER_CASE
#endif

// ---------------------------------------------------------------------------
// SwiGLU clamp site -- vj_moe_dot8.hip integration (NOT applied here; this file ships
// the helper only, see vj_router_math.h).
//
// The four identical SwiGLU sites in vj_moe_dot8.hip (lines 242, 301, 361, 499) read
//
//     if (lane16 == 0u) sm_y[half * 16u + sub_id] = (gu.x / (1.0f + __expf(-gu.x))) * gu.y;
//
// and become, with `swiglu_limit` threaded in as a kernel argument (10.0f for DS41):
//
//     if (lane16 == 0u)
//         sm_y[half * 16u + sub_id] = vj_swiglu_apply(gu.x, gu.y, swiglu_limit);
//
// gu.x = gate (w1), gu.y = up (w3), matching model.py:843-850. limit <= 0 restores the
// current no-clamp behaviour exactly, so the change is inert for models without a limit.
// ---------------------------------------------------------------------------
