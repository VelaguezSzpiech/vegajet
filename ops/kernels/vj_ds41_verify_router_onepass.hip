// SPDX-License-Identifier: AGPL-3.0-only
// DS41 verify router one-pass (VJ_DS41_VERIFY_ROUTER_ONEPASS=1, gfx906).
// Standalone VJ_VERIFY_M12 now uses vj_ds41_verify_router_tiled.hip:
// pad 0 keeps the one-pass grid below but elects six maxima via DPP/ballot;
// pad 1 and 2 run the tiled dot and per-token selection as separate dispatches.
//
// Replaces the two-launch verify router pair
//   vj_ds41_verify_router_logits_v2 + vj_ds41_verify_router_top6_v2
// with one launch per layer (VJ_VERIFY_M12: M=1..12):
//   * Phase 1: 4 rows per 256-thread work-group (one Wave64 per BF16 router row). Each Wave64
//     streams its row once with vectorized uint4 bf16 loads and accumulates float acc[M] in
//     registers in the exact per-lane FMA order and Wave64 xor reduction of
//     vj_ds41_verify_router_logits_v2, storing logits[m][row] to the existing logits buffer.
//   * Phase 2: every work-group fences and bumps one self-resetting arrival word. The final
//     arriving work-group uses its four Wave64s (one wave per token, looping m += 4 for M > 4)
//     to run the same sqrtsoftplus/noaux_tc + Wave64 DPP bitonic Top-6 selection as
//     vj_ds41_verify_router_top6_v2 / vj_ds41_router_top6_kernel and writes ids[m][6] and
//     weights[m][6] (plus optional k_eff[m]=6).
//
// ISA contract: <= 40 VGPR, 0 B private scratch, < 24576 B .text, no LDS-direct dword loads,
// no flat_load/flat_store, no s_bfe_i64, no inline-asm buffer_load / manual vmcnt(>0).
#ifndef VJ_DS41_VERIFY_ROUTER_ONEPASS_HIP
#define VJ_DS41_VERIFY_ROUTER_ONEPASS_HIP

#include "ops/kernels/vj_ds41_verify_router_onepass.hpp"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define VJ_OP_DEV __device__ __forceinline__
#define VJ_DS41_ROUTER_DPP_BODY_ONLY 1
#include "ops/kernels/vj_ds41_router_dpp.hip"
#undef VJ_DS41_ROUTER_DPP_BODY_ONLY
#else
#define VJ_OP_DEV inline
#endif

#if defined(__HIPCC__)
namespace vjds41verifyonepass {
namespace dev {
template <class T>
using Global = T __attribute__((address_space(1)))*;
using F4 = float __attribute__((ext_vector_type(4)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));

// Exact vj_ds41_verify_router_logits_v2 dot4 chain (two uint32 bf16 pairs = 4 elements).
VJ_OP_DEV void dot4(uint32_t a, uint32_t b, const F4& v, float& acc) {
    float s = fmaf(__uint_as_float(a << 16), v.x, acc);
    s = fmaf(__uint_as_float(a & 0xffff0000u), v.y, s);
    s = fmaf(__uint_as_float(b << 16), v.z, s);
    acc = fmaf(__uint_as_float(b & 0xffff0000u), v.w, s);
}

#if defined(VJ_VERIFY_M12) && !defined(VJ_MACRO_ROUTER)
// Stream one token group through a three-vector window. Keep token strides
// in the scalar MUBUF offset; only the 8-element column varies by lane.
template <uint32_t First, uint32_t Count>
VJ_OP_DEV void dot_group(__amdgpu_buffer_rsrc_t xp, uint32_t c, const U4& wv,
                         const Args& a, float* acc) {
    if (First && First >= a.M) return;
    auto load = [&](uint32_t i) {
        const uint32_t m = First + i / 2;
        // Missing tokens alias token zero. Only valid sums are published.
        const uint32_t off = m < a.M ? m * a.dim * 4u : 0u;
        return __builtin_bit_cast(F4, __builtin_amdgcn_raw_buffer_load_b128(
            xp, c * 32u, off + (i & 1u) * 16u, 0));
    };
    F4 x0 = load(0), x1 = load(1);
#pragma unroll
    for (uint32_t i = 0; i < 2 * Count; ++i) {
        const F4 next = i + 2 < 2 * Count ? load(i + 2) : F4{};
        __builtin_amdgcn_sched_barrier(0);
        float& sum = acc[First + i / 2];
        if (i & 1) dot4(wv.z, wv.w, x0, sum);
        else       dot4(wv.x, wv.y, x0, sum);
        // Anchor each FMA chain here instead of sinking it past the group
        // branch and extending all the X lifetimes. LLVM owns every wait.
        asm volatile("" : "+v"(sum));
        __builtin_amdgcn_sched_barrier(0);
        x0 = x1;
        x1 = next;
    }
}
#endif

// Agent-coherent L2 read of the logits published by the other work-groups.
VJ_OP_DEV float ld_l2_f32(const Global<const float> p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

VJ_OP_DEV void top6_wave(const Args& a, uint32_t tok, uint32_t lane, int* schedule_ids = nullptr) {
    const Global<const float> lg =
        reinterpret_cast<Global<const float>>(a.logits) + static_cast<size_t>(tok) * a.logits_stride;
    const Global<const float> bias = reinterpret_cast<Global<const float>>(a.bias);
    uint64_t key[kTopK];
#pragma unroll
    for (int j = 0; j < static_cast<int>(kTopK); ++j) key[j] = 0ull;
#if defined(VJ_MACRO_ROUTER) || defined(VJ_VERIFY_M12)
    // Uniform trip count, no dynamic register indexing. SortNet below is
    // permutation invariant; shift in only the occupied chunks of experts.
#pragma nounroll
    for (unsigned c = 0; c * kWave < a.n_experts; ++c) {
#pragma unroll
        for (int j = kTopK - 1; j > 0; --j) key[j] = key[j-1];
        key[0] = 0;
#else
#pragma unroll
    for (int c = 0; c < static_cast<int>(kMaxRows / kWave); ++c) {
#endif
        const uint32_t g = static_cast<uint32_t>(c * kWave) + lane;
        if (g < a.n_experts) {
#if defined(VJ_VERIFY_M12) && !defined(VJ_MACRO_ROUTER)
            // Put both reads in flight before starting the score math.
            const float logit = ld_l2_f32(lg + g);
            const float b = __builtin_nontemporal_load(bias + g);
            __builtin_amdgcn_sched_barrier(0);
            const float sel = vj_rtr::sqrtsoftplus(logit / a.gate_temp) + b;
#else
            const float z = ld_l2_f32(lg + g) / a.gate_temp;
            const float sigma = vj_rtr::sqrtsoftplus(z);
            const float sel = sigma + __builtin_nontemporal_load(bias + g);
#endif
#if defined(VJ_MACRO_ROUTER) || defined(VJ_VERIFY_M12)
            key[0] = vj_rtr::make_key(sel, g);
#else
            key[c] = vj_rtr::make_key(sel, g);
#endif
        }
    }
    vj_rtr::SortNet<6>::run(key);
    vj_rtr::merge_stage<1u, 6>(key);
    vj_rtr::merge_stage<2u, 6>(key);
    vj_rtr::merge_stage<4u, 6>(key);
    vj_rtr::merge_stage<8u, 6>(key);
    vj_rtr::merge_stage<16u, 6>(key);
    vj_rtr::merge_stage<32u, 6>(key);

    uint64_t mykey = 0ull;
#pragma unroll
    for (int j = 0; j < static_cast<int>(kTopK); ++j)
        if (lane == static_cast<uint32_t>(j)) mykey = key[j];
    const bool active = lane < kTopK;
    int32_t my_id = -1;
    float my_raw = 0.0f;
    if (active) {
        my_id = static_cast<int32_t>(vj_rtr::key_index(mykey));
        const float z = ld_l2_f32(lg + my_id) / a.gate_temp;
        my_raw = vj_rtr::sqrtsoftplus(z);
    }
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < static_cast<int>(kTopK); ++j)
        sum += __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(my_raw), j));
    const float denom = sum + 1e-20f;
    if (active && lane < a.slot_stride) {
        const Global<int32_t> idp =
            reinterpret_cast<Global<int32_t>>(a.ids) + static_cast<size_t>(tok) * a.slot_stride;
        const Global<float> wtp =
            reinterpret_cast<Global<float>>(a.weights) + static_cast<size_t>(tok) * a.slot_stride;
        if (schedule_ids) schedule_ids[tok * kTopK + lane] = my_id;
        __builtin_nontemporal_store(my_id, idp + lane);
        __builtin_nontemporal_store((my_raw / denom) * a.route_scale, wtp + lane);
    }
    if (lane == 0u && a.k_eff)
        __builtin_nontemporal_store(int32_t(kTopK),
                                    reinterpret_cast<Global<int32_t>>(a.k_eff) + tok);
}

#ifdef VJ_MACRO_ROUTER
// Half-wave (32-lane) cached-sigma Top-6 for E <= 192: two tokens execute in
// one Wave64 instruction stream.  Since each lane owns at most six experts the
// same SortNet<6> + five xor16..1 merge stages give the exact 64-lane order.
// The compute WGs already evaluated sqrtsoftplus once per (expert, token) in
// parallel and cached sigma after the logits row (logits_stride >= 2*E), so
// only the cheap key/sort path remains in the last-WG tail.
template<bool Fixed136 = false>
VJ_OP_DEV void top6_halfwave(const Args& a, uint32_t tok, uint32_t lane, int* schedule_ids) {
    const uint32_t sub = lane & 31u;
    const uint32_t half = lane >> 5;
    const Global<const float> sigp = reinterpret_cast<Global<const float>>(a.logits) +
                                    static_cast<size_t>(tok) * a.logits_stride + a.n_experts;
    const Global<const float> bias = reinterpret_cast<Global<const float>>(a.bias);
    const uint32_t ne = a.n_experts;
    // E <= 192: at most six 32-lane chunks.  Two chunks per round keeps two
    // cached-sigma and two bias loads in flight (3 rounds instead of 5 for
    // E=136) while holding only one key-building copy and no extra arrays.
    uint64_t key[kTopK];
#pragma unroll
    for (int j = 0; j < static_cast<int>(kTopK); ++j) key[j] = 0ull;
    if constexpr (Fixed136) {
        // Four full chunks and eight valid lanes. Clamp the final gather
        // to avoid a divergent VMEM loop and never read bias padding.
#pragma unroll
        for (unsigned j = 0; j < 5; ++j) {
            const unsigned g = j * 32 + sub, i = g < 136 ? g : 135;
            const float s = ld_l2_f32(sigp + i);
            const float b = __builtin_nontemporal_load(bias + i);
            key[j] = g < 136 ? vj_rtr::make_key(s + b, g) : 0ull;
        }
    } else {
    const uint32_t chunks = (ne + 31u) >> 5;
#pragma nounroll
    for (uint32_t c = 0; c < chunks; c += 2u) {
        const uint32_t ga = (c << 5) + sub, gb = ga + 32u;
        const bool ka = ga < ne, kb = gb < ne;
        const float sa = ka ? ld_l2_f32(sigp + ga) : 0.0f;
        const float sb = kb ? ld_l2_f32(sigp + gb) : 0.0f;
        const float ba = ka ? __builtin_nontemporal_load(bias + ga) : 0.0f;
        const float bb = kb ? __builtin_nontemporal_load(bias + gb) : 0.0f;
#pragma unroll
        for (int j = kTopK - 1; j > 0; --j) key[j] = key[j - 1];
        key[0] = ka ? vj_rtr::make_key(sa + ba, ga) : 0ull;
#pragma unroll
        for (int j = kTopK - 1; j > 0; --j) key[j] = key[j - 1];
        key[0] = kb ? vj_rtr::make_key(sb + bb, gb) : 0ull;
    }
    }
    vj_rtr::SortNet<6>::run(key);
    vj_rtr::merge_stage<1u, 6>(key);
    vj_rtr::merge_stage<2u, 6>(key);
    vj_rtr::merge_stage<4u, 6>(key);
    vj_rtr::merge_stage<8u, 6>(key);
    vj_rtr::merge_stage<16u, 6>(key);

    uint64_t mykey = 0ull;
#pragma unroll
    for (int j = 0; j < static_cast<int>(kTopK); ++j)
        if (sub == static_cast<uint32_t>(j)) mykey = key[j];
    int32_t my_id = -1;
    float my_raw = 0.0f;
    if (sub < kTopK) {
        my_id = static_cast<int32_t>(vj_rtr::key_index(mykey));
        // Opaque combined index: keep the payload/pointer derivation after the
        // merge so no address VGPR pair is live across the sorting network.
        uint64_t off = static_cast<uint64_t>(tok) * a.logits_stride + a.n_experts +
                       static_cast<uint32_t>(my_id);
        asm volatile("" : "+v"(off));
        my_raw = ld_l2_f32(reinterpret_cast<Global<const float>>(a.logits) + off);
    }
    // Exact ordered left fold of ranks 0..5 for each half-wave.  v_readlane
    // takes an immediate lane; branch by bit 5 so only six SGPRs are live.
    float sum = 0.0f;
    if constexpr (Fixed136) {
#pragma unroll
        for (unsigned j = 0; j < 6; ++j) sum += __shfl(my_raw, j, 32);
    } else if (!half) {
#define VJ_VR_RAW(I) __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(my_raw), (I)))
        sum += VJ_VR_RAW(0); sum += VJ_VR_RAW(1); sum += VJ_VR_RAW(2);
        sum += VJ_VR_RAW(3); sum += VJ_VR_RAW(4); sum += VJ_VR_RAW(5);
#undef VJ_VR_RAW
    } else {
#define VJ_VR_RAW(I) __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(my_raw), (I)))
        sum += VJ_VR_RAW(32); sum += VJ_VR_RAW(33); sum += VJ_VR_RAW(34);
        sum += VJ_VR_RAW(35); sum += VJ_VR_RAW(36); sum += VJ_VR_RAW(37);
#undef VJ_VR_RAW
    }
    const float denom = sum + 1e-20f;
    if (sub < kTopK && sub < a.slot_stride) {
        uint32_t idx = tok * a.slot_stride + sub + static_cast<uint32_t>(my_id);
        asm volatile("" : "+v"(idx));
        idx -= static_cast<uint32_t>(my_id);
        const Global<int32_t> idp = reinterpret_cast<Global<int32_t>>(a.ids) + idx;
        const Global<float> wtp = reinterpret_cast<Global<float>>(a.weights) + idx;
        if (schedule_ids) {
            uint32_t sidx = tok * kTopK + sub + static_cast<uint32_t>(my_id);
            asm volatile("" : "+v"(sidx));
            sidx -= static_cast<uint32_t>(my_id);
            schedule_ids[sidx] = my_id;
        }
        __builtin_nontemporal_store(my_id, idp);
        __builtin_nontemporal_store((my_raw / denom) * a.route_scale, wtp);
    }
    if (sub == 0u && a.k_eff) {
        uint32_t kidx = tok + static_cast<uint32_t>(my_id);
        asm volatile("" : "+v"(kidx));
        kidx -= static_cast<uint32_t>(my_id);
        __builtin_nontemporal_store(int32_t(kTopK),
                                    reinterpret_cast<Global<int32_t>>(a.k_eff) + kidx);
    }
}
#endif
} // namespace dev
} // namespace vjds41verifyonepass

#if defined(VJ_VERIFY_M12) && !defined(VJ_MACRO_ROUTER)
#include "vj_ds41_verify_router_tiled.hip"
#else
#ifdef VJ_MACRO_ROUTER
VJ_OP_DEV void macro_route(const vjmacro::Router& packet) {
    const auto& a = packet.route;
    __shared__ int schedule_ids[vjburst::pairs];
#else
#ifdef VJ_VERIFY_M12
extern "C" __global__ __launch_bounds__(256, 6)
#else
extern "C" __global__ __launch_bounds__(256, 5)
#endif
void vj_ds41_verify_router_onepass(const vjds41verifyonepass::Args a) {
    int* schedule_ids = nullptr;
#endif
    using namespace vjds41verifyonepass;
    using namespace vjds41verifyonepass::dev;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
#if defined(VJ_MACRO_ROUTER) || defined(VJ_VERIFY_M12)
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
#else
    const uint32_t wave = tid >> 6;
#endif
#if defined(VJ_MACRO_ROUTER)
    // Row and token-pair tile are derived after the launch-shape check below.
#elif defined(VJ_VERIFY_M12)
    // Match scalar BF16: one Wave64 per expert, not a four-wave fold.
    const uint32_t row = blockIdx.x * kWavesPerWg + wave;
#else
    const uint32_t row = blockIdx.x;
#endif
    const uint32_t nwg = gridDim.x;
    if (a.M < kMinM || a.M > kMaxM || a.n_experts < kTopK || a.n_experts > kMaxRows ||
        !a.dim || a.dim > 5120u || (a.dim & 7u) || a.logits_stride < a.n_experts ||
        a.slot_stride < kTopK || !a.x || !a.w || !a.logits || !a.bias || !a.ids || !a.weights ||
        !a.count || !(a.gate_temp > 0.0f) || ((a.x | a.w) & 15u) || (a.logits & 3u)) return;
    __shared__ uint32_t s_last;
#ifdef VJ_MACRO_ROUTER
    if (nwg != macro_grid_wgs(a.n_experts, a.M)) return;
    // One independent wave per expert. Reuse weights across a token pair;
    // let the four waves share read-only activations via cache, not WG sync.
    const uint32_t rg_count = (a.n_experts + kMacroRowsPerWg - 1u) / kMacroRowsPerWg;
    const uint32_t rg = blockIdx.x % rg_count;
    const uint32_t tg = blockIdx.x / rg_count;
    const uint32_t row = rg * kMacroRowsPerWg + wave;
    const uint32_t m0 = tg * kMacroTokPerWg, m1 = m0 + 1u;
    const bool two = m1 < a.M;
    const bool row_ok = row < a.n_experts;
    const uint32_t rc = row_ok ? row : 0u;
    const unsigned n8 = a.dim / 8;
    const unsigned d4 = a.dim >> 2;
    const bool cache_sigma = a.n_experts <= 192u && a.logits_stride >= 2u * a.n_experts;
    const Global<float> logits = reinterpret_cast<Global<float>>(a.logits);
    const Global<const U4> wrow = reinterpret_cast<Global<const U4>>(a.w) + static_cast<size_t>(rc) * n8;
    const Global<const F4> x0 = reinterpret_cast<Global<const F4>>(a.x) + static_cast<size_t>(m0) * d4;
    const Global<const F4> x1 = reinterpret_cast<Global<const F4>>(a.x) +
                                 (two ? static_cast<size_t>(m1) * d4 : size_t(0));
    __shared__ union {
        vjburst::Group wide[vjburst::pairs + 1];
        vjverify::v3::Slot narrow[vjburst::pairs + 1];
    } work;
    if (row_ok) {
        float acc0 = 0.f, acc1 = 0.f;
#pragma nounroll
        for (unsigned c = lane; c < n8; c += 64u) {
            const U4 w = wrow[c];
            const F4 xa = x0[2*c], xb = x0[2*c + 1];
            // x1 aliases token zero on the odd tail; never publish that dot.
            const F4 ya = x1[2*c], yb = x1[2*c + 1];
            __builtin_amdgcn_sched_barrier(0);
            dot4(w.x, w.y, xa, acc0);
            dot4(w.x, w.y, ya, acc1);
            dot4(w.z, w.w, xb, acc0);
            dot4(w.z, w.w, yb, acc1);
        }
        float v0 = acc0, v1 = acc1;
#pragma unroll
        for (unsigned mask = 32u; mask; mask >>= 1) {
            v0 += __shfl_xor(v0, mask, kWave);
            v1 += __shfl_xor(v1, mask, kWave);
        }
        if (!lane) {
            const unsigned nt = two ? 2u : 1u;
#pragma unroll 1
            for (unsigned k = 0; k < nt; ++k) {
                const uint32_t tk = k ? m1 : m0;
                const float v = k ? v1 : v0;
                const Global<float> lr = logits + static_cast<size_t>(tk) * a.logits_stride;
                __builtin_nontemporal_store(v, lr + row);
                if (cache_sigma) {
                    const float sig = vj_rtr::sqrtsoftplus(v / a.gate_temp);
                    __builtin_nontemporal_store(sig, lr + a.n_experts + row);
                }
            }
        }
    }
#else
#ifdef VJ_VERIFY_M12
    if (nwg != (a.n_experts + 3u) / 4u) return;
    const uint32_t first = lane, step = kWave;
#else
    if (nwg != grid_wgs(a.n_experts)) return;
    const uint32_t first = tid, step = kThreads;
    __shared__ float s_red[kMaxM][kWavesPerWg];
#endif
    float acc[kMaxM];
#pragma unroll
    for (int m = 0; m < static_cast<int>(kMaxM); ++m) acc[m] = 0.0f;
    if (row < a.n_experts) {
        const uint32_t n8 = a.dim >> 3;
#ifdef VJ_VERIFY_M12
        const auto wp = __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(a.w),
                                                          short(0), a.n_experts * a.dim * 2u, 0x27000);
        const auto xp = __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(a.x),
                                                          short(0), a.M * a.dim * 4u, 0x27000);
#else
        const uint32_t x_row_f4 = a.dim >> 2;
        const Global<const U4> wp = reinterpret_cast<Global<const U4>>(a.w) +
                                    static_cast<size_t>(row) * static_cast<size_t>(n8);
        const Global<const F4> xp = reinterpret_cast<Global<const F4>>(a.x);
#endif
        for (uint32_t c = first; c < n8; c += step) {
#ifdef VJ_VERIFY_M12
            const U4 wv = __builtin_amdgcn_raw_buffer_load_b128(wp, c * 16u, row * a.dim * 2u, 3);
            __builtin_amdgcn_sched_barrier(0);
            // One BF16 x4 feeds all tokens. The first X loads can issue
            // before unpacking W; there is no tail work at M=2,6,9,12.
            dot_group<0, 2>(xp, c, wv, a, acc);
            dot_group<2, 4>(xp, c, wv, a, acc);
            dot_group<6, 3>(xp, c, wv, a, acc);
            dot_group<9, 3>(xp, c, wv, a, acc);
#else
            const U4 wv = __builtin_nontemporal_load(wp + c);
#pragma unroll
            for (uint32_t m = 0; m < kMaxM; ++m) {
                if (m < a.M) {
                    const F4 x0 = xp[static_cast<size_t>(m) * x_row_f4 + c * 2u];
                    const F4 x1 = xp[static_cast<size_t>(m) * x_row_f4 + c * 2u + 1u];
                    dot4(wv.x, wv.y, x0, acc[m]);
                    dot4(wv.z, wv.w, x1, acc[m]);
                }
            }
#endif
        }
#pragma unroll
        for (uint32_t m = 0; m < kMaxM; ++m) {
            if (m < a.M) {
                float v = acc[m];
#pragma unroll
                for (uint32_t mask = 32u; mask; mask >>= 1) v += __shfl_xor(v, mask, kWave);
#ifdef VJ_VERIFY_M12
                if (!lane) __builtin_nontemporal_store(v, reinterpret_cast<Global<float>>(a.logits) + m * a.logits_stride + row);
#else
                if (lane == 0u) s_red[m][wave] = v;
#endif
            }
        }
#ifndef VJ_VERIFY_M12
        __syncthreads();
        if (tid < a.M) {
            const float sum = (s_red[tid][0] + s_red[tid][1]) + (s_red[tid][2] + s_red[tid][3]);
            const Global<float> lg = reinterpret_cast<Global<float>>(a.logits) + row;
            __builtin_nontemporal_store(sum, lg + static_cast<size_t>(tid) * a.logits_stride);
        }
#endif
    }

#endif
#ifdef VJ_MACRO_ROUTER
    vjmacro::activations(packet);
#endif
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        Global<uint32_t> cnt = reinterpret_cast<Global<uint32_t>>(a.count);
        const uint32_t old = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (old == nwg - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (__builtin_amdgcn_readfirstlane(s_last) == 0u) return;

    __threadfence();
#ifdef VJ_MACRO_ROUTER
    if (a.n_experts <= 192u && a.logits_stride >= 2u * a.n_experts) {
        // 8 half-wave token slots: a single round covers M<=6, two cover M<=12.
        const uint32_t slot = wave * 2u + (lane >> 5);
        for (uint32_t m = slot; m < a.M; m += 8u) top6_halfwave(a, m, lane, schedule_ids);
    } else {
        for (uint32_t m = wave; m < a.M; m += kWavesPerWg) top6_wave(a, m, lane, schedule_ids);
    }
#else
    for (uint32_t m = wave; m < a.M; m += kWavesPerWg) top6_wave(a, m, lane, schedule_ids);
#endif
    __syncthreads();
#ifdef VJ_MACRO_ROUTER
    vjmacro::schedule(packet, schedule_ids, &work);
#endif
    if (tid == 0u) {
        Global<uint32_t> cnt = reinterpret_cast<Global<uint32_t>>(a.count);
        __hip_atomic_store(cnt, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
#ifndef VJ_MACRO_ROUTER
    __builtin_amdgcn_s_waitcnt(0);
#endif
}
#if defined(VJ_MACRO_ROUTER) && !defined(VJ_MOE_PREP_HELPERS)
extern "C" __global__ __launch_bounds__(256, 5) __attribute__((amdgpu_num_vgpr(40)))
void vj_verify_macro_router(vjmacro::Router packet) {
    macro_route(packet);
    __builtin_amdgcn_s_waitcnt(0);
}
#endif
#endif // tiled M12 vs legacy/macro
#undef VJ_OP_DEV
#else
// Offline CPU replay: identical BF16 FMA chain, 64-lane XOR reduction and DPP bitonic Top-6.
namespace vjds41verifyonepass {
namespace cpu {
inline uint64_t make_key(float sel, uint32_t idx) {
    uint32_t b;
    __builtin_memcpy(&b, &sel, 4);
    if (b == 0x80000000u) b = 0u;
    const uint32_t ord = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(~idx);
}
inline uint32_t key_index(uint64_t key) {
    return ~static_cast<uint32_t>(key);
}
inline float sqrtsoftplus(float z) {
    const float sp = (z > 20.0f) ? z : log1pf(expf(z));
    return sqrtf(sp);
}
template <int A, int B>
inline void cex(uint64_t* k) {
    const uint64_t a = k[A], b = k[B];
    const bool swap = (a < b);
    k[A] = swap ? b : a;
    k[B] = swap ? a : b;
}
inline void sort6(uint64_t* k) {
    cex<0, 5>(k); cex<1, 3>(k); cex<2, 4>(k); cex<1, 2>(k); cex<3, 4>(k); cex<0, 3>(k);
    cex<2, 5>(k); cex<0, 1>(k); cex<2, 3>(k); cex<4, 5>(k); cex<1, 2>(k); cex<3, 4>(k);
}

inline bool valid(const Args& a) {
    return a.M >= kMinM && a.M <= kMaxM && a.n_experts >= kTopK && a.n_experts <= kMaxRows &&
           a.dim && a.dim <= 5120u && (a.dim & 7u) == 0u && a.logits_stride >= a.n_experts &&
           a.slot_stride >= kTopK && a.x && a.w && a.logits && a.bias && a.ids && a.weights &&
           a.count && a.gate_temp > 0.0f && ((a.x | a.w) & 15u) == 0u && (a.logits & 3u) == 0u;
}

inline void logits_row(const Args& a, uint32_t row, float* out) {
    const uint16_t* w = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(a.w));
    const float* x = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.x));
    const uint32_t n8 = a.dim >> 3;
    const size_t base = static_cast<size_t>(row) * a.dim;
    float lanes[kMaxM][kWave] = {};
    for (uint32_t l = 0; l < kWave; ++l) {
        float acc[kMaxM] = {};
        for (uint32_t c = l; c < n8; c += kWave) {
            float wv[8];
            for (uint32_t k = 0; k < 8u; ++k) {
                const uint32_t bits = static_cast<uint32_t>(w[base + static_cast<size_t>(c) * 8u + k]) << 16;
                float f;
                __builtin_memcpy(&f, &bits, 4);
                wv[k] = f;
            }
            for (uint32_t m = 0; m < a.M; ++m) {
                const float* xr = x + static_cast<size_t>(m) * a.dim + static_cast<size_t>(c) * 8u;
                float s = acc[m];
                for (uint32_t k = 0; k < 8u; ++k) s = fmaf(wv[k], xr[k], s);
                acc[m] = s;
            }
        }
        for (uint32_t m = 0; m < a.M; ++m) lanes[m][l] = acc[m];
    }
    for (uint32_t m = 0; m < a.M; ++m) {
        for (uint32_t mask = 32u; mask; mask >>= 1) {
            float next[kWave];
            for (uint32_t i = 0; i < kWave; ++i) next[i] = lanes[m][i] + lanes[m][i ^ mask];
            for (uint32_t i = 0; i < kWave; ++i) lanes[m][i] = next[i];
        }
        out[static_cast<size_t>(m) * a.logits_stride + row] = lanes[m][0];
    }
}

inline void top6(const Args& a, uint32_t tok, int32_t* ids, float* weights) {
    const float* lg = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.logits)) +
                      static_cast<size_t>(tok) * a.logits_stride;
    const float* bias = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.bias));
    uint64_t lane_k[kWave][kTopK], next_k[kWave][kTopK];
    for (uint32_t l = 0; l < kWave; ++l) {
        uint64_t k[kTopK] = {};
        for (uint32_t c = 0; c < kMaxRows / kWave; ++c) {
            const uint32_t g = c * kWave + l;
            if (g < a.n_experts) {
                const float z = lg[g] / a.gate_temp;
                const float sigma = sqrtsoftplus(z);
                k[c] = make_key(sigma + bias[g], g);
            }
        }
        sort6(k);
        for (int j = 0; j < static_cast<int>(kTopK); ++j) lane_k[l][j] = k[j];
    }
    for (uint32_t m = 1u; m < kWave; m <<= 1) {
        for (uint32_t l = 0; l < kWave; ++l) {
            uint64_t k[kTopK];
            for (int j = 0; j < static_cast<int>(kTopK); ++j) {
                const uint64_t A = lane_k[l][j];
                const uint64_t B = lane_k[l ^ m][kTopK - 1 - j];
                k[j] = (A < B) ? B : A;
            }
            sort6(k);
            for (int j = 0; j < static_cast<int>(kTopK); ++j) next_k[l][j] = k[j];
        }
        for (uint32_t l = 0; l < kWave; ++l)
            for (int j = 0; j < static_cast<int>(kTopK); ++j) lane_k[l][j] = next_k[l][j];
    }
    int32_t my_ids[kTopK];
    float raw[kTopK];
    float sum = 0.0f;
    for (int j = 0; j < static_cast<int>(kTopK); ++j) {
        const int32_t idx = static_cast<int32_t>(key_index(lane_k[0][j]));
        my_ids[j] = idx;
        const float z = lg[idx] / a.gate_temp;
        const float s = sqrtsoftplus(z);
        raw[j] = s;
        sum += s;
    }
    const float denom = sum + 1e-20f;
    for (int j = 0; j < static_cast<int>(kTopK); ++j) {
        ids[j] = my_ids[j];
        weights[j] = (raw[j] / denom) * a.route_scale;
    }
}
} // namespace cpu
} // namespace vjds41verifyonepass

extern "C" int vj_ds41_verify_router_onepass_cpu_run(const vjds41verifyonepass::Args& a) {
    using namespace vjds41verifyonepass;
    if (!cpu::valid(a)) return 0;
    uint32_t* cnt = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(a.count));
    if (!cnt || *cnt != 0u) return 0;
    float* logits = reinterpret_cast<float*>(static_cast<uintptr_t>(a.logits));
    for (uint32_t r = 0; r < a.n_experts; ++r) cpu::logits_row(a, r, logits);
    for (uint32_t m = 0; m < a.M; ++m) {
        int32_t* ids = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(a.ids)) +
                       static_cast<size_t>(m) * a.slot_stride;
        float* wt = reinterpret_cast<float*>(static_cast<uintptr_t>(a.weights)) +
                    static_cast<size_t>(m) * a.slot_stride;
        cpu::top6(a, m, ids, wt);
    }
    if (a.k_eff) {
        int32_t* ke = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(a.k_eff));
        for (uint32_t m = 0; m < a.M; ++m) ke[m] = static_cast<int32_t>(kTopK);
    }
    *cnt = 0u;
    return 1;
}
#undef VJ_OP_DEV
#endif // __HIPCC__

#endif // VJ_DS41_VERIFY_ROUTER_ONEPASS_HIP
