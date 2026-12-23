// SPDX-License-Identifier: AGPL-3.0-only
// Straight-line gfx906 decode kernels for bailingmoe3 (Ling-3.2-Air), TP=3 M=1, opt-in VEGAJET_DENSE_W4=1.
//
// These six entry points are the VJ_Q4_DOT8 (4.5 bpw XOR-8) twins of vj_ling_straight.hip's *_q8 kernels:
//
//   vj_ling_kda_pre_w4   replaces  ArResRmsQ8 + 6x GemvQ8Dp4a (dense weights are VJ_Q4_DOT8 images)
//   vj_ling_kda_post_w4  replaces  QuantizeF32 + GemvQ8Dp4a + ArTile (attn_output)
//   vj_ling_kda_recur_post_w4  (opt-in, VJ_LING_FUSE_KDA_POST=1) vj_kda_recur_chunk_kernel + vj_ling_kda_post_w4
//   vj_ling_kda_full_w4  (opt-in, VJ_LING_FUSE_KDA_FULL=1) vj_ling_kda_pre_w4 + vj_ling_kda_recur_post_w4
//   vj_ling_ffn_pre_w4   replaces  ArResRmsQ8 + RmsF32 + 3x GemvQ8Dp4a + Q8_1(fn) (shared gate/up are W4; router
//                        stays lossless BF16/FP32; with VJ_LING_FUSE_ROUTER the top-8 tail is unchanged)
//   vj_ling_ffn_post_w4  replaces  ActMulQ8 + GemvQ8Dp4a + MoeExpertCombine + ArTile (shared down is W4)
//
// ABI and activation quantisation are identical to the *_q8 kernels (ops/kernels/vj_ling_straight_abi.hpp):
// Q8_1 activations, two-plane weight image plane0 = VJ_Q4_DOT8 nibble words [rows][cols/8] (cols/2 B per row),
// plane1 = FP16 block scales [rows][cols/32].  The internal LDS staging is a permuted SoA layout built by the
// quantiser itself (8 dword slices, one per nibble lane), so the weight dot loop changes to:
//   u = w ^ 0x88888888 adds 8 to every signed nibble (mod 16) -> nibble lanes 0..15 unpack as positive int8;
//   dot4(u_even, x_even) + dot4(u_odd, x_odd) - 8*sum(x) reproduces exactly the signed-nibble dot with no
//   per-nibble sign extension, no v_perm_b32 and no v_mul_lo_u32.  The block sum is computed during
//   quantisation (exact integer butterfly), removing the separate stage_xsum8 pass and one barrier per launch.
// KDA post / FFN post pair two rows per block pass to share the LDS activation read and double load MLP.
// Routers, norms, K-quant experts and the LM head are not touched by this object.
//
// Gate contract (hsaco_gates.txt class `stream`): 0 B private segment, 0 VGPR/SGPR spills, vgpr_count <= 40
// (all six entry points <= 40 VGPR = 6 waves/SIMD; vj_ling_kda_full_w4: 39, recur_post_w4: 40), code < 24576 B
// per entry point, no MUBUF->LDS dword load, no flat_load/flat_store, kernarg_bytes == hbcx.
#if !defined(VJ_CPU_EMU)
#include <hip/hip_runtime.h>
#endif

#include "ops/kernels/vj_ling_straight_abi.hpp"
#include "ops/kernels/vj_ling_straight_common.hiph"
#include "ops/kernels/vj_ling_straight_ar.hiph"
#include "ops/kernels/vj_ling_w4.hiph"
#include "ops/kernels/vj_ling_common.hiph"   // vjling::xor_f32 / xor_u32 / sigmoid_ref: the grouped router's own primitives

namespace vjling {
namespace straight {

// ---------------------------------------------------------------------------------------------------------
// Fused group-limited top-8 router (VJ_LING_FUSE_ROUTER) -- the tail of vj_ling_ffn_pre_w4.
//
// Cross-work-group hand-off without a grid barrier and without spinning: every router work-group writes its
// logits with global_store_dword ... glc slc, drains them with an explicit s_waitcnt vmcnt(0)/lgkmcnt(0) and
// an agent-scope release, then bumps a per-launch arrival counter. The work-group that sees `router_wgs - 1`
// is the last one; by then every logit of this launch is in L2. It invalidates its own L1 (buffer_wbinvl1_vol),
// resets the counter for the next token and runs the selection, reading the 512 logits with GLC loads.
// Nothing ever waits on another work-group, so there is no co-residency assumption and no hang mode.
// ---------------------------------------------------------------------------------------------------------
#if defined(VJ_CPU_EMU)
VJ_DEV uint32_t arrive_agent(uint32_t* p) { return __atomic_fetch_add(p, 1u, __ATOMIC_SEQ_CST); }
VJ_DEV void     reset_agent(uint32_t* p) { __atomic_store_n(p, 0u, __ATOMIC_SEQ_CST); }
VJ_DEV float    load_l2(const float* p) { return *p; }
VJ_DEV void     store_l2_f32(float* p, float v) { *p = v; }
VJ_DEV void     wait_store_release() {}
VJ_DEV void     release_agent() {}
VJ_DEV void     inv_l1_vol() {}
#else
__device__ __forceinline__ uint32_t arrive_agent(uint32_t* p) {
    return __hip_atomic_fetch_add(p, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void reset_agent(uint32_t* p) {
    __hip_atomic_store(p, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// global_load_dword ... glc: served by L2, which every work-group's stores have reached (see arrive_agent).
__device__ __forceinline__ float load_l2(const float* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// Determinism law (gfx906): the fused-router logits are a cross-WG handoff.  Plain global_store_dword can
// linger in the producer CU's L1 write-combine path; glc slc forces the line to agent scope (L2), and the
// explicit s_waitcnt vmcnt(0)/lgkmcnt(0) drains it before the arrival atomic is released.
__device__ __forceinline__ void store_l2_f32(float* p, float v) {
    const uint64_t addr = reinterpret_cast<uint64_t>(p);
    const uint32_t bits = __float_as_uint(v);
    asm volatile("global_store_dword %0, %1, off glc slc" :: "v"(addr), "v"(bits) : "memory");
}
__device__ __forceinline__ void wait_store_release() {
    asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
}
// gfx906 agent-scope release: s_waitcnt vmcnt(0) lgkmcnt(0) (no cache maintenance; L1 is write-through).
__device__ __forceinline__ void release_agent() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent"); }
// Consumer side of the router logits handoff: invalidate L1 before the GLC logit reads.
__device__ __forceinline__ void inv_l1_vol() { asm volatile("buffer_wbinvl1_vol" ::: "memory"); }
#endif

// (value, index, unbiased probability) -- vj_vm_group_router.hip's Cand, field for field.
struct RCand { float v; uint32_t i; float p; };

// Wave64 arg-max on (v desc, i asc); p rides along. A verbatim copy of vj_vm_group_router.hip's wave_argmax
// (same exchange primitives, same step order, same take rule), so every lane converges to the same winner.
VJ_DEV RCand rwave_argmax(RCand c) {
#define VJ_RARGMAX_STEP(M)                                                      \
    {                                                                           \
        const float    ov = vjling::xor_f32<M>(c.v);                            \
        const uint32_t oi = vjling::xor_u32<M>(c.i);                            \
        const float    op = vjling::xor_f32<M>(c.p);                            \
        const bool take = (ov > c.v) || (ov == c.v && oi < c.i);                \
        c.v = take ? ov : c.v; c.i = take ? oi : c.i; c.p = take ? op : c.p;    \
    }
    VJ_RARGMAX_STEP(32) VJ_RARGMAX_STEP(16) VJ_RARGMAX_STEP(8)
    VJ_RARGMAX_STEP(4)  VJ_RARGMAX_STEP(2)  VJ_RARGMAX_STEP(1)
#undef VJ_RARGMAX_STEP
    return c;
}

// vj_ling_group_router_top8_kernel for one token on a 256-thread work-group: wave w owns expert groups w and
// w + 4 (64 experts each, lane == expert inside the group), i.e. the standalone kernel's wave-per-group mapping
// run twice per wave. Every value is computed by the same expression in the same order (sigmoid_ref, + bias,
// top-2 sum in double, rank with the lower-index tie-break, per-group top-8 by 8 butterfly rounds, the 64-way
// merge in wave 0, the double weight sum in selection order, clamp, divide, scale), so ids / wt are bit-identical.
VJ_DEV void fused_router_top8(const FfnPreArgs& a, uint32_t wave, uint32_t lane, float* s_gscore, float* s_cv,
                              uint32_t* s_ci, float* s_cp) {
    float selv[2], pv[2];
#pragma unroll
    for (uint32_t h = 0; h < 2u; ++h) {
        const uint32_t g = wave + 4u * h;
        const uint32_t e = (g << 6) + lane;
        const float x = load_l2(a.logits + e);
        const float p = vjling::sigmoid_ref(x);
        const float sel = a.rbias ? p + a.rbias[e] : p;
        selv[h] = sel;
        pv[h] = p;
        // ---- group score: top-2 of the group's selection values, summed in double ----
        RCand c{sel, e, p};
        const RCand t1 = rwave_argmax(c);
        c.v = (e == t1.i) ? -INFINITY : sel;
        const RCand t2 = rwave_argmax(c);
        if (lane == 0u) s_gscore[g] = static_cast<float>(static_cast<double>(t1.v) + static_cast<double>(t2.v));
    }
    __syncthreads();

#pragma unroll
    for (uint32_t h = 0; h < 2u; ++h) {
        const uint32_t g = wave + 4u * h;
        const uint32_t e = (g << 6) + lane;
        // ---- group selection: rank = #groups that beat this one (higher score, or equal and lower index) ----
        const float my = s_gscore[g];
        uint32_t rank = 0;
#pragma unroll
        for (uint32_t o = 0; o < kRouterGroups; ++o) {
            const float so = s_gscore[o];
            rank += (so > my || (so == my && o < g)) ? 1u : 0u;
        }
        // ---- per selected group: local top-8 (8 butterfly rounds); others publish empty candidates ----
        if (rank < kRouterGroupUsed) {
            RCand c{selv[h], e, pv[h]};
#pragma unroll 1
            for (uint32_t j = 0; j < kRouterTopK; ++j) {
                const RCand b = rwave_argmax(c);
                if (lane == j) { s_cv[g * 8u + j] = b.v; s_ci[g * 8u + j] = b.i; s_cp[g * 8u + j] = b.p; }
                if (e == b.i) c.v = -INFINITY;
            }
        } else if (lane < kRouterTopK) {
            s_cv[g * 8u + lane] = -INFINITY; s_ci[g * 8u + lane] = 0xFFFFFFFFu; s_cp[g * 8u + lane] = 0.0f;
        }
    }
    __syncthreads();

    // ---- wave 0: merge the 64 candidates into the final top-8, weights in selection order ----
    if (wave == 0u) {
        RCand c{s_cv[lane], s_ci[lane], s_cp[lane]};
        double   sum  = 0.0;                     // ggml_vec_sum_f32: ggml_float accumulation, in order
        uint32_t mine_i = 0;
        float    mine_p = 0.0f;
#pragma unroll 1
        for (uint32_t j = 0; j < kRouterTopK; ++j) {
            const RCand b = rwave_argmax(c);
            sum += static_cast<double>(b.p);
            if (lane == j) { mine_i = b.i; mine_p = b.p; }
            if (c.i == b.i) c.v = -INFINITY;
        }
        if (lane < kRouterTopK) {
            float w = mine_p;
            if (a.rnorm_w) {
                float s = static_cast<float>(sum);
                s = s < 6.103515625e-5f ? 6.103515625e-5f : s;    // ggml_clamp(sum, F16 min, inf)
                w = w / s;                                        // ggml_div
            }
            if (a.rscale != 0.0f && a.rscale != 1.0f) w = w * a.rscale;   // ggml_scale
            a.ids[lane] = static_cast<int32_t>(mine_i);
            a.wt[lane]  = w;
        }
    }
}


// ---------------------------------------------------------------------------------------------------------
// Cached MUBUF VJ_Q4_DOT8 row kernels for the dense W4 phases (gfx906):
//   * weight/scale planes are addressed through a wave-uniform 4-SGPR SRD (make_srd) with a 32-bit
//     per-lane byte offset -> buffer_load_dwordx4 / buffer_load_ushort, default cached policy (glc=0 slc=0).
//   * no 64-bit per-lane pointers, no v_mul_lo_u32 in the address arithmetic.
//   * gemv_q4_row2_mubuf<MAXNB> issues 2 blocks (b, b+32) in flight; gemv_q4_two_row_mubuf issues 2 rows.
//   * Numeric order is exactly vj_ling_w4.hiph's gemv_q4_row_soa / gemv_q4_two_row_soa.
// ---------------------------------------------------------------------------------------------------------
#if defined(VJ_CPU_EMU)
using VJW4Srd = const void*;
VJ_DEV VJW4Srd w4_make_srd(const void* p) { return p; }
VJ_DEV void w4_buf16(VJW4Srd r, uint32_t off, uint32_t& x, uint32_t& y, uint32_t& z, uint32_t& w) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(r) + off);
    x = p[0]; y = p[1]; z = p[2]; w = p[3];
}
VJ_DEV uint32_t w4_buf_u16(VJW4Srd r, uint32_t off) {
    uint16_t v;
    __builtin_memcpy(&v, reinterpret_cast<const uint8_t*>(r) + off, 2);
    return v;
}
#else
using VJW4Srd = __amdgpu_buffer_rsrc_t;
VJ_DEV VJW4Srd w4_make_srd(const void* p) {
    const uint64_t va = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va >> 32));
    const uint64_t u = (static_cast<uint64_t>(hi) << 32) | lo;
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF,
                                             0x00027000);
}
VJ_DEV void w4_buf16(VJW4Srd r, uint32_t off, uint32_t& x, uint32_t& y, uint32_t& z, uint32_t& w) {
    const uint4 v = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0u, 0));
    x = v.x; y = v.y; z = v.z; w = v.w;
}
VJ_DEV uint32_t w4_buf_u16(VJW4Srd r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, off, 0u, 0);
}
#endif

// 32-bit lane multiply without v_mul_lo_u32 (gfx906 v_mul_u32_u24): rows <= 2560 and wrow <= 1280 make every
// weight-plane byte offset < 2^22, so the 24-bit multiply is exact.
VJ_DEV uint32_t w4_mul_u32(uint32_t a, uint32_t b) {
#if defined(VJ_CPU_EMU)
    return a * b;
#else
    return __umul24(a, b);
#endif
}

template <uint32_t MAXNB>
VJ_DEV float gemv_q4_row_mubuf(VJW4Srd sw, VJW4Srd ssc, uint32_t roff, uint32_t ns,
                               const uint32_t* __restrict__ sq, const float* __restrict__ xs,
                               const int32_t* __restrict__ sx8, uint32_t sub) {
    const uint32_t soff = roff >> 3;   // scale row bytes = (cols/2)/8
    float a = 0.0f;
    for (uint32_t b = sub; b < ns; b += 32u) {
        uint32_t w0x, w0y, w0z, w0w;
        w4_buf16(sw, roff + (b << 4), w0x, w0y, w0z, w0w);
        const uint32_t q0 = w4_buf_u16(ssc, soff + (b << 1));
        const uint32_t e0 = sq[b],            o0 = sq[MAXNB + b];
        const uint32_t e1 = sq[2u * MAXNB + b], o1 = sq[3u * MAXNB + b];
        const uint32_t e2 = sq[4u * MAXNB + b], o2 = sq[5u * MAXNB + b];
        const uint32_t e3 = sq[6u * MAXNB + b], o3 = sq[7u * MAXNB + b];
        int32_t d = w4_word_dot_pre(w0x, e0, o0, 0);
        d = w4_word_dot_pre(w0y, e1, o1, d);
        d = w4_word_dot_pre(w0z, e2, o2, d);
        d = w4_word_dot_pre(w0w, e3, o3, d);
        d -= sx8[b];
        a = fmaf(static_cast<float>(d), f16_to_f32(static_cast<uint16_t>(q0)) * xs[b], a);
    }
    return half_sum32(a);
}

template <uint32_t MAXNB>
VJ_DEV float gemv_q4_row2_mubuf(VJW4Srd sw, VJW4Srd ssc, uint32_t roff, uint32_t ns,
                                const uint32_t* __restrict__ sq, const float* __restrict__ xs,
                                const int32_t* __restrict__ sx8, uint32_t sub) {
    const uint32_t soff = roff >> 3;
    float a = 0.0f;
    uint32_t b = sub;
    for (; b + 32u < ns; b += 64u) {
        uint32_t w0x, w0y, w0z, w0w, w1x, w1y, w1z, w1w;
        w4_buf16(sw, roff + (b << 4), w0x, w0y, w0z, w0w);
        w4_buf16(sw, roff + ((b + 32u) << 4), w1x, w1y, w1z, w1w);
        const uint32_t q0 = w4_buf_u16(ssc, soff + (b << 1));
        const uint32_t q1 = w4_buf_u16(ssc, soff + ((b + 32u) << 1));
        {
            const uint32_t e0 = sq[b],            o0 = sq[MAXNB + b];
            const uint32_t e1 = sq[2u * MAXNB + b], o1 = sq[3u * MAXNB + b];
            const uint32_t e2 = sq[4u * MAXNB + b], o2 = sq[5u * MAXNB + b];
            const uint32_t e3 = sq[6u * MAXNB + b], o3 = sq[7u * MAXNB + b];
            int32_t d = w4_word_dot_pre(w0x, e0, o0, 0);
            d = w4_word_dot_pre(w0y, e1, o1, d);
            d = w4_word_dot_pre(w0z, e2, o2, d);
            d = w4_word_dot_pre(w0w, e3, o3, d);
            d -= sx8[b];
            a = fmaf(static_cast<float>(d), f16_to_f32(static_cast<uint16_t>(q0)) * xs[b], a);
        }
        {
            const uint32_t b1 = b + 32u;
            const uint32_t e0 = sq[b1],            o0 = sq[MAXNB + b1];
            const uint32_t e1 = sq[2u * MAXNB + b1], o1 = sq[3u * MAXNB + b1];
            const uint32_t e2 = sq[4u * MAXNB + b1], o2 = sq[5u * MAXNB + b1];
            const uint32_t e3 = sq[6u * MAXNB + b1], o3 = sq[7u * MAXNB + b1];
            int32_t d = w4_word_dot_pre(w1x, e0, o0, 0);
            d = w4_word_dot_pre(w1y, e1, o1, d);
            d = w4_word_dot_pre(w1z, e2, o2, d);
            d = w4_word_dot_pre(w1w, e3, o3, d);
            d -= sx8[b1];
            a = fmaf(static_cast<float>(d), f16_to_f32(static_cast<uint16_t>(q1)) * xs[b1], a);
        }
    }
    if (b < ns) {
        uint32_t w0x, w0y, w0z, w0w;
        w4_buf16(sw, roff + (b << 4), w0x, w0y, w0z, w0w);
        const uint32_t q0 = w4_buf_u16(ssc, soff + (b << 1));
        const uint32_t e0 = sq[b],            o0 = sq[MAXNB + b];
        const uint32_t e1 = sq[2u * MAXNB + b], o1 = sq[3u * MAXNB + b];
        const uint32_t e2 = sq[4u * MAXNB + b], o2 = sq[5u * MAXNB + b];
        const uint32_t e3 = sq[6u * MAXNB + b], o3 = sq[7u * MAXNB + b];
        int32_t d = w4_word_dot_pre(w0x, e0, o0, 0);
        d = w4_word_dot_pre(w0y, e1, o1, d);
        d = w4_word_dot_pre(w0z, e2, o2, d);
        d = w4_word_dot_pre(w0w, e3, o3, d);
        d -= sx8[b];
        a = fmaf(static_cast<float>(d), f16_to_f32(static_cast<uint16_t>(q0)) * xs[b], a);
    }
    return half_sum32(a);
}

template <uint32_t MAXNB>
VJ_DEV void gemv_q4_two_row_mubuf(VJW4Srd sw, VJW4Srd ssc, uint32_t roffA, uint32_t roffB, uint32_t ns,
                                  const uint32_t* __restrict__ sq, const float* __restrict__ xs,
                                  const int32_t* __restrict__ sx8, uint32_t sub, float& outA, float& outB) {
    const uint32_t soffA = roffA >> 3, soffB = roffB >> 3;
    float aA = 0.0f, aB = 0.0f;
    for (uint32_t b = sub; b < ns; b += 32u) {
        uint32_t wAx, wAy, wAz, wAw, wBx, wBy, wBz, wBw;
        const uint32_t woff = b << 4;
        w4_buf16(sw, roffA + woff, wAx, wAy, wAz, wAw);
        w4_buf16(sw, roffB + woff, wBx, wBy, wBz, wBw);
        const uint32_t qA = w4_buf_u16(ssc, soffA + (b << 1));
        const uint32_t qB = w4_buf_u16(ssc, soffB + (b << 1));
        const uint32_t e0 = sq[b],            o0 = sq[MAXNB + b];
        const uint32_t e1 = sq[2u * MAXNB + b], o1 = sq[3u * MAXNB + b];
        const uint32_t e2 = sq[4u * MAXNB + b], o2 = sq[5u * MAXNB + b];
        const uint32_t e3 = sq[6u * MAXNB + b], o3 = sq[7u * MAXNB + b];
        int32_t dA = w4_word_dot_pre(wAx, e0, o0, 0);
        int32_t dB = w4_word_dot_pre(wBx, e0, o0, 0);
        dA = w4_word_dot_pre(wAy, e1, o1, dA);
        dB = w4_word_dot_pre(wBy, e1, o1, dB);
        dA = w4_word_dot_pre(wAz, e2, o2, dA);
        dB = w4_word_dot_pre(wBz, e2, o2, dB);
        dA = w4_word_dot_pre(wAw, e3, o3, dA);
        dB = w4_word_dot_pre(wBw, e3, o3, dB);
        const int32_t sx = sx8[b];
        dA -= sx;
        dB -= sx;
        const float xsc = xs[b];
        aA = fmaf(static_cast<float>(dA), f16_to_f32(static_cast<uint16_t>(qA)) * xsc, aA);
        aB = fmaf(static_cast<float>(dB), f16_to_f32(static_cast<uint16_t>(qB)) * xsc, aB);
    }
    outA = half_sum32(aA);
    outB = half_sum32(aB);
}

constexpr uint32_t kRouterChunks = kMaxD / 8u;         // 320 float4 chunks of 8 elements

template <uint32_t MAXNB>
VJ_DEV void gemv_q4_block_soa(const int8_t* __restrict__ w, const uint16_t* __restrict__ wd,
                              const uint32_t* __restrict__ sq, const float* __restrict__ xs,
                              const int32_t* __restrict__ sx8, uint32_t r0, uint32_t r1,
                              uint32_t d, uint32_t ns, uint32_t sub, uint32_t hw, float* __restrict__ y) {
    const uint32_t wrow = d >> 1;  // VJ_Q4_DOT8: cols/2 bytes per row
    const VJW4Srd sw = w4_make_srd(w), ssc = w4_make_srd(wd);
    for (uint32_t r = r0 + hw; r < r1; r += kRowsPerWg) {
        const uint32_t roff = w4_mul_u32(r, wrow);
        const float a = gemv_q4_row2_mubuf<MAXNB>(sw, ssc, roff, ns, sq, xs, sx8, sub);
        if (sub == 0u) y[r] = a;
    }
}

// The FFN router's FP32 input is staged in chunk-split layout: chunk c's first 4 floats live at float index
// 4c, its last 4 at kMaxD/2 + 4c.  A wave64 then reads each float4 array with stride 16 B (contiguous, no bank
// conflicts) instead of stride 32 B.  sf_idx maps a logical element index to that layout.
VJ_DEV uint32_t sf_idx(uint32_t i) {
    const uint32_t chunk = i >> 3;
    const uint32_t pos = i & 7u;
    return (pos < 4u) ? (chunk * 4u + pos) : (kMaxD / 2u + chunk * 4u + (pos - 4u));
}

VJ_DEV float gemv_router_row_bf16_split(const void* __restrict__ wr, const float* __restrict__ sf,
                                        uint32_t d, uint32_t lane) {
    const uint32_t n8 = d >> 3;
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(wr);
    const float4* xfe = reinterpret_cast<const float4*>(sf);
    const float4* xfo = xfe + kRouterChunks;
    float a = 0.0f;
    for (uint32_t c = lane; c < n8; c += 64u) {
        uint32_t px, py, pz, pw;
        load16_stream(wb + (static_cast<uint64_t>(c) << 4), px, py, pz, pw);
        const float4 x0 = xfe[c], x1 = xfo[c];
        a = fmaf(__uint_as_float(px << 16), x0.x, a);
        a = fmaf(__uint_as_float(px & 0xffff0000u), x0.y, a);
        a = fmaf(__uint_as_float(py << 16), x0.z, a);
        a = fmaf(__uint_as_float(py & 0xffff0000u), x0.w, a);
        a = fmaf(__uint_as_float(pz << 16), x1.x, a);
        a = fmaf(__uint_as_float(pz & 0xffff0000u), x1.y, a);
        a = fmaf(__uint_as_float(pw << 16), x1.z, a);
        a = fmaf(__uint_as_float(pw & 0xffff0000u), x1.w, a);
    }
    return wave_sum64(a);
}

VJ_DEV float gemv_router_row_f32_split(const void* __restrict__ wr, const float* __restrict__ sf,
                                       uint32_t d, uint32_t lane) {
    const float2* w2 = reinterpret_cast<const float2*>(wr);
    const uint32_t n2 = d >> 1;
    float a = 0.0f;
    for (uint32_t c = lane; c < n2; c += 64u) {
        const float2 wv = w2[c];
        const float2 xv = *reinterpret_cast<const float2*>(&sf[sf_idx(c << 1)]);
        a = fmaf(wv.x, xv.x, a);
        a = fmaf(wv.y, xv.y, a);
    }
    return wave_sum64(a);
}

// ---------------------------------------------------------------------------------------------------------
// 1. KDA pre-projection: RMSNorm(hidden) -> Q8_1 in LDS, then all six input projections from that staging.
//
// Grid: kda_pre_grid(rows5) work-groups (176 for Ling-3.2-Air at TP=3), 256 threads, 8 rows per work-group
// pass (one row per half-wave, 32 lanes per row, 80 blocks of 32 per projection = 2-3 blocks per lane at
// d = 2560).  Every work-group stages the same vector, so the staging cost is amortised over all six projections.
// ---------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kThreads, 6)
vj_ling_kda_pre_w4(const KdaPreArgs a) {
    __shared__ uint32_t s_q[8u * kMaxNbD];   // permuted SoA Q8_1 codes
    __shared__ float    s_sc[kMaxNbD];
    __shared__ int32_t  s_xsum[kMaxNbD];
    __shared__ float    s_red[8];

    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t wave = tid >> 6, lane = tid & 63u, sub = tid & 31u, hw = tid >> 5;
    const uint32_t d = a.d, nb = d >> 5;

    // ---- stage 1: residual fold + sum of squares (residual_rms_q8 order: stride kThreads, fmaf) ----------
    float ss = 0.0f;
    for (uint32_t i = tid; i < d; i += kThreads) {
        const float v = a.delta ? (a.delta[i] + a.hidden[i]) : a.hidden[i];
        ss = fmaf(v, v, ss);
    }
    ss = wave_sum64(ss);
    if (lane == 0u) s_red[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(d) + a.eps);

    // The fused vector is the state the next block reads; one work-group publishes it (hout never aliases).
    if (a.delta && a.hout && wg == 0u)
        for (uint32_t i = tid; i < d; i += kThreads) a.hout[i] = a.delta[i] + a.hidden[i];

    // ---- stage 2: block-32 Q8_1 in permuted SoA LDS (+ block sum and scale, computed in the same pass) ----
    const float scale_mul = a.norm_w ? 1.0f : inv;   // an absorbed gamma folds rsqrt into the block scale
    for (uint32_t b = hw; b < nb; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = 0.0f;
        if (c < d) v = a.delta ? (a.delta[c] + a.hidden[c]) : a.hidden[c];
        if (a.norm_w && c < d) v = v * inv * a.norm_w[c];
        q8_block_soa<kMaxNbD>(v, c, d, scale_mul, sub, b, s_q, s_sc, s_xsum);
    }
    __syncthreads();

    // ---- six projections off the one staging ------------------------------------------------------------
    // Work-group w owns the kRowsPerWg-row blocks w, w + nwg, ... of every projection, so the grid covers
    // nwg * kRowsPerWg rows per pass and each row is computed exactly once. Without the work-group term below
    // (r0 always 0) every work-group re-ran every row: the same numbers, but gridDim.x times the weight traffic,
    // which is the entire cost of this phase.
#pragma unroll 1
    for (uint32_t m = 0; m < kProjCount; ++m) {
        for (uint32_t r0 = wg * kRowsPerWg; r0 < a.rows[m]; r0 += nwg * kRowsPerWg) {
            const uint32_t r1 = (r0 + kRowsPerWg < a.rows[m]) ? (r0 + kRowsPerWg) : a.rows[m];
            gemv_q4_block_soa<kMaxNbD>(a.wq[m], a.ws[m], s_q, s_sc, s_xsum, r0, r1, d, nb, sub, hw, a.y[m]);
        }
    }
}

// Rows r, r + 8, ... < r1 of attn_output -> partial; two rows per b pass share the LDS x read.
VJ_DEV void kda_post_rows_w4(const KdaPostArgs& a, uint32_t r, uint32_t r1, uint32_t nb, uint32_t sub,
                             const uint32_t* sq, const float* sc, const int32_t* sx8) {
    const uint32_t wrow = a.k >> 1;  // VJ_Q4_DOT8: cols/2 bytes per row
    const VJW4Srd sw = w4_make_srd(a.w), ssc = w4_make_srd(a.ws);
    const uint32_t rstep = 2u * kRowsPerWg;
    const uint32_t bdelta = kRowsPerWg * wrow;
    uint32_t roff = w4_mul_u32(r, wrow);
    const uint32_t offstep = rstep * wrow;
    for (; r < r1; r += rstep, roff += offstep) {
        const uint32_t rB = r + kRowsPerWg;
        if (rB < r1) {
            float aA, aB;
            gemv_q4_two_row_mubuf<kMaxNbInner>(sw, ssc, roff, roff + bdelta, nb, sq, sc, sx8, sub, aA, aB);
            if (sub == 0u) { a.partial[r] = aA; a.partial[rB] = aB; }
        } else {
            const float acc = gemv_q4_row_mubuf<kMaxNbInner>(sw, ssc, roff, nb, sq, sc, sx8, sub);
            if (sub == 0u) a.partial[r] = acc;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// 2. KDA post-projection + inline BAR0 AllReduce + residual add.
//
// Grid: kda_post_grid(rows, tile_rows) work-groups, one AllReduce tile each (48 rows -> 54 work-groups for
// Ling-3.2-Air), 256 threads.  Work-group w owns exactly the rows [w*tile_rows, +tile_rows): it quantizes the
// recurrence output into its own LDS, streams those attn_output rows, pushes the tile to every card, waits
// for the peers' copies of that same tile, reduces in card order and adds the residual in place.  Because the
// GEMV row block and the AllReduce tile are the same rows there is no grid barrier and no cross-work-group
// dependency at all.
// ---------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kThreads, 6)
vj_ling_kda_post_w4(const KdaPostArgs a) {
    __shared__ uint32_t s_q[8u * kMaxNbInner];
    __shared__ float    s_sc[kMaxNbInner];
    __shared__ int32_t  s_xsum[kMaxNbInner];
    __shared__ uint32_t s_ok;

    const uint32_t tid = threadIdx.x, wg = blockIdx.x;
    if (wg >= vegajet::vmar::ar_tiles(a.ar)) return;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t k = a.k, nb = k >> 5;
    const uint32_t r0 = wg * a.ar.tile_rows;
    const uint32_t r1 = (r0 + a.ar.tile_rows < a.rows) ? (r0 + a.ar.tile_rows) : a.rows;

    // ---- quantize y (Opcode::QuantizeF32 order: scale = mx/127, the division form) ----------------------
    for (uint32_t b = hw; b < nb; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        const float v = (c < k) ? a.y[c] : 0.0f;
        q8_div_soa<kMaxNbInner>(v, c, k, sub, b, s_q, s_sc, s_xsum);
    }
    __syncthreads();

    // ---- this work-group's rows: attn_output tile -> partial ---------------------------------------------
    kda_post_rows_w4(a, r0 + hw, r1, nb, sub, s_q, s_sc, s_xsum);
    __syncthreads();

    // ---- push / flag / wait / reduce / residual (this work-group's tile only) ----------------------------
    ar::push_tile(a.ar, wg, tid, kThreads);
    __syncthreads();
    if (tid == 0u) ar::post_flags(a.ar, wg);
    if (tid == 0u) s_ok = ar::wait_tile(a.ar, wg) ? 1u : 0u;
    __syncthreads();
    // A timed-out peer must not look like a valid hidden state: record it in the rank's IO status word (the
    // codebase's IoBlock convention, bit 1) and leave the residual alone so the step is discarded.
    if (!s_ok) {
        if (tid == 0u && a.status) atomicOr(a.status, 2u);
        return;
    }
    // reduce into a.partial (== a.ar.out) and add the residual in place, row by row in the reducing thread:
    // hidden[r] = sum(partials of row r) + hidden[r]  (residual_rms_q8's x + residual). A separate loop over
    // a.partial after a __syncthreads() raced the reduce's untracked inline-asm stores (see ar::reduce_tile).
    ar::reduce_tile<true>(a.ar, wg, tid, kThreads, a.hidden);
}

// ---------------------------------------------------------------------------------------------------------
// 2b. KDA recurrence (one token) + post-projection + AllReduce + residual in one launch (VJ_LING_FUSE_KDA_POST=1):
//     vj_kda_recur_chunk_kernel + vj_ling_kda_post_w4. Body, hand-off and roles: vj_ling_recur_post.hiph.
// ---------------------------------------------------------------------------------------------------------
// 6 waves per SIMD (<= 40 VGPRs): the MUBUF row kernels below plus the fine-grained handoffs fit
// recur_post / full at 40 / 39 VGPR with 0 B private segment.  The launch has 71 work-groups for 60 CUs, so the
// 6-wave residency cap never bounds its occupancy.
extern "C" __global__ void __launch_bounds__(kThreads, 6)
vj_ling_kda_recur_post_w4(const KdaRecurPostArgs a) {
#define VJ_RP_STAGING                          \
    __shared__ uint32_t s_q[8u * kMaxNbInner]; \
    __shared__ float    s_sc[kMaxNbInner];     \
    __shared__ int32_t  s_xsum[kMaxNbInner];
#define VJ_RP_QUANTIZE(v, c, b) q8_div_soa<kMaxNbInner>(v, c, k, sub, b, s_q, s_sc, s_xsum)
#define VJ_RP_ROWS(r0, r1) kda_post_rows_w4(a.post, r0 + hw, r1, nb, sub, s_q, s_sc, s_xsum);
#define VJ_RP_W4 1
#include "ops/kernels/vj_ling_recur_post.hiph"
#undef VJ_RP_W4
}

// ---------------------------------------------------------------------------------------------------------
// 2c. The whole KDA block in one launch (VJ_LING_FUSE_KDA_FULL=1): vj_ling_kda_pre_w4 + 2b. Twin of vj_ling_kda_full_q8;
//     roles and hand-offs: KdaFullArgs in vj_ling_straight_abi.hpp.
// ---------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kThreads, 6)
vj_ling_kda_full_w4(const KdaFullArgs f) {
    const KdaRecurPostArgs& a = f.rp;
#define VJ_RP_KDA_FULL 1
#define VJ_RP_PRE_CODE uint32_t
#define VJ_RP_PRE_QUANTIZE(v, c, b) q8_block_soa<kMaxNbD>(v, c, d, scale_mul, sub, b, pre_q, pre_sc, pre_xsum)
#define VJ_RP_PRE_ROW(m, r, acc)                                                                                     \
    do {                                                                                                             \
        const VJW4Srd sw_ = w4_make_srd(f.pre.wq[m]), ssc_ = w4_make_srd(f.pre.ws[m]);                               \
        acc = gemv_q4_row_mubuf<kMaxNbD>(sw_, ssc_, w4_mul_u32(r, d >> 1), dnb, pre_q, pre_sc, pre_xsum, sub);       \
    } while (0)
#define VJ_RP_STAGING                          \
    __shared__ uint32_t s_q[8u * kMaxNbInner]; \
    __shared__ float    s_sc[kMaxNbInner];     \
    __shared__ int32_t  s_xsum[kMaxNbInner];
#define VJ_RP_QUANTIZE(v, c, b) q8_div_soa<kMaxNbInner>(v, c, k, sub, b, s_q, s_sc, s_xsum)
#define VJ_RP_ROWS(r0, r1) kda_post_rows_w4(a.post, r0 + hw, r1, nb, sub, s_q, s_sc, s_xsum);
#define VJ_RP_W4 1
#include "ops/kernels/vj_ling_recur_post.hiph"
#undef VJ_RP_W4
}

// ---------------------------------------------------------------------------------------------------------
// 3. FFN pre: hout = hidden + delta, RMSNorm once, then in ONE launch the router logits, the shared-expert
//    gate / up projections and the Q8_1 pair (`fn, fs`) the routed-expert kernels read.
//
// Grid: ffn_pre_grid(rrows, grows, urows) work-groups (128 router + 192 shared-expert for Ling-3.2-Air).
// Work-group roles are a prefix of the grid: [0, router_wgs) run 4 router rows each (64 lanes per row, the
// VEGAJET_FAST_DOT8=1 reduction the live stack uses), the rest run 8 shared-expert gate/up rows each.
//
// The staging is what makes the Q8_1 export free: the fold is already in LDS as the raw vector, the Q8_1 codes
// are computed from it for the gate / up GEMVs, and the same bytes are what `fn, fs` wants -- the routed
// experts read the Q8_1 of exactly this vector. Writing them out here removes the separate bytecode launch
// (norm -> Q8_1) that used to sit between this dispatch and the routed-expert GEMVs.
// ---------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kThreads, 4)
vj_ling_ffn_pre_w4(const FfnPreArgs a) {
    __shared__ float    s_f[kMaxD];        // normalized vector (chunk-split for the router), FP32
    __shared__ uint32_t s_q[8u * kMaxNbD]; // the same vector as permuted SoA Q8_1 codes
    __shared__ float    s_sc[kMaxNbD];
    __shared__ int32_t  s_xsum[kMaxNbD];
    __shared__ float    s_red[8];
    // fused router (VJ_LING_FUSE_ROUTER): the arrival verdict and the standalone router's LDS, 772 B
    __shared__ uint32_t s_last;
    __shared__ float    s_gscore[kRouterGroups];
    __shared__ float    s_cv[kRouterGroups * kRouterTopK];
    __shared__ uint32_t s_ci[kRouterGroups * kRouterTopK];
    __shared__ float    s_cp[kRouterGroups * kRouterTopK];

    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t wave = tid >> 6, lane = tid & 63u, sub = tid & 31u, hw = tid >> 5;
    const uint32_t d = a.d, nb = d >> 5;
    const bool router_q8 = (a.rbf16 == 2u);
    const uint32_t rpw = router_q8 ? kRouterRowsPerWgQ8 : kRouterRowsPerWg;
    const uint32_t router_wgs = a.rrows ? ((a.rrows + rpw - 1u) / rpw) : 0u;

    // ---- stage 1: fold the mixer output, stash the raw vector (chunk-split layout), sum of squares --------
    float ss = 0.0f;
    for (uint32_t i = tid; i < d; i += kThreads) {
        const float v = a.delta ? (a.delta[i] + a.hidden[i]) : a.hidden[i];
        s_f[sf_idx(i)] = v;
        ss = fmaf(v, v, ss);
    }
    ss = wave_sum64(ss);
    if (lane == 0u) s_red[wave] = ss;
    __syncthreads();
    // ArResRmsQ8 order (stride kThreads, four wave partials summed in order): the Q8_1 block scales use this
    const float inv_q = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(d) + a.eps);
    // RmsF32 order (stride 64, every wave reduces the whole vector): the FP32 router input uses this one.
    // VEGAJET_ROUTER_Q8=1 reads the already-staged Q8_1 codes/scales, so the FP32 normalized copy is not built.
    float inv_r = 0.0f;
    if (!router_q8) {
        float ssr = 0.0f;
        for (uint32_t i = lane; i < d; i += 64u) {
            const float v = s_f[sf_idx(i)];
            ssr = fmaf(v, v, ssr);
        }
        inv_r = rsqrtf(wave_sum64(ssr) / static_cast<float>(d) + a.eps);
    }

    if (a.delta && a.hout && wg == 0u)
        for (uint32_t i = tid; i < d; i += kThreads) a.hout[i] = a.delta[i] + a.hidden[i];

    // ---- stage 2: permuted SoA Q8_1 codes from the raw vector; fn_q / fn_sc are exported in raw order -----
    const float scale_mul = a.norm_w ? 1.0f : inv_q;
    for (uint32_t b = hw; b < nb; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = 0.0f;
        if (c < d) {
            v = s_f[sf_idx(c)];
            if (a.norm_w) v = v * inv_q * a.norm_w[c];
        }
        const float mx = half_max32(fabsf(v));
        const float dscale = mx * (1.0f / 127.0f) * scale_mul;
        const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
        int32_t qv = 0;
        if (c < d) {
            qv = max(-127, min(127, __float2int_rn(v * id)));
            store_q_soa<kMaxNbD>(s_q, b, sub, qv);
        }
        const int32_t sx = qblock_sum32(qv);
        if (sub == 0u) { s_sc[b] = dscale; s_xsum[b] = sx << 3; }
        // The Q8_1 pair the routed-expert GEMVs consume: single-writer (wg == 0), raw linear order.
        if (wg == 0u) {
            if (a.fn_q && c < d) a.fn_q[c] = static_cast<int8_t>(qv);
            if (a.fn_sc && sub == 0u) a.fn_sc[b] = dscale;
        }
    }
    __syncthreads();   // stage 1's ssr reads are done before s_f is rewritten in place below

    if (!router_q8) {
        for (uint32_t c = tid; c < d; c += kThreads) {
            const uint32_t idx = sf_idx(c);
            const float v = s_f[idx];
            s_f[idx] = a.norm_w ? (v * inv_r * a.norm_w[c]) : (v * inv_r);
        }
    }
    __syncthreads();

    if (wg < router_wgs) {
        if (router_q8) {
            // ---- Q8 router rows: 8 per work-group, one row per half-wave (32 lanes, v_dot4_i32_i8) ----------
            const RouterQ8Planes qp = router_q8_planes(a.rw, a.rrows, d);
            for (uint32_t r = wg * kRouterRowsPerWgQ8 + hw; r < a.rrows; r += router_wgs * kRouterRowsPerWgQ8) {
                const uint32_t roff = router_q8_row_off(r, d);
                const uint32_t soff = router_q8_row_off(r, nb) << 1;
                const float acc = gemv_router_row_q8_soa<kMaxNbD>(qp, roff, soff, nb, s_q, s_sc, sub);
                if (sub == 0u) store_l2_f32(a.logits + r, acc);
            }
        } else if (a.rbf16) {
            // ---- router rows: 4 per work-group, 64 lanes per row ------------------------------------------
            for (uint32_t r = wg * kRouterRowsPerWg + wave; r < a.rrows; r += router_wgs * kRouterRowsPerWg) {
                const void* wr = reinterpret_cast<const uint8_t*>(a.rw) + static_cast<uint64_t>(r) * (d * 2u);
                const float acc = gemv_router_row_bf16_split(wr, s_f, d, lane);
                if (lane == 0u) store_l2_f32(a.logits + r, acc);
            }
        } else {
            // ---- F32 router rows: 4 per work-group, 64 lanes per row --------------------------------------
            for (uint32_t r = wg * kRouterRowsPerWg + wave; r < a.rrows; r += router_wgs * kRouterRowsPerWg) {
                const void* wr = reinterpret_cast<const float*>(a.rw) + static_cast<uint64_t>(r) * d;
                const float acc = gemv_router_row_f32_split(wr, s_f, d, lane);
                if (lane == 0u) store_l2_f32(a.logits + r, acc);
            }
        }
        // ---- fused top-8: the last router work-group to arrive routes the token (see fused_router_top8) ------
        if (a.ids) {
            wait_store_release();            // drain this WG's glc slc logit stores to L2
            release_agent();                 // agent-scope release before the arrival atomic
            __syncthreads();                 // ... for all four waves of the work-group
            if (tid == 0u) s_last = (arrive_agent(a.rcount) == router_wgs - 1u) ? 1u : 0u;
            __syncthreads();
            if (s_last) {                    // work-group uniform
                inv_l1_vol();                // consumer side: drop any stale L1 lines before the GLC reads
                if (tid == 0u) reset_agent(a.rcount);   // every router work-group has arrived: 0 for the next token
                fused_router_top8(a, wave, lane, s_gscore, s_cv, s_ci, s_cp);
            }
        }
    } else {
        // ---- shared-expert gate + up: 8 rows per work-group over the two planes --------------------------
        const uint32_t sw = wg - router_wgs, nsw = nwg - router_wgs;
        const uint32_t total = a.grows + a.urows;
        for (uint32_t g = sw * kRowsPerWg + hw; g < total; g += nsw * kRowsPerWg) {
            const uint32_t r = (g < a.grows) ? g : (g - a.grows);
            const int8_t* w = (g < a.grows) ? a.gw : a.uw;
            const uint16_t* ws = (g < a.grows) ? a.gs : a.us;
            float* y = (g < a.grows) ? a.gy : a.uy;
            const uint64_t wrow = d >> 1;  // VJ_Q4_DOT8: cols/2 bytes per row
            const float acc = gemv_q4_row_soa<kMaxNbD>(
                reinterpret_cast<const uint8_t*>(w) + static_cast<uint64_t>(r) * wrow,
                ws + static_cast<uint64_t>(r) * nb, s_q, s_sc, s_xsum, nb, sub);
            if (sub == 0u) y[r] = acc;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// 4. FFN post (MoE tail): shared SwiGLU (+ SiluClampPost) -> Q8_1 in LDS, the shared down projection, the
//    top-k routed combine and the inline BAR0 AllReduce, one dispatch.
//
// Grid: ffn_post_grid(rows, tile_rows) work-groups, one AllReduce tile each (54 for Ling-3.2-Air at TP=3), 256
// threads. Work-group w owns exactly the rows [w*tile_rows, +tile_rows): it stages the shared activation for
// the whole inner width (768 -> the same 768 B for every tile, so 24 scale words), streams its rows of
// ffn_down_shexp, adds sum_k wt[k] * ed[k][row], then pushes / waits / reduces in card order and writes the
// block output. The AllReduce tile is the row block the work-group just computed, so there is no grid barrier.
// ---------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kThreads, 6)
vj_ling_ffn_post_w4(const FfnPostArgs a) {
    __shared__ uint32_t s_q[8u * kMaxNbFfn];
    __shared__ float    s_sc[kMaxNbFfn];
    __shared__ int32_t  s_xsum[kMaxNbFfn];
    __shared__ uint32_t s_ok;

    const uint32_t tid = threadIdx.x, wg = blockIdx.x;
    if (wg >= vegajet::vmar::ar_tiles(a.ar)) return;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t inner = a.inner, nb = inner >> 5;
    const uint32_t r0 = wg * a.ar.tile_rows;
    const uint32_t r1 = (r0 + a.ar.tile_rows < a.rows) ? (r0 + a.ar.tile_rows) : a.rows;

    // ---- stage 1: shared SwiGLU+clamp -> permuted SoA Q8_1 (quant_block form, scale_mul = 1) ------------
    // SiluClampPost: act = min(silu(g), L); u = clamp(u, -L, L); v = act * u.   (L == 0 means no clamp)
    const float L = a.clamp;
    for (uint32_t b = hw; b < nb; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = 0.0f;
        if (c < inner) {
            const float g = a.gy[c];
            float u = a.uy[c];
            float act = g / (1.0f + __expf(-g));
            if (L != 0.0f) {
                act = fminf(act, L);
                u = fmaxf(-L, fminf(u, L));
            }
            v = act * u;
        }
        q8_block_soa<kMaxNbFfn>(v, c, inner, 1.0f, sub, b, s_q, s_sc, s_xsum);
    }
    __syncthreads();

    // ---- stage 2: this work-group's rows of the shared down projection + the routed combine ---------------
    const uint64_t wrow = inner >> 1;  // VJ_Q4_DOT8: cols/2 bytes per row
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(a.dw);
    for (uint32_t r = r0 + hw; r < r1; r += 2u * kRowsPerWg) {
        const uint32_t rB = r + kRowsPerWg;
        if (rB < r1) {
            float aA, aB;
            gemv_q4_two_row_soa<kMaxNbFfn>(wb + static_cast<uint64_t>(r) * wrow, a.ds + static_cast<uint64_t>(r) * nb,
                                           wb + static_cast<uint64_t>(rB) * wrow, a.ds + static_cast<uint64_t>(rB) * nb,
                                           s_q, s_sc, s_xsum, nb, sub, aA, aB);
            if (a.ed && a.wt) {
                for (uint32_t e = 0; e < a.top_k; ++e) {
                    const float wv = a.wt[e];
                    aA = fmaf(wv, a.ed[static_cast<uint64_t>(e) * a.rows + r], aA);
                    aB = fmaf(wv, a.ed[static_cast<uint64_t>(e) * a.rows + rB], aB);
                }
            }
            if (sub == 0u) { a.partial[r] = aA; a.partial[rB] = aB; }
        } else {
            float acc = gemv_q4_row_soa<kMaxNbFfn>(
                wb + static_cast<uint64_t>(r) * wrow, a.ds + static_cast<uint64_t>(r) * nb,
                s_q, s_sc, s_xsum, nb, sub);
            if (a.ed && a.wt) {
                for (uint32_t e = 0; e < a.top_k; ++e)
                    acc = fmaf(a.wt[e], a.ed[static_cast<uint64_t>(e) * a.rows + r], acc);
            }
            if (sub == 0u) a.partial[r] = acc;
        }
    }
    __syncthreads();

    // ---- stage 3: push / flag / wait / reduce into the block output --------------------------------------
    ar::push_tile(a.ar, wg, tid, kThreads);
    __syncthreads();
    if (tid == 0u) ar::post_flags(a.ar, wg);
    if (tid == 0u) s_ok = ar::wait_tile(a.ar, wg) ? 1u : 0u;
    __syncthreads();
    // A timed-out peer must not look like a valid block output: record it in the rank's IO status word (the
    // codebase's IoBlock convention, bit 1) and leave the tile alone so the step is discarded.
    if (!s_ok) {
        if (tid == 0u && a.status) atomicOr(a.status, 2u);
        return;
    }
    ar::reduce_tile(a.ar, wg, tid, kThreads);  // writes a.hout: d.out is the block output, not the partial
}

}  // namespace straight
}  // namespace vjling
