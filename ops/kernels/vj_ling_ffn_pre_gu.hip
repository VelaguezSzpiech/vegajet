// SPDX-License-Identifier: AGPL-3.0-only
// vj_ling_ffn_pre_gu_<gate><up>: the whole front half of a bailingmoe3 (Ling-3.2-Air) MoE block in one launch.
// Opt-in, VJ_LING_FUSE_FFN_PRE_GU=1. It replaces
//
//   vj_ling_ffn_pre_q8             fold + RMSNorm, router logits + top-8, shared-expert gate / up, Q8_1 pair fn, fs
//   vj_ling_kq_gu_q8_<gate><up>    routed gate + up + SwiGLU + int8 requant of the 8 selected experts
//
// VEGAJET_DENSE_W4=1 selects the vj_ling_ffn_pre_gu_w4_<gate><up> twins: the same launch with the shared-expert gate /
// up planes decoded as VJ_Q4_DOT8 (the vj_ling_ffn_pre_w4 staging and row dot), while the fused router, the Q8_1 export
// the K-quant routed experts read and the routed gate / up body stay identical. VEGAJET_MOE_W4_DOT8=1 (with dense W4)
// additionally routes Q4_K routed gate / up sides through the XOR-8 VJ_Q4_DOT8 decoder on the same permuted SoA Q8_1
// staging; Q6_K sides keep the in-place block decoder.
//
// VEGAJET_ROUTER_Q8=1 (rbf16 == 2) replaces the router rows with a VJ_Q8_DP4A x Q8_1 dot (raw_buffer_load_b128 +
// v_dot4_i32_i8, 32 lanes per row, 8 rows per work-group): 64 router work-groups leave 112 shared-expert work-groups
// in the same resident grid (64 router + n_gu routed + 112 shared for Ling-3.2-Air TP=3); the FP32 router staging
// and its normalized rewrite are skipped.
//
// Work-group roles, hand-off and forward progress: FfnPreGuArgs in vj_ling_straight_abi.hpp. Arithmetic: the two bodies
// are the ones of the kernels above (vj_ling_ffn_pre_body.hiph, gu_q8_body), so every output is bit-identical.
//
// Hand-off (gfx906): every value a routed-expert work-group reads (codes, scales, ids) and the logits are stored with
// glc slc; every wave drains (s_waitcnt vmcnt(0), lgkmcnt(0)) before the arrival atomic / the flag; the consumer sees
// the flag with a glc slc load and runs buffer_wbinvl1 before its first (cached) read.
#if !defined(VJ_CPU_EMU)
#include <hip/hip_runtime.h>
#endif

#define VJ_LING_HELPERS_ONLY 1
#include "vj_ling_straight.hip"   // fused_router_top8, arrive_agent / reset_agent, gemv helpers, ar::
#include "vj_ling_w4.hiph"        // VJ_Q4_DOT8 activation staging and row dots (*_w4 twins)

// The router of this launch writes ids: read the id from L2 (glc slc, never the scalar cache, which buffer_wbinvl1 does
// not touch) and keep it in an SGPR -- the whole work-group runs one expert slot.
#define VJ_KQ_GU_EXPERT_ID(ids, slot)                                          \
    static_cast<int32_t>(__builtin_amdgcn_readfirstlane(                       \
        vjling::straight::ar::load4(reinterpret_cast<uint64_t>(ids) + 4ull * (slot))))
// No instruction: a register tie that keeps the loop at 47 VGPRs instead of spilling.
#define VJ_KQ_GU_AFTER(q, da, db) asm volatile("" : "+v"((q).x) : "v"(da), "v"(db))
#include "vj_ling_kq_moe.hip"     // gu_q8_body

namespace vjling {
namespace straight {

// The d codes as 32-bit glc slc stores (d is a multiple of 32).
VJ_DEV void export_codes(int8_t* dst, const int8_t* s_q, uint32_t tid, uint32_t d) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(s_q);
    for (uint32_t i = tid; i < (d >> 2); i += kThreads) ar::store4(reinterpret_cast<uint64_t>(dst) + 4ull * i, w[i]);
}

// VJ_FP_W4: the same d codes in linear order, unpacked from the permuted SoA staging (8 dword slices, word 2j =
// bytes 8j+0,2,4,6 and word 2j+1 = bytes 8j+1,3,5,7). Two glc slc dword stores per 8 codes; dst is 4 B aligned.
VJ_DEV void export_codes_soa(int8_t* dst, const uint32_t* sq, uint32_t tid, uint32_t d) {
    for (uint32_t i = tid; i < (d >> 3); i += kThreads) {
        const uint32_t col = 2u * (i & 3u) * kMaxNbD + (i >> 2);
        const uint32_t e = sq[col], o = sq[kMaxNbD + col];
        const uint64_t addr = reinterpret_cast<uint64_t>(dst) + 8ull * i;
        ar::store4(addr, (e & 0xffu) | ((o & 0xffu) << 8) | ((e & 0xff00u) << 8) | ((o & 0xff00u) << 16));
        ar::store4(addr + 4ull, ((e >> 16) & 0xffu) | ((o >> 8) & 0xff00u) | ((e >> 8) & 0xff0000u) | (o & 0xff000000u));
    }
}

// The FFN router's FP32 input in the *_w4 twins is staged in chunk-split layout: chunk c's first 4 floats live at
// float index 4c, its last 4 at kMaxD/2 + 4c.  A wave64 then reads each float4 array with stride 16 B (contiguous,
// no bank conflicts) instead of stride 32 B.  sf_idx maps a logical element index to that layout (same code as
// vj_ling_dense_w4.hip's vj_ling_ffn_pre_w4, so the W4 pre half is bit-identical to vj_ling_ffn_pre_w4).
constexpr uint32_t kRouterChunks = kMaxD / 8u;         // 320 float4 chunks of 8 elements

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

// Work-group i of the routed-expert slice: 8 expert slots (kRouterTopK) per 32-row scale group.
struct GuSliceIx {
    uint32_t i;
    __device__ __forceinline__ uint32_t group() const { return i >> 3; }
    __device__ __forceinline__ uint32_t slot() const { return i & 7u; }
};

// Shared-memory union of the W4 FFN pre launch: a work-group runs either the shared-expert / router half or a
// routed-expert (VJ_Q4_DOT8) half, never both, so both layouts overlay the same LDS bytes. The pre half needs
// 13,472 B (s_f + the SoA Q8_1 staging + scales + xsum + reduction), the routed half 3,200 B; the router tail
// (s_last / group score / candidates) sits after the union. Total 14,248 B <= 16,384 B.
struct PreGuW4Lds {
    union {
        struct {
            float    f[kMaxD];
            uint32_t q[8u * kMaxNbD];
            float    sc[kMaxNbD];
            int32_t  xsum[kMaxNbD];
            float    red[8];
        } pre;
        MoeW4ActLds dot;
    } u;
    uint32_t last;
    float    gscore[kRouterGroups];
    float    cv[kRouterGroups * kRouterTopK];
    uint32_t ci[kRouterGroups * kRouterTopK];
    float    cp[kRouterGroups * kRouterTopK];
};

template <uint32_t GTY, uint32_t UTY>
VJ_DEV void ffn_pre_gu_body(const FfnPreGuArgs& k) {
    const FfnPreArgs& a = k.pre;
    const uint32_t gu_rpw = (a.rbf16 == 2u) ? kRouterRowsPerWgQ8 : kRouterRowsPerWg;  // Q8 router: one row per half-wave
    const uint32_t gu_wg0 = (a.rrows + gu_rpw - 1u) / gu_rpw;                         // == router_wgs of the pre half
    const uint32_t gu_i = blockIdx.x - gu_wg0;                                      // wraps for the router work-groups

    if (gu_i < k.n_gu) {
        __shared__ uint32_t s_go;
        if (threadIdx.x == 0u) {
            const bool ok = ar::handoff_wait(k.sync, k.epoch, k.status);
            ar::handoff_acquire();
            s_go = ok ? 1u : 0u;
        }
        __syncthreads();
        if (!s_go) {
            if (threadIdx.x == 0u) ar::ar_note_site(k.status, vegajet::vmar::kSiteGridBarrier, blockIdx.x, k.epoch);
            return;
        }
        gu_q8_body<GTY, UTY, GuSliceIx, false>(k.gu, GuSliceIx{gu_i});
        return;
    }

#define VJ_FP_WG (blockIdx.x < gu_wg0 ? blockIdx.x : blockIdx.x - k.n_gu)
#define VJ_FP_NWG (gridDim.x - k.n_gu)
#define VJ_FP_EXPORT_CODES(dst, s) export_codes(dst, s, tid, d);
#define VJ_FP_STORE_F32(p, i, v) ar::stg_f32(p, i, v)
#define VJ_FP_RELEASE ar::handoff_drain
// Only wave 0 (lanes 0..7) stores ids / wt in fused_router_top8; handoff_publish drains that wave before the
// glc slc flag store, so the old all-wave drain + __syncthreads() pair before it was redundant.
#define VJ_FP_TOP8(...)                                           \
    fused_router_top8<true>(__VA_ARGS__);                         \
    if (tid == 0u) ar::handoff_publish(k.sync, k.epoch)
#include "vj_ling_ffn_pre_body.hiph"
}

// VEGAJET_DENSE_W4=1 twin: the shared-expert gate / up planes are VJ_Q4_DOT8. The routed-expert slice and the
// hand-off protocol are the same code as ffn_pre_gu_body.
template <uint32_t GTY, uint32_t UTY>
VJ_DEV void ffn_pre_gu_w4_body(const FfnPreGuArgs& k) {
    const FfnPreArgs& a = k.pre;
    const uint32_t gu_rpw = (a.rbf16 == 2u) ? kRouterRowsPerWgQ8 : kRouterRowsPerWg;  // Q8 router: one row per half-wave
    const uint32_t gu_wg0 = (a.rrows + gu_rpw - 1u) / gu_rpw;                         // == router_wgs of the pre half
    const uint32_t gu_i = blockIdx.x - gu_wg0;                                      // wraps for the router work-groups
    __shared__ PreGuW4Lds sh;

    if (gu_i < k.n_gu) {
        __shared__ uint32_t s_go;
        if (threadIdx.x == 0u) {
            const bool ok = ar::handoff_wait(k.sync, k.epoch, k.status);
            ar::handoff_acquire();
            s_go = ok ? 1u : 0u;
        }
        __syncthreads();
        if (!s_go) {
            if (threadIdx.x == 0u) ar::ar_note_site(k.status, vegajet::vmar::kSiteGridBarrier, blockIdx.x, k.epoch);
            return;
        }
        gu_q8_body<GTY, UTY, GuSliceIx, true>(k.gu, GuSliceIx{gu_i}, &sh.u.dot);
        return;
    }

#define VJ_FP_W4 1
#define VJ_FP_EXT_LDS 1
#define VJ_FP_WG (blockIdx.x < gu_wg0 ? blockIdx.x : blockIdx.x - k.n_gu)
#define VJ_FP_NWG (gridDim.x - k.n_gu)
#define VJ_FP_EXPORT_SOA_CODES(dst, s) export_codes_soa(dst, s, tid, d);
#define VJ_FP_STORE_F32(p, i, v) ar::stg_f32(p, i, v)
#define VJ_FP_RELEASE ar::handoff_drain
#define VJ_FP_TOP8(...)                                           \
    fused_router_top8<true>(__VA_ARGS__);                         \
    if (tid == 0u) ar::handoff_publish(k.sync, k.epoch)
#define s_f sh.u.pre.f
#define s_q sh.u.pre.q
#define s_sc sh.u.pre.sc
#define s_xsum sh.u.pre.xsum
#define s_red sh.u.pre.red
#define s_last sh.last
#define s_gscore sh.gscore
#define s_cv sh.cv
#define s_ci sh.ci
#define s_cp sh.cp
#include "vj_ling_ffn_pre_body.hiph"
#undef s_cp
#undef s_ci
#undef s_cv
#undef s_gscore
#undef s_last
#undef s_red
#undef s_xsum
#undef s_sc
#undef s_q
#undef s_f
#undef VJ_FP_EXT_LDS
#undef VJ_FP_W4
}

}  // namespace straight
}  // namespace vjling

#if defined(__HIP_DEVICE_COMPILE__)
#define VJ_PRE_GU_VGPR __attribute__((amdgpu_num_vgpr(48)))
#else
#define VJ_PRE_GU_VGPR
#endif

#define VJ_PRE_GU_KERNEL(NAME, G, U)                                        \
    extern "C" __global__ void __launch_bounds__(256, 4) VJ_PRE_GU_VGPR     \
    vj_ling_ffn_pre_gu_##NAME(const vjling::straight::FfnPreGuArgs k) { vjling::straight::ffn_pre_gu_body<G, U>(k); }

VJ_PRE_GU_KERNEL(1212, 12u, 12u)
VJ_PRE_GU_KERNEL(1214, 12u, 14u)
VJ_PRE_GU_KERNEL(1412, 14u, 12u)
VJ_PRE_GU_KERNEL(1414, 14u, 14u)
VJ_PRE_GU_KERNEL(0808, 8u, 8u)
VJ_PRE_GU_KERNEL(0202, 2u, 2u)

#define VJ_PRE_GU_W4_KERNEL(NAME, G, U)                                     \
    extern "C" __global__ void __launch_bounds__(256, 4) VJ_PRE_GU_VGPR     \
    vj_ling_ffn_pre_gu_w4_##NAME(const vjling::straight::FfnPreGuArgs k) { vjling::straight::ffn_pre_gu_w4_body<G, U>(k); }

VJ_PRE_GU_W4_KERNEL(1212, 12u, 12u)
VJ_PRE_GU_W4_KERNEL(1214, 12u, 14u)
VJ_PRE_GU_W4_KERNEL(1412, 14u, 12u)
VJ_PRE_GU_W4_KERNEL(1414, 14u, 14u)
VJ_PRE_GU_W4_KERNEL(0808, 8u, 8u)
VJ_PRE_GU_W4_KERNEL(0202, 2u, 2u)
