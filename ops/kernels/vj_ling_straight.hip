// SPDX-License-Identifier: AGPL-3.0-only
// Straight-line gfx906 decode kernels for bailingmoe3 (Ling-3.2-Air), TP=3 M=1.
//
// These four entry points replace the dense-projection phases that the live X-Ray capture shows running inside
// the bytecode VM at 136 GB/s/GPU (vj_vm_gdn_block / vj_vm_ffn_block / vj_vm_ffn_iq_block / vj_vm_attn_block):
//
//   vj_ling_kda_pre_q8   replaces  ArResRmsQ8 + 6x GemvQ8Dp4a                     (KDA block launch `a`)
//   vj_ling_kda_post_q8  replaces  QuantizeF32 + GemvQ8Dp4a + ArTile               (KDA block launch `o`)
//   vj_ling_kda_recur_post_q8  (opt-in) vj_kda_recur_chunk_kernel + vj_ling_kda_post_q8 in one launch
//   vj_ling_kda_full_q8  (opt-in) vj_ling_kda_pre_q8 + vj_ling_kda_recur_post_q8: the whole KDA block in one launch
//   vj_ling_ffn_pre_q8   replaces  ArResRmsQ8 + RmsF32 + 3x GemvQ8Dp4a + Q8_1(fn)  (FFN block launch 1)
//                        and, with VJ_LING_FUSE_ROUTER (default on), the standalone vj_ling_group_router_top8_kernel
//   vj_ling_ffn_post_q8  replaces  ActMulQ8 + GemvQ8Dp4a + MoeExpertCombine + ArTile (MoE FFN tail)
//
// The last two are what removes the two bytecode launches per MoE block that the X-Ray capture shows costing
// Norm/HC/Q 2.61 ms, ActMul 1.05 ms and MoeComb 0.20 ms: the FFN input's Q8_1 pair (`fn, fs`) is exported from
// the launch that already stages that vector, and the whole FFN tail runs as one dispatch.
//
// What changes in the timing is not the dot product -- the VM already emits the same v_dot4_i32_i8 loop -- it
// is (a) one launch instead of a phase chain with GridBarriers, (b) one LDS staging of the normalized
// activation per work-group instead of one per projection, and (c) no interpreter dispatch at all.
//
// Numerics are transcriptions of the VM routines (vj_ling_straight_common.hiph names the routine each helper
// mirrors); test_ling_straight.py compiles this same file for the CPU and diffs every output against a
// reference implementation of those ops.
//
// Gate contract (hsaco_gates.txt in this directory, class `stream`):
//   0 B private segment, 0 VGPR/SGPR spills, vgpr_count <= 48, code < 24576 B per entry point,
//   no MUBUF->LDS dword load, no s_bfe_i64 / buffer_wbinvl1, kernarg_bytes == hbcx.
#if !defined(VJ_CPU_EMU)
#include <hip/hip_runtime.h>
#endif

#include "vj_ling_straight_abi.hpp"
#include "vj_ling_straight_common.hiph"
#include "vj_ling_straight_ar.hiph"
#include "vj_ling_w4.hiph"      // VJ_Q4_DOT8 SoA activation staging + XOR-8 dense dots (MTP W4 twins)
#include "vj_ling_common.hiph"   // vjling::xor_f32 / xor_u32 / sigmoid_ref: the grouped router's own primitives

namespace vjling {
namespace straight {

// ---------------------------------------------------------------------------------------------------------
// Fused group-limited top-8 router (VJ_LING_FUSE_ROUTER) -- the tail of vj_ling_ffn_pre_q8.
//
// Cross-work-group hand-off without a grid barrier and without spinning: every router work-group writes its
// logits, makes them visible at agent scope (s_waitcnt vmcnt(0); the gfx906 L1 is write-through, so that is
// the whole release), then bumps a per-launch arrival counter. The work-group that sees `router_wgs - 1` is the
// last one; by then every logit of this launch is in L2. It resets the counter for the next token and runs the
// selection, reading the 512 logits with GLC loads (L2, never a stale L1 line), so no buffer_wbinvl1 is needed.
// Nothing ever waits on another work-group, so there is no co-residency assumption and no hang mode.
// ---------------------------------------------------------------------------------------------------------
#if defined(VJ_CPU_EMU)
VJ_DEV uint32_t arrive_agent(uint32_t* p) { return __atomic_fetch_add(p, 1u, __ATOMIC_SEQ_CST); }
VJ_DEV void     reset_agent(uint32_t* p) { __atomic_store_n(p, 0u, __ATOMIC_SEQ_CST); }
VJ_DEV float    load_l2(const float* p) { return *p; }
VJ_DEV void     release_agent() {}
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
// gfx906 agent-scope release: s_waitcnt vmcnt(0) lgkmcnt(0) (no cache maintenance; L1 is write-through).
__device__ __forceinline__ void release_agent() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent"); }
#endif

// (value, index, unbiased probability) -- vj_vm_group_router.hip's Cand, field for field.
struct RCand { float v; uint32_t i; float p; };

#if defined(VJ_CPU_EMU)
// CPU emulator path keeps the original butterfly arg-max / top-8 transcription (the GPU path below is the
// Wave64 DPP + bitonic-network implementation of the same total order).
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
template <bool kHandoffIds = false>
VJ_DEV void fused_router_top8(const FfnPreArgs& a, uint32_t wave, uint32_t lane, float* s_gscore, float* s_cv,
                              uint32_t* s_ci, float* s_cp, float* s_scratch) {
    (void)s_scratch;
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
            // kHandoffIds (vj_ling_ffn_pre_gu_*): work-groups of the same launch read ids, so the store is glc slc.
            if constexpr (kHandoffIds) ar::store4(reinterpret_cast<uint64_t>(a.ids + lane), mine_i);
            else a.ids[lane] = static_cast<int32_t>(mine_i);
            a.wt[lane]  = w;
        }
    }
}
#else  // !VJ_CPU_EMU
namespace router_fast {

// Wave64 lane exchange: DPP quad permutations for xor 1/2 (no LDS traffic, no lgkmcnt wait), ds_swizzle for
// xor 4/8/16 (within the 32-lane half), and __shfl_xor only for the one cross-half exchange (xor 32).
VJ_DEV uint32_t lane_xor1(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0xB1, 0xF, 0xF, true));
}
VJ_DEV uint32_t lane_xor2(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0x4E, 0xF, 0xF, true));
}
template <uint32_t M>
VJ_DEV uint32_t lane_xor(uint32_t v) {
    if constexpr (M == 1u) return lane_xor1(v);
    else if constexpr (M == 2u) return lane_xor2(v);
    else if constexpr (M < 32u)
        return static_cast<uint32_t>(
            __builtin_amdgcn_ds_swizzle(static_cast<int>(v), static_cast<int>((M << 10) | 0x1fu)));
    else
        return static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), static_cast<int>(M), 64));
}
template <uint32_t M>
VJ_DEV float lane_xor_f32(float v) {
    return __int_as_float(static_cast<int>(lane_xor<M>(static_cast<uint32_t>(__float_as_int(v)))));
}
VJ_DEV float lane_read_f32(float v, uint32_t l) {
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), static_cast<int>(l)));
}
VJ_DEV uint32_t lane_read_u32(uint32_t v, uint32_t l) {
    return static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(v), static_cast<int>(l)));
}

// Total order (float value descending, expert id ascending) packed into one unsigned 64-bit key:
// the top 32 bits are the IEEE float mapped to a monotone unsigned order (with -0 canonicalised to +0 so the
// tie-break matches C float equality), the low 32 bits are ~index so a larger key means the smaller index.
VJ_DEV uint64_t make_key(float v, uint32_t idx) {
    const uint32_t bits = static_cast<uint32_t>(__float_as_int(v));
    const uint32_t b = (bits == 0x80000000u) ? 0u : bits;
    const uint32_t ord = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint32_t>(~idx);
}
VJ_DEV uint32_t key_idx(uint64_t key) {
    return ~static_cast<uint32_t>(key);
}
template <uint32_t M>
VJ_DEV uint64_t key_xor(uint64_t key) {
    const uint32_t plo = lane_xor<M>(static_cast<uint32_t>(key));
    const uint32_t phi = lane_xor<M>(static_cast<uint32_t>(key >> 32));
    return (static_cast<uint64_t>(phi) << 32) | plo;
}

// One bitonic compare-exchange stage: partner lane = lane ^ M, block size K (direction alternates on bit K;
// the inverted direction makes the final k = 64 / k = 32 block descending, lane 0 = largest key).
template <uint32_t M, uint32_t K>
VJ_DEV void bitonic_stage(uint64_t& key, uint32_t lane) {
    const uint64_t p = key_xor<M>(key);
    const bool dir_asc = ((lane & K) != 0u);
    const bool keep_max = (((lane & M) != 0u) == dir_asc);
    const bool gt = (key > p);
    key = keep_max ? (gt ? key : p) : (gt ? p : key);
}
template <uint32_t K, uint32_t J>
VJ_DEV void bitonic_inner(uint64_t& key, uint32_t lane) {
    bitonic_stage<J, K>(key, lane);
    if constexpr (J > 1u) bitonic_inner<K, J / 2u>(key, lane);
}
template <uint32_t K, uint32_t LIMIT>
VJ_DEV void bitonic_outer(uint64_t& key, uint32_t lane) {
    bitonic_inner<K, K / 2u>(key, lane);
    if constexpr (K < LIMIT) bitonic_outer<K * 2u, LIMIT>(key, lane);
}

// Top-2 values of a 64-lane wave (values only: the group score is sum_rows of the two largest selection values,
// tie order independent). Two groups are reduced in lockstep so the independent shuffles fill the DS latency.
template <uint32_t M>
VJ_DEV void top2_round(float& a10, float& a20, float& a11, float& a21) {
    const float b10 = lane_xor_f32<M>(a10);
    const float b20 = lane_xor_f32<M>(a20);
    const float b11 = lane_xor_f32<M>(a11);
    const float b21 = lane_xor_f32<M>(a21);
    const float n10 = fmaxf(a10, b10);
    const float n20 = fmaxf(fmaxf(a20, b20), fminf(a10, b10));
    const float n11 = fmaxf(a11, b11);
    const float n21 = fmaxf(fmaxf(a21, b21), fminf(a11, b11));
    a10 = n10; a20 = n20; a11 = n11; a21 = n21;
}

}  // namespace router_fast

// vj_ling_group_router_top8_kernel for one token on a 256-thread work-group: wave w owns expert groups w and
// w + 4 (64 experts each, lane == expert inside the group) in phase 1, then each wave sorts ONE selected group
// (rank == wave) in parallel in phase 2, and wave 0 merges the 32 candidates in phase 3.
//
// Bit-identical to the standalone router: sigmoid_ref(x), optional + bias, group score = (float)((double)t1 +
// (double)t2) over the two largest selection values, rank with the (so > my || (so == my && o < g)) rule,
// per-selected-group top-8 sorted by (value desc, id asc), global top-8 in that same total order, then the
// double accumulation of p in selection order, clamp (F16 min), divide and scale.  s_scratch is >= 1024 floats
// of dead LDS (the caller's s_f staging) holding sel[512] and p[512] so waves can be reassigned to selected
// groups; it is written before the first barrier and read before the second.
template <bool kHandoffIds = false>
VJ_DEV void fused_router_top8(const FfnPreArgs& a, uint32_t wave, uint32_t lane, float* s_gscore, float* s_cv,
                              uint32_t* s_ci, float* s_cp, float* s_scratch) {
    using namespace router_fast;
    float* const s_sel  = s_scratch;
    float* const s_prob = s_scratch + kRouterExperts;

    float selv0, selv1;
#pragma unroll
    for (uint32_t h = 0; h < 2u; ++h) {
        const uint32_t g = wave + 4u * h;
        const uint32_t e = (g << 6) + lane;
        const float x = load_l2(a.logits + e);
        const float p = vjling::sigmoid_ref(x);
        const float sel = a.rbias ? p + a.rbias[e] : p;
        if (h == 0u) selv0 = sel; else selv1 = sel;
        s_sel[e]  = sel;
        s_prob[e] = p;
    }

    // ---- group score: top-2 selection values of each of the 8 groups ----
    float a10 = selv0, a20 = -INFINITY, a11 = selv1, a21 = -INFINITY;
    top2_round<1u>(a10, a20, a11, a21);
    top2_round<2u>(a10, a20, a11, a21);
    top2_round<4u>(a10, a20, a11, a21);
    top2_round<8u>(a10, a20, a11, a21);
    top2_round<16u>(a10, a20, a11, a21);
    const float h10 = lane_read_f32(a10, 32u), h20 = lane_read_f32(a20, 32u);
    const float h11 = lane_read_f32(a11, 32u), h21 = lane_read_f32(a21, 32u);
    const float m10 = fmaxf(a10, h10);
    const float m20 = fmaxf(fmaxf(a20, h20), fminf(a10, h10));
    const float m11 = fmaxf(a11, h11);
    const float m21 = fmaxf(fmaxf(a21, h21), fminf(a11, h11));
    if (lane == 0u) {
        s_gscore[wave]      = static_cast<float>(static_cast<double>(m10) + static_cast<double>(m20));
        s_gscore[wave + 4u] = static_cast<float>(static_cast<double>(m11) + static_cast<double>(m21));
    }
    __syncthreads();

    // ---- phase 2: every wave takes the selected group whose rank == wave and sorts its 64 experts ----
    // Lanes 0..7 each own one group's rank (lower-index tie-break preserved); ballot picks the group for this wave.
    const uint32_t og = lane & 7u;
    const float my = s_gscore[og];
    uint32_t rank = 0u;
#pragma unroll
    for (uint32_t o = 0; o < kRouterGroups; ++o) {
        const float so = s_gscore[o];
        rank += (so > my || (so == my && o < og)) ? 1u : 0u;
    }
    const uint64_t gmask = __builtin_amdgcn_ballot_w64((lane < kRouterGroups) && (rank == wave));
    const uint32_t gsel = static_cast<uint32_t>(__ffsll(static_cast<long long>(gmask)) - 1);

    const uint32_t e = (gsel << 6) + lane;
    uint64_t key = make_key(s_sel[e], e);
    bitonic_outer<2u, 64u>(key, lane);
    (void)s_cp;
    if (lane < kRouterTopK) {
        const uint32_t idx = key_idx(key);
        const uint32_t slot = wave * kRouterTopK + lane;
        s_cv[slot] = s_sel[idx];
        s_ci[slot] = idx;
    }
    __syncthreads();

    // ---- phase 3 (wave 0): merge the 4 x 8 = 32 candidates into the final top-8, weights in selection order ----
    if (wave == 0u) {
        uint64_t fkey = 0ull;
        if (lane < kRouterGroupUsed * kRouterTopK) fkey = make_key(s_cv[lane], s_ci[lane]);
        bitonic_outer<2u, 32u>(fkey, lane);
        double   sum = 0.0;                      // ggml_vec_sum_f32: ggml_float accumulation, in order
        uint32_t mine_i = 0;
        float    mine_p = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < kRouterTopK; ++j) {
            const uint32_t idx = key_idx(lane_read_u32(static_cast<uint32_t>(fkey), j));
            const float pj = s_prob[idx];
            sum += static_cast<double>(pj);
            if (lane == j) { mine_i = idx; mine_p = pj; }
        }
        if (lane < kRouterTopK) {
            float w = mine_p;
            if (a.rnorm_w) {
                float s = static_cast<float>(sum);
                s = s < 6.103515625e-5f ? 6.103515625e-5f : s;    // ggml_clamp(sum, F16 min, inf)
                w = w / s;                                        // ggml_div
            }
            if (a.rscale != 0.0f && a.rscale != 1.0f) w = w * a.rscale;   // ggml_scale
            if constexpr (kHandoffIds) ar::store4(reinterpret_cast<uint64_t>(a.ids + lane), mine_i);
            else a.ids[lane] = static_cast<int32_t>(mine_i);
            a.wt[lane] = w;
        }
    }
}
#endif  // VJ_CPU_EMU

// vj_ling_verify_m.hip includes this file for the helpers above only (the fused router selection).
#if !defined(VJ_LING_HELPERS_ONLY)
// ---------------------------------------------------------------------------------------------------------
// 1. KDA pre-projection: RMSNorm(hidden) -> Q8_1 in LDS, then all six input projections from that staging.
//
// Grid: kda_pre_grid(rows5) work-groups (176 for Ling-3.2-Air at TP=3), 256 threads, 8 rows per work-group
// pass (one row per half-wave, 32 lanes per row, 5 blocks of 32 per lane at d = 2560).  Every work-group
// stages the same vector, so the staging cost is amortised over all six projections.
// ---------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kThreads, 4)
vj_ling_kda_pre_q8(const KdaPreArgs a) {
    __shared__ int8_t s_q[kMaxD];
    __shared__ float  s_sc[kMaxD / 32u];
    __shared__ float  s_red[8];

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

    // ---- stage 2: block-32 Q8_1 (quant_block order; mx is the block max of the raw / normalized value)----
    const float scale_mul = a.norm_w ? 1.0f : inv;   // an absorbed gamma folds rsqrt into the block scale
    for (uint32_t b = hw; b < nb; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = 0.0f;
        if (c < d) v = a.delta ? (a.delta[c] + a.hidden[c]) : a.hidden[c];
        if (a.norm_w && c < d) v = v * inv * a.norm_w[c];
        quant_block(v, c, d, scale_mul, sub, s_q, s_sc, b);
    }
    __syncthreads();

    // ---- six projections off the one staging ------------------------------------------------------------
    // Work-group w owns the kRowsPerWg-row blocks w, w + nwg, ... of every projection, so the grid covers
    // nwg * kRowsPerWg rows per pass and each row is computed exactly once. Without the work-group term below
    // (r0 always 0) every work-group re-ran every row: the same numbers, but gridDim.x times the weight traffic,
    // which is the entire cost of this phase.
#pragma unroll
    for (uint32_t m = 0; m < kProjCount; ++m) {
        for (uint32_t r0 = wg * kRowsPerWg; r0 < a.rows[m]; r0 += nwg * kRowsPerWg) {
            const uint32_t r1 = (r0 + kRowsPerWg < a.rows[m]) ? (r0 + kRowsPerWg) : a.rows[m];
            gemv_q8_block(a.wq[m], a.ws[m], s_q, s_sc, r0, r1, d, nb, sub, hw, a.y[m]);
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
extern "C" __global__ void __launch_bounds__(kThreads, 4)
vj_ling_kda_post_q8(const KdaPostArgs a) {
    __shared__ int8_t s_q[kMaxInner];
    __shared__ float  s_sc[kMaxInner / 32u];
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
        quant_div(v, c, k, sub, s_q, s_sc, b);
    }
    __syncthreads();

    // ---- this work-group's rows: attn_output tile -> partial ---------------------------------------------
    for (uint32_t r = r0 + hw; r < r1; r += kRowsPerWg) {
        const float acc = gemv_q8_row(a.w + static_cast<uint64_t>(r) * k,
                                      a.ws + static_cast<uint64_t>(r) * nb, s_q, s_sc, nb, sub);
        if (sub == 0u) a.partial[r] = acc;
    }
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
    ar::reduce_tile(a.ar, wg, tid, kThreads, a.hidden);
}

// ---------------------------------------------------------------------------------------------------------
// 2b. KDA recurrence (one token) + post-projection + AllReduce + residual in one launch.
//
// Roles, flags and forward progress: KdaRecurPostArgs in vj_ling_straight_abi.hpp. Arithmetic: every expression and
// every reduction order is vj_vm_kda.hip's (one state row per half-wave, the same butterflies, the same per-wave
// partial sums of o^2), so state, conv ring and y are bit-identical to vj_kda_recur_chunk_kernel at T = 1; from y
// on it is vj_ling_kda_post_q8.
// ---------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kThreads, 4)
vj_ling_kda_recur_post_q8(const KdaRecurPostArgs a) {
#define VJ_RP_STAGING                 \
    __shared__ int8_t s_q[kMaxInner]; \
    __shared__ float  s_sc[kMaxInner / 32u];
#define VJ_RP_QUANTIZE(v, c, b) quant_div(v, c, k, sub, s_q, s_sc, b)
#define VJ_RP_ROWS(r0, r1)                                                                                   \
    for (uint32_t r = r0 + hw; r < r1; r += kRowsPerWg) {                                                    \
        const float acc = gemv_q8_row(a.post.w + static_cast<uint64_t>(r) * k,                               \
                                      a.post.ws + static_cast<uint64_t>(r) * nb, s_q, s_sc, nb, sub);        \
        if (sub == 0u) a.post.partial[r] = acc;                                                              \
    }
#include "vj_ling_recur_post.hiph"
}

// ---------------------------------------------------------------------------------------------------------
// 2c. The whole KDA block in one launch: 1. + 2b. (roles and hand-offs: KdaFullArgs). Every output is bit-identical to
// vj_ling_kda_pre_q8 followed by vj_ling_kda_recur_post_q8.
// ---------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kThreads, 4)
vj_ling_kda_full_q8(const KdaFullArgs f) {
    const KdaRecurPostArgs& a = f.rp;
#define VJ_RP_KDA_FULL 1
#define VJ_RP_PRE_CODE int8_t
#define VJ_RP_PRE_QUANTIZE(v, c, b) quant_block(v, c, d, scale_mul, sub, pre_q, pre_sc, b)
#define VJ_RP_PRE_ROW(m, r, acc)                                                                             \
    acc = gemv_q8_row(f.pre.wq[m] + static_cast<uint64_t>(r) * d, f.pre.ws[m] + static_cast<uint64_t>(r) * dnb, \
                      pre_q, pre_sc, dnb, sub)
#define VJ_RP_STAGING                 \
    __shared__ int8_t s_q[kMaxInner]; \
    __shared__ float  s_sc[kMaxInner / 32u];
#define VJ_RP_QUANTIZE(v, c, b) quant_div(v, c, k, sub, s_q, s_sc, b)
#define VJ_RP_ROWS(r0, r1)                                                                                   \
    for (uint32_t r = r0 + hw; r < r1; r += kRowsPerWg) {                                                    \
        const float acc = gemv_q8_row(a.post.w + static_cast<uint64_t>(r) * k,                               \
                                      a.post.ws + static_cast<uint64_t>(r) * nb, s_q, s_sc, nb, sub);        \
        if (sub == 0u) a.post.partial[r] = acc;                                                              \
    }
#include "vj_ling_recur_post.hiph"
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
vj_ling_ffn_pre_q8(const FfnPreArgs a) {
#define VJ_FP_WG blockIdx.x
#define VJ_FP_NWG gridDim.x
#define VJ_FP_EXPORT_CODES(dst, s) for (uint32_t i = tid; i < d; i += kThreads) dst[i] = s[i];
#define VJ_FP_STORE_F32(p, i, v) p[i] = v
#define VJ_FP_RELEASE release_agent
#define VJ_FP_TOP8 fused_router_top8
#include "vj_ling_ffn_pre_body.hiph"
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
extern "C" __global__ void __launch_bounds__(kThreads, 4)
vj_ling_ffn_post_q8(const FfnPostArgs a) {
    __shared__ int8_t   s_q[kMaxFfnInner];
    __shared__ float    s_sc[kMaxFfnInner / 32u];
    __shared__ uint32_t s_ok;

    const uint32_t tid = threadIdx.x, wg = blockIdx.x;
    if (wg >= vegajet::vmar::ar_tiles(a.ar)) return;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t inner = a.inner, nb = inner >> 5;
    const uint32_t r0 = wg * a.ar.tile_rows;
    const uint32_t r1 = (r0 + a.ar.tile_rows < a.rows) ? (r0 + a.ar.tile_rows) : a.rows;

    // ---- stage 1: shared SwiGLU+clamp -> Q8_1 (quant_block form, scale_mul = 1) --------------------------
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
        quant_block(v, c, inner, 1.0f, sub, s_q, s_sc, b);
    }
    __syncthreads();

    // ---- stage 2: this work-group's rows of the shared down projection + the routed combine ---------------
    for (uint32_t r = r0 + hw; r < r1; r += kRowsPerWg) {
        float acc = gemv_q8_row(a.dw + static_cast<uint64_t>(r) * inner,
                                a.ds + static_cast<uint64_t>(r) * nb, s_q, s_sc, nb, sub);
        // MoeExpertCombine's arithmetic: acc starts at the shared expert's output, then one fmaf per expert, so the
        // sum is the same chain the VM ran (gemv_q8_row returns the half-wave butterfly value on every lane).
        if (a.ed && a.wt) {
            for (uint32_t e = 0; e < a.top_k; ++e)
                acc = fmaf(a.wt[e], a.ed[static_cast<uint64_t>(e) * a.rows + r], acc);
        }
        if (sub == 0u) a.partial[r] = acc;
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

#endif  // VJ_LING_HELPERS_ONLY

#if !defined(VJ_CPU_EMU)
// =============================================================================================================
// Rank-0 blk.<nextn> (MTP) straight-line draft path for Ling-3.2-Air (bailingmoe3).
//
// The per-row interpreter used to pay 14 in-kernel GridBarriers (5 launches, 28 non-barrier ops) and streamed
// every projection through the generic bytecode kernels. A draft token now runs eight small streaming kernels
// with the arithmetic of the op each replaces (bit-identical draft ids):
//   vj_ling_mtp_mla_proj_q8   attn_norm + qn/qp/kvl/kpe/gt projections (one LDS staging of the normalized vector)
//   vj_ling_mtp_mla_post_q8   kv RMS norm + q/k_pe RoPE + KV store + MlaAbsorb (role-partitioned, no grid barrier)
//   vj_ling_mtp_latent_q8     LatentAttention (same 7-way Split-KV / merge order as vj_vm_mla_block)
//   vj_ling_mtp_attn_out_q8   GatedNorm (O*sigmoid(gt) -> Q8_1) + attn_output GEMV
//   vj_ling_mtp_ffn_pre_q8    Ffn RMS norm + router logits + shared gate/up (router / shared WGs in one launch)
//   vj_ling_mtp_ffn_mid_q8    shared SwiGLU->Q8 + shared down + routed gate/up expert GEMV
//   vj_ling_mtp_ffn_down_q8   routed SwiGLU->Q8 + routed down expert GEMV (all top-k slots, LDS activations)
//   vj_ling_mtp_headnorm_q8   MoeExpertCombine + layer_output_norm -> Q8_1 / chain hidden (one work-group)
// All parameters live in one host-built MtpFastDesc (see core/vm_ling_dispatch.hpp; mirrored layout pinned there).
// =============================================================================================================
constexpr uint32_t kMtpThreads  = 256u;
constexpr uint32_t kMtpMaxD     = 2560u;
constexpr uint32_t kMtpMaxShared = 1024u;
constexpr uint32_t kMtpMaxFf    = 1024u;
constexpr uint32_t kMtpMaxAttr  = 8192u;
constexpr uint32_t kMtpMaxKv    = 512u;
constexpr uint32_t kMtpMaxRope  = 64u;
constexpr uint32_t kMtpMaxTopK  = 8u;
constexpr uint32_t kMtpFlagGeGlu        = 1u << 4;
constexpr uint32_t kMtpFlagSiluClampPost = 1u << 29;
constexpr uint32_t kMtpFlagSwigluClamp  = 1u << 19;

struct alignas(8) MtpRowArgs { uint64_t desc; uint32_t pos; uint32_t pad; };
struct alignas(8) MtpQ8Proj { uint64_t w, ws, y; uint32_t rows, cols; };
struct alignas(8) MtpFastDesc {
    uint64_t x_va, res_va, res2_va, status_va;
    uint32_t d, nwg_vm;
    float eps;
    uint32_t pad0;
    uint64_t attn_gamma;
    MtpQ8Proj proj[5];
    uint64_t kv_norm_gamma, kvn_va, qp_va, kpe_va, kpe_invf, qa_va, kb_w;
    uint32_t nope, kv_lora, rope, heads;
    uint32_t kb_aux0, kv_page_tokens;
    uint64_t cache_k, cache_v, page_table;
    uint64_t lat_query, lat_rot_query, lat_latent, lat_rot_key, lat_value_proj, lat_out, lat_ws;
    uint32_t lat_heads, lat_rank, lat_rot_dim, lat_output_dim;
    float lat_scale;
    uint32_t lat_flags, lat_vq8;
    uint64_t o_va, gt_va;
    uint64_t attn_out_w, attn_out_ws, attn_out_y;
    uint32_t attn_out_rows, attn_out_cols, gn_flags, gn_pad;
    uint64_t ffn_gamma, fn_q_va, fn_sc_va;
    uint64_t router_w, router_logits;
    uint32_t router_rows, router_cols, router_bf16, router_pad;
    uint64_t sg_w, sg_ws, sg_y;
    uint32_t sg_rows, sg_pad;
    uint64_t su_w, su_ws, su_y;
    uint32_t su_rows, su_pad;
    uint32_t shared_act_flags;
    float shared_act_eps;
    uint64_t sdown_w, sdown_ws, sdown_y;
    uint32_t sdown_rows, sdown_cols, sdown_pad0, sdown_pad1;
    uint64_t ids_va, wt_va;
    uint64_t rg_w, rg_ws, ru_w, ru_ws, eg_y, eu_y;
    uint64_t rg_w_stride, rg_s_stride, ru_w_stride, ru_s_stride;
    uint32_t r_act_rows, r_cols, r_k, r_experts;
    uint32_t routed_act_flags;
    float routed_act_eps;
    uint32_t rpad0, rpad1;
    uint64_t rd_w, rd_ws, ed_y;
    uint64_t rd_w_stride, rd_s_stride;
    uint32_t rd_rows, rd_cols, rd_pad0, rd_pad1;
    uint64_t headnorm_gamma, hn_va, hs_va;
    uint64_t efq_va, efs_va;   // Sub4Activation (int4 + float2{d,d*sum}) pair for VEGAJET_DENSE_W4=1, else 0
    uint32_t w4_mode, w4_pad;  // 1 = VJ_Q4_DOT8 dense + Q4_DOT8/Sub4 routed fast kernels (31-op template)
};
static_assert(sizeof(MtpFastDesc) == 864, "MtpFastDesc ABI size (mirrors vmling::MtpFastDesc)");
static_assert(sizeof(MtpQ8Proj) == 32, "MtpQ8Proj ABI size");
static_assert(sizeof(MtpRowArgs) == 16, "MtpRowArgs ABI size");
using GMtpDesc = const MtpFastDesc __attribute__((address_space(1)))*;

typedef uint32_t __attribute__((ext_vector_type(4))) mtp_v4;
using GPF  = const float __attribute__((address_space(1)))*;
using GPFS = float __attribute__((address_space(1)))*;
using GPI8 = const int8_t __attribute__((address_space(1)))*;
using GPI8S = int8_t __attribute__((address_space(1)))*;
using GPU8 = const uint8_t __attribute__((address_space(1)))*;
using GPU8S = uint8_t __attribute__((address_space(1)))*;
using GPU16 = const uint16_t __attribute__((address_space(1)))*;
using GPU16S = uint16_t __attribute__((address_space(1)))*;
using GPU32 = const uint32_t __attribute__((address_space(1)))*;
using GPU32S = uint32_t __attribute__((address_space(1)))*;
using GPI32 = const int32_t __attribute__((address_space(1)))*;
using GI32S = int32_t __attribute__((address_space(1)))*;
using GPV4 = const mtp_v4 __attribute__((address_space(1)))*;

VJ_DEV float gld_f32(uint64_t a) { return *reinterpret_cast<GPF>(a); }
VJ_DEV void  gst_f32(uint64_t a, float v) { *reinterpret_cast<GPFS>(a) = v; }
VJ_DEV int8_t gld_i8(uint64_t a) { return *reinterpret_cast<GPI8>(a); }
VJ_DEV void  gst_i8(uint64_t a, int8_t v) { *reinterpret_cast<GPI8S>(a) = v; }
VJ_DEV uint8_t gld_u8(uint64_t a) { return *reinterpret_cast<GPU8>(a); }
VJ_DEV void  gst_u8(uint64_t a, uint8_t v) { *reinterpret_cast<GPU8S>(a) = v; }
VJ_DEV uint16_t gld_u16(uint64_t a) { return *reinterpret_cast<GPU16>(a); }
VJ_DEV void  gst_u16(uint64_t a, uint16_t v) { *reinterpret_cast<GPU16S>(a) = v; }
VJ_DEV uint32_t gld_u32(uint64_t a) { return *reinterpret_cast<GPU32>(a); }
VJ_DEV void  gst_u32(uint64_t a, uint32_t v) { *reinterpret_cast<GPU32S>(a) = v; }
VJ_DEV void  gst_i32(uint64_t a, int32_t v) { *reinterpret_cast<GI32S>(a) = v; }
VJ_DEV void gld16(uint64_t a, uint32_t& x, uint32_t& y, uint32_t& z, uint32_t& w) {
    const mtp_v4 v = *reinterpret_cast<GPV4>(a); x = v[0]; y = v[1]; z = v[2]; w = v[3];
}
VJ_DEV void gld16_nt(uint64_t a, uint32_t& x, uint32_t& y, uint32_t& z, uint32_t& w) {
    const mtp_v4 v = __builtin_nontemporal_load(reinterpret_cast<GPV4>(a));
    x = v[0]; y = v[1]; z = v[2]; w = v[3];
}
VJ_DEV void lds16(const void* p, uint32_t& x, uint32_t& y, uint32_t& z, uint32_t& w) {
    const uint4 v = *reinterpret_cast<const uint4*>(p); x = v.x; y = v.y; z = v.z; w = v.w;
}
VJ_DEV uint16_t f32_to_f16_bits(float f) { return __half_as_ushort(__float2half_rn(f)); }
VJ_DEV float mtp_act(float g, float u, uint32_t flags, float eps) {
    if (flags & kMtpFlagSwigluClamp) { g = fminf(g, eps); u = fmaxf(-eps, fminf(u, eps)); }
    float act = (flags & kMtpFlagGeGlu)
        ? 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g)))
        : g / (1.0f + __expf(-g));
    if (flags & kMtpFlagSiluClampPost) { act = fminf(act, eps); u = fmaxf(-eps, fminf(u, eps)); }
    return act * u;
}

// MTP dense W4 twins: one row of a VJ_Q4_DOT8 dense plane (cols/2 bytes per row, FP16 block scales)
// against the permuted SoA Q8_1 activation staged by q8_block_soa(). Same int32 block dot as gemv_q4a8_dot4
// and the same fmaf chain / half-wave butterfly, so every output is bit-identical to GemvQ4A8.
template <uint32_t MAXNB>
VJ_DEV float mtp_w4_row_dot_lds(uint64_t waddr, uint64_t wsaddr, const uint32_t* sq, const float* xs,
                                const int32_t* sx8, uint32_t ns, uint32_t sub) {
    float a = 0.0f;
    for (uint32_t b = sub; b < ns; b += 32u) {
        uint32_t w0, w1, w2, w3;
        gld16_nt(waddr + (static_cast<uint64_t>(b) << 4), w0, w1, w2, w3);
        int32_t d = w4_word_dot_pre(w0, sq[b], sq[MAXNB + b], 0);
        d = w4_word_dot_pre(w1, sq[2u * MAXNB + b], sq[3u * MAXNB + b], d);
        d = w4_word_dot_pre(w2, sq[4u * MAXNB + b], sq[5u * MAXNB + b], d);
        d = w4_word_dot_pre(w3, sq[6u * MAXNB + b], sq[7u * MAXNB + b], d);
        d -= sx8[b];
        const uint16_t wd = gld_u16(wsaddr + (static_cast<uint64_t>(b) << 1));
        a = fmaf(static_cast<float>(d), f16_to_f32(wd) * xs[b], a);
    }
    return half_sum32(a);
}

// MTP routed-expert W4 dot: VJ_Q4_DOT8 weight nibbles x Sub4Activation int4 codes (v_dot8_i32_i4), matching
// gemv_q4(act4=true) with Sub4Activation: xd_mul=2, so the float2 scale lane xd[2b] (dscale) scales each block.
VJ_DEV int32_t mtp_dot8(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sdot8(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
VJ_DEV float mtp_w4_act4_row_dot_lds(uint64_t waddr, uint64_t wsaddr, const uint8_t* xq, const float* xs,
                                     uint32_t ns, uint32_t sub) {
    float a = 0.0f;
    for (uint32_t b = sub; b < ns; b += 32u) {
        uint32_t w0, w1, w2, w3, x0, x1, x2, x3;
        gld16_nt(waddr + (static_cast<uint64_t>(b) << 4), w0, w1, w2, w3);
        lds16(xq + (static_cast<uint64_t>(b) << 4), x0, x1, x2, x3);
        int32_t d = mtp_dot8(w0, x0, 0);
        d = mtp_dot8(w1, x1, d);
        d = mtp_dot8(w2, x2, d);
        d = mtp_dot8(w3, x3, d);
        const uint16_t wd = gld_u16(wsaddr + (static_cast<uint64_t>(b) << 1));
        a = fmaf(static_cast<float>(d), f16_to_f32(wd) * xs[2u * b], a);
    }
    return half_sum32(a);
}

// QuantizeF32 / ActMulQ8 Sub4Activation block (int4 codes two per byte, float2{d, d*sum} at 2b): exact
// transcription of quant_block(true, ...) in ops/kernels/vj_universal_vm.hip.
VJ_DEV void mtp_quant_sub4_block(float v, uint32_t c, uint32_t cols, uint32_t sub, uint32_t b,
                                 uint8_t* q, float* sc) {
    const float mx = half_max32(fabsf(v));
    const float d = mx * (1.0f / 7.0f);
    const float id = mx > 0.0f ? 7.0f / mx : 0.0f;
    int32_t code = 0;
    if (c < cols) code = max(-8, min(7, __float2int_rn(v * id)));
    const uint32_t odd = __shfl_down(static_cast<uint32_t>(code) & 0xFu, 1u, 32u);
    const float sum = half_sum32(static_cast<float>(code));
    if ((sub & 1u) == 0u)
        q[static_cast<uint64_t>(b) * 16u + (sub >> 1)] =
            static_cast<uint8_t>((static_cast<uint32_t>(code) & 0xFu) | (odd << 4));
    if (sub == 0u) { sc[2u * b] = d; sc[2u * b + 1u] = d * sum; }
}

// Bytecode gemv_q8 fast 8-row branch (32-element blocks, one fmaf per block), weights nontemporal (glc slc).
VJ_DEV float mtp_q8_8row_dot(uint64_t waddr, uint64_t wsaddr, const int8_t* xq, const float* xs,
                             uint32_t ns, uint32_t sub) {
    float a = 0.0f;
    for (uint32_t b = sub; b < ns; b += 32u) {
        uint32_t w0x, w0y, w0z, w0w, w1x, w1y, w1z, w1w;
        uint32_t x0x, x0y, x0z, x0w, x1x, x1y, x1z, x1w;
        gld16_nt(waddr + (static_cast<uint64_t>(b) << 5), w0x, w0y, w0z, w0w);
        gld16_nt(waddr + (static_cast<uint64_t>(b) << 5) + 16u, w1x, w1y, w1z, w1w);
        lds16(xq + (b << 5), x0x, x0y, x0z, x0w);
        lds16(xq + (b << 5) + 16u, x1x, x1y, x1z, x1w);
        int32_t d = dot4(w0x, x0x);
        d = dot4(w0y, x0y, d); d = dot4(w0z, x0z, d); d = dot4(w0w, x0w, d);
        d = dot4(w1x, x1x, d); d = dot4(w1y, x1y, d); d = dot4(w1z, x1z, d); d = dot4(w1w, x1w, d);
        const uint16_t wd = gld_u16(wsaddr + (static_cast<uint64_t>(b) << 1));
        a = fmaf(static_cast<float>(d), f16_to_f32(wd) * xs[b], a);
    }
    return half_sum32(a);
}

// Bytecode gemv_q8 fast small-row branch (rows <= 2*nwg && cols >= 512): 1 WG per row, 4 wave partials.
VJ_DEV void mtp_q8_smallrow(uint64_t wva, uint64_t wsva, const int8_t* xq, const float* xs,
                            uint32_t rows, uint32_t cols, uint64_t yva,
                            uint32_t wg, uint32_t nwg, uint32_t tid, float* sp) {
    const uint32_t lane = tid & 63u, wave = tid >> 6, n16 = cols >> 4, ns = cols >> 5;
    for (uint32_t r = wg; r < rows; r += nwg) {
        const uint64_t wr = wva + static_cast<uint64_t>(r) * cols;
        const uint64_t wdr = wsva + static_cast<uint64_t>(r) * ns * 2u;
        float a = 0.0f;
        for (uint32_t t = tid; t < n16; t += kMtpThreads) {
            uint32_t w0, w1, w2, w3, x0, x1, x2, x3;
            gld16(wr + (static_cast<uint64_t>(t) << 4), w0, w1, w2, w3);
            lds16(xq + (t << 4), x0, x1, x2, x3);
            const uint32_t b = t >> 1;
            int32_t d = dot4(w0, x0);
            d = dot4(w1, x1, d); d = dot4(w2, x2, d); d = dot4(w3, x3, d);
            const uint16_t wd = gld_u16(wdr + (static_cast<uint64_t>(b) << 1));
            a = fmaf(static_cast<float>(d), f16_to_f32(wd) * xs[b], a);
        }
        a = wave_sum64(a);
        if (lane == 0u) sp[wave] = a;
        __syncthreads();
        if (tid == 0u) gst_f32(yva + 4ull * r, sp[0] + sp[1] + sp[2] + sp[3]);
        __syncthreads();
    }
}

// Bytecode gemv_q8_experts fast branch (16-element half-blocks, one fmaf per half-block): the FFN kernels use it
// for both dense and expert-indexed Q8 projections. x / xd are the local LDS staging of the activation.
VJ_DEV float mtp_q8x_dot(uint64_t waddr, uint64_t wsaddr, const int8_t* x, const float* xd,
                         uint32_t cols, uint32_t sub) {
    const uint32_t n16 = cols >> 4;
    float a = 0.0f;
    for (uint32_t t = sub; t < n16; t += 32u) {
        uint32_t w0, w1, w2, w3, x0, x1, x2, x3;
        gld16_nt(waddr + (static_cast<uint64_t>(t) << 4), w0, w1, w2, w3);
        lds16(x + (t << 4), x0, x1, x2, x3);
        const uint32_t b = t >> 1;
        int32_t d = dot4(w0, x0);
        d = dot4(w1, x1, d); d = dot4(w2, x2, d); d = dot4(w3, x3, d);
        const uint16_t wd = gld_u16(wsaddr + (static_cast<uint64_t>(b) << 1));
        a = fmaf(static_cast<float>(d), f16_to_f32(wd) * xd[b], a);
    }
    return half_sum32(a);
}

// ---------------------------------------------------------------------------------------------------------
// K1: attn_norm + qn / qp / kvl / kpe / gt projections.
// ---------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kMtpThreads, 4)
vj_ling_mtp_mla_proj_q8(const MtpRowArgs arg) {
    __shared__ int8_t s_q[kMtpMaxD];
    __shared__ float  s_sc[kMtpMaxD / 32u];
    __shared__ float  s_red[8];
    __shared__ float  s_part[4];
    const GMtpDesc __restrict__ a = reinterpret_cast<GMtpDesc>(arg.desc);
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t wave = tid >> 6, lane = tid & 63u, sub = tid & 31u, hw = tid >> 5;
    const uint32_t d = a->d, nb = d >> 5;
    const uint64_t xva = a->x_va, rva = a->res_va, gva = a->attn_gamma;
    float ss = 0.0f;
    for (uint32_t i = tid; i < d; i += kMtpThreads) {
        const float v = gld_f32(xva + 4ull * i);
        ss = fmaf(v, v, ss);
    }
    ss = wave_sum64(ss);
    if (lane == 0u) s_red[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(d) + a->eps);
    // The draft row enters with an all-zero residual row: write $res = $x and normalize $x.
    if (wg == 0u)
        for (uint32_t i = tid; i < d; i += kMtpThreads) gst_f32(rva + 4ull * i, gld_f32(xva + 4ull * i));
    for (uint32_t b = hw; b < nb; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = 0.0f;
        if (c < d) v = (gld_f32(xva + 4ull * c) * inv) * gld_f32(gva + 4ull * c);
        quant_block(v, c, d, 1.0f, sub, s_q, s_sc, b);
    }
    __syncthreads();
#pragma unroll
    for (uint32_t p = 0; p < 5u; ++p) {
        const uint32_t rows = a->proj[p].rows, cols = a->proj[p].cols, ns = cols >> 5;
        const uint64_t wv = a->proj[p].w, wsv = a->proj[p].ws, yv = a->proj[p].y;
        if (rows == 0u) continue;
        if (rows <= 2u * a->nwg_vm && cols >= 512u) {
            mtp_q8_smallrow(wv, wsv, s_q, s_sc, rows, cols, yv, wg, nwg, tid, s_part);
        } else {
            for (uint32_t r = wg * 8u + hw; r < rows; r += nwg * 8u) {
                const float v = mtp_q8_8row_dot(wv + static_cast<uint64_t>(r) * cols,
                                                wsv + static_cast<uint64_t>(r) * ns * 2u, s_q, s_sc, ns, sub);
                if (sub == 0u) gst_f32(yv + 4ull * r, v);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// K2: kv RMSNorm + kpe / qp split-half RoPE + KV store + MlaAbsorb F32 (role-partitioned, no grid barrier).
// ---------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kMtpThreads, 6)
vj_ling_mtp_mla_post_q8(const MtpRowArgs arg) {
    __shared__ float s_kvn[kMtpMaxKv];
    __shared__ float s_kpe[kMtpMaxRope];
    const GMtpDesc __restrict__ a = reinterpret_cast<GMtpDesc>(arg.desc);
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t lane = tid & 63u, wave = tid >> 6, sub = tid & 31u, hw = tid >> 5;
    const uint64_t kvl_va = a->proj[2].y;  // kvl is proj[2] output
    if (wg == 0u) {
        // RmsF32(kvl -> kvn), single row; replicate the VM's wave_sum and per-block writes.
        const uint32_t cols = a->kv_lora, nblk = cols >> 5;
        float ss = 0.0f;
        for (uint32_t c = lane; c < cols; c += 64u) {
            const float x = gld_f32(kvl_va + 4ull * c);
            ss = fmaf(x, x, ss);
        }
        ss = wave_sum64(ss);
        const float inv = rsqrtf(ss / static_cast<float>(cols) + a->eps);
        for (uint32_t b = hw; b < nblk; b += 8u) {
            const uint32_t c = (b << 5) + sub;
            if (c < cols) {
                const float v = (gld_f32(kvl_va + 4ull * c) * inv) * gld_f32(a->kv_norm_gamma + 4ull * c);
                s_kvn[c] = v;
                gst_f32(a->kvn_va + 4ull * c, v);
            }
        }
        // QkNormRope equally rotates kpe in place (rows = 1, skip RMS).
        if (wave == 0u) {
            const uint32_t hd = a->rope, half = hd >> 1;
            const float theta = static_cast<float>(arg.pos);
            for (uint32_t p = lane; p < half; p += 64u) {
                const float x = gld_f32(a->kpe_va + 4ull * p);
                const float y = gld_f32(a->kpe_va + 4ull * (p + half));
                float s, c;
                sincosf(theta * gld_f32(a->kpe_invf + 4ull * p), &s, &c);
                const float o0 = x * c - y * s, o1 = x * s + y * c;
                s_kpe[p] = o0; s_kpe[p + half] = o1;
                gst_f32(a->kpe_va + 4ull * p, o0);
                gst_f32(a->kpe_va + 4ull * (p + half), o1);
            }
            for (uint32_t p = hd + lane; p < hd; p += 64u) {}  // rot == hd for Ling MTP
        }
        __syncthreads();
        // PagedKvStore of the current position (two FP16 planes: kv_lora latent, rope rotary key).
        // arg.pad != 0 signals mla_kv_slot0 (slot = pos - 1 for pos > 0, matching llama.cpp draft-mtp).
        const uint32_t pt = a->kv_page_tokens;
        const uint32_t kv_slot = (arg.pad && arg.pos > 0u) ? (arg.pos - 1u) : arg.pos;
        if (!pt || kv_slot / pt >= 1u) {
            if (tid == 0u) gst_u32(a->status_va, gld_u32(a->status_va) | 1u);
        } else {
            const uint32_t phys = gld_u32(a->page_table + 4ull * (kv_slot / pt));
            const uint64_t row = static_cast<uint64_t>(phys) * pt + (kv_slot % pt);
            const uint32_t kw = a->kv_lora, vw = a->rope;
            for (uint32_t i = tid; i < kw; i += kMtpThreads)
                gst_u16(a->cache_k + 2ull * (row * kw + i), f32_to_f16_bits(s_kvn[i]));
            for (uint32_t i = tid; i < vw; i += kMtpThreads)
                gst_u16(a->cache_v + 2ull * (row * vw + i), f32_to_f16_bits(s_kpe[i]));
        }
    }
    // All work-groups: qp split-half RoPE (in place) and MlaAbsorb F32 (qa = qn x attn_k_b).
    {
        const uint32_t hd = a->rope, half = hd >> 1;
        const float theta = static_cast<float>(arg.pos);
        for (uint32_t h = wg * 4u + wave; h < a->heads; h += nwg * 4u) {
            const uint64_t base = a->qp_va + 4ull * (static_cast<uint64_t>(h) * hd);
            for (uint32_t p = lane; p < half; p += 64u) {
                const float x = gld_f32(base + 4ull * p);
                const float y = gld_f32(base + 4ull * (p + half));
                float s, c;
                sincosf(theta * gld_f32(a->kpe_invf + 4ull * p), &s, &c);
                gst_f32(base + 4ull * p, x * c - y * s);
                gst_f32(base + 4ull * (p + half), x * s + y * c);
            }
        }
        const uint32_t nope = a->nope, stride = a->kb_aux0 >> 16;
        const uint64_t total = static_cast<uint64_t>(a->heads) * a->kv_lora;
        const uint64_t qn_va = a->proj[0].y;
        for (uint64_t e = static_cast<uint64_t>(wg) * 8u + hw; e < total; e += static_cast<uint64_t>(nwg) * 8u) {
            const uint32_t h = static_cast<uint32_t>(e / a->kv_lora);
            const uint64_t qb = static_cast<uint64_t>(h) * stride;
            const uint64_t wrow = a->kb_w + 4ull * e * nope;
            float s = 0.0f;
            for (uint32_t n = sub; n < nope; n += 32u)
                s = fmaf(gld_f32(wrow + 4ull * n), gld_f32(qn_va + 4ull * (qb + n)), s);
            s = half_sum32(s);
            if (sub == 0u) gst_f32(a->qa_va + 4ull * e, s);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// K4: GatedNorm (O * sigmoid(gt) -> Q8_1, gate per head) + attn_output GEMV.
// ---------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kMtpThreads, 4)
vj_ling_mtp_attn_out_q8(const MtpRowArgs arg) {
    __shared__ int8_t s_q[kMtpMaxAttr];
    __shared__ float  s_sc[kMtpMaxAttr / 32u];
    const GMtpDesc __restrict__ a = reinterpret_cast<GMtpDesc>(arg.desc);
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t total = a->attn_out_cols;  // heads * v_head_dim
    const uint32_t nblk = total >> 5;
    const uint32_t C = a->lat_output_dim;
    const uint64_t ova = a->o_va, gtva = a->gt_va;
    for (uint32_t b = hw; b < nblk; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = 0.0f;
        if (c < total) {
            const float g = gld_f32(gtva + 4ull * (c / C));
            v = gld_f32(ova + 4ull * c) * (1.0f / (1.0f + expf(-g)));
        }
        quant_block(v, c, total, 1.0f, sub, s_q, s_sc, b);
    }
    __syncthreads();
    const uint32_t rows = a->attn_out_rows, cols = total, ns = cols >> 5;
    for (uint32_t r = wg * 8u + hw; r < rows; r += nwg * 8u) {
        const float v = mtp_q8_8row_dot(a->attn_out_w + static_cast<uint64_t>(r) * cols,
                                        a->attn_out_ws + static_cast<uint64_t>(r) * ns * 2u, s_q, s_sc, ns, sub);
        if (sub == 0u) gst_f32(a->attn_out_y + 4ull * r, v);
    }
}

// ---------------------------------------------------------------------------------------------------------
// K5: ffn norm fold (+ R1 scratch) + router logits + shared gate/up. Router WGs [0, router_wgs) and shared
// WGs run in one launch; a shared WG exports fn_q/fn_sc from its staged LDS copy.
// ---------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kMtpThreads, 4)
vj_ling_mtp_ffn_pre_q8(const MtpRowArgs arg) {
    __shared__ alignas(16) uint8_t s_buf[4u * kMtpMaxD];
    __shared__ float s_red[4];
    __shared__ float s_part[4];
    const GMtpDesc __restrict__ a = reinterpret_cast<GMtpDesc>(arg.desc);
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t wave = tid >> 6, lane = tid & 63u, sub = tid & 31u, hw = tid >> 5;
    const uint32_t d = a->d, nb = d >> 5;
    const uint64_t xva = a->x_va, rva = a->res_va, gva = a->ffn_gamma;
    const uint32_t router_wgs = (a->router_rows + 3u) / 4u;
    if (wg < router_wgs) {
        // ---- router work-groups: RmsF32 order (stride 64 over R1), then router rows -------------------
        const uint32_t lane64 = lane;
        float ssr = 0.0f;
        for (uint32_t c = lane64; c < d; c += 64u) {
            const float v = gld_f32(xva + 4ull * c) + gld_f32(rva + 4ull * c);
            ssr = fmaf(v, v, ssr);
        }
        ssr = wave_sum64(ssr);
        const float invr = rsqrtf(ssr / static_cast<float>(d) + a->eps);
        float* s_f = reinterpret_cast<float*>(s_buf);
        for (uint32_t c = tid; c < d; c += kMtpThreads) {
            const float raw = gld_f32(xva + 4ull * c) + gld_f32(rva + 4ull * c);
            s_f[c] = (raw * invr) * gld_f32(gva + 4ull * c);
        }
        if (wg == 0u)
            for (uint32_t c = tid; c < d; c += kMtpThreads)
                gst_f32(a->res2_va + 4ull * c, gld_f32(xva + 4ull * c) + gld_f32(rva + 4ull * c));
        __syncthreads();
        const uint32_t rows = a->router_rows, cols = a->router_cols;
        if (a->router_bf16) {
            const float4* x4 = reinterpret_cast<const float4*>(s_f);
            const uint32_t n8 = cols >> 3;
            const uint64_t rbytes = static_cast<uint64_t>(cols) * 2u;
            for (uint32_t r = wg * 4u + wave; r < rows; r += router_wgs * 4u) {
                const uint64_t wr = a->router_w + static_cast<uint64_t>(r) * rbytes;
                float acc = 0.0f;
                for (uint32_t c = lane; c < n8; c += 64u) {
                    uint32_t px, py, pz, pw;
                    gld16_nt(wr + (static_cast<uint64_t>(c) << 4), px, py, pz, pw);
                    const float4 x0 = x4[c * 2u], x1 = x4[c * 2u + 1u];
                    acc = fmaf(__uint_as_float(px << 16), x0.x, acc);
                    acc = fmaf(__uint_as_float(px & 0xffff0000u), x0.y, acc);
                    acc = fmaf(__uint_as_float(py << 16), x0.z, acc);
                    acc = fmaf(__uint_as_float(py & 0xffff0000u), x0.w, acc);
                    acc = fmaf(__uint_as_float(pz << 16), x1.x, acc);
                    acc = fmaf(__uint_as_float(pz & 0xffff0000u), x1.y, acc);
                    acc = fmaf(__uint_as_float(pw << 16), x1.z, acc);
                    acc = fmaf(__uint_as_float(pw & 0xffff0000u), x1.w, acc);
                }
                acc = wave_sum64(acc);
                if (lane == 0u) gst_f32(a->router_logits + 4ull * r, acc);
            }
        } else if (rows <= 2u * a->nwg_vm && cols >= 256u) {
            const uint32_t n4 = cols >> 2;
            for (uint32_t r = wg; r < rows; r += router_wgs) {
                const uint64_t wr = a->router_w + static_cast<uint64_t>(r) * cols * 4u;
                float acc = 0.0f;
                for (uint32_t c = tid; c < n4; c += kMtpThreads) {
                    uint32_t w0, w1, w2, w3;
                    gld16(wr + (static_cast<uint64_t>(c) << 4), w0, w1, w2, w3);
                    const float4 xv = reinterpret_cast<const float4*>(s_f)[c];
                    acc = fmaf(__uint_as_float(w0), xv.x, acc);
                    acc = fmaf(__uint_as_float(w1), xv.y, acc);
                    acc = fmaf(__uint_as_float(w2), xv.z, acc);
                    acc = fmaf(__uint_as_float(w3), xv.w, acc);
                }
                acc = wave_sum64(acc);
                if (lane == 0u) s_part[wave] = acc;
                __syncthreads();
                if (tid == 0u) gst_f32(a->router_logits + 4ull * r, s_part[0] + s_part[1] + s_part[2] + s_part[3]);
                __syncthreads();
            }
        } else {
            const uint32_t n2 = cols >> 1;
            const float2* x2 = reinterpret_cast<const float2*>(s_f);
            for (uint32_t r = wg * 4u + wave; r < rows; r += router_wgs * 4u) {
                const uint64_t wr = a->router_w + static_cast<uint64_t>(r) * cols * 4u;
                float acc = 0.0f;
                for (uint32_t c = lane; c < n2; c += 64u) {
                    const float2 wv = *reinterpret_cast<const float2 __attribute__((address_space(1)))*>(wr + 8ull * c);
                    const float2 xv = x2[c];
                    acc = fmaf(wv.x, xv.x, acc);
                    acc = fmaf(wv.y, xv.y, acc);
                }
                acc = wave_sum64(acc);
                if (lane == 0u) gst_f32(a->router_logits + 4ull * r, acc);
            }
        }
    } else {
        // ---- shared-expert work-groups: ArResRmsQ8 order -> Q8_1 LDS -> gate / up GEMV ---------------
        const uint32_t sw = wg - router_wgs, nsw = nwg - router_wgs;
        float ss = 0.0f;
        for (uint32_t i = tid; i < d; i += kMtpThreads) {
            const float v = gld_f32(xva + 4ull * i) + gld_f32(rva + 4ull * i);
            ss = fmaf(v, v, ss);
        }
        ss = wave_sum64(ss);
        if (lane == 0u) s_red[wave] = ss;
        __syncthreads();
        const float inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(d) + a->eps);
        int8_t* s_q = reinterpret_cast<int8_t*>(s_buf);
        float* s_sc = reinterpret_cast<float*>(s_buf + kMtpMaxD);
        for (uint32_t b = hw; b < nb; b += 8u) {
            const uint32_t c = (b << 5) + sub;
            float v = 0.0f;
            if (c < d) {
                const float raw = gld_f32(xva + 4ull * c) + gld_f32(rva + 4ull * c);
                v = (raw * inv) * gld_f32(gva + 4ull * c);
            }
            quant_block(v, c, d, 1.0f, sub, s_q, s_sc, b);
        }
        __syncthreads();
        if (sw == 0u) {
            for (uint32_t i = tid; i < d; i += kMtpThreads) gst_i8(a->fn_q_va + i, s_q[i]);
            for (uint32_t b = tid; b < nb; b += kMtpThreads) gst_f32(a->fn_sc_va + 4ull * b, s_sc[b]);
        }
        const uint32_t rows = a->sg_rows + a->su_rows, ns = d >> 5;
        for (uint32_t g = sw * 8u + hw; g < rows; g += nsw * 8u) {
            const bool is_g = g < a->sg_rows;
            const uint32_t r = is_g ? g : (g - a->sg_rows);
            const uint64_t wv = is_g ? a->sg_w : a->su_w;
            const uint64_t wsv = is_g ? a->sg_ws : a->su_ws;
            const uint64_t yv = is_g ? a->sg_y : a->su_y;
            const float v = mtp_q8x_dot(wv + static_cast<uint64_t>(r) * d,
                                        wsv + static_cast<uint64_t>(r) * ns * 2u, s_q, s_sc, d, sub);
            if (sub == 0u) gst_f32(yv + 4ull * r, v);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// K6: shared SwiGLU->Q8_1 + shared down GEMV and routed gate/up expert GEMV (both from one staged LDS set).
// ---------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kMtpThreads, 4)
vj_ling_mtp_ffn_mid_q8(const MtpRowArgs arg) {
    __shared__ int8_t s_xq[kMtpMaxD];
    __shared__ float  s_xs[kMtpMaxD / 32u];
    __shared__ int8_t s_sq[kMtpMaxShared];
    __shared__ float  s_ss[kMtpMaxShared / 32u];
    const GMtpDesc __restrict__ a = reinterpret_cast<GMtpDesc>(arg.desc);
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t d = a->d, nsd = d >> 5;
    for (uint32_t i = tid; i < d; i += kMtpThreads) s_xq[i] = gld_i8(a->fn_q_va + i);
    for (uint32_t b = tid; b < nsd; b += kMtpThreads) s_xs[b] = gld_f32(a->fn_sc_va + 4ull * b);
    const uint32_t sci = a->sdown_cols, nbs = sci >> 5;
    for (uint32_t b = hw; b < nbs; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = 0.0f;
        if (c < sci)
            v = mtp_act(gld_f32(a->sg_y + 4ull * c), gld_f32(a->su_y + 4ull * c),
                        a->shared_act_flags, a->shared_act_eps);
        quant_block(v, c, sci, 1.0f, sub, s_sq, s_ss, b);
    }
    __syncthreads();
    // Shared-expert down projection (dense Q8_DP4A, bytecode gemv_q8_experts arithmetic).
    {
        const uint32_t rows = a->sdown_rows, cols = sci, ns = cols >> 5;
        for (uint32_t r = wg * 8u + hw; r < rows; r += nwg * 8u) {
            const float v = mtp_q8x_dot(a->sdown_w + static_cast<uint64_t>(r) * cols,
                                        a->sdown_ws + static_cast<uint64_t>(r) * ns * 2u, s_sq, s_ss, cols, sub);
            if (sub == 0u) gst_f32(a->sdown_y + 4ull * r, v);
        }
    }
    // Routed gate / up expert GEMVs.
    {
        const uint32_t rows = a->r_act_rows, cols = a->r_cols, ns = cols >> 5;
        const uint32_t k = a->r_k, experts = a->r_experts;
        const uint64_t total = static_cast<uint64_t>(k) * rows;
        for (uint64_t gr = static_cast<uint64_t>(wg) * 8u + hw; gr < total; gr += static_cast<uint64_t>(nwg) * 8u) {
            const uint32_t j = static_cast<uint32_t>(gr / rows);
            const uint32_t r = static_cast<uint32_t>(gr - static_cast<uint64_t>(j) * rows);
            const uint32_t id = gld_u32(a->ids_va + 4ull * j);
            const uint64_t outoff = 4ull * (static_cast<uint64_t>(j) * rows + r);
            if (id == 0xffffffffu) {
                if (sub == 0u) { gst_f32(a->eg_y + outoff, 0.0f); gst_f32(a->eu_y + outoff, 0.0f); }
                continue;
            }
            if (id >= experts) { if (tid == 0u) gst_u32(a->status_va, gld_u32(a->status_va) | 1u); continue; }
            const float vg = mtp_q8x_dot(a->rg_w + static_cast<uint64_t>(id) * a->rg_w_stride + static_cast<uint64_t>(r) * cols,
                                         a->rg_ws + static_cast<uint64_t>(id) * a->rg_s_stride + static_cast<uint64_t>(r) * ns * 2u,
                                         s_xq, s_xs, cols, sub);
            const float vu = mtp_q8x_dot(a->ru_w + static_cast<uint64_t>(id) * a->ru_w_stride + static_cast<uint64_t>(r) * cols,
                                         a->ru_ws + static_cast<uint64_t>(id) * a->ru_s_stride + static_cast<uint64_t>(r) * ns * 2u,
                                         s_xq, s_xs, cols, sub);
            if (sub == 0u) { gst_f32(a->eg_y + outoff, vg); gst_f32(a->eu_y + outoff, vu); }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// K7: routed SwiGLU->Q8_1 into LDS (all top-k slots) + routed down expert GEMV.
// ---------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kMtpThreads, 4)
vj_ling_mtp_ffn_down_q8(const MtpRowArgs arg) {
    __shared__ int8_t s_eq[kMtpMaxTopK][kMtpMaxFf];
    __shared__ float  s_es[kMtpMaxTopK][kMtpMaxFf / 32u];
    const GMtpDesc __restrict__ a = reinterpret_cast<GMtpDesc>(arg.desc);
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t k = a->r_k, cols = a->r_act_rows, nblk = cols >> 5;
    for (uint32_t j = 0; j < k; ++j) {
        for (uint32_t b = hw; b < nblk; b += 8u) {
            const uint32_t c = (b << 5) + sub;
            float v = 0.0f;
            if (c < cols) {
                const uint64_t off = 4ull * (static_cast<uint64_t>(j) * cols + c);
                v = mtp_act(gld_f32(a->eg_y + off), gld_f32(a->eu_y + off),
                            a->routed_act_flags, a->routed_act_eps);
            }
            quant_block(v, c, cols, 1.0f, sub, s_eq[j], s_es[j], b);
        }
    }
    __syncthreads();
    const uint32_t rows = a->rd_rows, rcols = a->rd_cols, ns = rcols >> 5;
    const uint32_t experts = a->r_experts;
    const uint64_t total = static_cast<uint64_t>(k) * rows;
    for (uint64_t gr = static_cast<uint64_t>(wg) * 8u + hw; gr < total; gr += static_cast<uint64_t>(nwg) * 8u) {
        const uint32_t j = static_cast<uint32_t>(gr / rows);
        const uint32_t r = static_cast<uint32_t>(gr - static_cast<uint64_t>(j) * rows);
        const uint32_t id = gld_u32(a->ids_va + 4ull * j);
        const uint64_t outoff = 4ull * (static_cast<uint64_t>(j) * rows + r);
        if (id == 0xffffffffu) { if (sub == 0u) gst_f32(a->ed_y + outoff, 0.0f); continue; }
        if (id >= experts) { if (tid == 0u) gst_u32(a->status_va, gld_u32(a->status_va) | 1u); continue; }
        const float v = mtp_q8x_dot(a->rd_w + static_cast<uint64_t>(id) * a->rd_w_stride + static_cast<uint64_t>(r) * rcols,
                                    a->rd_ws + static_cast<uint64_t>(id) * a->rd_s_stride + static_cast<uint64_t>(r) * ns * 2u,
                                    s_eq[j], s_es[j], rcols, sub);
        if (sub == 0u) gst_f32(a->ed_y + outoff, v);
    }
}

// ---------------------------------------------------------------------------------------------------------
// K8: one work-group: MoeExpertCombine + layer_output_norm fold -> $res / $x and hn,hs (head Q8_1).
// ---------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kMtpThreads, 4)
vj_ling_mtp_headnorm_q8(const MtpRowArgs arg) {
    __shared__ float s_res[kMtpMaxD];
    __shared__ float s_red[4];
    const GMtpDesc __restrict__ a = reinterpret_cast<GMtpDesc>(arg.desc);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6, lane = tid & 63u, sub = tid & 31u, hw = tid >> 5;
    const uint32_t d = a->d, nb = d >> 5, k = a->r_k;
    float ss = 0.0f;
    for (uint32_t i = tid; i < d; i += kMtpThreads) {
        float acc = gld_f32(a->sdown_y + 4ull * i);
        for (uint32_t j = 0; j < k; ++j)
            acc = fmaf(gld_f32(a->wt_va + 4ull * j),
                       gld_f32(a->ed_y + 4ull * (static_cast<uint64_t>(j) * d + i)), acc);
        gst_f32(a->x_va + 4ull * i, acc);
        const float v = acc + gld_f32(a->res2_va + 4ull * i);
        s_res[i] = v;
        gst_f32(a->res_va + 4ull * i, v);
        ss = fmaf(v, v, ss);
    }
    ss = wave_sum64(ss);
    if (lane == 0u) s_red[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(d) + a->eps);
    const uint64_t gva = a->headnorm_gamma;
    for (uint32_t b = hw; b < nb; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = 0.0f;
        if (c < d) v = (s_res[c] * inv) * gld_f32(gva + 4ull * c);
        const float mx = half_max32(fabsf(v));
        const float ds = mx * (1.0f / 127.0f);
        const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
        if (c < d) gst_i8(a->hn_va + c, static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * id)))));
        if (sub == 0u) gst_f32(a->hs_va + 4ull * b, ds);
    }
}


// =========================================================================================================
// VEGAJET_DENSE_W4=1 MTP fast-draft twins: dense projections decode VJ_Q4_DOT8 (GemvQ4A8), routed
// experts decode VJ_Q4_DOT8 x Sub4Activation (GemvQ4Dot8). Same ABI/descriptor; only the five weight
// phases need twins (mla_post / latent / headnorm have no dense W4 weights and reuse the q8 symbols).
// =========================================================================================================
extern "C" __global__ void __launch_bounds__(kMtpThreads, 4)
vj_ling_mtp_mla_proj_w4(const MtpRowArgs arg) {
    constexpr uint32_t MAXNB = kMtpMaxD / 32u;
    __shared__ uint32_t s_q[8u * MAXNB];
    __shared__ float  s_sc[MAXNB];
    __shared__ int32_t s_xsum[MAXNB];
    __shared__ float  s_red[8];
    const GMtpDesc __restrict__ a = reinterpret_cast<GMtpDesc>(arg.desc);
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t wave = tid >> 6, lane = tid & 63u, sub = tid & 31u, hw = tid >> 5;
    const uint32_t d = a->d, nb = d >> 5;
    const uint64_t xva = a->x_va, rva = a->res_va, gva = a->attn_gamma;
    float ss = 0.0f;
    for (uint32_t i = tid; i < d; i += kMtpThreads) {
        const float v = gld_f32(xva + 4ull * i);
        ss = fmaf(v, v, ss);
    }
    ss = wave_sum64(ss);
    if (lane == 0u) s_red[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(d) + a->eps);
    if (wg == 0u)
        for (uint32_t i = tid; i < d; i += kMtpThreads) gst_f32(rva + 4ull * i, gld_f32(xva + 4ull * i));
    for (uint32_t b = hw; b < nb; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = 0.0f;
        if (c < d) v = (gld_f32(xva + 4ull * c) * inv) * gld_f32(gva + 4ull * c);
        q8_block_soa<MAXNB>(v, c, d, 1.0f, sub, b, s_q, s_sc, s_xsum);
    }
    __syncthreads();
#pragma unroll
    for (uint32_t p = 0; p < 5u; ++p) {
        const uint32_t rows = a->proj[p].rows, cols = a->proj[p].cols, ns = cols >> 5;
        const uint64_t wv = a->proj[p].w, wsv = a->proj[p].ws, yv = a->proj[p].y;
        if (rows == 0u) continue;
        const uint64_t wrow = cols >> 1;
        for (uint32_t r = wg * 8u + hw; r < rows; r += nwg * 8u) {
            const float v = mtp_w4_row_dot_lds<MAXNB>(wv + static_cast<uint64_t>(r) * wrow,
                                                       wsv + static_cast<uint64_t>(r) * ns * 2u,
                                                       s_q, s_sc, s_xsum, ns, sub);
            if (sub == 0u) gst_f32(yv + 4ull * r, v);
        }
    }
}

extern "C" __global__ void __launch_bounds__(kMtpThreads, 4)
vj_ling_mtp_attn_out_w4(const MtpRowArgs arg) {
    constexpr uint32_t MAXNB = kMtpMaxAttr / 32u;
    __shared__ uint32_t s_q[8u * MAXNB];
    __shared__ float  s_sc[MAXNB];
    __shared__ int32_t s_xsum[MAXNB];
    const GMtpDesc __restrict__ a = reinterpret_cast<GMtpDesc>(arg.desc);
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t total = a->attn_out_cols;
    const uint32_t nblk = total >> 5;
    const uint32_t C = a->lat_output_dim;
    const uint64_t ova = a->o_va, gtva = a->gt_va;
    for (uint32_t b = hw; b < nblk; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = 0.0f;
        if (c < total) {
            const float g = gld_f32(gtva + 4ull * (c / C));
            v = gld_f32(ova + 4ull * c) * (1.0f / (1.0f + expf(-g)));
        }
        q8_block_soa<MAXNB>(v, c, total, 1.0f, sub, b, s_q, s_sc, s_xsum);
    }
    __syncthreads();
    const uint32_t rows = a->attn_out_rows, cols = total, ns = cols >> 5;
    const uint64_t wrow = cols >> 1;
    for (uint32_t r = wg * 8u + hw; r < rows; r += nwg * 8u) {
        const float v = mtp_w4_row_dot_lds<MAXNB>(a->attn_out_w + static_cast<uint64_t>(r) * wrow,
                                                  a->attn_out_ws + static_cast<uint64_t>(r) * ns * 2u,
                                                  s_q, s_sc, s_xsum, ns, sub);
        if (sub == 0u) gst_f32(a->attn_out_y + 4ull * r, v);
    }
}

extern "C" __global__ void __launch_bounds__(kMtpThreads, 4)
vj_ling_mtp_ffn_pre_w4(const MtpRowArgs arg) {
    constexpr uint32_t MAXNB = kMtpMaxD / 32u;
    __shared__ alignas(16) uint8_t s_buf[4u * kMtpMaxD];
    __shared__ float s_red[4];
    __shared__ float s_part[4];
    const GMtpDesc __restrict__ a = reinterpret_cast<GMtpDesc>(arg.desc);
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t wave = tid >> 6, lane = tid & 63u, sub = tid & 31u, hw = tid >> 5;
    const uint32_t d = a->d, nb = d >> 5;
    const uint64_t xva = a->x_va, rva = a->res_va, gva = a->ffn_gamma;
    const uint32_t router_wgs = (a->router_rows + 3u) / 4u;
    if (wg < router_wgs) {
        // ---- router work-groups: RmsF32 order (stride 64), then router rows + Sub4 efq/efs export ---------
        float ssr = 0.0f;
        for (uint32_t c = lane; c < d; c += 64u) {
            const float v = gld_f32(xva + 4ull * c) + gld_f32(rva + 4ull * c);
            ssr = fmaf(v, v, ssr);
        }
        ssr = wave_sum64(ssr);
        const float invr = rsqrtf(ssr / static_cast<float>(d) + a->eps);
        float* s_f = reinterpret_cast<float*>(s_buf);
        for (uint32_t c = tid; c < d; c += kMtpThreads) {
            const float raw = gld_f32(xva + 4ull * c) + gld_f32(rva + 4ull * c);
            s_f[c] = (raw * invr) * gld_f32(gva + 4ull * c);
        }
        if (wg == 0u)
            for (uint32_t c = tid; c < d; c += kMtpThreads)
                gst_f32(a->res2_va + 4ull * c, gld_f32(xva + 4ull * c) + gld_f32(rva + 4ull * c));
        __syncthreads();
        if (wg == 0u && a->efq_va && a->efs_va) {
            const uint64_t efq = a->efq_va, efs = a->efs_va;
            for (uint32_t b = hw; b < nb; b += 8u) {
                const uint32_t c = (b << 5) + sub;
                const float v = (c < d) ? s_f[c] : 0.0f;
                const float mx = half_max32(fabsf(v));
                const float ds = mx * (1.0f / 7.0f);
                const float id = mx > 0.0f ? 7.0f / mx : 0.0f;
                int32_t code = 0;
                if (c < d) code = max(-8, min(7, __float2int_rn(v * id)));
                const uint32_t odd = __shfl_down(static_cast<uint32_t>(code) & 0xFu, 1u, 32u);
                const float sum = half_sum32(static_cast<float>(code));
                if ((sub & 1u) == 0u)
                    gst_u8(efq + static_cast<uint64_t>(b) * 16u + (sub >> 1),
                           static_cast<uint8_t>((static_cast<uint32_t>(code) & 0xFu) | (odd << 4)));
                if (sub == 0u) {
                    gst_f32(efs + 8ull * b, ds);
                    gst_f32(efs + 8ull * b + 4ull, ds * sum);
                }
            }
        }
        const uint32_t rows = a->router_rows, cols = a->router_cols;
        if (a->router_bf16) {
            const float4* x4 = reinterpret_cast<const float4*>(s_f);
            const uint32_t n8 = cols >> 3;
            const uint64_t rbytes = static_cast<uint64_t>(cols) * 2u;
            for (uint32_t r = wg * 4u + wave; r < rows; r += router_wgs * 4u) {
                const uint64_t wr = a->router_w + static_cast<uint64_t>(r) * rbytes;
                float acc = 0.0f;
                for (uint32_t c = lane; c < n8; c += 64u) {
                    uint32_t px, py, pz, pw;
                    gld16_nt(wr + (static_cast<uint64_t>(c) << 4), px, py, pz, pw);
                    const float4 x0 = x4[c * 2u], x1 = x4[c * 2u + 1u];
                    acc = fmaf(__uint_as_float(px << 16), x0.x, acc);
                    acc = fmaf(__uint_as_float(px & 0xffff0000u), x0.y, acc);
                    acc = fmaf(__uint_as_float(py << 16), x0.z, acc);
                    acc = fmaf(__uint_as_float(py & 0xffff0000u), x0.w, acc);
                    acc = fmaf(__uint_as_float(pz << 16), x1.x, acc);
                    acc = fmaf(__uint_as_float(pz & 0xffff0000u), x1.y, acc);
                    acc = fmaf(__uint_as_float(pw << 16), x1.z, acc);
                    acc = fmaf(__uint_as_float(pw & 0xffff0000u), x1.w, acc);
                }
                acc = wave_sum64(acc);
                if (lane == 0u) gst_f32(a->router_logits + 4ull * r, acc);
            }
        } else if (rows <= 2u * a->nwg_vm && cols >= 256u) {
            const uint32_t n4 = cols >> 2;
            for (uint32_t r = wg; r < rows; r += router_wgs) {
                const uint64_t wr = a->router_w + static_cast<uint64_t>(r) * cols * 4u;
                float acc = 0.0f;
                for (uint32_t c = tid; c < n4; c += kMtpThreads) {
                    uint32_t w0, w1, w2, w3;
                    gld16(wr + (static_cast<uint64_t>(c) << 4), w0, w1, w2, w3);
                    const float4 xv = reinterpret_cast<const float4*>(s_f)[c];
                    acc = fmaf(__uint_as_float(w0), xv.x, acc);
                    acc = fmaf(__uint_as_float(w1), xv.y, acc);
                    acc = fmaf(__uint_as_float(w2), xv.z, acc);
                    acc = fmaf(__uint_as_float(w3), xv.w, acc);
                }
                acc = wave_sum64(acc);
                if (lane == 0u) s_part[wave] = acc;
                __syncthreads();
                if (tid == 0u) gst_f32(a->router_logits + 4ull * r, s_part[0] + s_part[1] + s_part[2] + s_part[3]);
                __syncthreads();
            }
        } else {
            const uint32_t n2 = cols >> 1;
            const float2* x2 = reinterpret_cast<const float2*>(s_f);
            for (uint32_t r = wg * 4u + wave; r < rows; r += router_wgs * 4u) {
                const uint64_t wr = a->router_w + static_cast<uint64_t>(r) * cols * 4u;
                float acc = 0.0f;
                for (uint32_t c = lane; c < n2; c += 64u) {
                    const float2 wv = *reinterpret_cast<const float2 __attribute__((address_space(1)))*>(wr + 8ull * c);
                    const float2 xv = x2[c];
                    acc = fmaf(wv.x, xv.x, acc);
                    acc = fmaf(wv.y, xv.y, acc);
                }
                acc = wave_sum64(acc);
                if (lane == 0u) gst_f32(a->router_logits + 4ull * r, acc);
            }
        }
    } else {
        // ---- shared-expert work-groups: ArResRmsQ8 order -> SoA Q8_1 -> W4 gate / up --------------------
        const uint32_t sw = wg - router_wgs, nsw = nwg - router_wgs;
        float ss = 0.0f;
        for (uint32_t i = tid; i < d; i += kMtpThreads) {
            const float v = gld_f32(xva + 4ull * i) + gld_f32(rva + 4ull * i);
            ss = fmaf(v, v, ss);
        }
        ss = wave_sum64(ss);
        if (lane == 0u) s_red[wave] = ss;
        __syncthreads();
        const float inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(d) + a->eps);
        uint32_t* s_q = reinterpret_cast<uint32_t*>(s_buf);
        float* s_sc = reinterpret_cast<float*>(s_buf + 8u * MAXNB * 4u);
        int32_t* s_xsum = reinterpret_cast<int32_t*>(s_buf + 8u * MAXNB * 4u + MAXNB * 4u);
        for (uint32_t b = hw; b < nb; b += 8u) {
            const uint32_t c = (b << 5) + sub;
            float v = 0.0f;
            if (c < d) {
                const float raw = gld_f32(xva + 4ull * c) + gld_f32(rva + 4ull * c);
                v = (raw * inv) * gld_f32(gva + 4ull * c);
            }
            q8_block_soa<MAXNB>(v, c, d, 1.0f, sub, b, s_q, s_sc, s_xsum);
        }
        __syncthreads();
        const uint32_t rows = a->sg_rows + a->su_rows, ns = d >> 5;
        const uint64_t wrow = d >> 1;
        for (uint32_t g = sw * 8u + hw; g < rows; g += nsw * 8u) {
            const bool is_g = g < a->sg_rows;
            const uint32_t r = is_g ? g : (g - a->sg_rows);
            const uint64_t wv = is_g ? a->sg_w : a->su_w;
            const uint64_t wsv = is_g ? a->sg_ws : a->su_ws;
            const uint64_t yv = is_g ? a->sg_y : a->su_y;
            const float v = mtp_w4_row_dot_lds<MAXNB>(wv + static_cast<uint64_t>(r) * wrow,
                                                       wsv + static_cast<uint64_t>(r) * ns * 2u,
                                                       s_q, s_sc, s_xsum, ns, sub);
            if (sub == 0u) gst_f32(yv + 4ull * r, v);
        }
    }
}

extern "C" __global__ void __launch_bounds__(kMtpThreads, 4)
vj_ling_mtp_ffn_mid_w4(const MtpRowArgs arg) {
    constexpr uint32_t kShNb = kMtpMaxShared / 32u;
    constexpr uint32_t kDNb = kMtpMaxD / 32u;
    __shared__ uint32_t s_sq[8u * kShNb];
    __shared__ float  s_ss[kShNb];
    __shared__ int32_t s_sx[kShNb];
    __shared__ uint8_t s_efq[kMtpMaxD / 2u];
    __shared__ float   s_efs[2u * kDNb];
    const GMtpDesc __restrict__ a = reinterpret_cast<GMtpDesc>(arg.desc);
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t d = a->d, nsd = d >> 5;
    for (uint32_t i = tid; i < (d >> 1); i += kMtpThreads) s_efq[i] = gld_u8(a->efq_va + i);
    for (uint32_t i = tid; i < 2u * nsd; i += kMtpThreads) s_efs[i] = gld_f32(a->efs_va + 4ull * i);
    const uint32_t sci = a->sdown_cols, nbs = sci >> 5;
    for (uint32_t b = hw; b < nbs; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = 0.0f;
        if (c < sci)
            v = mtp_act(gld_f32(a->sg_y + 4ull * c), gld_f32(a->su_y + 4ull * c),
                        a->shared_act_flags, a->shared_act_eps);
        q8_block_soa<kShNb>(v, c, sci, 1.0f, sub, b, s_sq, s_ss, s_sx);
    }
    __syncthreads();
    // Shared-expert down projection: VJ_Q4_DOT8 dense (GemvQ4A8).
    {
        const uint32_t rows = a->sdown_rows, cols = sci, ns = cols >> 5;
        const uint64_t wrow = cols >> 1;
        for (uint32_t r = wg * 8u + hw; r < rows; r += nwg * 8u) {
            const float v = mtp_w4_row_dot_lds<kShNb>(a->sdown_w + static_cast<uint64_t>(r) * wrow,
                                                       a->sdown_ws + static_cast<uint64_t>(r) * ns * 2u,
                                                       s_sq, s_ss, s_sx, ns, sub);
            if (sub == 0u) gst_f32(a->sdown_y + 4ull * r, v);
        }
    }
    // Routed gate / up expert GEMVs: VJ_Q4_DOT8 x Sub4Activation (shared efq/efs pair).
    {
        const uint32_t rows = a->r_act_rows, cols = a->r_cols, ns = cols >> 5;
        const uint64_t wrow = cols >> 1;
        const uint32_t k = a->r_k, experts = a->r_experts;
        const uint64_t total = static_cast<uint64_t>(k) * rows;
        for (uint64_t gr = static_cast<uint64_t>(wg) * 8u + hw; gr < total; gr += static_cast<uint64_t>(nwg) * 8u) {
            const uint32_t j = static_cast<uint32_t>(gr / rows);
            const uint32_t r = static_cast<uint32_t>(gr - static_cast<uint64_t>(j) * rows);
            const uint32_t id = gld_u32(a->ids_va + 4ull * j);
            const uint64_t outoff = 4ull * (static_cast<uint64_t>(j) * rows + r);
            if (id == 0xffffffffu) {
                if (sub == 0u) { gst_f32(a->eg_y + outoff, 0.0f); gst_f32(a->eu_y + outoff, 0.0f); }
                continue;
            }
            if (id >= experts) { if (tid == 0u) gst_u32(a->status_va, gld_u32(a->status_va) | 1u); continue; }
            const float vg = mtp_w4_act4_row_dot_lds(
                a->rg_w + static_cast<uint64_t>(id) * a->rg_w_stride + static_cast<uint64_t>(r) * wrow,
                a->rg_ws + static_cast<uint64_t>(id) * a->rg_s_stride + static_cast<uint64_t>(r) * ns * 2u,
                s_efq, s_efs, ns, sub);
            const float vu = mtp_w4_act4_row_dot_lds(
                a->ru_w + static_cast<uint64_t>(id) * a->ru_w_stride + static_cast<uint64_t>(r) * wrow,
                a->ru_ws + static_cast<uint64_t>(id) * a->ru_s_stride + static_cast<uint64_t>(r) * ns * 2u,
                s_efq, s_efs, ns, sub);
            if (sub == 0u) { gst_f32(a->eg_y + outoff, vg); gst_f32(a->eu_y + outoff, vu); }
        }
    }
}

extern "C" __global__ void __launch_bounds__(kMtpThreads, 4)
vj_ling_mtp_ffn_down_w4(const MtpRowArgs arg) {
    constexpr uint32_t kFfNb = kMtpMaxFf / 32u;
    __shared__ uint8_t s_eq[kMtpMaxTopK][kFfNb * 16u];
    __shared__ float   s_es[kMtpMaxTopK][2u * kFfNb];
    const GMtpDesc __restrict__ a = reinterpret_cast<GMtpDesc>(arg.desc);
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t k = a->r_k, cols = a->r_act_rows, nblk = cols >> 5;
    for (uint32_t j = 0; j < k; ++j) {
        for (uint32_t b = hw; b < nblk; b += 8u) {
            const uint32_t c = (b << 5) + sub;
            float v = 0.0f;
            if (c < cols) {
                const uint64_t off = 4ull * (static_cast<uint64_t>(j) * cols + c);
                v = mtp_act(gld_f32(a->eg_y + off), gld_f32(a->eu_y + off),
                            a->routed_act_flags, a->routed_act_eps);
            }
            mtp_quant_sub4_block(v, c, cols, sub, b, s_eq[j], s_es[j]);
        }
    }
    __syncthreads();
    const uint32_t rows = a->rd_rows, rcols = a->rd_cols, ns = rcols >> 5;
    const uint64_t wrow = rcols >> 1;
    const uint32_t experts = a->r_experts;
    const uint64_t total = static_cast<uint64_t>(k) * rows;
    for (uint64_t gr = static_cast<uint64_t>(wg) * 8u + hw; gr < total; gr += static_cast<uint64_t>(nwg) * 8u) {
        const uint32_t j = static_cast<uint32_t>(gr / rows);
        const uint32_t r = static_cast<uint32_t>(gr - static_cast<uint64_t>(j) * rows);
        const uint32_t id = gld_u32(a->ids_va + 4ull * j);
        const uint64_t outoff = 4ull * (static_cast<uint64_t>(j) * rows + r);
        if (id == 0xffffffffu) { if (sub == 0u) gst_f32(a->ed_y + outoff, 0.0f); continue; }
        if (id >= experts) { if (tid == 0u) gst_u32(a->status_va, gld_u32(a->status_va) | 1u); continue; }
        const float v = mtp_w4_act4_row_dot_lds(
            a->rd_w + static_cast<uint64_t>(id) * a->rd_w_stride + static_cast<uint64_t>(r) * wrow,
            a->rd_ws + static_cast<uint64_t>(id) * a->rd_s_stride + static_cast<uint64_t>(r) * ns * 2u,
            s_eq[j], s_es[j], ns, sub);
        if (sub == 0u) gst_f32(a->ed_y + outoff, v);
    }
}

// ---------------------------------------------------------------------------------------------------------
// K3: LatentAttention for the MTP block: F16 latent/rot-key cache, F32 attn_v_b value plane, 7-way Split-KV
// (nwg = 240, heads = 32 -> wph = 7) with the exact score / softmax / merge order of vj_vm_mla_block.
// ---------------------------------------------------------------------------------------------------------
VJ_DEV float mtp_lat_word(uint64_t row, uint32_t boff, uint32_t sh, uint32_t hv) {
    const uint32_t w = gld_u32(row + boff);
    const float hf = f16_to_f32(static_cast<uint16_t>(w >> sh));
    return hv != 0u ? hf : __uint_as_float(w);
}
VJ_DEV uint32_t mtp_lat_uni32(uint32_t x) {
    return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int32_t>(x)));
}
VJ_DEV uint64_t mtp_lat_uni64(uint64_t x) {
    return (static_cast<uint64_t>(mtp_lat_uni32(static_cast<uint32_t>(x >> 32))) << 32) |
           mtp_lat_uni32(static_cast<uint32_t>(x));
}
VJ_DEV uint64_t mtp_lat_v64(uint64_t x) { asm volatile("" : "+v"(x)); return x; }
VJ_DEV uint32_t mtp_lat_v32(uint32_t x) { asm volatile("" : "+v"(x)); return x; }
VJ_DEV void mtp_lat_st_u32(uint64_t p, uint32_t v) {
    asm volatile("global_store_dword %0, %1, off glc slc" :: "v"(p), "v"(v) : "memory");
}
VJ_DEV void mtp_lat_st_f32(uint64_t p, float v) { mtp_lat_st_u32(p, __float_as_uint(v)); }
VJ_DEV uint32_t mtp_lat_ld_u32(uint64_t p) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)" : "=&v"(v) : "v"(p) : "memory");
    return v;
}

extern "C" __global__ void __launch_bounds__(kMtpThreads, 4)
vj_ling_mtp_latent_q8(const MtpRowArgs arg) {
    __shared__ float s_at[1024];
    const GMtpDesc __restrict__ a = reinterpret_cast<GMtpDesc>(arg.desc);
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t lane = tid & 63u, wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    float* s_lat = s_at;
    float* s_lv = s_at + 512u;
    const uint32_t heads_g = a->lat_heads;
    const uint32_t wph0 = (heads_g > 0u && nwg >= heads_g) ? (nwg / heads_g) : 1u;
    if (wg >= (wph0 > 1u ? heads_g * wph0 : nwg)) return;
    uint32_t h = wph0 > 1u ? (wg / wph0) : wg;
    for (;;) {
        const uint32_t rank = a->lat_rank;
        const uint32_t rot = a->lat_rot_dim;
        const uint32_t tokens = arg.pad ? arg.pos : (arg.pos + 1u);
        const float scale = a->lat_scale;
        const uint64_t qh = a->lat_query + 4ull * h * rank;
        const uint64_t rqh = a->lat_rot_query + 4ull * h * rot;
        const uint64_t rot_key_va = a->lat_rot_key;
        const uint32_t nt = tokens;
        const bool split_kv = (a->lat_ws != 0ull) && (wph0 > 1u);
        const uint32_t sp = wg % wph0;
        const uint32_t tok_lo = split_kv ? static_cast<uint32_t>((static_cast<uint64_t>(nt) * sp) / wph0) : 0u;
        const uint32_t tok_hi = split_kv ? static_cast<uint32_t>((static_cast<uint64_t>(nt) * (sp + 1u)) / wph0) : nt;
        for (uint32_t k = tid; k < 512u; k += kMtpThreads) s_lat[k] = (k < rank) ? gld_f32(qh + 4ull * k) : 0.0f;
        const float qr = (rot != 0u && lane < rot) ? gld_f32(rqh + 4ull * lane) : 0.0f;
        __syncthreads();
        const uint32_t row_b = rank << 1, rot_b = rot << 1;
        uint32_t hv = 1u, vds = 128u;
        asm volatile("" : "+v"(hv), "+v"(vds));
        const uint32_t vo = (lane >> 1) << 2;
        const uint32_t sh = (lane & 1u) << 4;
        const uint32_t vor = lane < rot ? vo : 0u;
        const uint32_t o0 = vo + vds * ((wave * 64u < rank) ? wave : 0u);
        const uint32_t o1 = vo + vds * ((wave * 64u + 256u < rank) ? (wave + 4u) : 0u);
        float mx = -INFINITY, den = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t c0 = tok_lo; c0 < tok_hi; c0 += 512u) {
            const uint32_t c1 = min(tok_hi, c0 + 512u);
#pragma unroll 1
            for (uint32_t t = c0 + wave; t < c1; t += 4u) {
                const uint64_t lrow = a->lat_latent + static_cast<uint64_t>(t) * row_b;
                const uint64_t rrow = rot ? (rot_key_va + static_cast<uint64_t>(t) * rot_b) : lrow;
                float sc = 0.0f;
#pragma unroll 1
                for (uint32_t w = 0; w < 4u; ++w) {
                    const uint32_t cw0 = (w * 64u < rank) ? w : 0u;
                    const uint32_t cw1 = (w * 64u + 256u < rank) ? (w + 4u) : 0u;
                    sc = fmaf(s_lat[w * 64u + lane], mtp_lat_word(lrow, vo + vds * cw0, sh, hv), sc);
                    sc = fmaf(s_lat[w * 64u + 256u + lane], mtp_lat_word(lrow, vo + vds * cw1, sh, hv), sc);
                }
                sc = fmaf(qr, mtp_lat_word(rrow, vor, sh, hv), sc);
                const float total = wave_sum64(sc);
                if (lane == 0u) s_lv[t - c0] = total;
            }
            __syncthreads();
#pragma unroll 1
            for (uint32_t t = c0; t < c1; ++t) {
                const uint64_t lrow = a->lat_latent + static_cast<uint64_t>(t) * row_b;
                const float l0 = mtp_lat_word(lrow, o0, sh, hv);
                const float l1 = mtp_lat_word(lrow, o1, sh, hv);
                const float sum = s_lv[t - c0];
                if (sum != -INFINITY) {
                    const float score = sum * scale;
                    const float next = fmaxf(mx, score);
                    const float keep = isinf(mx) ? 0.0f : __expf(mx - next);
                    const float w = __expf(score - next);
                    den = den * keep + w;
                    mx = next;
                    acc0 = fmaf(w, l0, acc0 * keep);
                    acc1 = fmaf(w, l1, acc1 * keep);
                }
            }
            __syncthreads();
        }
        float out0, out1;
        if (split_kv) {
            constexpr uint64_t kSlotBytes = 528ull * 4ull;
            const uint64_t ws_va = a->lat_ws;
            const uint64_t slot = ws_va + static_cast<uint64_t>(wg) * kSlotBytes;
            mtp_lat_st_f32(slot + static_cast<uint64_t>(tid) * 4ull, acc0);
            mtp_lat_st_f32(slot + static_cast<uint64_t>(tid + 256u) * 4ull, acc1);
            if (tid == 0u) {
                mtp_lat_st_f32(slot + 512ull * 4ull, mx);
                mtp_lat_st_f32(slot + 513ull * 4ull, den);
            }
            asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
            __syncthreads();
            const uint64_t hbar = ws_va + 240ull * kSlotBytes + static_cast<uint64_t>(h) * 128ull;
            if (tid == 0u) {
                __threadfence();
                const uint32_t old_sense = mtp_lat_ld_u32(hbar + 64ull);
                using LGPU32 = uint32_t __attribute__((address_space(1)))*;
                LGPU32 hb = reinterpret_cast<LGPU32>(hbar);
                const uint32_t arrived = __atomic_fetch_add(&hb[0], 1u, __ATOMIC_RELAXED) + 1u;
                if (arrived == wph0) {
                    mtp_lat_st_u32(hbar, 0u);
                    asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
                    __threadfence();
                    mtp_lat_st_u32(hbar + 64ull, old_sense ^ 1u);
                } else {
                    const uint64_t t0s = static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime());
                    for (uint32_t spin = 0u;; ++spin) {
                        if (mtp_lat_ld_u32(hbar + 64ull) != old_sense) break;
                        if ((static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime()) - t0s) >= 200000000ull ||
                            vegajet::vmar::ar_spin_abort(nullptr, spin)) {
                            gst_u32(a->status_va, gld_u32(a->status_va) | 1u);
                            break;
                        }
                        __builtin_amdgcn_s_sleep(1);
                    }
                }
            }
            __syncthreads();
            asm volatile("buffer_wbinvl1" ::: "memory");
            __syncthreads();
            const uint64_t hb_f = ws_va + static_cast<uint64_t>(h) * static_cast<uint64_t>(wph0) * kSlotBytes;
            float M = -INFINITY;
            for (uint32_t s = 0u; s < wph0; ++s)
                M = fmaxf(M, gld_f32(hb_f + static_cast<uint64_t>(s) * 528ull * 4ull + 512ull * 4ull));
            float den_tot = 0.0f;
            out0 = 0.0f; out1 = 0.0f;
            for (uint32_t s = 0u; s < wph0; ++s) {
                const uint64_t off = static_cast<uint64_t>(s) * 528ull * 4ull;
                const float ms = gld_f32(hb_f + off + 512ull * 4ull);
                if (ms == -INFINITY) continue;
                const float w = __expf(ms - M);
                den_tot = fmaf(gld_f32(hb_f + off + 513ull * 4ull), w, den_tot);
                out0 = fmaf(gld_f32(hb_f + off + static_cast<uint64_t>(tid) * 4ull), w, out0);
                out1 = fmaf(gld_f32(hb_f + off + static_cast<uint64_t>(tid + 256u) * 4ull), w, out1);
            }
            const float inv = den_tot > 0.0f ? (1.0f / den_tot) : 0.0f;
            out0 *= inv; out1 *= inv;
        } else {
            const float inv_den = den > 0.0f ? (1.0f / den) : 0.0f;
            out0 = acc0 * inv_den; out1 = acc1 * inv_den;
        }
        if (tid < rank) s_lat[tid] = out0;
        if (tid + 256u < rank) s_lat[tid + 256u] = out1;
        __syncthreads();
        const uint32_t sub_wg = wph0 > 1u ? (wg % wph0) : 0u;
        const uint32_t d_stride = wph0 * 4u;
        const uint64_t row_bytes = static_cast<uint64_t>(rank) * 4u;
        const uint32_t out_dim = a->lat_output_dim;
        for (uint32_t d = sub_wg * 4u + wave; d < out_dim; d += d_stride) {
            const uint64_t j = static_cast<uint64_t>(h) * out_dim + d;
            const uint64_t pjf = a->lat_value_proj + j * row_bytes;
            float acc = 0.0f;
#pragma unroll 1
            for (uint32_t k = lane; k < rank; k += 64u) acc = fmaf(gld_f32(pjf + 4ull * k), s_lat[k], acc);
            acc = wave_sum64(acc);
            if (lane == 0u) gst_f32(a->lat_out + 4ull * j, acc);
        }
        __syncthreads();
        if (nwg >= heads_g) break;
        h += nwg;
        if (h >= heads_g) break;
    }
}
#endif  // !VJ_CPU_EMU

}  // namespace straight
}  // namespace vjling
