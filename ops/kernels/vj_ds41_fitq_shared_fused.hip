// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in VJ_DS41_SHARED_COMBINE_FUSED=1 shared-expert fusion object.
//
// 1) vj_ds41_fitq_shared_gu_fused_t{1..6}: one launch for the shared expert
//    x -> Q8 pack -> gate/up W4 dot -> SwiGLU -> Q8 activation frame (slot 6).
//    Replaces vj_ds41_fitq_w4_pack + vj_ds41_fitq_w4_gu_act{, _retile}:
//      * one 1024-thread workgroup owns one 32-row inter-block (32 half-waves,
//        one row per half-wave) and T tokens (T = 1..6, template constant);
//      * the FFN activation x is quantised straight into a padded 48 B/block LDS
//        image (12 words: 8 code words + f32 scale + i32 sum + 2 pad), so no pack
//        kernel and no HBM2 activation round-trip;
//      * each shared W4 gate/up block is loaded once per K iteration and its XOR-8
//        nibble unpack is hoisted out of the token loop: the weight image is read
//        once per workgroup instead of once per token;
//      * per-lane accumulation, sum32/sum8 butterfly trees, SwiGLU, Q8 quant and
//        every memcpy'd frame byte are identical to the baseline, so outputs are
//        bit-exact.
//
// 2) vj_ds41_fitq_shared_combine_m6 / _m12: bit-exact replacement for
//    vj_ds41_fitq_w4_combine (same 256-byte K7DownArgs ABI). A 256-thread
//    workgroup owns 32 output rows (8 lanes per row, 8 rows per wave) and stages
//    the shared Q8 activation in the same padded 48 B/block LDS image; each row's
//    three W4 down blocks are unpacked once and reused across all tokens, then the
//    routed slots combine with the identical k7_combine7 order, FP16 finite check
//    and sticky status atomics.
#define VJ_DS41_K7_NO_ENTRIES
#include "ops/kernels/vj_ds41_k7_moe.hip"
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
#include "ops/kernels/vj_ds41_fitq_shared_fused_abi.hpp"

using namespace vegajet::ds41k7;
using namespace vegajet::ds41k7::dev;
using namespace fitq_verify;

namespace {

using U = uint32_t;

// Two independent 64-bit weight requests (the k7 shared_codes<Pair> pattern).
// The rolled K loop issues one row block per iteration, so a single dwordx4
// request would sit behind the static wide-load/vmcnt audit ratio; the pair
// returns the same 16 code bytes through the tracked raw buffer loads.
template <uint32_t kAux>
__device__ __forceinline__ uint4 ld_w16(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    const uint2 lo = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(r, off, 0u, kAux));
    U hi_off = off + 8u;
    asm("" : "+v"(hi_off));  // keep the two 64-bit requests independent (no dwordx4 merge)
    const uint2 hi = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(r, hi_off, 0u, kAux));
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

// ------------------------------------------------------------------------------------------------
// Shared GU (+ fused pack + SwiGLU + Q8): one workgroup per 32-row inter-block x token group
// ------------------------------------------------------------------------------------------------
template <U T> struct alignas(16) GuLds {
    // Padded Q8 activation blocks: token-major [T][160], 12 words (48 B) each:
    //   words 0..7  : 32 permutation-ordered Q8 codes (bytes)
    //   word  8     : f32 block scale bits
    //   word  9     : i32 block code sum
    //   words 10..11: pad (bank-conflict swizzle to 48 B stride)
    U act[T * vjfitqshared::kKBlocks * vjfitqshared::kActBlockWords];
    float gval[T * 32];   // reduced gate total per (token slot, row in block)
    float uval[T * 32];   // reduced up total per (token slot, row in block)
};

// One K pass: loads the shared W4 image (gate or up) once per K iteration, unpacks
// each nibble block once, and accumulates T tokens from the LDS activation image.
// Per-lane accumulation order (blocks i = 32*it + lane, ascending) is identical to
// the baseline project<true>, so sum32() reproduces every output bit.
template <U T>
__device__ __forceinline__ void gu_pass(const vjfitqshared::GuFusedArgs& a, U row_off,
                                        __amdgpu_buffer_rsrc_t rs, float (&acc)[T],
                                        const U* act, U lane) {
    #pragma unroll 1
    for (U base = 0; base < vjfitqshared::kKBlocks; base += 32u) {
        const U i = base + lane;
        const uint4 w4 = ld_w16<3u>(rs, row_off + 16u * i);
        const U sw = ld_b16<3>(rs, row_off + 2560u + 2u * i);
        // Hoist the XOR-8 nibble unpack out of the token loop (it depends on w only).
        const U x0 = w4.x ^ 0x88888888u, x1 = w4.y ^ 0x88888888u;
        const U x2 = w4.z ^ 0x88888888u, x3 = w4.w ^ 0x88888888u;
        const U m0 = x0 & 0x0F0F0F0Fu, m1 = (x0 >> 4) & 0x0F0F0F0Fu;
        const U m2 = x1 & 0x0F0F0F0Fu, m3 = (x1 >> 4) & 0x0F0F0F0Fu;
        const U m4 = x2 & 0x0F0F0F0Fu, m5 = (x2 >> 4) & 0x0F0F0F0Fu;
        const U m6 = x3 & 0x0F0F0F0Fu, m7 = (x3 >> 4) & 0x0F0F0F0Fu;
        const float sc = h2f(sw);
        #pragma unroll
        for (U t = 0; t < T; ++t) {
            const U* blk = act + (t * vjfitqshared::kKBlocks + i) * vjfitqshared::kActBlockWords;
            const uint4 xa = *reinterpret_cast<const uint4*>(blk);
            const uint4 xb = *reinterpret_cast<const uint4*>(blk + 4);
            const float xs = __uint_as_float(blk[8]);
            const int32_t sum = static_cast<int32_t>(blk[9]);
            int32_t d = sdot4(m0, xa.x, 0);
            d = sdot4(m1, xa.y, d);
            d = sdot4(m2, xa.z, d);
            d = sdot4(m3, xa.w, d);
            d = sdot4(m4, xb.x, d);
            d = sdot4(m5, xb.y, d);
            d = sdot4(m6, xb.z, d);
            d = sdot4(m7, xb.w, d);
            acc[t] = fmaf(sc * xs, float(d - 8 * sum), acc[t]);
        }
    }
}

// run<T>: one workgroup = one 32-row inter-block (blockIdx.x 0..23) x token group
// blockIdx.y; threadIdx.x>>5 is the row inside the block, threadIdx.x&31 traverses K.
template <U T>
__device__ __forceinline__ void run_gu_fused(const vjfitqshared::GuFusedArgs& a) {
    if (a.dim != vjfitqshared::kDim || a.inter != vjfitqshared::kInter || a.m < 1u ||
        a.m > 12u || !a.gate || !a.up || !a.x || !a.eaq || !a.eas || !a.easum || !(a.limit > 0.f))
        return;
    const U tid = threadIdx.x;
    const U lane = tid & 31u;
    const U hw = tid >> 5;                      // 0..31: half-wave = row inside the 32-row block
    const U first = blockIdx.y * T;
    if (first >= a.m) return;
    const U nt = (a.m - first < T) ? (a.m - first) : T;
    const U row_local = hw;
    const U row = blockIdx.x * 32u + row_local; // 0..767

    __shared__ GuLds<T> sm;
    U* act = sm.act;

    // ---- Prologue: quantise the token group's FFN activation x (fp32) into the
    // padded 48 B/block LDS image. Each half-wave owns blocks hw, hw+32, ... .
    // The 32 lanes cooperatively quantise one 32-element block with the same
    // max32 / round / sum32_i32 sequence as vj_ds41_fitq_w4_pack.
    #pragma unroll 1
    for (U blk = hw; blk < T * vjfitqshared::kKBlocks; blk += 32u) {
        const U t = blk / vjfitqshared::kKBlocks;
        const U b = blk - t * vjfitqshared::kKBlocks;
        const U tclamp = (t < nt) ? t : (nt - 1u);
        const U tok = first + tclamp;
        const float v = gptr<const float>(a.x)[uint64_t(tok) * vjfitqshared::kDim + b * 32u + lane];
        const float mx = max32(fabsf(v));
        const int q = k7_q8_round(v, k7_q8_inv(mx));
        const int sum = sum32_i32(q);
        U* dst = act + blk * vjfitqshared::kActBlockWords;
        reinterpret_cast<uint8_t*>(dst)[k7_perm_nibble(lane)] = static_cast<uint8_t>(static_cast<int8_t>(q));
        if (lane == 0u) {
            dst[8] = __float_as_uint(k7_q8_scale(mx));
            dst[9] = static_cast<U>(sum);
        }
    }
    __syncthreads();

    U row_off;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(row_off) : "v"(row), "s"(vjfitqshared::kRowStride));

    // ---- Gate pass (then up pass) so only T accumulators are live: the shared
    // weight image is streamed exactly once for the whole token group.
    {
        float acc[T];
        #pragma unroll
        for (U t = 0; t < T; ++t) acc[t] = 0.f;
        gu_pass<T>(a, row_off, make_srd(a.gate), acc, act, lane);
        #pragma unroll
        for (U t = 0; t < T; ++t) {
            const float gtot = sum32(acc[t]);
            if (lane == 0u) sm.gval[t * 32u + row_local] = gtot;
        }
    }
    {
        float acc[T];
        #pragma unroll
        for (U t = 0; t < T; ++t) acc[t] = 0.f;
        gu_pass<T>(a, row_off, make_srd(a.up), acc, act, lane);
        #pragma unroll
        for (U t = 0; t < T; ++t) {
            const float utot = sum32(acc[t]);
            if (lane == 0u) sm.uval[t * 32u + row_local] = utot;
        }
    }
    __syncthreads();

    // ---- SwiGLU + Q8 activation block: half-wave t owns token slot t and its 32
    // lanes hold the 32 rows of inter-block blockIdx.x (identical to activate()).
    if (hw < T) {
        const U t = hw;
        if (t < nt) {
            const U m = first + t;
            const float g = sm.gval[t * 32u + lane];
            const float u = sm.uval[t * 32u + lane];
            const float x = k7_swiglu(g, u, a.limit);
            const float mx = max32(fabsf(x));
            const int q = k7_q8_round(x, k7_q8_inv(mx));
            const int sum = sum32_i32(q);
            const U dst = (vjfitqshared::kSlots * m + 6u) * vjfitqshared::kGroups + blockIdx.x;
            gptr<int8_t>(a.eaq)[uint64_t(dst) * 32u + k7_perm_nibble(lane)] = static_cast<int8_t>(q);
            if (lane == 0u) {
                gptr<float>(a.eas)[dst] = k7_q8_scale(mx);
                gptr<int>(a.easum)[dst] = sum;
            }
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
}

// ------------------------------------------------------------------------------------------------
// Fused shared down + routed combine: same 256-byte K7DownArgs ABI as vj_ds41_fitq_w4_combine
// ------------------------------------------------------------------------------------------------
template <U MAXM> struct alignas(16) CombineLds {
    U act[MAXM * vjfitqshared::kGroups * vjfitqshared::kActBlockWords];  // padded shared Q8 [token][24 blocks]
    float shared_out[MAXM * 32];                                          // [token][row in 32-row block]
    float weights[72];                                                    // [6*MAXM] routed slot weights (0 if inactive)
};

template <U MAXM>
__device__ __forceinline__ void run_shared_combine(const vjds41spec::K7DownArgs& a) {
    const U tid = threadIdx.x;
    const U M = a.pad;
    if (a.inter != vjfitqshared::kInter || a.w4_stride != vjfitqshared::kDownRowStride ||
        M < 1u || M > MAXM)
        return;
    const U lane = tid & 7u;              // 8 lanes per output row (24 K blocks / 8 = 3 steps)
    const U row_local = tid >> 3;         // 0..31 rows inside this workgroup's block
    const U row = blockIdx.x * 32u + row_local;

    __shared__ CombineLds<MAXM> sm;
    U* act = sm.act;

    // ---- Prologue: stage the shared-slot Q8 activation frame [M][24 blocks] into
    // padded 48 B LDS blocks (8 code words + scale + sum). Bytes are copied from the
    // baseline eaq/eas/easum layout: token stride 7*768 / 7*24*4 bytes, slot 6.
    {
        constexpr U kGroupWords = vjfitqshared::kGroups * 8u;     // 192 words per token
        constexpr U kEaqTokenWords = vjfitqshared::kSlots * vjfitqshared::kInter / 4u;   // 1344
        constexpr U kSlot6WordOff = 6u * kGroupWords;             // 1152
        const U nwords = M * kGroupWords;
        #pragma unroll 1
        for (U w = tid; w < nwords; w += 256u) {
            const U m = w / kGroupWords;
            const U r = w - m * kGroupWords;
            const U i = r >> 3;
            const U j = r & 7u;
            act[(m * vjfitqshared::kGroups + i) * vjfitqshared::kActBlockWords + j] =
                gptr<const U>(a.eaq)[uint64_t(m) * kEaqTokenWords + kSlot6WordOff + r];
        }
        #pragma unroll 1
        for (U w = tid; w < M * vjfitqshared::kGroups; w += 256u) {
            const U m = w / vjfitqshared::kGroups;
            const U i = w - m * vjfitqshared::kGroups;
            const U b = (vjfitqshared::kSlots * m + 6u) * vjfitqshared::kGroups + i;
            U* dst = act + (m * vjfitqshared::kGroups + i) * vjfitqshared::kActBlockWords;
            dst[8] = __float_as_uint(gptr<const float>(a.eas)[b]);
            dst[9] = static_cast<U>(gptr<const int>(a.easum)[b]);
        }
    }
    if (tid < 6u * M) {
        const int id = gptr<const int>(a.idx)[tid];
        const float r = gptr<const float>(a.w)[tid];
        const bool live = k7_slot_active(id, r);
        if (live && unsigned(id) >= a.experts) mark_status(a.status);
        sm.weights[tid] = live && unsigned(id) < a.experts ? r : 0.f;
    }
    __syncthreads();

    // ---- Shared down: hoist each lane's three W4 weight blocks and unpack them
    // once, then accumulate every token from LDS. Per-token FMA order over
    // i = lane, lane+8, lane+16 matches the baseline exactly; sum8 is the same tree.
    U off;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(off) : "v"(row),
        "s"(vjfitqshared::kDownRowStride));
    const __amdgpu_buffer_rsrc_t rs = make_srd(a.sh_down_img);
    float acc[MAXM];
    #pragma unroll
    for (U t = 0; t < MAXM; ++t) acc[t] = 0.f;
    #pragma unroll 1
    for (U k = 0; k < 3u; ++k) {
        const U i = lane + 8u * k;
        const uint4 w = ld_w16<3u>(rs, off + 16u * i);
        const U sw = ld_b16<3>(rs, off + 384u + 2u * i);
        const U x0 = w.x ^ 0x88888888u, x1 = w.y ^ 0x88888888u;
        const U x2 = w.z ^ 0x88888888u, x3 = w.w ^ 0x88888888u;
        const U m0 = x0 & 0x0F0F0F0Fu, m1 = (x0 >> 4) & 0x0F0F0F0Fu;
        const U m2 = x1 & 0x0F0F0F0Fu, m3 = (x1 >> 4) & 0x0F0F0F0Fu;
        const U m4 = x2 & 0x0F0F0F0Fu, m5 = (x2 >> 4) & 0x0F0F0F0Fu;
        const U m6 = x3 & 0x0F0F0F0Fu, m7 = (x3 >> 4) & 0x0F0F0F0Fu;
        const float sc = h2f(sw);
        #pragma unroll
        for (U t = 0; t < MAXM; ++t) {
            if (t < M) {
                const U* blk = act + (t * vjfitqshared::kGroups + i) * vjfitqshared::kActBlockWords;
                const uint4 xa = *reinterpret_cast<const uint4*>(blk);
                const uint4 xb = *reinterpret_cast<const uint4*>(blk + 4);
                const float xs = __uint_as_float(blk[8]);
                const int32_t sum = static_cast<int32_t>(blk[9]);
                int32_t d = sdot4(m0, xa.x, 0);
                d = sdot4(m1, xa.y, d);
                d = sdot4(m2, xa.z, d);
                d = sdot4(m3, xa.w, d);
                d = sdot4(m4, xb.x, d);
                d = sdot4(m5, xb.y, d);
                d = sdot4(m6, xb.z, d);
                d = sdot4(m7, xb.w, d);
                acc[t] = fmaf(sc * xs, float(d - 8 * sum), acc[t]);
                asm volatile("" : "+v"(acc[t]));
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
    #pragma unroll
    for (U t = 0; t < MAXM; ++t) {
        if (t < M) {
            const float y = sum8(acc[t]);
            if (lane == 0u) sm.shared_out[t * 32u + row_local] = y;
        }
    }
    __syncthreads();

    // ---- Routed MoE combine + residual output. Same slot order, active-slot
    // masking, FP16 finite check and sticky status bit as vj_ds41_fitq_w4_combine.
    bool invalid_wire = false;
    #pragma unroll 1
    for (U idx = tid; idx < M * 32u; idx += 256u) {
        const U m = idx >> 5;
        const U rl = idx & 31u;
        const U gr = blockIdx.x * 32u + rl;
        float p[6];
        #pragma unroll
        for (U j = 0; j < 6u; ++j) {
            const float y = gptr<const float>(a.down_img)[(uint64_t(m) * 6u + j) * vjfitqshared::kDim + gr];
            const float rw = sm.weights[m * 6u + j];
            p[j] = rw ? y * rw : 0.f;
            asm("" : "+v"(p[j]));
        }
        const float sum = k7_combine7(p[0], p[1], p[2], p[3], p[4], p[5], sm.shared_out[idx]);
        invalid_wire |= !vegajet::vmar::ar_finite_half(sum);
        gptr<float>(a.ar.out)[uint64_t(m) * vjfitqshared::kDim + gr] = sum;
    }
    if (invalid_wire && a.status) atomicOr(gptr<uint32_t>(a.status), 2u);
    __builtin_amdgcn_s_waitcnt(0);
}

}  // namespace

#define VJ_SHARED_GU_ENTRY(T)                                                                        \
    extern "C" __global__ __launch_bounds__(1024, 1) void vj_ds41_fitq_shared_gu_fused_t##T(          \
        const vjfitqshared::GuFusedArgs a) {                                                          \
        run_gu_fused<T>(a);                                                                           \
    }

// VJ_SHARED_FUSED_PART: 1 = gu_lo (T=1..4), 2 = gu_hi (T=5..6), 3 = combine.
// 0/undefined compiles all eight (standalone convenience); the shipped objects use 1/2/3.
#ifndef VJ_SHARED_FUSED_PART
#define VJ_SHARED_FUSED_PART 0
#endif
#if VJ_SHARED_FUSED_PART == 0 || VJ_SHARED_FUSED_PART == 1
VJ_SHARED_GU_ENTRY(1)
VJ_SHARED_GU_ENTRY(2)
VJ_SHARED_GU_ENTRY(3)
VJ_SHARED_GU_ENTRY(4)
#endif
#if VJ_SHARED_FUSED_PART == 0 || VJ_SHARED_FUSED_PART == 2
VJ_SHARED_GU_ENTRY(5)
VJ_SHARED_GU_ENTRY(6)
#endif
#if VJ_SHARED_FUSED_PART == 0 || VJ_SHARED_FUSED_PART == 3
extern "C" __global__ __launch_bounds__(256, 4) void vj_ds41_fitq_shared_combine_m6(
    const vjds41spec::K7DownArgs a) {
    run_shared_combine<vjfitqshared::kCombineMaxM6>(a);
}

extern "C" __global__ __launch_bounds__(256, 4) void vj_ds41_fitq_shared_combine_m12(
    const vjds41spec::K7DownArgs a) {
    run_shared_combine<vjfitqshared::kCombineMaxM12>(a);
}
#endif
