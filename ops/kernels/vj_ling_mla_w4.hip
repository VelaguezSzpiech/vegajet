// SPDX-License-Identifier: AGPL-3.0-only
// Straight-line gfx906 W4 MLA decode kernels for bailingmoe3 (Ling-3.2-Air), TP=3 M=1.
//
// Opt-in with VEGAJET_DENSE_W4=1 (VJ_LING_W4_MLA_STRAIGHT=1, default ON). The seven absorbed-MLA blocks
// (blk.5,11,17,23,29,35,41) stop running through the vj_vm_mla_block bytecode interpreter and stream:
//
//   vj_ling_mla_proj_w4    ArResRmsQ8 + q_n / q_p / kvl / kpe / gate dense projections (VJ_Q4_DOT8)
//   vj_ling_mla_post_w4    kv RMSNorm + shared k_pe RoPE + KV store + q_p RoPE + MlaAbsorb (FP16 attn_k_b)
//   vj_ling_mla_latent_w4  absorbed LatentAttention + value up-projection (FP16 attn_v_b)
//   vj_ling_mla_out_w4     GatedNorm O*sigmoid(gt) -> Q8_1 + attn_output Q4 GEMV (+ optional inline BAR0 AR)
//
// Every phase is one dispatch with no in-kernel GridBarrier: the work-groups are role-partitioned or work on
// disjoint rows, so there is no co-residency assumption and no wait. The one cross-WG hand-off is the existing
// deterministic Split-KV merge of LatentAttention (per-head barrier lines in the engine's MLA workspace).
//
// Numerics:
//   * dense GEMVs use the same Q8_1 permuted-SoA staging and XOR-8 VJ_Q4_DOT8 dot as vj_ling_*_w4
//     (ops/kernels/vj_ling_w4.hiph), so the math is the engine's W4 dense path bit for bit;
//   * attn_k_b / attn_v_b are compact FP16 copies of the FP32 tensors: MlaAbsorb and LatentAttention evaluate
//     the same sums against f16-decoded weights;
//   * the norm/RoPE/softmax/write order mirrors vj_vm_mla_block's helpers.
//
// Gate contract (hsaco_gates.txt class `stream`): 0 B private segment, 0 VGPR/SGPR spills, vgpr_count <= 48,
// code < 24576 B per entry point, no MUBUF->LDS dword load, no flat_load/flat_store.
#if !defined(VJ_CPU_EMU)
#include <hip/hip_runtime.h>
#endif

#include "vj_ling_mla_w4_abi.hpp"
#include "vj_ling_straight_abi.hpp"
#include "vj_ling_straight_common.hiph"
#include "vj_ling_w4.hiph"
#include "vj_ling_straight_ar.hiph"

namespace vjling {
namespace straight {

using GPF  = const float __attribute__((address_space(1)))*;
using GPFS = float __attribute__((address_space(1)))*;
using GPU8 = const uint8_t __attribute__((address_space(1)))*;
using GPU16 = const uint16_t __attribute__((address_space(1)))*;
using GPU16S = uint16_t __attribute__((address_space(1)))*;
using GPU32 = const uint32_t __attribute__((address_space(1)))*;
using GPU32S = uint32_t __attribute__((address_space(1)))*;
using GPI32 = const int32_t __attribute__((address_space(1)))*;

VJ_DEV float mla_gld_f32(uint64_t a) { return *reinterpret_cast<GPF>(a); }
VJ_DEV void mla_gst_f32(uint64_t a, float v) { *reinterpret_cast<GPFS>(a) = v; }
VJ_DEV uint32_t mla_gld_u32(uint64_t a) { return *reinterpret_cast<GPU32>(a); }
VJ_DEV void mla_gst_u32(uint64_t a, uint32_t v) { *reinterpret_cast<GPU32S>(a) = v; }
VJ_DEV void mla_gst_u16(uint64_t a, uint16_t v) { *reinterpret_cast<GPU16S>(a) = v; }
VJ_DEV uint16_t mla_f32_to_f16_bits(float f) { return __half_as_ushort(__float2half_rn(f)); }
VJ_DEV void mla_set_status(uint64_t status, uint32_t bit, uint32_t tid) {
    if (tid == 0u && status) atomicOr(reinterpret_cast<GPU32S>(status), bit);
}

#if !defined(VJ_CPU_EMU)
__device__ __forceinline__ uint32_t mla_arrive_agent(uint32_t* p) {
    return __hip_atomic_fetch_add(p, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void mla_st_glc_slc(uint64_t p, uint32_t v) {
    asm volatile("global_store_dword %0, %1, off glc slc" :: "v"(p), "v"(v) : "memory");
}
__device__ __forceinline__ void mla_st_f32_glc_slc(uint64_t p, float v) { mla_st_glc_slc(p, __float_as_uint(v)); }
__device__ __forceinline__ uint32_t mla_ld_glc_slc(uint64_t p) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return v;
}
#endif

struct MlaU4 { uint32_t x, y, z, w; };

// ---------------------------------------------------------------------------------------------------------
// MUBUF LLVM-builtin loads for the VJ_Q4_DOT8 weight/scale planes, the FP16 attn_k_b / attn_v_b / latent
// planes and the GatedNorm/ArResRmsQ8 staging rows.
//   * One wave-uniform 4-SGPR SRD covers each whole plane; the per-lane byte offset stays 32-bit, so the
//     kernels keep no 64-bit per-lane pointers and LLVM tracks every load (no inline asm, no manual waits).
//   * raw_buffer_load_b128 / b16 / b32 replace scalar global_load_* + 64-bit address arithmetic. Weight and
//     scale planes stream with glc+slc (aux 3) because they are read once per token; activation planes use
//     the default cached policy (aux 0) because every work-group replays the same staged row.
//   * The FMA order (b = sub, sub+32, ...), the 4-block unrolled loops and every half_sum32 / wave_sum64
//     butterfly stay bit-identical to the scalar paths.
// ---------------------------------------------------------------------------------------------------------
#if defined(VJ_CPU_EMU)
using MlaF16Srd = const void*;
VJ_DEV MlaF16Srd mla_f16_srd(uint64_t va) { return reinterpret_cast<const void*>(static_cast<uintptr_t>(va)); }
VJ_DEV uint32_t mla_buf_b16(MlaF16Srd r, uint32_t off) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(r) + off;
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
}
VJ_DEV uint32_t mla_buf_b32(MlaF16Srd r, uint32_t off) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(r) + off;
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
VJ_DEV MlaU4 mla_buf_b128(MlaF16Srd r, uint32_t off, bool stream) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(r) + off;
    (void)stream;
    MlaU4 v;
    v.x = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
          (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    v.y = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 8) |
          (static_cast<uint32_t>(p[6]) << 16) | (static_cast<uint32_t>(p[7]) << 24);
    v.z = static_cast<uint32_t>(p[8]) | (static_cast<uint32_t>(p[9]) << 8) |
          (static_cast<uint32_t>(p[10]) << 16) | (static_cast<uint32_t>(p[11]) << 24);
    v.w = static_cast<uint32_t>(p[12]) | (static_cast<uint32_t>(p[13]) << 8) |
          (static_cast<uint32_t>(p[14]) << 16) | (static_cast<uint32_t>(p[15]) << 24);
    return v;
}
VJ_DEV uint32_t mla_buf_b16_nt(MlaF16Srd r, uint32_t off) { return mla_buf_b16(r, off); }
#else
using MlaF16Srd = __amdgpu_buffer_rsrc_t;
VJ_DEV MlaF16Srd mla_f16_srd(uint64_t va) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va >> 32));
    const uint64_t u = (static_cast<uint64_t>(hi) << 32) | lo;
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF,
                                             0x00027000);
}
VJ_DEV uint32_t mla_buf_b16(MlaF16Srd r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, off, 0u, 0);
}
VJ_DEV uint32_t mla_buf_b16_nt(MlaF16Srd r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, off, 0u, 3);
}
VJ_DEV uint32_t mla_buf_b32(MlaF16Srd r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, off, 0u, 0);
}
VJ_DEV MlaU4 mla_buf_b128(MlaF16Srd r, uint32_t off, bool stream) {
    const uint4 v = stream ? __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0u, 3))
                           : __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0u, 0));
    return {v.x, v.y, v.z, v.w};
}
#endif

// 32-bit lane multiply under 2^24: rows <= 4096 and wrow <= 2048 keep every plane offset < 2^22.
VJ_DEV uint32_t mla_mul_u32(uint32_t a, uint32_t b) {
#if defined(VJ_CPU_EMU)
    return a * b;
#else
    return __umul24(a, b);
#endif
}

// Exact 4-block (128-element) Q8_1 staging of one half-wave: each lane loads 4 consecutive values (one b128),
// so the 8 lanes of each 8-lane group hold one 32-element block (lane8*4 + j).  The reduction tree shape
// changes only for the max of non-negative values and the integer sum, both associative and exact, so the
// stored codes / scale / 8*sum are bit-identical to q8_block_soa for every block.
template <uint32_t MAXNB>
VJ_DEV void q8_chunk4_soa(float v0, float v1, float v2, float v3, float scale_mul,
                          uint32_t sub, uint32_t b0, uint32_t* sq, float* sc, int32_t* sx8) {
    const uint32_t lane8 = sub & 7u, grp = sub >> 3;
    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    mx = fmaxf(mx, swz32<4>(mx));
    mx = fmaxf(mx, swz32<2>(mx));
    mx = fmaxf(mx, swz32<1>(mx));
    const float d = mx * (1.0f / 127.0f) * scale_mul;
    const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
    const int32_t q0 = max(-127, min(127, __float2int_rn(v0 * id)));
    const int32_t q1 = max(-127, min(127, __float2int_rn(v1 * id)));
    const int32_t q2 = max(-127, min(127, __float2int_rn(v2 * id)));
    const int32_t q3 = max(-127, min(127, __float2int_rn(v3 * id)));
    const uint32_t bb = b0 + grp;
    const uint32_t subl = lane8 << 2;
    store_q_soa<MAXNB>(sq, bb, subl + 0u, q0);
    store_q_soa<MAXNB>(sq, bb, subl + 1u, q1);
    store_q_soa<MAXNB>(sq, bb, subl + 2u, q2);
    store_q_soa<MAXNB>(sq, bb, subl + 3u, q3);
    float sf = static_cast<float>(q0 + q1 + q2 + q3);
    sf += swz32<4>(sf);
    sf += swz32<2>(sf);
    sf += swz32<1>(sf);
    if (lane8 == 0u) {
        sc[bb] = d;
        sx8[bb] = static_cast<int32_t>(sf) << 3;
    }
}

// Optional inline BAR0 AllReduce (sharded MLA geometry): phase D overlays a vmar::ArTileDesc on the
// unused phase-B operand bytes (offset of kv_norm_gamma, 128 B).  A zero descriptor (ad.n == 0, the
// replicated Ling plan) keeps the plain register-to-y path with no AllReduce.  The direct push is the
// proven direct_push_3()/push_pair_3() discipline: a finished row pair is packed FP16 and stored (glc slc)
// straight from the registers into all 3 cards' BAR0 receive slots, removing partial reload + push_tile().
VJ_DEV bool mla_direct_push_3(const vegajet::vmar::ArTileDesc& d, uint32_t r0, uint32_t r1) {
    return ((d.reserved[0] & ar::kArFlagFp16Wire) != 0u) && (d.n == 3u) &&
           ((r0 & 1u) == 0u) && ((r1 & 1u) == 0u) && ((ar::row_stride(d) & 1u) == 0u);
}
VJ_DEV void mla_push_pair_3(const vegajet::vmar::ArTileDesc& d, uint32_t row_even, float v0, float v1) {
    const uint32_t half = ar::row_stride(d) >> 1;
    const uint64_t word = static_cast<uint64_t>(d.epoch & 1u) * d.n * half +
                          static_cast<uint64_t>(d.me) * half + (row_even >> 1);
    const uint32_t w = static_cast<uint32_t>(ar::f32_to_f16(v0)) |
                       (static_cast<uint32_t>(ar::f32_to_f16(v1)) << 16);
    const uint64_t o = 4ull * word;
    ar::store4(d.peer_rx[0] + o, w);
    ar::store4(d.peer_rx[1] + o, w);
    ar::store4(d.peer_rx[2] + o, w);
}

template <uint32_t MAXNB>
VJ_DEV float mla_gemv_q4_row_soa(MlaF16Srd sw, MlaF16Srd ssc, uint32_t roff, uint32_t soff,
                                 const uint32_t* __restrict__ sq, const float* __restrict__ xs,
                                 const int32_t* __restrict__ sx8, uint32_t ns, uint32_t sub) {
    float a = 0.0f;
    for (uint32_t b = sub; b < ns; b += 32u) {
        const MlaU4 w = mla_buf_b128(sw, roff + (b << 4), true);
        const uint32_t wd = mla_buf_b16_nt(ssc, soff + (b << 1));
        const uint32_t e0 = sq[b],            o0 = sq[MAXNB + b];
        const uint32_t e1 = sq[2u * MAXNB + b], o1 = sq[3u * MAXNB + b];
        const uint32_t e2 = sq[4u * MAXNB + b], o2 = sq[5u * MAXNB + b];
        const uint32_t e3 = sq[6u * MAXNB + b], o3 = sq[7u * MAXNB + b];
        int32_t d = w4_word_dot_pre(w.x, e0, o0, 0);
        d = w4_word_dot_pre(w.y, e1, o1, d);
        d = w4_word_dot_pre(w.z, e2, o2, d);
        d = w4_word_dot_pre(w.w, e3, o3, d);
        d -= sx8[b];
        a = fmaf(static_cast<float>(d), f16_to_f32(static_cast<uint16_t>(wd)) * xs[b], a);
    }
    return half_sum32(a);
}

template <uint32_t MAXNB>
VJ_DEV void mla_gemv_q4_block(uint64_t w, uint64_t wd,
                              const uint32_t* __restrict__ sq, const float* __restrict__ xs,
                              const int32_t* __restrict__ sx8, uint32_t r0, uint32_t r1,
                              uint32_t d, uint32_t ns, uint32_t sub, uint32_t hw, uint64_t y) {
    const uint32_t wrow = d >> 1;
    const MlaF16Srd sw = mla_f16_srd(w), ssc = mla_f16_srd(wd);
    for (uint32_t r = r0 + hw; r < r1; r += kRowsPerWg) {
        const uint32_t roff = mla_mul_u32(r, wrow);
        const uint32_t soff = roff >> 3;   // (cols/2)/8 == (cols/32)*2 bytes of FP16 scales per row
        const float acc = mla_gemv_q4_row_soa<MAXNB>(sw, ssc, roff, soff, sq, xs, sx8, ns, sub);
        if (sub == 0u) mla_gst_f32(y + 4ull * r, acc);
    }
}

// ---------------------------------------------------------------------------------------------------------
// A: residual fold + RMSNorm + Q8_1 staging (permuted SoA), then the five dense input projections.
// Grid: mla_proj_grid(max rows) work-groups, 256 threads. Mirrors vj_ling_kda_pre_w4's staging and GEMV order.
// ---------------------------------------------------------------------------------------------------------
#if !defined(VJ_LING_MLA_HELPERS_ONLY)
extern "C" __global__ void __launch_bounds__(kThreads, 6)
vj_ling_mla_proj_w4(const MlaW4Args a) {
    __shared__ uint32_t s_q[8u * kMaxNbD];
    __shared__ float    s_sc[kMaxNbD];
    __shared__ int32_t  s_xsum[kMaxNbD];
    __shared__ float    s_red[8];

    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t wave = tid >> 6, lane = tid & 63u, sub = tid & 31u, hw = tid >> 5;
    const uint32_t d = a.d, nb = d >> 5;

    float ss = 0.0f;
    for (uint32_t i = tid; i < d; i += kThreads) {
        const float v = a.delta ? (mla_gld_f32(a.delta + 4ull * i) + mla_gld_f32(a.hidden + 4ull * i))
                                : mla_gld_f32(a.hidden + 4ull * i);
        ss = fmaf(v, v, ss);
    }
    ss = wave_sum64(ss);
    if (lane == 0u) s_red[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(d) + a.eps);

    if (a.delta && a.hout && wg == 0u)
        for (uint32_t i = tid; i < d; i += kThreads)
            mla_gst_f32(a.hout + 4ull * i, mla_gld_f32(a.delta + 4ull * i) + mla_gld_f32(a.hidden + 4ull * i));

    const float scale_mul = a.gate ? 1.0f : inv;
    const uint32_t full4 = nb & ~3u;
    const MlaF16Srd sh = mla_f16_srd(a.hidden);
    const MlaF16Srd sd = mla_f16_srd(a.delta);
    const MlaF16Srd sg = mla_f16_srd(a.gate);
    for (uint32_t b = hw * 4u; b < full4; b += 32u) {
        const uint32_t off = (b << 7) + (sub << 4);
        const MlaU4 hv = mla_buf_b128(sh, off, false);
        float v0 = __uint_as_float(hv.x), v1 = __uint_as_float(hv.y);
        float v2 = __uint_as_float(hv.z), v3 = __uint_as_float(hv.w);
        if (a.delta) {
            const MlaU4 dv = mla_buf_b128(sd, off, false);
            v0 = __uint_as_float(dv.x) + v0; v1 = __uint_as_float(dv.y) + v1;
            v2 = __uint_as_float(dv.z) + v2; v3 = __uint_as_float(dv.w) + v3;
        }
        if (a.gate) {
            const MlaU4 gv = mla_buf_b128(sg, off, false);
            v0 = v0 * inv * __uint_as_float(gv.x); v1 = v1 * inv * __uint_as_float(gv.y);
            v2 = v2 * inv * __uint_as_float(gv.z); v3 = v3 * inv * __uint_as_float(gv.w);
        }
        q8_chunk4_soa<kMaxNbD>(v0, v1, v2, v3, scale_mul, sub, b, s_q, s_sc, s_xsum);
    }
    for (uint32_t b = full4 + hw; b < nb; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = 0.0f;
        if (c < d) v = a.delta ? (mla_gld_f32(a.delta + 4ull * c) + mla_gld_f32(a.hidden + 4ull * c))
                               : mla_gld_f32(a.hidden + 4ull * c);
        if (a.gate && c < d) v = v * inv * mla_gld_f32(a.gate + 4ull * c);
        q8_block_soa<kMaxNbD>(v, c, d, scale_mul, sub, b, s_q, s_sc, s_xsum);
    }
    __syncthreads();

#pragma unroll 1
    for (uint32_t m = 0; m < 5u; ++m) {
        const uint32_t rows = a.proj[m].rows, cols = a.proj[m].cols, ns = cols >> 5;
        if (!rows || cols != d) continue;
        for (uint32_t r0 = wg * kRowsPerWg; r0 < rows; r0 += nwg * kRowsPerWg) {
            const uint32_t r1 = (r0 + kRowsPerWg < rows) ? (r0 + kRowsPerWg) : rows;
            mla_gemv_q4_block<kMaxNbD>(a.proj[m].w, a.proj[m].ws, s_q, s_sc, s_xsum, r0, r1, d, ns, sub, hw, a.proj[m].y);
        }
    }
}
#endif  // !VJ_LING_MLA_HELPERS_ONLY

// ---------------------------------------------------------------------------------------------------------
// B: kv RMSNorm (WG 0), shared k_pe RoPE (WG 0), KV cache store (WG 0), q_rope in-place (all WGs) and
//    MlaAbsorb qa = q_n x attn_k_b^T (FP16 k_b, all WGs). No inter-WG dependency.
// Grid: mla_post_grid(heads, kv_lora) work-groups, 256 threads.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kMlaMaxKv = 512u;
constexpr uint32_t kMlaMaxRope = 64u;

#if !defined(VJ_LING_MLA_HELPERS_ONLY)
extern "C" __global__ void __launch_bounds__(kThreads, 6)
vj_ling_mla_post_w4(const MlaW4Args a) {
    __shared__ float s_kvn[kMlaMaxKv];
    __shared__ float s_kpe[kMlaMaxRope];

    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t lane = tid & 63u, wave = tid >> 6, sub = tid & 31u, hw = tid >> 5;
    const uint32_t kv_lora = a.kv_lora, rope = a.rope, nope = a.nope, heads = a.heads;
    const float theta = static_cast<float>(a.pos);

    if (wg == 0u) {
        // RmsF32 of the raw kv_a latent (stride 64 over the row, wave64 sum, rsqrt).
        const uint32_t nb = kv_lora >> 5;
        float ss = 0.0f;
        for (uint32_t c = lane; c < kv_lora; c += 64u) {
            const float x = mla_gld_f32(a.kvl + 4ull * c);
            ss = fmaf(x, x, ss);
        }
        ss = wave_sum64(ss);
        const float inv = rsqrtf(ss / static_cast<float>(kv_lora) + a.eps);
        for (uint32_t b = hw; b < nb; b += 8u) {
            const uint32_t c = (b << 5) + sub;
            if (c < kv_lora) {
                const float v = (mla_gld_f32(a.kvl + 4ull * c) * inv) * mla_gld_f32(a.kv_norm_gamma + 4ull * c);
                s_kvn[c] = v;
                mla_gst_f32(a.kvn + 4ull * c, v);
            }
        }
        // QkNormRopeKv SkipRms on the shared rotary key (one row of `rope` FP32 values).
        if (wave == 0u) {
            const uint32_t half = rope >> 1;
            for (uint32_t p = lane; p < half; p += 64u) {
                const float x = mla_gld_f32(a.kpe + 4ull * p);
                const float yv = mla_gld_f32(a.kpe + 4ull * (p + half));
                float s, c;
                sincosf(theta * mla_gld_f32(a.rope_invf + 4ull * p), &s, &c);
                const float o0 = x * c - yv * s, o1 = x * s + yv * c;
                s_kpe[p] = o0;
                s_kpe[p + half] = o1;
                mla_gst_f32(a.kpe + 4ull * p, o0);
                mla_gst_f32(a.kpe + 4ull * (p + half), o1);
            }
        }
        __syncthreads();
        // PagedKvStore of this position into the two FP16 planes (one page: page_table[0] -> 0).
        const uint32_t pt = a.page_tokens;
        const uint32_t pos = a.pos;
        if (!pt) {
            mla_set_status(a.status, 1u, tid);
        } else {
            const uint32_t page = pos / pt;
            const uint32_t phys = a.page_table ? mla_gld_u32(a.page_table + 4ull * page) : 0u;
            const uint32_t pages = 1u;  // the engine maps the whole context in one page
            if (page >= pages) {
                mla_set_status(a.status, 1u, tid);
            } else {
                const uint64_t row = static_cast<uint64_t>(phys) * pt + (pos % pt);
                for (uint32_t i = tid; i < kv_lora; i += kThreads)
                    mla_gst_u16(a.cache_k + 2ull * (row * kv_lora + i), mla_f32_to_f16_bits(s_kvn[i]));
                for (uint32_t i = tid; i < rope; i += kThreads)
                    mla_gst_u16(a.cache_v + 2ull * (row * rope + i), mla_f32_to_f16_bits(s_kpe[i]));
            }
        }
    }

    // q_rope split-half rotation, in place, per head.
    {
        const uint32_t half = rope >> 1;
        for (uint32_t h = wg * 4u + wave; h < heads; h += nwg * 4u) {
            const uint64_t base = a.qp + 4ull * static_cast<uint64_t>(h) * rope;
            for (uint32_t p = lane; p < half; p += 64u) {
                const float x = mla_gld_f32(base + 4ull * p);
                const float yv = mla_gld_f32(base + 4ull * (p + half));
                float s, c;
                sincosf(theta * mla_gld_f32(a.rope_invf + 4ull * p), &s, &c);
                mla_gst_f32(base + 4ull * p, x * c - yv * s);
                mla_gst_f32(base + 4ull * (p + half), x * s + yv * c);
            }
        }
    }

    // MlaAbsorb: qa[h][r] = sum_n attn_k_b[h][r][n] * q_n[h][n] (FP16 k_b, 32 lanes per row).
    // Each half-wave takes a contiguous row slice -> one head per slice, so the nope=128 fast path keeps the
    // four q_n lanes in registers across every row of the head (bit-exact FMA order and butterfly preserved).
    // Weight rows are read with raw_buffer_load_b16 LLVM builtins, 4 blocks (b, b+32, b+64, b+96) in flight.
    {
        const MlaF16Srd skb = mla_f16_srd(a.kb);
        const MlaF16Srd sqn = mla_f16_srd(a.qn);
        const uint32_t total = heads * kv_lora;
        const uint32_t ns = nope >> 5;
        // Work-groups that ran the q_rope rotation (WG 0 also ran the kv norm/rope/store) skip MlaAbsorb and let
        // the remaining work-groups share the rows: the serial prologue overlaps the weight streaming instead of
        // adding to the tail. With nwg <= the rotary group count every group still absorbs.
        const uint32_t rope_wgs = min(nwg, (heads + 3u) >> 2);
        const bool skip_abs = (nwg > rope_wgs) && (wg < rope_wgs);
        const uint32_t nHw = (nwg > rope_wgs) ? ((nwg - rope_wgs) * 8u) : (nwg * 8u);
        const uint32_t id = (nwg > rope_wgs) ? ((wg - rope_wgs) * 8u + hw) : (wg * 8u + hw);
        const uint32_t lo = skip_abs ? 0u : (total * id) / nHw;
        const uint32_t hi = skip_abs ? 0u : (total * (id + 1u)) / nHw;
        const uint32_t row_step = nope << 1;
        const uint32_t lane_w = sub << 1;
        const uint32_t lane_q = sub << 2;
        uint32_t e = lo;
        uint32_t base_w = static_cast<uint32_t>(static_cast<uint64_t>(lo) * row_step);
        while (e < hi) {
            const uint32_t h = e / kv_lora;
            const uint32_t seg_end = min(hi, (h + 1u) * kv_lora);
            const uint32_t qoff = (h * nope) << 2;
            if (ns == 4u) {
                const uint32_t qb = qoff + lane_q;
                const float q0 = __uint_as_float(mla_buf_b32(sqn, qb));
                const float q1 = __uint_as_float(mla_buf_b32(sqn, qb + 128u));
                const float q2 = __uint_as_float(mla_buf_b32(sqn, qb + 256u));
                const float q3 = __uint_as_float(mla_buf_b32(sqn, qb + 384u));
                for (; e < seg_end; ++e, base_w += row_step) {
                    const uint32_t wb = base_w + lane_w;
                    const uint32_t w0 = mla_buf_b16(skb, wb);
                    const uint32_t w1 = mla_buf_b16(skb, wb + 64u);
                    const uint32_t w2 = mla_buf_b16(skb, wb + 128u);
                    const uint32_t w3 = mla_buf_b16(skb, wb + 192u);
                    float s = 0.0f;
                    s = fmaf(f16_to_f32(static_cast<uint16_t>(w0)), q0, s);
                    s = fmaf(f16_to_f32(static_cast<uint16_t>(w1)), q1, s);
                    s = fmaf(f16_to_f32(static_cast<uint16_t>(w2)), q2, s);
                    s = fmaf(f16_to_f32(static_cast<uint16_t>(w3)), q3, s);
                    s = half_sum32(s);
                    if (sub == 0u) mla_gst_f32(a.qa + 4ull * e, s);
                }
            } else {
                for (; e < seg_end; ++e, base_w += row_step) {
                    float s = 0.0f;
                    uint32_t n = sub, i = 0u;
                    for (; i + 3u < ns; i += 4u, n += 128u) {
                        const uint32_t w0 = mla_buf_b16(skb, base_w + (n << 1));
                        const uint32_t w1 = mla_buf_b16(skb, base_w + ((n + 32u) << 1));
                        const uint32_t w2 = mla_buf_b16(skb, base_w + ((n + 64u) << 1));
                        const uint32_t w3 = mla_buf_b16(skb, base_w + ((n + 96u) << 1));
                        const uint32_t q0 = mla_buf_b32(sqn, qoff + (n << 2));
                        const uint32_t q1 = mla_buf_b32(sqn, qoff + ((n + 32u) << 2));
                        const uint32_t q2 = mla_buf_b32(sqn, qoff + ((n + 64u) << 2));
                        const uint32_t q3 = mla_buf_b32(sqn, qoff + ((n + 96u) << 2));
                        s = fmaf(f16_to_f32(static_cast<uint16_t>(w0)), __uint_as_float(q0), s);
                        s = fmaf(f16_to_f32(static_cast<uint16_t>(w1)), __uint_as_float(q1), s);
                        s = fmaf(f16_to_f32(static_cast<uint16_t>(w2)), __uint_as_float(q2), s);
                        s = fmaf(f16_to_f32(static_cast<uint16_t>(w3)), __uint_as_float(q3), s);
                    }
                    for (; i < ns; ++i, n += 32u) {
                        const uint32_t w0 = mla_buf_b16(skb, base_w + (n << 1));
                        const uint32_t q0 = mla_buf_b32(sqn, qoff + (n << 2));
                        s = fmaf(f16_to_f32(static_cast<uint16_t>(w0)), __uint_as_float(q0), s);
                    }
                    s = half_sum32(s);
                    if (sub == 0u) mla_gst_f32(a.qa + 4ull * e, s);
                }
            }
        }
    }
}
#endif  // !VJ_LING_MLA_HELPERS_ONLY

// ---------------------------------------------------------------------------------------------------------
// C: absorbed LatentAttention (FP16 latent / rot-key cache) + FP16 value up-projection.
// Grid: 240 work-groups, 256 threads. Split-KV across wph = 240 / heads WGs per head, same deterministic merge
// order and barrier protocol as vj_vm_mla_block / vj_ling_mtp_latent_q8.
// ---------------------------------------------------------------------------------------------------------
VJ_DEV float mla_lat_word16(MlaF16Srd row, uint32_t boff, uint32_t sh) {
    const uint32_t w = mla_buf_b32(row, boff);
    return f16_to_f32(static_cast<uint16_t>(w >> sh));
}
// Raw global address overload kept for vj_ling_verify_m.hip's M-token helper body.
VJ_DEV float mla_lat_word16(uint64_t row, uint32_t boff, uint32_t sh) {
    const uint32_t w = mla_gld_u32(row + boff);
    return f16_to_f32(static_cast<uint16_t>(w >> sh));
}

#if !defined(VJ_LING_MLA_HELPERS_ONLY)
extern "C" __global__ void __launch_bounds__(kThreads, 6)
vj_ling_mla_latent_w4(const MlaW4Args a) {
    __shared__ float s_at[1024];
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t lane = tid & 63u, wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    float* s_lat = s_at;
    float* s_lv = s_at + 512u;
    const uint32_t heads_g = a.lat_heads;
    const uint32_t wph0 = (heads_g > 0u && nwg >= heads_g) ? (nwg / heads_g) : 1u;
    if (wg >= (wph0 > 1u ? heads_g * wph0 : heads_g)) return;
    const uint32_t h = wph0 > 1u ? (wg / wph0) : wg;
    const uint32_t rank = a.lat_rank, rot = a.lat_rot_dim;
    const uint32_t tokens = a.pos + 1u;
    const float scale = a.lat_scale;
    const uint64_t qh = a.lat_query + 4ull * h * rank;
    const uint64_t rqh = a.lat_rot_query + 4ull * h * rot;
    const uint64_t rot_key_va = a.lat_rot_key;
    const bool split_kv = (a.lat_ws != 0ull) && (wph0 > 1u);
    const uint32_t sp = wg % wph0;
    const uint32_t tok_lo = split_kv ? static_cast<uint32_t>((static_cast<uint64_t>(tokens) * sp) / wph0) : 0u;
    const uint32_t tok_hi = split_kv ? static_cast<uint32_t>((static_cast<uint64_t>(tokens) * (sp + 1u)) / wph0) : tokens;

    for (uint32_t k = tid; k < 512u; k += kThreads) s_lat[k] = (k < rank) ? mla_gld_f32(qh + 4ull * k) : 0.0f;
    const float qr = (rot != 0u && lane < rot) ? mla_gld_f32(rqh + 4ull * lane) : 0.0f;
    const MlaF16Srd sr_lat = mla_f16_srd(a.lat_latent);
    const MlaF16Srd sr_rot = mla_f16_srd(rot_key_va);
    __syncthreads();

    const uint32_t row_b = rank << 1, rot_b = rot << 1;
    const uint32_t vds = 128u;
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
            const uint32_t lrow = static_cast<uint32_t>(static_cast<uint64_t>(t) * row_b);
            const uint32_t rrow = rot ? static_cast<uint32_t>(static_cast<uint64_t>(t) * rot_b) : lrow;
            float sc = 0.0f;
#pragma unroll 1
            for (uint32_t w = 0; w < 4u; ++w) {
                const uint32_t cw0 = (w * 64u < rank) ? w : 0u;
                const uint32_t cw1 = (w * 64u + 256u < rank) ? (w + 4u) : 0u;
                sc = fmaf(s_lat[w * 64u + lane], mla_lat_word16(sr_lat, lrow + vo + vds * cw0, sh), sc);
                sc = fmaf(s_lat[w * 64u + 256u + lane], mla_lat_word16(sr_lat, lrow + vo + vds * cw1, sh), sc);
            }
            sc = fmaf(qr, mla_lat_word16(sr_rot, rrow + vor, sh), sc);
            const float total = wave_sum64(sc);
            if (lane == 0u) s_lv[t - c0] = total;
        }
        __syncthreads();
#pragma unroll 1
        for (uint32_t t = c0; t < c1; ++t) {
            const uint32_t lrow = static_cast<uint32_t>(static_cast<uint64_t>(t) * row_b);
            const float l0 = mla_lat_word16(sr_lat, lrow + o0, sh);
            const float l1 = mla_lat_word16(sr_lat, lrow + o1, sh);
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
        const uint64_t ws_va = a.lat_ws;
        const uint64_t slot = ws_va + static_cast<uint64_t>(wg) * kSlotBytes;
        mla_st_f32_glc_slc(slot + static_cast<uint64_t>(tid) * 4ull, acc0);
        mla_st_f32_glc_slc(slot + static_cast<uint64_t>(tid + 256u) * 4ull, acc1);
        if (tid == 0u) {
            mla_st_f32_glc_slc(slot + 512ull * 4ull, mx);
            mla_st_f32_glc_slc(slot + 513ull * 4ull, den);
        }
        asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
        __syncthreads();
        const uint64_t hbar = ws_va + 240ull * kSlotBytes + static_cast<uint64_t>(h) * 128ull;
        if (tid == 0u) {
            __threadfence();
            const uint32_t old_sense = mla_ld_glc_slc(hbar + 64ull);
            using LGPU32 = uint32_t __attribute__((address_space(1)))*;
            LGPU32 hb = reinterpret_cast<LGPU32>(hbar);
            const uint32_t arrived = __atomic_fetch_add(&hb[0], 1u, __ATOMIC_RELAXED) + 1u;
            if (arrived == wph0) {
                mla_st_glc_slc(hbar, 0u);
                asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
                __threadfence();
                mla_st_glc_slc(hbar + 64ull, old_sense ^ 1u);
            } else {
                const uint64_t t0s = static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime());
                for (uint32_t spin = 0u;; ++spin) {
                    if (mla_ld_glc_slc(hbar + 64ull) != old_sense) break;
                    if ((static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime()) - t0s) >= 200000000ull ||
                        vegajet::vmar::ar_spin_abort(nullptr, spin)) {
                        mla_set_status(a.status, 1u, tid);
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
            M = fmaxf(M, mla_gld_f32(hb_f + static_cast<uint64_t>(s) * 528ull * 4ull + 512ull * 4ull));
        float den_tot = 0.0f;
        out0 = 0.0f;
        out1 = 0.0f;
        for (uint32_t s = 0u; s < wph0; ++s) {
            const uint64_t off = static_cast<uint64_t>(s) * 528ull * 4ull;
            const float ms = mla_gld_f32(hb_f + off + 512ull * 4ull);
            if (ms == -INFINITY) continue;
            const float w = __expf(ms - M);
            den_tot = fmaf(mla_gld_f32(hb_f + off + 513ull * 4ull), w, den_tot);
            out0 = fmaf(mla_gld_f32(hb_f + off + static_cast<uint64_t>(tid) * 4ull), w, out0);
            out1 = fmaf(mla_gld_f32(hb_f + off + static_cast<uint64_t>(tid + 256u) * 4ull), w, out1);
        }
        const float inv = den_tot > 0.0f ? (1.0f / den_tot) : 0.0f;
        out0 *= inv;
        out1 *= inv;
    } else {
        const float inv_den = den > 0.0f ? (1.0f / den) : 0.0f;
        out0 = acc0 * inv_den;
        out1 = acc1 * inv_den;
    }
    if (tid < rank) s_lat[tid] = out0;
    if (tid + 256u < rank) s_lat[tid + 256u] = out1;
    __syncthreads();

    // FP16 value up-projection O = P x attn_v_b: MUBUF builtin loads, 8/4-block unroll (all loads issued before
    // the k = lane, lane+64, ... FMA chain) keeps the exact reduction order of the previous scalar loop.
    const uint32_t out_dim = a.lat_out_dim;
    const uint32_t row_bytes = rank << 1;
    const MlaF16Srd svb = mla_f16_srd(a.lat_vb);
    const uint32_t sub_wg = wph0 > 1u ? (wg % wph0) : 0u;
    const uint32_t d_stride = wph0 * 4u;
    for (uint32_t d = sub_wg * 4u + wave; d < out_dim; d += d_stride) {
        const uint32_t j = h * out_dim + d;
        const uint32_t roff = static_cast<uint32_t>(static_cast<uint64_t>(j) * row_bytes);
        float acc = 0.0f;
        uint32_t k = lane;
        for (; k + 448u < rank; k += 512u) {
            const uint32_t w0 = mla_buf_b16(svb, roff + (k << 1));
            const uint32_t w1 = mla_buf_b16(svb, roff + ((k + 64u) << 1));
            const uint32_t w2 = mla_buf_b16(svb, roff + ((k + 128u) << 1));
            const uint32_t w3 = mla_buf_b16(svb, roff + ((k + 192u) << 1));
            const uint32_t w4 = mla_buf_b16(svb, roff + ((k + 256u) << 1));
            const uint32_t w5 = mla_buf_b16(svb, roff + ((k + 320u) << 1));
            const uint32_t w6 = mla_buf_b16(svb, roff + ((k + 384u) << 1));
            const uint32_t w7 = mla_buf_b16(svb, roff + ((k + 448u) << 1));
            const float x0 = s_lat[k];
            const float x1 = s_lat[k + 64u];
            const float x2 = s_lat[k + 128u];
            const float x3 = s_lat[k + 192u];
            const float x4 = s_lat[k + 256u];
            const float x5 = s_lat[k + 320u];
            const float x6 = s_lat[k + 384u];
            const float x7 = s_lat[k + 448u];
            acc = fmaf(f16_to_f32(static_cast<uint16_t>(w0)), x0, acc);
            acc = fmaf(f16_to_f32(static_cast<uint16_t>(w1)), x1, acc);
            acc = fmaf(f16_to_f32(static_cast<uint16_t>(w2)), x2, acc);
            acc = fmaf(f16_to_f32(static_cast<uint16_t>(w3)), x3, acc);
            acc = fmaf(f16_to_f32(static_cast<uint16_t>(w4)), x4, acc);
            acc = fmaf(f16_to_f32(static_cast<uint16_t>(w5)), x5, acc);
            acc = fmaf(f16_to_f32(static_cast<uint16_t>(w6)), x6, acc);
            acc = fmaf(f16_to_f32(static_cast<uint16_t>(w7)), x7, acc);
        }
        for (; k + 192u < rank; k += 256u) {
            const uint32_t w0 = mla_buf_b16(svb, roff + (k << 1));
            const uint32_t w1 = mla_buf_b16(svb, roff + ((k + 64u) << 1));
            const uint32_t w2 = mla_buf_b16(svb, roff + ((k + 128u) << 1));
            const uint32_t w3 = mla_buf_b16(svb, roff + ((k + 192u) << 1));
            const float x0 = s_lat[k];
            const float x1 = s_lat[k + 64u];
            const float x2 = s_lat[k + 128u];
            const float x3 = s_lat[k + 192u];
            acc = fmaf(f16_to_f32(static_cast<uint16_t>(w0)), x0, acc);
            acc = fmaf(f16_to_f32(static_cast<uint16_t>(w1)), x1, acc);
            acc = fmaf(f16_to_f32(static_cast<uint16_t>(w2)), x2, acc);
            acc = fmaf(f16_to_f32(static_cast<uint16_t>(w3)), x3, acc);
        }
#pragma unroll 1
        for (; k < rank; k += 64u)
            acc = fmaf(f16_to_f32(static_cast<uint16_t>(mla_buf_b16(svb, roff + (k << 1)))), s_lat[k], acc);
        acc = wave_sum64(acc);
        if (lane == 0u) mla_gst_f32(a.lat_out + 4ull * j, acc);
    }
}
#endif  // !VJ_LING_MLA_HELPERS_ONLY

// ---------------------------------------------------------------------------------------------------------
// D: GatedNorm GateOnly|GateRowBroadcast (O * sigmoid(gt[h])) -> Q8_1 permuted SoA, then attn_output Q4 GEMV.
// Grid: mla_out_grid(rows) work-groups, 256 threads. Every WG stages the same head-wide vector into its own LDS
// (no cross-WG hand-off), then streams its disjoint row blocks.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kMlaMaxAttr = 4096u;
constexpr uint32_t kMlaMaxNbAttr = kMlaMaxAttr / 32u;

#if !defined(VJ_LING_MLA_HELPERS_ONLY)
extern "C" __global__ void __launch_bounds__(kThreads, 6)
vj_ling_mla_out_w4(const MlaW4Args a) {
    __shared__ uint32_t s_q[8u * kMlaMaxNbAttr];
    __shared__ float    s_sc[kMlaMaxNbAttr];
    __shared__ int32_t  s_xsum[kMlaMaxNbAttr];

    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t total = a.attn_out_cols, nb = total >> 5;
    const uint32_t vdim = a.v_head_dim;
    const uint32_t full4 = nb & ~3u;
    const bool vec_ok = (vdim & 3u) == 0u;
    if (vec_ok) {
        const MlaF16Srd so = mla_f16_srd(a.o_va);
        for (uint32_t b = hw * 4u; b < full4; b += 32u) {
            const uint32_t c = (b << 5) + (sub << 2);
            const MlaU4 ov = mla_buf_b128(so, (b << 7) + (sub << 4), false);
            const float g = mla_gld_f32(a.gt_va + 4ull * (c / vdim));
            const float sig = 1.0f / (1.0f + expf(-g));
            q8_chunk4_soa<kMlaMaxNbAttr>(__uint_as_float(ov.x) * sig, __uint_as_float(ov.y) * sig,
                                         __uint_as_float(ov.z) * sig, __uint_as_float(ov.w) * sig,
                                         1.0f, sub, b, s_q, s_sc, s_xsum);
        }
    }
    for (uint32_t b = (vec_ok ? (full4 + hw) : hw); b < nb; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = 0.0f;
        if (c < total) {
            const float g = mla_gld_f32(a.gt_va + 4ull * (c / vdim));
            v = mla_gld_f32(a.o_va + 4ull * c) * (1.0f / (1.0f + expf(-g)));
        }
        q8_block_soa<kMlaMaxNbAttr>(v, c, total, 1.0f, sub, b, s_q, s_sc, s_xsum);
    }
    __syncthreads();
    const uint32_t rows = a.attn_out_rows, cols = total, ns = cols >> 5;
    const vegajet::vmar::ArTileDesc& ad = *reinterpret_cast<const vegajet::vmar::ArTileDesc*>(
        reinterpret_cast<const uint8_t*>(&a) + offsetof(MlaW4Args, kv_norm_gamma));
    if (ad.n != 0u) {
        __shared__ uint32_t s_ok;
        const uint32_t t0 = wg * ad.tile_rows;
        if (t0 >= rows) return;
        const uint32_t t1 = (t0 + ad.tile_rows < rows) ? (t0 + ad.tile_rows) : rows;
        const bool dp = mla_direct_push_3(ad, t0, t1);
        const uint32_t wrow = cols >> 1;
        const MlaF16Srd sw = mla_f16_srd(a.attn_out_w), ssc = mla_f16_srd(a.attn_out_ws);
        for (uint32_t r = t0 + hw; r < t1; r += kRowsPerWg) {
            const uint32_t roff = mla_mul_u32(r, wrow);
            const float acc = mla_gemv_q4_row_soa<kMlaMaxNbAttr>(sw, ssc, roff, roff >> 3, s_q, s_sc, s_xsum, ns, sub);
            if (dp) {
                const float odd = __shfl_xor(acc, 32, 64);
                if (sub == 0u) {
                    mla_gst_f32(a.attn_out_y + 4ull * r, acc);
                    if ((hw & 1u) == 0u) mla_push_pair_3(ad, r, acc, odd);
                }
            } else if (sub == 0u) {
                mla_gst_f32(a.attn_out_y + 4ull * r, acc);
            }
        }
        if (!dp) {
            ar::handoff_drain();
            __syncthreads();
            ar::push_tile(ad, wg, tid, kThreads);
            __syncthreads();
        } else {
            ar::handoff_drain();
            __syncthreads();
        }
        if (tid == 0u) {
            ar::post_flags(ad, wg);
            s_ok = ar::wait_tile(ad, wg) ? 1u : 0u;
        }
        __syncthreads();
        if (!s_ok) {
            if (tid == 0u && a.status) atomicOr(reinterpret_cast<GPU32S>(a.status), 2u);
            return;
        }
        ar::reduce_tile(ad, wg, tid, kThreads);
        return;
    }
    for (uint32_t r0 = wg * kRowsPerWg; r0 < rows; r0 += nwg * kRowsPerWg) {
        const uint32_t r1 = (r0 + kRowsPerWg < rows) ? (r0 + kRowsPerWg) : rows;
        mla_gemv_q4_block<kMlaMaxNbAttr>(a.attn_out_w, a.attn_out_ws, s_q, s_sc, s_xsum, r0, r1, cols, ns, sub, hw, a.attn_out_y);
    }
}
#endif  // !VJ_LING_MLA_HELPERS_ONLY

}  // namespace straight
}  // namespace vjling
