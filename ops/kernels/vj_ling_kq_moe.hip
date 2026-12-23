// SPDX-License-Identifier: AGPL-3.0-only
// Fused routed-expert MoE for IN-PLACE GGUF K-quant experts (ggml Q4_K / Q5_K / Q6_K) on gfx906.
//
// Why this exists
// ---------------
// VegaJet has no expert-indexed native-format kernel for ggml type 12 (Q4_K) or 14 (Q6_K):
// ops/kernels/vj_vm_moe_iq.hip decodes only {16,18,20,22,23,42}, and core/quant_registry.cpp routes
// K-quant experts to VJ_Q8_DP4A (8.5 bpw). Ling-3.2-Air's expert stack is 4.9324 bpw, so VJ_Q8_DP4A costs
// 42.10 GiB/GPU and does not fit a 32 GiB MI50. These kernels read the disk blocks where they lie: no repack
// pass, no VRAM growth (23.70 GiB/GPU), weights bit-exact against ggml. Only the activation is quantized to
// int8 (W4A8), the same contract VJ_Q4_DOT8 / VJ_Q8_DP4A already accept.
//
// Arithmetic (identical to ggml dequantize_row_q4_K/_q5_K/_q6_K folded into a dot product):
//   Q4_K/Q5_K: y = d*sc - dmin*m       =>  x.y = xd*( d*sc*DOT(q,x) - dmin*m*SUM(x) )
//   Q6_K     : y = d*sc16*(q - 32)     =>  x.y = xd*d*( sc0*(DOT0-32*SUM0) + sc1*(DOT1-32*SUM1) )
// DOT uses v_dot4_i32_i8 over int8 activations, so both terms are exact for a given x quantization. SUM is
// shared between gate and up, halving the sdot count.
//
// Geometry (Ling-3.2-Air, TP=3)
//   gate/up: column-parallel. This rank owns 256 of the 768 d_ff rows, all 2560 cols.
//   down   : row-parallel over K. This rank owns 256 of the 768 d_ff cols (== exactly one K-quant
//            superblock, which is why native_k_unit == 256 lines up), all 2560 d_model rows.
//   2560 cols = 80 sub-blocks of 32 = 8 lanes x 10 sub-blocks, and 10*L is always even, so sub-blocks
//   (10L+2u, 10L+2u+1) share a single 32-byte read that serves both nibble halves. No remainder anywhere.
//
// Integration (ling32_full_integration.patch): bailingmoe3's clamp is llama.cpp's POST-SiLU form
//   min(silu(g), L) * clamp(u, -L, L)     (vm::SiluClampPost; NOT the DeepSeek silu(min(g, L)) form),
// `down` loops over every 256-element K superblock of its slice (K = 256 at TP=3, K = 768 for the unsplit
// rank-0 nextn block), and Q8_0 (blk.41) / Q4_0 (blk.42, nextn) instances cover the two non-K-quant MoE layers.
//
// Gate contract: 0 B private segment (no VGPR/SGPR spill), no MUBUF->LDS dword load, code < 24576 B, and
// the kernel-argument buffer byte count equals sizeof() of the structs below exactly.

#include <hip/hip_runtime.h>

#include "vj_ling_abi.hpp"
#if defined(VJ_LING_FFN_POST_KQ)
#include "vj_ling_straight_abi.hpp"
#include "vj_ling_straight_common.hiph"
#include "vj_ling_straight_ar.hiph"
#include "vj_ling_w4.hiph"
#endif
// VEGAJET_MOE_W4_DOT8=1 routed-expert VJ_Q4_DOT8 path: the base object and the W4 fused post object decode it. The
// non-W4 fused post object stays free of the extra code path (it is only loaded without VEGAJET_DENSE_W4=1).
#if !defined(VJ_LING_FFN_POST_KQ) || defined(VJ_LING_DENSE_W4)
#define VJ_LING_MOE_W4_SUPPORT 1
#include "vj_ling_w4.hiph"
#endif

namespace vjling {

// Wave64 DPP reductions: offsets below 32 use ds_swizzle bit-mask mode (no lane-address VGPR),
// offset 32 crosses the two 32-lane halves and uses a hardware shuffle.
template <uint32_t M>
__device__ __forceinline__ float kq_xor_f32(float v) {
    if constexpr (M < 32u) {
        return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), static_cast<int>((M << 10) | 0x1fu)));
    } else {
        return __shfl_xor(v, static_cast<int>(M), 64u);
    }
}

// Constant block-size byte offset as shifts/adds (empty asm tie keeps LLVM from folding the sum back
// into v_mul_lo_u32 inside the dequant loop; strict ISA gate: 0 MUL32 in inner dequant loops).
template <uint32_t BB>
__device__ __forceinline__ uint32_t blk_off(uint32_t blk) {
    uint32_t t = blk << 7;
    asm volatile("" : "+v"(t));
    if constexpr (BB == 144u) {
        return t + (blk << 4);
    } else if constexpr (BB == 176u) {
        return t + (blk << 5) + (blk << 4);
    } else {
        return t + (blk << 6) + (blk << 4) + (blk << 1);
    }
}

typedef uint32_t u32v4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float fp16_u16(uint32_t b) {
    _Float16 h;
    const uint16_t v = static_cast<uint16_t>(b);
    __builtin_memcpy(&h, &v, 2);
    return static_cast<float>(h);
}

// Ordinary cached AS1 global loads (default cache policy; streaming-bypass loads hurt on KQ).
__device__ __forceinline__ u32v4 ld_x4(const uint8_t* p) {
    return *reinterpret_cast<const u32v4*>(p);
}
__device__ __forceinline__ uint32_t ld_u16(const uint8_t* p) {
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p));
}

// 4-SGPR MUBUF SRD (untyped 32-bit offset, default cached policy: glc=0 slc=0 LDS=0).
__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_srd(uint64_t va) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va >> 32));
    const uint64_t u = (static_cast<uint64_t>(hi) << 32) | lo;
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF,
                                             0x00027000);
}
__device__ __forceinline__ uint4 buf_b128(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, voff, soff, 0));
}
__device__ __forceinline__ uint2 buf_b64(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(r, voff, soff, 0));
}
__device__ __forceinline__ uint32_t buf_b32(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, voff, soff, 0);
}
// Streaming (glc+slc=1) MUBUF loads for the dense W4 shared-down weight/scale planes (read once per token).
__device__ __forceinline__ uint4 buf_b128_nt(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, voff, soff, 3));
}
__device__ __forceinline__ uint32_t buf_b16_nt(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, voff, soff, 3);
}

// Scale/min for the even/odd sub-block pair j0=2*pair, j0+1 from the 16 B block header.
__device__ __forceinline__ void scale_pair_hdr(uint32_t pair, const u32v4& h,
                                               uint32_t& sa, uint32_t& ma,
                                               uint32_t& sb, uint32_t& mb) {
    const uint32_t sh  = (pair & 1u) * 16u;
    const uint32_t hi  = 0u - (pair >> 1);
    const uint32_t ay  = (h.y >> sh) & 0xFFFFu;
    const uint32_t az  = (h.z >> sh) & 0xFFFFu;
    const uint32_t aw  = (h.w >> sh) & 0xFFFFu;
    const uint32_t a   = (ay & ~hi) | (az & hi);
    const uint32_t b   = (az & ~hi) | (aw & hi);
    const uint32_t c   = ay & hi;
    const uint32_t scp = ((a & 0x3F3Fu) & ~hi) |
                         ((((b & 0x0F0Fu) | ((c & 0xC0C0u) >> 2))) & hi);
    const uint32_t mp  = ((b & 0x3F3Fu) & ~hi) |
                         ((((b & 0xF0F0u) >> 4) | ((a & 0xC0C0u) >> 2)) & hi);
    sa = scp & 0xFFu;
    sb = (scp >> 8) & 0xFFu;
    ma = mp & 0xFFu;
    mb = (mp >> 8) & 0xFFu;
}

constexpr uint32_t kGuUnroll = 1u;   // 1 is the ratified value: 2 costs 8-24 B of scratch, 5 costs 812 B
constexpr uint32_t kRowsGu = 8u;    // gate/up rows per workgroup (64 threads, 1 wave)
constexpr uint32_t kRowsDown = 32u; // down rows per workgroup (256 threads, 4 waves)
constexpr uint32_t kRowsGuQ8 = 32u; // fused gate/up/requant rows per workgroup (256 threads, 4 waves) == one Q8 group
static_assert(kRowsGuQ8 == 32u && kRowsGuQ8 / 8u == 4u, "gu_q8: one work-group is one 32-row scale group of 4 waves");

// ---- ABI: VjLingKqGuArgs / VjLingKqGuQ8Args / VjLingKqDownArgs / VjLingKqRequantArgs live in vj_ling_abi.hpp (host packer + device).

// ---- scalar helpers ----------------------------------------------------------------------------
__device__ __forceinline__ float fp16_at(const uint8_t* p) {
    const uint16_t b = uint16_t(p[0] | (uint16_t(p[1]) << 8));
    _Float16 h;
    __builtin_memcpy(&h, &b, 2);
    return static_cast<float>(h);
}

__device__ __forceinline__ int32_t sdot4(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}

// ggml get_scale_min_k4: 6-bit sub-block scale/min from the 12 packed bytes at blk+4.
__device__ __forceinline__ void scale_min_k4(uint32_t j, const uint8_t* q, uint32_t& sc, uint32_t& m) {
    if (j < 4u) {
        sc = uint32_t(q[j] & 63u);
        m  = uint32_t(q[j + 4u] & 63u);
    } else {
        sc = uint32_t(q[j + 4u] & 0x0Fu) | (uint32_t(q[j - 4u] >> 6) << 4);
        m  = uint32_t(q[j + 4u] >> 4)     | (uint32_t(q[j] >> 6) << 4);
    }
}

// 32 int8 activations as 8 named scalars. Every field is address-free so SROA keeps the whole
// structure in VGPR; taking &x of a uint4 local is what forces private scratch on gfx906.
struct X8 { uint32_t a0, a1, a2, a3, a4, a5, a6, a7; };

__device__ __forceinline__ X8 ld_x8(const int8_t* p) {
    const uint4 lo = *reinterpret_cast<const uint4*>(p);
    const uint4 hi = *reinterpret_cast<const uint4*>(p + 16);
    X8 r;
    r.a0 = lo.x; r.a1 = lo.y; r.a2 = lo.z; r.a3 = lo.w;
    r.a4 = hi.x; r.a5 = hi.y; r.a6 = hi.z; r.a7 = hi.w;
    return r;
}

__device__ __forceinline__ X8 ld_x8_buf(__amdgpu_buffer_rsrc_t r, uint32_t voff) {
    const uint4 lo = buf_b128(r, voff);
    const uint4 hi = buf_b128(r, voff + 16u);
    X8 x;
    x.a0 = lo.x; x.a1 = lo.y; x.a2 = lo.z; x.a3 = lo.w;
    x.a4 = hi.x; x.a5 = hi.y; x.a6 = hi.z; x.a7 = hi.w;
    return x;
}

// Sum of 8 int8 values per word; one v_dot4 with a constant 1 vector.
__device__ __forceinline__ int32_t sum32(const X8& x) {
    int32_t s = 0;
    s = sdot4(0x01010101u, x.a0, s); s = sdot4(0x01010101u, x.a1, s);
    s = sdot4(0x01010101u, x.a2, s); s = sdot4(0x01010101u, x.a3, s);
    s = sdot4(0x01010101u, x.a4, s); s = sdot4(0x01010101u, x.a5, s);
    s = sdot4(0x01010101u, x.a6, s); s = sdot4(0x01010101u, x.a7, s);
    return s;
}

// Q6_K needs a scale per 16 elements, so sum the two halves separately.
__device__ __forceinline__ uint2 sum_half16(const X8& x) {
    int32_t lo = 0, hi = 0;
    lo = sdot4(0x01010101u, x.a0, lo); lo = sdot4(0x01010101u, x.a1, lo);
    lo = sdot4(0x01010101u, x.a2, lo); lo = sdot4(0x01010101u, x.a3, lo);
    hi = sdot4(0x01010101u, x.a4, hi); hi = sdot4(0x01010101u, x.a5, hi);
    hi = sdot4(0x01010101u, x.a6, hi); hi = sdot4(0x01010101u, x.a7, hi);
    return make_uint2(static_cast<uint32_t>(lo), static_cast<uint32_t>(hi));
}

// 4 bytes at a 2-byte-aligned address (Q6_K blocks are 210 B, so odd blocks are only 2-mod-4 aligned).
__device__ __forceinline__ uint32_t u32_2al(const uint8_t* p) {
    const uint16_t a = uint16_t(p[0] | (uint16_t(p[1]) << 8));
    const uint16_t b = uint16_t(p[2] | (uint16_t(p[3]) << 8));
    return uint32_t(a) | (uint32_t(b) << 16);
}

// ---- Q4_K / Q5_K -------------------------------------------------------------------------------
// DOT of one 32-element group whose 32 packed bytes are (qlo,qhi); `sh` picks the nibble half.
__device__ __forceinline__ int32_t q4_dot(const uint4& qlo, const uint4& qhi, uint32_t sh, const X8& x) {
    int32_t d = 0;
    d = sdot4((qlo.x >> sh) & 0x0F0F0F0Fu, x.a0, d);
    d = sdot4((qlo.y >> sh) & 0x0F0F0F0Fu, x.a1, d);
    d = sdot4((qlo.z >> sh) & 0x0F0F0F0Fu, x.a2, d);
    d = sdot4((qlo.w >> sh) & 0x0F0F0F0Fu, x.a3, d);
    d = sdot4((qhi.x >> sh) & 0x0F0F0F0Fu, x.a4, d);
    d = sdot4((qhi.y >> sh) & 0x0F0F0F0Fu, x.a5, d);
    d = sdot4((qhi.z >> sh) & 0x0F0F0F0Fu, x.a6, d);
    d = sdot4((qhi.w >> sh) & 0x0F0F0F0Fu, x.a7, d);
    return d;
}

// Q5_K: the 5th bit lives in the qh plane at blk+16, bit `sub` of each byte.
__device__ __forceinline__ uint32_t q5_nib(uint32_t q, uint32_t h, uint32_t sh, uint32_t sub) {
    return ((q >> sh) & 0x0F0F0F0Fu) | (((h >> sub) & 0x01010101u) << 4);
}

__device__ __forceinline__ int32_t q5_dot(const uint4& qlo, const uint4& qhi, const uint4& hlo,
                                          const uint4& hhi, uint32_t sh, uint32_t sub, const X8& x) {
    int32_t d = 0;
    d = sdot4(q5_nib(qlo.x, hlo.x, sh, sub), x.a0, d);
    d = sdot4(q5_nib(qlo.y, hlo.y, sh, sub), x.a1, d);
    d = sdot4(q5_nib(qlo.z, hlo.z, sh, sub), x.a2, d);
    d = sdot4(q5_nib(qlo.w, hlo.w, sh, sub), x.a3, d);
    d = sdot4(q5_nib(qhi.x, hhi.x, sh, sub), x.a4, d);
    d = sdot4(q5_nib(qhi.y, hhi.y, sh, sub), x.a5, d);
    d = sdot4(q5_nib(qhi.z, hhi.z, sh, sub), x.a6, d);
    d = sdot4(q5_nib(qhi.w, hhi.w, sh, sub), x.a7, d);
    return d;
}

// ---- Q6_K --------------------------------------------------------------------------------------
// DOT of one 32-element Q6_K sub-block. Returns sc0*(DOT0-32*SUM0) + sc1*(DOT1-32*SUM1) pre-scaled by d*xd.
__device__ __forceinline__ uint32_t q6_nib(uint32_t ql, uint32_t qh, uint32_t nsh, uint32_t hsh) {
    return ((ql >> nsh) & 0x0F0F0F0Fu) | (((qh >> hsh) & 0x03030303u) << 4);
}

__device__ __forceinline__ float q6_group(const uint8_t* b, uint32_t sub, const X8& x, float xd) {
    const uint32_t h   = sub >> 2;
    const uint32_t kk  = sub & 3u;
    const uint32_t nsh = (kk >= 2u) ? 4u : 0u;
    const uint32_t hsh = 2u * kk;
    const uint8_t* ql  = b + 64u * h + (kk & 1u) * 32u;
    const uint8_t* qh  = b + 128u + 32u * h;
    const uint32_t v0 = q6_nib(u32_2al(ql),      u32_2al(qh),      nsh, hsh);
    const uint32_t v1 = q6_nib(u32_2al(ql + 4u), u32_2al(qh + 4u), nsh, hsh);
    const uint32_t v2 = q6_nib(u32_2al(ql + 8u), u32_2al(qh + 8u), nsh, hsh);
    const uint32_t v3 = q6_nib(u32_2al(ql + 12u), u32_2al(qh + 12u), nsh, hsh);
    const uint32_t v4 = q6_nib(u32_2al(ql + 16u), u32_2al(qh + 16u), nsh, hsh);
    const uint32_t v5 = q6_nib(u32_2al(ql + 20u), u32_2al(qh + 20u), nsh, hsh);
    const uint32_t v6 = q6_nib(u32_2al(ql + 24u), u32_2al(qh + 24u), nsh, hsh);
    const uint32_t v7 = q6_nib(u32_2al(ql + 28u), u32_2al(qh + 28u), nsh, hsh);
    int32_t d0 = 0, d1 = 0;
    d0 = sdot4(v0, x.a0, d0); d0 = sdot4(v1, x.a1, d0);
    d0 = sdot4(v2, x.a2, d0); d0 = sdot4(v3, x.a3, d0);
    d1 = sdot4(v4, x.a4, d1); d1 = sdot4(v5, x.a5, d1);
    d1 = sdot4(v6, x.a6, d1); d1 = sdot4(v7, x.a7, d1);
    const uint2 sm = sum_half16(x);
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192u + 8u * h + 2u * kk);
    const float  d   = fp16_at(b + 208u);
    return d * xd * (float(sc[0]) * float(d0 - 32 * static_cast<int32_t>(sm.x)) +
                    float(sc[1]) * float(d1 - 32 * static_cast<int32_t>(sm.y)));
}

// ---- Q8_0 / Q4_0 (34 B / 18 B blocks: fp16 d, then 32 int8 / 16 packed nibbles; only 2-byte aligned) ----------
__device__ __forceinline__ float q8_0_group(const uint8_t* b, const X8& x, float xd) {
    const uint8_t* q = b + 2u;
    int32_t d = 0;
    d = sdot4(u32_2al(q),       x.a0, d); d = sdot4(u32_2al(q + 4u),  x.a1, d);
    d = sdot4(u32_2al(q + 8u),  x.a2, d); d = sdot4(u32_2al(q + 12u), x.a3, d);
    d = sdot4(u32_2al(q + 16u), x.a4, d); d = sdot4(u32_2al(q + 20u), x.a5, d);
    d = sdot4(u32_2al(q + 24u), x.a6, d); d = sdot4(u32_2al(q + 28u), x.a7, d);
    return fp16_at(b) * xd * float(d);
}

// ggml block_q4_0: element j < 16 is the low nibble of qs[j], element j + 16 its high nibble; value (q - 8) * d.
__device__ __forceinline__ float q4_0_group(const uint8_t* b, const X8& x, float xd) {
    const uint8_t* q = b + 2u;
    const uint32_t w0 = u32_2al(q), w1 = u32_2al(q + 4u), w2 = u32_2al(q + 8u), w3 = u32_2al(q + 12u);
    int32_t d = 0;
    d = sdot4(w0 & 0x0F0F0F0Fu, x.a0, d); d = sdot4(w1 & 0x0F0F0F0Fu, x.a1, d);
    d = sdot4(w2 & 0x0F0F0F0Fu, x.a2, d); d = sdot4(w3 & 0x0F0F0F0Fu, x.a3, d);
    d = sdot4((w0 >> 4) & 0x0F0F0F0Fu, x.a4, d); d = sdot4((w1 >> 4) & 0x0F0F0F0Fu, x.a5, d);
    d = sdot4((w2 >> 4) & 0x0F0F0F0Fu, x.a6, d); d = sdot4((w3 >> 4) & 0x0F0F0F0Fu, x.a7, d);
    return fp16_at(b) * xd * float(d - 8 * sum32(x));
}

// ---- fused gate + up --------------------------------------------------------
// Lane L owns sub-blocks 10L..10L+9 of one row. `xe`/`xo` are the two 32-element activation groups of the
// sub-block pair (s0, s0+1); they are loaded once and reused by both projections.
template <uint32_t TY>
__device__ __forceinline__ void pair_accum(const uint8_t* rowp, uint32_t s0, const X8& xe, const X8& xo,
                                           const float* xd, float& acc) {
    if constexpr (TY == 8u) {
        acc += q8_0_group(rowp + s0 * 34u, xe, xd[s0]);
        acc += q8_0_group(rowp + (s0 + 1u) * 34u, xo, xd[s0 + 1u]);
    } else if constexpr (TY == 2u) {
        acc += q4_0_group(rowp + s0 * 18u, xe, xd[s0]);
        acc += q4_0_group(rowp + (s0 + 1u) * 18u, xo, xd[s0 + 1u]);
    } else if constexpr (TY == 14u) {
        const uint8_t* b = rowp + blk_off<210u>(s0 >> 3);
        const uint32_t sub = s0 & 7u;
        acc += q6_group(b, sub, xe, xd[s0]);
        acc += q6_group(b, sub + 1u, xo, xd[s0 + 1u]);
    } else {
        constexpr uint32_t BB   = (TY == 12u) ? 144u : 176u;
        constexpr uint32_t QOFF = (TY == 12u) ? 16u : 48u;
        const uint8_t* b  = rowp + ((TY == 12u) ? blk_off<144u>(s0 >> 3) : blk_off<176u>(s0 >> 3));
        const uint32_t j0 = s0 & 7u;
        const u32v4 hdr = ld_x4(b);
        uint32_t sa, ma, sb, mb;
        scale_pair_hdr(j0 >> 1, hdr, sa, ma, sb, mb);
        const float d = fp16_u16(hdr.x), dmin = fp16_u16(hdr.x >> 16);
        const uint4* q = reinterpret_cast<const uint4*>(b + QOFF + 32u * (j0 >> 1));
        const uint4 qlo = q[0], qhi = q[1];
        int32_t dlo, dhi;
        if constexpr (TY == 12u) {
            dlo = q4_dot(qlo, qhi, 0u, xe);
            dhi = q4_dot(qlo, qhi, 4u, xo);
        } else {
            const uint4 hlo = *reinterpret_cast<const uint4*>(b + 16u);
            const uint4 hhi = *reinterpret_cast<const uint4*>(b + 32u);
            dlo = q5_dot(qlo, qhi, hlo, hhi, 0u, j0, xe);
            dhi = q5_dot(qlo, qhi, hlo, hhi, 4u, j0 + 1u, xo);  // the high-nibble sub-block's qh bit is j0 + 1
        }
        acc += xd[s0]       * (d * float(sa) * float(dlo) - dmin * float(ma) * float(sum32(xe)));
        acc += xd[s0 + 1u]  * (d * float(sb) * float(dhi) - dmin * float(mb) * float(sum32(xo)));
    }
}

// MUBUF-loaded Q4_K/Q5_K pair: 16 B header + 32 B qs (2x dwordx4), activations already in registers.
template <uint32_t TY>
__device__ __forceinline__ void pair_accum_buf(__amdgpu_buffer_rsrc_t rw, uint32_t row_voff, uint32_t s0,
                                               const X8& xe, const X8& xo,
                                               __amdgpu_buffer_rsrc_t rxd, float& acc) {
    constexpr uint32_t BB   = (TY == 12u) ? 144u : 176u;
    constexpr uint32_t QOFF = (TY == 12u) ? 16u : 48u;
    const uint32_t blk = s0 >> 3;
    const uint32_t boff = (TY == 12u) ? blk_off<144u>(blk) : blk_off<176u>(blk);
    const uint32_t bv = row_voff + boff;
    const uint32_t j0 = s0 & 7u;
    const uint4 hdr = buf_b128(rw, bv);
    uint32_t sa, ma, sb, mb;
    {
        // scale_pair_hdr on the 16 B header (h.w = q[8..11], h.z = q[4..7], h.y = q[0..3])
        u32v4 hv;
        hv.x = hdr.x; hv.y = hdr.y; hv.z = hdr.z; hv.w = hdr.w;
        scale_pair_hdr(j0 >> 1, hv, sa, ma, sb, mb);
    }
    const float d = fp16_u16(hdr.x), dmin = fp16_u16(hdr.x >> 16);
    const uint32_t qv = bv + QOFF + 32u * (j0 >> 1);
    const uint4 qlo = buf_b128(rw, qv);
    const uint4 qhi = buf_b128(rw, qv + 16u);
    int32_t dlo, dhi;
    if constexpr (TY == 12u) {
        dlo = q4_dot(qlo, qhi, 0u, xe);
        dhi = q4_dot(qlo, qhi, 4u, xo);
    } else {
        const uint4 hlo = buf_b128(rw, bv + 16u);
        const uint4 hhi = buf_b128(rw, bv + 32u);
        dlo = q5_dot(qlo, qhi, hlo, hhi, 0u, j0, xe);
        dhi = q5_dot(qlo, qhi, hlo, hhi, 4u, j0 + 1u, xo);
    }
    const uint2 xdv = buf_b64(rxd, 4u * s0);
    const float x0 = __uint_as_float(xdv.x), x1 = __uint_as_float(xdv.y);
    acc += x0 * (d * float(sa) * float(dlo) - dmin * float(ma) * float(sum32(xe)));
    acc += x1 * (d * float(sb) * float(dhi) - dmin * float(mb) * float(sum32(xo)));
}

struct K4Hdr2 { uint32_t h0, sm; };

__device__ __forceinline__ K4Hdr2 q4k_hdr2(__amdgpu_buffer_rsrc_t rw, uint32_t voff, uint32_t pair) {
    const uint4 hv = buf_b128(rw, voff);
    const uint32_t sh = (pair & 1u) * 16u;
    const uint32_t hi = 0u - (pair >> 1);
    const uint32_t ay = (hv.y >> sh) & 0xFFFFu;
    const uint32_t az = (hv.z >> sh) & 0xFFFFu;
    const uint32_t aw = (hv.w >> sh) & 0xFFFFu;
    const uint32_t a  = (ay & ~hi) | (az & hi);
    const uint32_t b  = (az & ~hi) | (aw & hi);
    const uint32_t c  = ay & hi;
    const uint32_t scp = ((a & 0x3F3Fu) & ~hi) |
                         ((((b & 0x0F0Fu) | ((c & 0xC0C0u) >> 2))) & hi);
    const uint32_t mp  = ((b & 0x3F3Fu) & ~hi) |
                         ((((b & 0xF0F0u) >> 4) | ((a & 0xC0C0u) >> 2)) & hi);
    K4Hdr2 r; r.h0 = hv.x; r.sm = scp | (mp << 16);
    return r;
}

__device__ __forceinline__ int32_t q4_dot4_sh(uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3,
                                              const uint4& x, uint32_t sh, int32_t d) {
    d = sdot4((q0 >> sh) & 0x0F0F0F0Fu, x.x, d);
    d = sdot4((q1 >> sh) & 0x0F0F0F0Fu, x.y, d);
    d = sdot4((q2 >> sh) & 0x0F0F0F0Fu, x.z, d);
    d = sdot4((q3 >> sh) & 0x0F0F0F0Fu, x.w, d);
    return d;
}

__device__ __forceinline__ int32_t sum4w(const uint4& x, int32_t s) {
    s = sdot4(0x01010101u, x.x, s); s = sdot4(0x01010101u, x.y, s);
    s = sdot4(0x01010101u, x.z, s); s = sdot4(0x01010101u, x.w, s);
    return s;
}

// 16 B vector load at a (possibly only 2-byte-aligned) Q6_K address; LLVM lowers this to the same
// unaligned global_load_dwordx4 that the baseline u32_2al sequence compiles to on gfx906.
__device__ __forceinline__ uint4 ld_u4_ptr(const uint8_t* p) {
    return *reinterpret_cast<const uint4*>(p);
}

// Q6_K pair (s0, s0+1): both sub-blocks share one 32 B qh chunk and one 16 B-ish scale/d block
// header, so the pair loads 96 B of weights instead of 128 B while keeping both sub-blocks in flight.
__device__ __forceinline__ void q6_pair_accum(__amdgpu_buffer_rsrc_t rx, __amdgpu_buffer_rsrc_t rd,
                                              const uint8_t* rowp, uint32_t s0, float& acc) {
    const uint8_t* b = rowp + blk_off<210u>(s0 >> 3);
    const uint32_t sub = s0 & 7u;
    const uint32_t h = sub >> 2, kk = sub & 3u;
    const uint32_t nsh = (kk >= 2u) ? 4u : 0u;
    const uint32_t hsh0 = 2u * kk;
    const uint32_t hsh1 = hsh0 + 2u;
    const uint8_t* ql0 = b + 64u * h;
    const uint8_t* ql1 = ql0 + 32u;
    const uint8_t* qh  = b + 128u + 32u * h;
    const uint32_t sx = s0 * 32u;

    // first 16 elements: 4 loads in flight (shared qh half + ql0 + ql1 + x0);
    // x1 joins once sub-block 0 has consumed its registers.
    const uint4 qha = ld_u4_ptr(qh);
    const uint4 qla = ld_u4_ptr(ql0);
    const uint4 qlb = ld_u4_ptr(ql1);
    const uint4 xa = buf_b128(rx, sx);
    int32_t t00;
    {
        int32_t d = 0, sm = 0;
        const uint32_t v0 = q6_nib(qla.x, qha.x, nsh, hsh0);
        const uint32_t v1 = q6_nib(qla.y, qha.y, nsh, hsh0);
        const uint32_t v2 = q6_nib(qla.z, qha.z, nsh, hsh0);
        const uint32_t v3 = q6_nib(qla.w, qha.w, nsh, hsh0);
        d = sdot4(v0, xa.x, d); d = sdot4(v1, xa.y, d);
        d = sdot4(v2, xa.z, d); d = sdot4(v3, xa.w, d);
        sm = sdot4(0x01010101u, xa.x, sm); sm = sdot4(0x01010101u, xa.y, sm);
        sm = sdot4(0x01010101u, xa.z, sm); sm = sdot4(0x01010101u, xa.w, sm);
        t00 = d - 32 * sm;
    }
    asm volatile("" ::: "memory");
    const uint4 xb = buf_b128(rx, sx + 32u);
    int32_t t10;
    {
        int32_t d = 0, sm = 0;
        const uint32_t v0 = q6_nib(qlb.x, qha.x, nsh, hsh1);
        const uint32_t v1 = q6_nib(qlb.y, qha.y, nsh, hsh1);
        const uint32_t v2 = q6_nib(qlb.z, qha.z, nsh, hsh1);
        const uint32_t v3 = q6_nib(qlb.w, qha.w, nsh, hsh1);
        d = sdot4(v0, xb.x, d); d = sdot4(v1, xb.y, d);
        d = sdot4(v2, xb.z, d); d = sdot4(v3, xb.w, d);
        sm = sdot4(0x01010101u, xb.x, sm); sm = sdot4(0x01010101u, xb.y, sm);
        sm = sdot4(0x01010101u, xb.z, sm); sm = sdot4(0x01010101u, xb.w, sm);
        t10 = d - 32 * sm;
    }

    // second 16 elements, same 4-in-flight pattern
    const uint4 qhb = ld_u4_ptr(qh + 16u);
    const uint4 qlc = ld_u4_ptr(ql0 + 16u);
    const uint4 qld = ld_u4_ptr(ql1 + 16u);
    const uint4 xc = buf_b128(rx, sx + 16u);
    int32_t t01;
    {
        int32_t d = 0, sm = 0;
        const uint32_t v0 = q6_nib(qlc.x, qhb.x, nsh, hsh0);
        const uint32_t v1 = q6_nib(qlc.y, qhb.y, nsh, hsh0);
        const uint32_t v2 = q6_nib(qlc.z, qhb.z, nsh, hsh0);
        const uint32_t v3 = q6_nib(qlc.w, qhb.w, nsh, hsh0);
        d = sdot4(v0, xc.x, d); d = sdot4(v1, xc.y, d);
        d = sdot4(v2, xc.z, d); d = sdot4(v3, xc.w, d);
        sm = sdot4(0x01010101u, xc.x, sm); sm = sdot4(0x01010101u, xc.y, sm);
        sm = sdot4(0x01010101u, xc.z, sm); sm = sdot4(0x01010101u, xc.w, sm);
        t01 = d - 32 * sm;
    }
    asm volatile("" ::: "memory");
    const uint4 xd = buf_b128(rx, sx + 48u);
    int32_t t11;
    {
        int32_t d = 0, sm = 0;
        const uint32_t v0 = q6_nib(qld.x, qhb.x, nsh, hsh1);
        const uint32_t v1 = q6_nib(qld.y, qhb.y, nsh, hsh1);
        const uint32_t v2 = q6_nib(qld.z, qhb.z, nsh, hsh1);
        const uint32_t v3 = q6_nib(qld.w, qhb.w, nsh, hsh1);
        d = sdot4(v0, xd.x, d); d = sdot4(v1, xd.y, d);
        d = sdot4(v2, xd.z, d); d = sdot4(v3, xd.w, d);
        sm = sdot4(0x01010101u, xd.x, sm); sm = sdot4(0x01010101u, xd.y, sm);
        sm = sdot4(0x01010101u, xd.z, sm); sm = sdot4(0x01010101u, xd.w, sm);
        t11 = d - 32 * sm;
    }

    const uint32_t scw = u32_2al(b + 192u + 8u * h + 2u * kk);
    const float sd = fp16_u16(ld_u16(b + 208u));
    const uint2 xdv = buf_b64(rd, 4u * s0);
    const float xd0 = __uint_as_float(xdv.x), xd1 = __uint_as_float(xdv.y);
    const int32_t sc0 = static_cast<int8_t>(scw & 0xFFu);
    const int32_t sc1 = static_cast<int8_t>((scw >> 8) & 0xFFu);
    const int32_t sc2 = static_cast<int8_t>((scw >> 16) & 0xFFu);
    const int32_t sc3 = static_cast<int8_t>((scw >> 24) & 0xFFu);
    acc += sd * xd0 * (float(sc0) * float(t00) + float(sc1) * float(t01));
    acc += sd * xd1 * (float(sc2) * float(t10) + float(sc3) * float(t11));
}

// One row of gate+up+SwiGLU (+ SiluClampPost). Lane L of the row's 8-lane group sums sub-blocks 10L..10L+9; the
// DPP xor butterfly leaves the full sums in all 8 lanes (a+b == b+a, so the lanes agree bit for bit) and every lane
// returns the same activation. Shared verbatim by the unfused (fp32 `mid`) and fused (int8 `eq, es`) entry points,
// so both see the identical fp32 reduction tree. `A` is VjLingKqGuArgs or VjLingKqGuQ8Args (same field names).
// Q4_K/Q6_K rows: gate and up are accumulated in one 16-element-chunk loop so the activation loads and the
// integer byte-sums are shared; the two 16 B weight halves are loaded 4-in-flight per chunk (MUBUF cached loads),
// and the per-16-element accumulation order keeps every fp32 term bit-identical to the per-sub-block path.
template <uint32_t TY, typename A>
__device__ __forceinline__ void gu_accum(const A& k, const uint8_t* base, uint32_t e, uint32_t row,
                                         uint32_t row_bytes, uint64_t expert_stride, uint32_t row0,
                                         uint32_t lane,
                                         __amdgpu_buffer_rsrc_t rx, __amdgpu_buffer_rsrc_t rd, float& acc) {
    if constexpr (TY == 12u || TY == 13u) {
        const uint64_t wva = reinterpret_cast<uint64_t>(base) + uint64_t(e) * expert_stride +
                             uint64_t(row0) * row_bytes;
        const __amdgpu_buffer_rsrc_t rw = make_srd(wva);
        const uint32_t rowoff = __umul24(row, row_bytes);
#pragma unroll kGuUnroll
        for (uint32_t u = 0; u < 5u; ++u) {
            const uint32_t s0 = 10u * lane + 2u * u;
            const X8 xe = ld_x8_buf(rx, 32u * s0);
            const X8 xo = ld_x8_buf(rx, 32u * (s0 + 1u));
            pair_accum_buf<TY>(rw, rowoff, s0, xe, xo, rd, acc);
        }
    } else if constexpr (TY == 14u) {
        const uint8_t* rowp = base + uint64_t(e) * expert_stride + uint64_t(row0 + row) * row_bytes;
#pragma unroll kGuUnroll
        for (uint32_t u = 0; u < 5u; ++u) {
            const uint32_t s0 = 10u * lane + 2u * u;
            q6_pair_accum(rx, rd, rowp, s0, acc);
        }
    } else {
        const uint8_t* rowp = base + uint64_t(e) * expert_stride + uint64_t(row0 + row) * row_bytes;
#pragma unroll kGuUnroll
        for (uint32_t u = 0; u < 5u; ++u) {
            const uint32_t s0 = 10u * lane + 2u * u;
            const X8 xe = ld_x8(k.xq + 32u * s0);
            const X8 xo = ld_x8(k.xq + 32u * (s0 + 1u));
            pair_accum<TY>(rowp, s0, xe, xo, k.xd, acc);
        }
    }
}

// How gu_row reads its expert id. vj_ling_ffn_pre_gu.hip overrides it: there the same launch writes ids.
#if !defined(VJ_KQ_GU_EXPERT_ID)
#define VJ_KQ_GU_EXPERT_ID(ids, slot) (ids)[slot]
#endif
// Scheduling hook of the Q4_K + Q4_K loop: the odd sub-block's nibbles of q are unpacked after the even dots da, db.
// Empty here: at 6 waves/SIMD the scheduler does that by itself. vj_ling_ffn_pre_gu.hip runs at 4 waves/SIMD because of
// its LDS, where LLVM aims at 64 VGPRs and unpacks everything first.
#if !defined(VJ_KQ_GU_AFTER)
#define VJ_KQ_GU_AFTER(q, da, db) ((void)0)
#endif

#if defined(VJ_LING_MOE_W4_SUPPORT)
// Routed-expert VJ_Q4_DOT8 row math (VEGAJET_MOE_W4_DOT8=1): the same XOR-8 identity as the dense W4 twins,
// against the permuted Q8_1 SoA staging in MoeW4ActLds. One 8-lane row group; lane l owns blocks l, l+8, ...
// `tag` is gate_row0 / up_row0: kMoeW4Marker | total_experts. The weight image is plane0 (rows*cols/2 B per
// expert) followed by plane1 (rows*cols/32 FP16 scales per expert); plane1 per-expert stride is plane0 / 8.
template <uint32_t MAXNB>
__device__ __forceinline__ void gu_w4_side_acc(const uint8_t* __restrict__ base, uint32_t tag, uint32_t expert_stride,
                                               uint32_t row_bytes, uint32_t e, uint32_t row, uint32_t nb,
                                               uint32_t lane, const uint32_t* __restrict__ sq,
                                               const float* __restrict__ xs, const int32_t* __restrict__ sx8,
                                               float& acc) {
    const uint32_t total = tag & ~kMoeW4Marker;
    const uint32_t p0off = __umul24(e, expert_stride) + __umul24(row, row_bytes);
    const uint32_t p1off = __umul24(total, expert_stride) + __umul24(e, expert_stride >> 3) +
                           __umul24(row, row_bytes >> 3);
    const uint8_t* wr = base + p0off;
    const uint16_t* wdr = reinterpret_cast<const uint16_t*>(base + p1off);
    float a = acc;
#pragma unroll 1
    for (uint32_t b = lane; b < nb; b += 8u) {
        uint32_t w0, w1, w2, w3;
        straight::load16_stream(wr + (b << 4), w0, w1, w2, w3);
        const uint32_t e0 = sq[b],             o0 = sq[MAXNB + b];
        const uint32_t e1 = sq[2u * MAXNB + b], o1 = sq[3u * MAXNB + b];
        const uint32_t e2 = sq[4u * MAXNB + b], o2 = sq[5u * MAXNB + b];
        const uint32_t e3 = sq[6u * MAXNB + b], o3 = sq[7u * MAXNB + b];
        int32_t d = straight::w4_word_dot_pre(w0, e0, o0, 0);
        d = straight::w4_word_dot_pre(w1, e1, o1, d);
        d = straight::w4_word_dot_pre(w2, e2, o2, d);
        d = straight::w4_word_dot_pre(w3, e3, o3, d);
        d -= sx8[b];
        a = fmaf(static_cast<float>(d), straight::f16_to_f32(wdr[b]) * xs[b], a);
    }
    acc = a;
}

template <uint32_t MAXNB>
__device__ __forceinline__ void gu_w4_both_acc(const uint8_t* __restrict__ gbase, uint32_t gtag, uint32_t ges,
                                               uint32_t grb, const uint8_t* __restrict__ ubase, uint32_t utag,
                                               uint32_t ues, uint32_t urb, uint32_t e, uint32_t row, uint32_t nb,
                                               uint32_t lane, const uint32_t* __restrict__ sq,
                                               const float* __restrict__ xs, const int32_t* __restrict__ sx8,
                                               float& ag, float& au) {
    const uint32_t gtotal = gtag & ~kMoeW4Marker, utotal = utag & ~kMoeW4Marker;
    const uint32_t gp0 = __umul24(e, ges) + __umul24(row, grb);
    const uint32_t gp1 = __umul24(gtotal, ges) + __umul24(e, ges >> 3) + __umul24(row, grb >> 3);
    const uint32_t up0 = __umul24(e, ues) + __umul24(row, urb);
    const uint32_t up1 = __umul24(utotal, ues) + __umul24(e, ues >> 3) + __umul24(row, urb >> 3);
    const uint8_t* gwr = gbase + gp0;
    const uint8_t* uwr = ubase + up0;
    const uint16_t* gdr = reinterpret_cast<const uint16_t*>(gbase + gp1);
    const uint16_t* udr = reinterpret_cast<const uint16_t*>(ubase + up1);
    float a = ag, bacc = au;
#pragma unroll 1
    for (uint32_t b = lane; b < nb; b += 8u) {
        uint32_t gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
        straight::load16_stream(gwr + (b << 4), gw0, gw1, gw2, gw3);
        straight::load16_stream(uwr + (b << 4), uw0, uw1, uw2, uw3);
        const uint32_t e0 = sq[b],             o0 = sq[MAXNB + b];
        const uint32_t e1 = sq[2u * MAXNB + b], o1 = sq[3u * MAXNB + b];
        const uint32_t e2 = sq[4u * MAXNB + b], o2 = sq[5u * MAXNB + b];
        const uint32_t e3 = sq[6u * MAXNB + b], o3 = sq[7u * MAXNB + b];
        int32_t dg = straight::w4_word_dot_pre(gw0, e0, o0, 0);
        int32_t du = straight::w4_word_dot_pre(uw0, e0, o0, 0);
        dg = straight::w4_word_dot_pre(gw1, e1, o1, dg);
        du = straight::w4_word_dot_pre(uw1, e1, o1, du);
        dg = straight::w4_word_dot_pre(gw2, e2, o2, dg);
        du = straight::w4_word_dot_pre(uw2, e2, o2, du);
        dg = straight::w4_word_dot_pre(gw3, e3, o3, dg);
        du = straight::w4_word_dot_pre(uw3, e3, o3, du);
        const int32_t sx = sx8[b];
        dg -= sx;
        du -= sx;
        const float xsc = xs[b];
        a = fmaf(static_cast<float>(dg), straight::f16_to_f32(gdr[b]) * xsc, a);
        bacc = fmaf(static_cast<float>(du), straight::f16_to_f32(udr[b]) * xsc, bacc);
    }
    ag = a;
    au = bacc;
}
#endif

template <uint32_t GTY, uint32_t UTY, bool DOT8, typename A>
__device__ __forceinline__ float gu_row(const A& k, uint32_t slot, uint32_t row, uint32_t lane,
                                        const straight::MoeW4ActLds* lds = nullptr) {
    const int32_t  e = VJ_KQ_GU_EXPERT_ID(k.ids, slot);
    float ag = 0.0f, au = 0.0f;
#if defined(VJ_LING_MOE_W4_SUPPORT)
    bool w4_row = false;
    if constexpr (DOT8 && (GTY == 12u || UTY == 12u)) {
        const bool gd = (GTY == 12u) && ((k.gate_row0 & kMoeW4Marker) != 0u);
        const bool ud = (UTY == 12u) && ((k.up_row0 & kMoeW4Marker) != 0u);
        if (gd || ud) {
            w4_row = true;
            const uint32_t nb = k.k >> 5;
            if (gd && ud) {
                gu_w4_both_acc<straight::kMaxNbD>(
                    reinterpret_cast<const uint8_t*>(k.gate), k.gate_row0, static_cast<uint32_t>(k.gate_expert_stride),
                    k.gate_row_bytes, reinterpret_cast<const uint8_t*>(k.up), k.up_row0,
                    static_cast<uint32_t>(k.up_expert_stride), k.up_row_bytes, uint32_t(e), row, nb, lane, lds->sq,
                    lds->sc, lds->sx8, ag, au);
            } else {
                if (gd) {
                    gu_w4_side_acc<straight::kMaxNbD>(
                        reinterpret_cast<const uint8_t*>(k.gate), k.gate_row0,
                        static_cast<uint32_t>(k.gate_expert_stride), k.gate_row_bytes, uint32_t(e), row, nb, lane,
                        lds->sq, lds->sc, lds->sx8, ag);
                } else {
                    const __amdgpu_buffer_rsrc_t rx = make_srd(reinterpret_cast<uint64_t>(k.xq));
                    const __amdgpu_buffer_rsrc_t rd = make_srd(reinterpret_cast<uint64_t>(k.xd));
                    gu_accum<GTY>(k, reinterpret_cast<const uint8_t*>(k.gate), uint32_t(e), row, k.gate_row_bytes,
                                  k.gate_expert_stride, k.gate_row0, lane, rx, rd, ag);
                }
                if (ud) {
                    gu_w4_side_acc<straight::kMaxNbD>(
                        reinterpret_cast<const uint8_t*>(k.up), k.up_row0, static_cast<uint32_t>(k.up_expert_stride),
                        k.up_row_bytes, uint32_t(e), row, nb, lane, lds->sq, lds->sc, lds->sx8, au);
                } else {
                    const __amdgpu_buffer_rsrc_t rx = make_srd(reinterpret_cast<uint64_t>(k.xq));
                    const __amdgpu_buffer_rsrc_t rd = make_srd(reinterpret_cast<uint64_t>(k.xd));
                    gu_accum<UTY>(k, reinterpret_cast<const uint8_t*>(k.up), uint32_t(e), row, k.up_row_bytes,
                                  k.up_expert_stride, k.up_row0, lane, rx, rd, au);
                }
            }
        }
    }
    if (!w4_row) {
#endif
    if constexpr (GTY == 12u || GTY == 13u || GTY == 14u || UTY == 12u || UTY == 13u || UTY == 14u) {
        const __amdgpu_buffer_rsrc_t rx = make_srd(reinterpret_cast<uint64_t>(k.xq));
        const __amdgpu_buffer_rsrc_t rd = make_srd(reinterpret_cast<uint64_t>(k.xd));
        if constexpr (GTY == 12u && UTY == 12u) {
            const uint64_t gva = reinterpret_cast<uint64_t>(reinterpret_cast<const uint8_t*>(k.gate)) +
                                 uint64_t(uint32_t(e)) * k.gate_expert_stride +
                                 uint64_t(k.gate_row0) * k.gate_row_bytes;
            const uint64_t uva = reinterpret_cast<uint64_t>(reinterpret_cast<const uint8_t*>(k.up)) +
                                 uint64_t(uint32_t(e)) * k.up_expert_stride +
                                 uint64_t(k.up_row0) * k.up_row_bytes;
            const __amdgpu_buffer_rsrc_t rg = make_srd(gva);
            const __amdgpu_buffer_rsrc_t ru = make_srd(uva);
            const uint32_t g_rowoff = __umul24(row, k.gate_row_bytes);
            const uint32_t u_rowoff = __umul24(row, k.up_row_bytes);
#pragma unroll kGuUnroll
            for (uint32_t u = 0; u < 5u; ++u) {
                const uint32_t s0 = 10u * lane + 2u * u;
                const uint32_t boff = blk_off<144u>(s0 >> 3);
                const uint32_t pair = (s0 & 7u) >> 1;
                const uint32_t gbv = g_rowoff + boff;
                const uint32_t ubv = u_rowoff + boff;
                const K4Hdr2 gh = q4k_hdr2(rg, gbv, pair);
                const K4Hdr2 uh = q4k_hdr2(ru, ubv, pair);
                const uint32_t qoff = 16u + 32u * pair;
                uint4 gqlo = buf_b128(rg, gbv + qoff);
                uint4 uqlo = buf_b128(ru, ubv + qoff);
                const uint4 xef = buf_b128(rx, 32u * s0);
                const uint4 xof = buf_b128(rx, 32u * (s0 + 1u));
                int32_t gde = q4_dot4_sh(gqlo.x, gqlo.y, gqlo.z, gqlo.w, xef, 0u, 0);
                int32_t ude = q4_dot4_sh(uqlo.x, uqlo.y, uqlo.z, uqlo.w, xef, 0u, 0);
                int32_t sme = sum4w(xef, 0);
                VJ_KQ_GU_AFTER(gqlo, gde, sme);
                VJ_KQ_GU_AFTER(uqlo, ude, sme);
                int32_t gdo = q4_dot4_sh(gqlo.x, gqlo.y, gqlo.z, gqlo.w, xof, 4u, 0);
                int32_t udo = q4_dot4_sh(uqlo.x, uqlo.y, uqlo.z, uqlo.w, xof, 4u, 0);
                int32_t smo = sum4w(xof, 0);
                uint4 gqhi = buf_b128(rg, gbv + qoff + 16u);
                uint4 uqhi = buf_b128(ru, ubv + qoff + 16u);
                const uint4 xes = buf_b128(rx, 32u * s0 + 16u);
                const uint4 xos = buf_b128(rx, 32u * (s0 + 1u) + 16u);
                gde = q4_dot4_sh(gqhi.x, gqhi.y, gqhi.z, gqhi.w, xes, 0u, gde);
                ude = q4_dot4_sh(uqhi.x, uqhi.y, uqhi.z, uqhi.w, xes, 0u, ude);
                sme = sum4w(xes, sme);
                VJ_KQ_GU_AFTER(gqhi, gde, sme);
                VJ_KQ_GU_AFTER(uqhi, ude, sme);
                gdo = q4_dot4_sh(gqhi.x, gqhi.y, gqhi.z, gqhi.w, xos, 4u, gdo);
                udo = q4_dot4_sh(uqhi.x, uqhi.y, uqhi.z, uqhi.w, xos, 4u, udo);
                smo = sum4w(xos, smo);
                const uint2 xdv = buf_b64(rd, 4u * s0);
                const float x0 = __uint_as_float(xdv.x), x1 = __uint_as_float(xdv.y);
                const float gd = fp16_u16(gh.h0), gdm = fp16_u16(gh.h0 >> 16);
                const float ud = fp16_u16(uh.h0), udm = fp16_u16(uh.h0 >> 16);
                ag += x0 * (gd * float(gh.sm & 0xFFu) * float(gde) -
                            gdm * float((gh.sm >> 16) & 0xFFu) * float(sme));
                au += x0 * (ud * float(uh.sm & 0xFFu) * float(ude) -
                            udm * float((uh.sm >> 16) & 0xFFu) * float(sme));
                ag += x1 * (gd * float((gh.sm >> 8) & 0xFFu) * float(gdo) -
                            gdm * float((gh.sm >> 24) & 0xFFu) * float(smo));
                au += x1 * (ud * float((uh.sm >> 8) & 0xFFu) * float(udo) -
                            udm * float((uh.sm >> 24) & 0xFFu) * float(smo));
            }
        } else {
            gu_accum<GTY>(k, reinterpret_cast<const uint8_t*>(k.gate), uint32_t(e), row, k.gate_row_bytes,
                          k.gate_expert_stride, k.gate_row0, lane, rx, rd, ag);
            gu_accum<UTY>(k, reinterpret_cast<const uint8_t*>(k.up), uint32_t(e), row, k.up_row_bytes,
                          k.up_expert_stride, k.up_row0, lane, rx, rd, au);
        }
    } else {
        const uint8_t* gr = reinterpret_cast<const uint8_t*>(k.gate) + uint64_t(e) * k.gate_expert_stride +
                            uint64_t(k.gate_row0 + row) * k.gate_row_bytes;
        const uint8_t* ur = reinterpret_cast<const uint8_t*>(k.up) + uint64_t(e) * k.up_expert_stride +
                            uint64_t(k.up_row0 + row) * k.up_row_bytes;
#pragma unroll kGuUnroll
        for (uint32_t u = 0; u < 5u; ++u) {
            const uint32_t s0 = 10u * lane + 2u * u;
            const X8 xe = ld_x8(k.xq + 32u * s0);
            const X8 xo = ld_x8(k.xq + 32u * (s0 + 1u));
            pair_accum<GTY>(gr, s0, xe, xo, k.xd, ag);
        }
#pragma unroll kGuUnroll
        for (uint32_t u = 0; u < 5u; ++u) {
            const uint32_t s0 = 10u * lane + 2u * u;
            const X8 xe = ld_x8(k.xq + 32u * s0);
            const X8 xo = ld_x8(k.xq + 32u * (s0 + 1u));
            pair_accum<UTY>(ur, s0, xe, xo, k.xd, au);
        }
    }
#if defined(VJ_LING_MOE_W4_SUPPORT)
    }
#endif
    ag += kq_xor_f32<4>(ag); au += kq_xor_f32<4>(au);
    ag += kq_xor_f32<2>(ag); au += kq_xor_f32<2>(au);
    ag += kq_xor_f32<1>(ag); au += kq_xor_f32<1>(au);
    // llama.cpp bailingmoe3 (vm::SiluClampPost): min(silu(g), L) * clamp(u, -L, L); L <= 0 disables it.
    float sil = ag / (1.0f + __expf(-ag));
    if (k.clamp > 0.0f) {
        sil = fminf(sil, k.clamp);
        au = fmaxf(fminf(au, k.clamp), -k.clamp);
    }
    return sil * au;
}

template <uint32_t GTY, uint32_t UTY>
__device__ __forceinline__ void gu_body(const VjLingKqGuArgs& k) {
    const uint32_t lane = threadIdx.x & 7u;
    const uint32_t rg   = threadIdx.x >> 3;
    const uint32_t slot = blockIdx.y;
    const uint32_t row  = blockIdx.x * kRowsGu + rg;
    if (row >= k.rows || slot >= k.nslots) return;
    const float v = gu_row<GTY, UTY, false>(k, slot, row, lane);
    if (lane == 0u) k.mid[uint64_t(slot) * k.mid_stride + row] = v;
}

// ---- fused gate + up + SwiGLU + int8 requant (VJ_LING_KQ_FUSED, default on) -------------------------------------
// One work-group = 256 threads = 4 waves = 32 rows = exactly one 32-row int8 scale group of `eq, es`, so the group
// amax never leaves the work-group: 8-row wave max by Wave64 DPP/shuffle, then 4 floats through LDS. The row math is
// gu_row() above and the quantizer below is requant_body()'s expression for expression:
//   amax = max(0, |v_0|, ..., |v_31|)  (fmaxf ignores a NaN operand either way, and max is order-free, so the
//                                       shuffle/LDS tree returns the sequential loop's bits)
//   dd = amax / 127, id = dd != 0 ? 1 / dd : 0, q = (int8) roundf(v * id), es = (float)(_Float16) dd
// The fp32 `em` row never touches memory and the vj_ling_kq_requant launch disappears.
// `Ix` says which (scale group, expert slot) this work-group owns: the 2-D grid here, a slice of a 1-D grid in
// vj_ling_ffn_pre_gu.hip.
struct GuGridIx {
    __device__ __forceinline__ uint32_t group() const { return blockIdx.x; }
    __device__ __forceinline__ uint32_t slot() const { return blockIdx.y; }
};
template <uint32_t GTY, uint32_t UTY, class Ix = GuGridIx, bool DOT8 = true>
__device__ __forceinline__ void gu_q8_body(const VjLingKqGuQ8Args& k, const Ix ix = Ix{},
                                           straight::MoeW4ActLds* w4_lds = nullptr) {
    __shared__ float wave_amax[kRowsGuQ8 / 8u];
    const uint32_t t    = threadIdx.x;
    const uint32_t lane = t & 7u;
    const uint32_t rg   = t >> 3;
    const uint32_t g    = ix.group();  // scale group == work-group
    const uint32_t slot = ix.slot();
    if (slot >= k.nslots || (g + 1u) * kRowsGuQ8 > k.rows) return;  // uniform per work-group (barrier below)
    const uint32_t row = g * kRowsGuQ8 + rg;
#if defined(VJ_LING_MOE_W4_SUPPORT)
    if constexpr (DOT8 && (GTY == 12u || UTY == 12u)) {
        const bool gd = (GTY == 12u) && ((k.gate_row0 & kMoeW4Marker) != 0u);
        const bool ud = (UTY == 12u) && ((k.up_row0 & kMoeW4Marker) != 0u);
        if (gd || ud) {
            straight::stage_q8_linear_soa<straight::kMaxNbD>(k.xq, k.xd, k.k >> 5, w4_lds->sq, w4_lds->sc,
                                                             w4_lds->sx8, t, 256u);
            __syncthreads();
        }
    }
#endif
    const float v = gu_row<GTY, UTY, DOT8>(k, slot, row, lane, w4_lds);
    float m = fabsf(v);
    m = fmaxf(m, kq_xor_f32<8>(m));
    m = fmaxf(m, kq_xor_f32<16>(m));
    m = fmaxf(m, kq_xor_f32<32>(m));
    if ((t & 63u) == 0u) wave_amax[t >> 6] = m;
    __syncthreads();
    const float amax = fmaxf(0.0f, fmaxf(fmaxf(wave_amax[0], wave_amax[1]), fmaxf(wave_amax[2], wave_amax[3])));
    const float dd = amax / 127.0f;
    const float id = dd != 0.0f ? 1.0f / dd : 0.0f;
    if (lane == 0u) k.out_q8[uint64_t(slot) * k.q8_stride + row] = static_cast<int8_t>(roundf(v * id));
    if (t == 0u) {
        const _Float16 dh = static_cast<_Float16>(dd);
        k.out_d[uint64_t(slot) * k.d_stride + g] = static_cast<float>(dh);
    }
}

// ---- down ------------------------------------------------------------------
// 8-lane sub-wave row packing (8 rows per Wave64): lanes of each 8-lane group share one
// row.  Q4_K/Q5_K use a half-superblock pairing (each lane loads one unique 16 B weight
// chunk, then XOR-1 combines the two halves of its 32-element subblock pair).  All weight,
// header and activation loads use ordinary cached AS1 loads (default cache policy).
// (u32v4 / fp16_u16 / ld_x4 / ld_u16 / scale_pair_hdr live with the row helpers above)

__device__ __forceinline__ int32_t sum16(const u32v4& x) {
    int32_t s = 0;
    s = sdot4(0x01010101u, x.x, s);
    s = sdot4(0x01010101u, x.y, s);
    s = sdot4(0x01010101u, x.z, s);
    s = sdot4(0x01010101u, x.w, s);
    return s;
}

__device__ __forceinline__ int32_t q4_dot16(const u32v4& q, uint32_t sh, const u32v4& x) {
    int32_t d = 0;
    d = sdot4((q.x >> sh) & 0x0F0F0F0Fu, x.x, d);
    d = sdot4((q.y >> sh) & 0x0F0F0F0Fu, x.y, d);
    d = sdot4((q.z >> sh) & 0x0F0F0F0Fu, x.z, d);
    d = sdot4((q.w >> sh) & 0x0F0F0F0Fu, x.w, d);
    return d;
}

__device__ __forceinline__ int32_t q5_dot16(const u32v4& q, const u32v4& h, uint32_t sh, uint32_t sub,
                                            const u32v4& x) {
    int32_t d = 0;
    d = sdot4(q5_nib(q.x, h.x, sh, sub), x.x, d);
    d = sdot4(q5_nib(q.y, h.y, sh, sub), x.y, d);
    d = sdot4(q5_nib(q.z, h.z, sh, sub), x.z, d);
    d = sdot4(q5_nib(q.w, h.w, sh, sub), x.w, d);
    return d;
}


// One 256-value superblock: lane=(pair<<1)|half; each lane owns the `half` 16-element half of
// sub-blocks (2*pair, 2*pair+1), loading one unique 16 B qs chunk (plus qh half for Q5_K).
template <uint32_t TY>
__device__ __forceinline__ float down_kq_half(const uint8_t* b, uint32_t lane,
                                              const int8_t* xq, const float* xd) {
    constexpr uint32_t QOFF = (TY == 12u) ? 16u : 48u;
    const uint32_t pair = lane >> 1;
    const uint32_t half = lane & 1u;
    const uint32_t j0   = 2u * pair;
    const u32v4 hdr = ld_x4(b);
    const uint8_t* qp = b + QOFF + 32u * pair + 16u * half;
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(xq) + 32u * j0 + 16u * half;
    if constexpr (TY == 12u) {
        // Q4_K: overlap the 16 B header and the 16 B weight chunk before the first sdot
        // (2+ in-flight MLP).  The empty asm is a register-scheduling tie: the header feeds
        // the q.x read/write operand and the sdot consumes q.x, so neither load can sink
        // past the first dot; it emits no instruction.
        u32v4 q = ld_x4(qp);
        const u32v4 xl = ld_x4(xp);
        uint32_t qx = q.x;
        asm volatile("" : "+v"(qx) : "v"(hdr.x));
        q.x = qx;
        uint32_t sa, ma, sb, mb;
        scale_pair_hdr(pair, hdr, sa, ma, sb, mb);
        const float d    = fp16_u16(hdr.x);
        const float dmin = fp16_u16(hdr.x >> 16);
        const float ksa = d * float(sa);
        const float kma = dmin * float(ma);
        const float ksb = d * float(sb);
        const float kmb = dmin * float(mb);
        const int32_t dl = q4_dot16(q, 0u, xl);
        // Keep the second 16-element half sequential so only one activation half is live.
        asm volatile("" ::: "memory");
        const u32v4 xh = ld_x4(xp + 32u);
        const int32_t sl = sum16(xl);
        const int32_t dh = q4_dot16(q, 4u, xh);
        const int32_t sh = sum16(xh);
        const float* xdp = xd + j0;
        return xdp[0] * (ksa * float(dl) - kma * float(sl)) +
               xdp[1] * (ksb * float(dh) - kmb * float(sh));
    } else {
        // Q5_K: the two 16 B weight loads (qs chunk + qh half) are already in flight before
        // the first sdot; keeping the 16 B scale header load after the dots holds the
        // kernel at 34 VGPR (strictly <= 36) with zero scratch.
        const u32v4 q = ld_x4(qp);
        const u32v4 xl = ld_x4(xp);
        const u32v4 xh = ld_x4(xp + 32u);
        uint32_t sa, ma, sb, mb;
        scale_pair_hdr(pair, hdr, sa, ma, sb, mb);
        const float d    = fp16_u16(hdr.x);
        const float dmin = fp16_u16(hdr.x >> 16);
        const u32v4 h = ld_x4(b + 16u + 16u * half);
        const int32_t dl = q5_dot16(q, h, 0u, j0, xl);
        const int32_t dh = q5_dot16(q, h, 4u, j0 + 1u, xh);
        const int32_t sl = sum16(xl);
        const int32_t sh = sum16(xh);
        const float* xdp = xd + j0;
        return xdp[0] * (d * float(sa) * float(dl) - dmin * float(ma) * float(sl)) +
               xdp[1] * (d * float(sb) * float(dh) - dmin * float(mb) * float(sh));
    }
}

// Q6_K / Q8_0 / Q4_0 down row (8 lanes = 8 blocks of 32 values), cached AS1 loads.
template <uint32_t TY>
__device__ __forceinline__ float down_row_other(const uint8_t* rowp, uint32_t s,
                                                const int8_t* xq, const float* xd) {
    if constexpr (TY == 8u) {
        const X8 x = ld_x8(xq + 32u * s);
        const uint8_t* b = rowp + s * 34u;
        u32v4 q0 = ld_x4(b + 2u);
        const u32v4 q1 = ld_x4(b + 18u);
        const uint32_t ds = ld_u16(b);
        uint32_t q0x = q0.x;
        asm volatile("" : "+v"(q0x) : "v"(q1.x), "v"(ds));
        q0.x = q0x;
        int32_t d = 0;
        d = sdot4(q0.x, x.a0, d); d = sdot4(q0.y, x.a1, d);
        d = sdot4(q0.z, x.a2, d); d = sdot4(q0.w, x.a3, d);
        d = sdot4(q1.x, x.a4, d); d = sdot4(q1.y, x.a5, d);
        d = sdot4(q1.z, x.a6, d); d = sdot4(q1.w, x.a7, d);
        return fp16_u16(ds) * xd[s] * float(d);
    } else if constexpr (TY == 2u) {
        const X8 x = ld_x8(xq + 32u * s);
        const uint8_t* b = rowp + s * 18u;
        u32v4 w = ld_x4(b + 2u);
        const uint32_t ds = ld_u16(b);
        uint32_t wx = w.x;
        asm volatile("" : "+v"(wx) : "v"(ds));
        w.x = wx;
        int32_t d = 0;
        d = sdot4(w.x & 0x0F0F0F0Fu, x.a0, d); d = sdot4(w.y & 0x0F0F0F0Fu, x.a1, d);
        d = sdot4(w.z & 0x0F0F0F0Fu, x.a2, d); d = sdot4(w.w & 0x0F0F0F0Fu, x.a3, d);
        d = sdot4((w.x >> 4) & 0x0F0F0F0Fu, x.a4, d); d = sdot4((w.y >> 4) & 0x0F0F0F0Fu, x.a5, d);
        d = sdot4((w.z >> 4) & 0x0F0F0F0Fu, x.a6, d); d = sdot4((w.w >> 4) & 0x0F0F0F0Fu, x.a7, d);
        return fp16_u16(ds) * xd[s] * float(d - 8 * sum32(x));
    } else {
        const uint32_t sub = s & 7u;
        const uint8_t* b = rowp + (s >> 3) * 210u;
        const uint32_t hh   = sub >> 2;
        const uint32_t kk   = sub & 3u;
        const uint32_t nsh  = (kk >= 2u) ? 4u : 0u;
        const uint32_t hsh  = 2u * kk;
        const uint32_t sc_off = 192u + 8u * hh + 2u * kk;
        const uint8_t* ql   = b + 64u * hh + (kk & 1u) * 32u;
        const uint8_t* qhp  = b + 128u + 32u * hh;
        const uint8_t* xp   = reinterpret_cast<const uint8_t*>(xq) + 32u * s;

        const u32v4 l0 = ld_x4(ql);
        const u32v4 h0 = ld_x4(qhp);
        const uint32_t scw = ld_u16(b + sc_off);
        const uint32_t dsw = ld_u16(b + 208u);
        const uint32_t v0 = q6_nib(l0.x, h0.x, nsh, hsh);
        const uint32_t v1 = q6_nib(l0.y, h0.y, nsh, hsh);
        const uint32_t v2 = q6_nib(l0.z, h0.z, nsh, hsh);
        const uint32_t v3 = q6_nib(l0.w, h0.w, nsh, hsh);
        const u32v4 xl = ld_x4(xp);
        int32_t d0 = 0;
        d0 = sdot4(v0, xl.x, d0); d0 = sdot4(v1, xl.y, d0);
        d0 = sdot4(v2, xl.z, d0); d0 = sdot4(v3, xl.w, d0);
        const int32_t t0 = d0 - 32 * sum16(xl);
        // Keep the second 16-element half's three 16 B loads after the first half is consumed: without this
        // dependency LLVM hoists all six loads (24 VGPR) above the dots and the Q6_K variant spills at 48 VGPR.
        // The empty asm emits no instruction; it only orders the address register after t0.
        uint32_t off2 = 16u;
        asm volatile("" : "+v"(off2) : "v"(static_cast<uint32_t>(t0)));

        const u32v4 l1 = ld_x4(ql + off2);
        const u32v4 h1 = ld_x4(qhp + off2);
        const uint32_t v4 = q6_nib(l1.x, h1.x, nsh, hsh);
        const uint32_t v5 = q6_nib(l1.y, h1.y, nsh, hsh);
        const uint32_t v6 = q6_nib(l1.z, h1.z, nsh, hsh);
        const uint32_t v7 = q6_nib(l1.w, h1.w, nsh, hsh);
        const u32v4 xh = ld_x4(xp + off2);
        int32_t d1 = 0;
        d1 = sdot4(v4, xh.x, d1); d1 = sdot4(v5, xh.y, d1);
        d1 = sdot4(v6, xh.z, d1); d1 = sdot4(v7, xh.w, d1);
        const int32_t t1 = d1 - 32 * sum16(xh);

        const float sc0 = float(static_cast<int8_t>(scw & 0xFFu));
        const float sc1 = float(static_cast<int8_t>((scw >> 8) & 0xFFu));
        const float dd  = fp16_u16(dsw);
        return dd * xd[s] * (sc0 * float(t0) + sc1 * float(t1));
    }
}

#if defined(VJ_LING_MOE_W4_SUPPORT)
// Routed-expert VJ_Q4_DOT8 down row (VEGAJET_MOE_W4_DOT8=1): weight plane0 row (K/2 bytes) + FP16 scale
// row (K/16 bytes), XOR-8 dot against the permuted Q8_1 SoA staging of this expert slot. Eight lanes cover
// blocks l, l+8, ...; the reduction order is the same 1, 2, 4 DPP butterfly as down_row_e.
template <uint32_t MAXNB>
__device__ __forceinline__ float down_w4_row_e(const VjLingKqDownArgs& k, const uint8_t* __restrict__ wbase,
                                               const uint8_t* __restrict__ sbase, uint32_t row, uint32_t lane,
                                               const uint32_t* __restrict__ sq, const float* __restrict__ xs,
                                               const int32_t* __restrict__ sx8) {
    const uint32_t nb = k.k >> 5;
    const uint8_t* wr = wbase + __umul24(row, k.row_bytes_full);
    const uint16_t* wdr = reinterpret_cast<const uint16_t*>(sbase + __umul24(row, k.row_bytes_full >> 3));
    float a = 0.0f;
#pragma unroll 1
    for (uint32_t b = lane; b < nb; b += 8u) {
        uint32_t w0, w1, w2, w3;
        straight::load16_stream(wr + (b << 4), w0, w1, w2, w3);
        const uint32_t e0 = sq[b],             o0 = sq[MAXNB + b];
        const uint32_t e1 = sq[2u * MAXNB + b], o1 = sq[3u * MAXNB + b];
        const uint32_t e2 = sq[4u * MAXNB + b], o2 = sq[5u * MAXNB + b];
        const uint32_t e3 = sq[6u * MAXNB + b], o3 = sq[7u * MAXNB + b];
        int32_t d = straight::w4_word_dot_pre(w0, e0, o0, 0);
        d = straight::w4_word_dot_pre(w1, e1, o1, d);
        d = straight::w4_word_dot_pre(w2, e2, o2, d);
        d = straight::w4_word_dot_pre(w3, e3, o3, d);
        d -= sx8[b];
        a = fmaf(static_cast<float>(d), straight::f16_to_f32(wdr[b]) * xs[b], a);
    }
    a += kq_xor_f32<1>(a);
    a += kq_xor_f32<2>(a);
    a += kq_xor_f32<4>(a);
    return a;
}
#endif

// One routed down row of expert slot `slot`: every lane of the 8-lane group returns the full sum. Shared verbatim by
// vj_ling_kq_down_* and the fused vj_ling_ffn_post_kq_*, so both run the same FP32 reduction tree.
// `wbase` is the expert's row-0 pointer (w + expert index * expert_stride + k_off_bytes), 32-bit lane offsets keep
// the address arithmetic free of v_mul_lo_u32 (computed once per slot, not per row block); the 24-bit products are
// exact for the Ling-3.2-Air expert images (d_model <= 2560, row_bytes <= 630, experts * stride < 2^32).
template <uint32_t TY>
__device__ __forceinline__ float down_row_e(const VjLingKqDownArgs& k, const uint8_t* wbase, uint32_t slot,
                                            uint32_t row, uint32_t lane) {
    const uint8_t* wr = wbase + __umul24(row, k.row_bytes_full);
    const int8_t* xq = k.mid_q8 + __umul24(slot, k.mid_stride);
    const float*  xd = k.mid_d + __umul24(slot, k.mid_d_stride);
    float a = 0.0f;
    if constexpr (TY == 12u || TY == 13u) {
        constexpr uint32_t BB = (TY == 12u) ? 144u : 176u;
        const uint32_t nb = k.k >> 8;
        uint32_t g = 0;
        do {
            a += down_kq_half<TY>(wr + g * BB, lane, xq + (g << 8), xd + (g << 3));
            ++g;
        } while (g < nb);
    } else {
        const uint32_t ng = k.k >> 5;
#pragma unroll 1
        for (uint32_t s = lane; s < ng; s += 8u) a += down_row_other<TY>(wr, s, xq, xd);
    }
    // Wave64 DPP (ds_swizzle SWAP 1/2/4) replaces the address-VGPR-heavy ds_bpermute __shfl_xor; the pairing and
    // order of the three steps (1, then 2, then 4) are identical inside every 8-lane group, so the FP32 tree is
    // bit for bit the same.
    a += kq_xor_f32<1>(a);
    a += kq_xor_f32<2>(a);
    a += kq_xor_f32<4>(a);
    return a;
}

template <uint32_t TY>
__device__ __forceinline__ float down_row(const VjLingKqDownArgs& k, uint32_t slot, uint32_t row, uint32_t lane) {
    const int32_t e = k.ids[slot];
    const uint32_t eoff = __umul24(static_cast<uint32_t>(e), static_cast<uint32_t>(k.expert_stride));
    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(k.w) + eoff + k.k_off_bytes;
    return down_row_e<TY>(k, wbase, slot, row, lane);
}

template <uint32_t TY>
__device__ __forceinline__ void down_body(const VjLingKqDownArgs& k) {
    const uint32_t lane = threadIdx.x & 7u;
    const uint32_t rg   = threadIdx.x >> 3;
    const uint32_t slot = blockIdx.y;
    const uint32_t row  = blockIdx.x * kRowsDown + rg;
#if defined(VJ_LING_MOE_W4_SUPPORT)
    if constexpr (TY == 12u) {
        if (k.pad0 & kMoeW4Marker) {
            __shared__ straight::MoeW4ActLds w4_lds;
            if (slot >= k.nslots) return;  // uniform per work-group
            const uint32_t nb = k.k >> 5;
            straight::stage_q8_linear_soa<straight::kMaxNbFfn>(
                k.mid_q8 + uint64_t(slot) * k.mid_stride, k.mid_d + uint64_t(slot) * k.mid_d_stride, nb,
                w4_lds.sq, w4_lds.sc, w4_lds.sx8, threadIdx.x, 256u);
            __syncthreads();
            if (row >= k.d_model) return;
            const int32_t e = k.ids[slot];
            const uint32_t total = k.pad0 & ~kMoeW4Marker;
            const uint32_t ew = static_cast<uint32_t>(k.expert_stride);
            const uint8_t* wbase = reinterpret_cast<const uint8_t*>(k.w) + __umul24(uint32_t(e), ew) + k.k_off_bytes;
            const uint8_t* sbase = reinterpret_cast<const uint8_t*>(k.w) + __umul24(total, ew) +
                                   __umul24(uint32_t(e), ew >> 3);
            const float a = down_w4_row_e<straight::kMaxNbFfn>(k, wbase, sbase, row, lane,
                                                               w4_lds.sq, w4_lds.sc, w4_lds.sx8);
            if (lane == 0u) k.out[uint64_t(slot) * k.d_model + row] = a;
            return;
        }
    }
#endif
    if (row >= k.d_model || slot >= k.nslots) return;
    const float a = down_row<TY>(k, slot, row, lane);
    if (lane == 0u) k.out[uint64_t(slot) * k.d_model + row] = a;
}

// ---- mid requant: fp32 swiglu -> int8 with one scale per 32 d_ff rows ----------------
__device__ __forceinline__ void requant_body(const VjLingKqRequantArgs& k) {
    const uint32_t slot = blockIdx.y;
    const uint32_t g    = threadIdx.x;
    if (slot >= k.nslots || g >= (k.rows / k.group)) return;
    const float* p = k.mid + uint64_t(slot) * k.stride + uint64_t(g) * k.group;
    float amax = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 32u; ++i) amax = fmaxf(amax, fabsf(p[i]));
    const float dd = amax / 127.0f;
    const float id = dd != 0.0f ? 1.0f / dd : 0.0f;
    int8_t* q = k.out_q8 + uint64_t(slot) * k.stride + uint64_t(g) * k.group;
#pragma unroll
    for (uint32_t i = 0; i < 32u; ++i) q[i] = static_cast<int8_t>(roundf(p[i] * id));
    const _Float16 dh = static_cast<_Float16>(dd);
    k.out_d[uint64_t(slot) * (k.stride / k.group) + g] = static_cast<float>(dh);
}

}  // namespace vjling

// ---- entry points ------------------------------------------------------------------------------
#if defined(VJ_LING_HELPERS_ONLY)     // vj_ling_verify_m.hip: the block decoders above, no entry point
#elif !defined(VJ_LING_FFN_POST_KQ)   // vj_ling_kq_moe.hsaco; the other build is vj_ling_ffn_post_kq.hsaco (end of file)
// A Q6_K up projection (210 B blocks, read as 16-bit halves) needs more than 48 VGPRs under TheRock 7.12 (ROCm 6.4.1
// fits it, 7.12 spills 3 VGPRs = 16 B of scratch at a 5-wave bound): the two Q6_K-up variants run at 4 waves/SIMD
// (gate class `tiled`, <= 64 VGPR, 0 B scratch) instead of waiving a spill.
// One symbol per disk-type pair actually present in Ling-3.2-Air: gate is Q4_K on 39 of 41 MoE layers,
// up is Q4_K on 30 and Q6_K on 9. (12,13)/(13,13)/(14,12)/(14,14) follow from the same template.
extern "C" __global__ void __launch_bounds__(64, 6)
vj_ling_kq_gu_1212(vjling::VjLingKqGuArgs k) { vjling::gu_body<12u, 12u>(k); }

extern "C" __global__ void __launch_bounds__(64, 6)
vj_ling_kq_gu_1214(vjling::VjLingKqGuArgs k) { vjling::gu_body<12u, 14u>(k); }

extern "C" __global__ void __launch_bounds__(64, 6)
vj_ling_kq_gu_1412(vjling::VjLingKqGuArgs k) { vjling::gu_body<14u, 12u>(k); }

extern "C" __global__ void __launch_bounds__(64, 6)
vj_ling_kq_gu_1414(vjling::VjLingKqGuArgs k) { vjling::gu_body<14u, 14u>(k); }

extern "C" __global__ void __launch_bounds__(256, 4)
vj_ling_kq_down_12(vjling::VjLingKqDownArgs k) { vjling::down_body<12u>(k); }

extern "C" __global__ void __launch_bounds__(256, 4)
vj_ling_kq_down_13(vjling::VjLingKqDownArgs k) { vjling::down_body<13u>(k); }

extern "C" __global__ void __launch_bounds__(256, 4)
vj_ling_kq_down_14(vjling::VjLingKqDownArgs k) { vjling::down_body<14u>(k); }

extern "C" __global__ void __launch_bounds__(64, 5)
vj_ling_kq_gu_0808(vjling::VjLingKqGuArgs k) { vjling::gu_body<8u, 8u>(k); }

extern "C" __global__ void __launch_bounds__(64, 6)
vj_ling_kq_gu_0202(vjling::VjLingKqGuArgs k) { vjling::gu_body<2u, 2u>(k); }

extern "C" __global__ void __launch_bounds__(256, 4)
vj_ling_kq_down_08(vjling::VjLingKqDownArgs k) { vjling::down_body<8u>(k); }

extern "C" __global__ void __launch_bounds__(256, 4)
vj_ling_kq_down_02(vjling::VjLingKqDownArgs k) { vjling::down_body<2u>(k); }

extern "C" __global__ void __launch_bounds__(64, 1)
vj_ling_kq_requant(vjling::VjLingKqRequantArgs k) { vjling::requant_body(k); }

// Fused gate + up + SwiGLU + int8 requant (one launch instead of gu + requant). Same disk-type pairs; all six
// variants run at 6 waves/SIMD (<=40 VGPR, 0 B scratch, 0 MUL32).
#if defined(VJ_LING_MOE_W4_SUPPORT)
#define VJ_KQ_GU_Q8_ENTRY(SYM, G, U)                                                         \
    extern "C" __global__ void __launch_bounds__(256, 6)                                   \
    vj_ling_kq_gu_q8_##SYM(vjling::VjLingKqGuQ8Args k) {                                    \
        __shared__ vjling::straight::MoeW4ActLds w4_lds;                                    \
        vjling::gu_q8_body<G, U>(k, vjling::GuGridIx{}, &w4_lds);                           \
    }
#else
#define VJ_KQ_GU_Q8_ENTRY(SYM, G, U)                                                         \
    extern "C" __global__ void __launch_bounds__(256, 6)                                   \
    vj_ling_kq_gu_q8_##SYM(vjling::VjLingKqGuQ8Args k) { vjling::gu_q8_body<G, U>(k); }
#endif

VJ_KQ_GU_Q8_ENTRY(1212, 12u, 12u)
VJ_KQ_GU_Q8_ENTRY(1214, 12u, 14u)
VJ_KQ_GU_Q8_ENTRY(1412, 14u, 12u)
VJ_KQ_GU_Q8_ENTRY(1414, 14u, 14u)
VJ_KQ_GU_Q8_ENTRY(0808, 8u, 8u)
VJ_KQ_GU_Q8_ENTRY(0202, 2u, 2u)

// ---- routed down + FFN tail in one dispatch (VJ_LING_FUSE_DOWN) --------------------------------------------------
// -DVJ_LING_FFN_POST_KQ=1 builds this file as a second object, vj_ling_ffn_post_kq.hsaco, holding only the five entry
// points below; without it vj_ling_kq_moe.hsaco is byte-identical to the object before they existed.
// Adding -DVJ_LING_DENSE_W4=1 builds the third object, vj_ling_ffn_post_kq_w4.hsaco: the same five entry points as
// vj_ling_ffn_post_kq_w4_<type>, with the shared down projection read as VJ_Q4_DOT8 (VEGAJET_DENSE_W4=1).
#else
namespace vjling {

// Every store of this wave has reached L2 and every LDS / scalar access is complete (the release half of a hand-off).
__device__ __forceinline__ void drain_stores() {
#if !defined(VJ_CPU_EMU)
    asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}

// Fast FP16-wire AllReduce push of one finished row pair straight from the registers that computed it: no
// partial global store/reload round trip and no separate push_tile() phase.  The predicate is uniform per
// work-group and covers exactly the 3-card even-row/even-stride tile layout push_tile() uses; every other
// geometry keeps the generic push_tile() path after the compute loop.
__device__ __forceinline__ bool direct_push_3(const straight::FfnPostArgs& a, uint32_t r0, uint32_t r1) {
    const vegajet::vmar::ArTileDesc& d = a.ar;
    return ((d.reserved[0] & straight::ar::kArFlagFp16Wire) != 0u) && (d.n == 3u) &&
           ((r0 & 1u) == 0u) && ((r1 & 1u) == 0u) &&
           ((straight::ar::row_stride(d) & 1u) == 0u);
}
__device__ __forceinline__ void push_pair_3(const straight::FfnPostArgs& a, uint32_t row_even,
                                            float v0, float v1) {
    const vegajet::vmar::ArTileDesc& d = a.ar;
    const uint32_t half = straight::ar::row_stride(d) >> 1;
    const uint64_t word = static_cast<uint64_t>(d.epoch & 1u) * d.n * half +
                          static_cast<uint64_t>(d.me) * half + (row_even >> 1);
    const uint32_t w = static_cast<uint32_t>(straight::ar::f32_to_f16(v0)) |
                       (static_cast<uint32_t>(straight::ar::f32_to_f16(v1)) << 16);
    const uint64_t o = 4ull * word;
    straight::ar::store4(d.peer_rx[0] + o, w);
    straight::ar::store4(d.peer_rx[1] + o, w);
    straight::ar::store4(d.peer_rx[2] + o, w);
}

#if defined(VJ_LING_DENSE_W4)
// Shared-expert VJ_Q4_DOT8 down row, 8 lanes per row (8 rows per Wave64, 100% lane utilisation at ns = 24):
// lane l owns blocks l, l+8 and l+16 of the row.  Blocks l and l+16 are the first butterfly pair of the baseline
// 32-lane gemv_q4_row_soa (xor 16), block l+8 is the partner's value (xor 16 with its zero lane, then xor 8); the
// remaining xor 4/2/1 butterfly runs over the 8-lane group with ds_swizzle, so every FP32 add keeps the exact
// baseline association and operand order (bit-identical output).  The three 16 B weight blocks and their FP16
// scales use LLVM MUBUF builtins (raw_buffer_load_b128/b16, glc+slc streaming) with 2 blocks in flight and 32-bit
// SRD offsets (no 64-bit per-lane pointers, no v_mul_lo_u32, no inline asm).
template <uint32_t MAXNB>
__device__ __forceinline__ float ffn_shared_down_row8(__amdgpu_buffer_rsrc_t sw, __amdgpu_buffer_rsrc_t ssc,
                                                      uint32_t roff, uint32_t soff, uint32_t ns,
                                                      const uint32_t* __restrict__ sq,
                                                      const float* __restrict__ xs,
                                                      const int32_t* __restrict__ sx8, uint32_t lane8) {
    const uint32_t b0 = lane8, b1 = lane8 + 8u, b2 = lane8 + 16u;
    const bool h0 = b0 < ns, h1 = b1 < ns, h2 = b2 < ns;

    uint4 w0 = make_uint4(0u, 0u, 0u, 0u), w2 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t q0 = 0u, q2 = 0u;
    if (h0) {
        w0 = buf_b128_nt(sw, roff + (b0 << 4));
        q0 = buf_b16_nt(ssc, soff + (b0 << 1));
    }
    if (h2) {
        w2 = buf_b128_nt(sw, roff + (b2 << 4));
        q2 = buf_b16_nt(ssc, soff + (b2 << 1));
    }
    float x0 = 0.0f, x2 = 0.0f;
    if (h0) {
        const uint32_t e0 = sq[b0],             o0 = sq[MAXNB + b0];
        const uint32_t e1 = sq[2u * MAXNB + b0], o1 = sq[3u * MAXNB + b0];
        const uint32_t e2 = sq[4u * MAXNB + b0], o2 = sq[5u * MAXNB + b0];
        const uint32_t e3 = sq[6u * MAXNB + b0], o3 = sq[7u * MAXNB + b0];
        int32_t d = straight::w4_word_dot_pre(w0.x, e0, o0, 0);
        d = straight::w4_word_dot_pre(w0.y, e1, o1, d);
        d = straight::w4_word_dot_pre(w0.z, e2, o2, d);
        d = straight::w4_word_dot_pre(w0.w, e3, o3, d);
        d -= sx8[b0];
        x0 = fmaf(static_cast<float>(d), straight::f16_to_f32(static_cast<uint16_t>(q0)) * xs[b0], 0.0f);
    }
    if (h2) {
        const uint32_t e0 = sq[b2],             o0 = sq[MAXNB + b2];
        const uint32_t e1 = sq[2u * MAXNB + b2], o1 = sq[3u * MAXNB + b2];
        const uint32_t e2 = sq[4u * MAXNB + b2], o2 = sq[5u * MAXNB + b2];
        const uint32_t e3 = sq[6u * MAXNB + b2], o3 = sq[7u * MAXNB + b2];
        int32_t d = straight::w4_word_dot_pre(w2.x, e0, o0, 0);
        d = straight::w4_word_dot_pre(w2.y, e1, o1, d);
        d = straight::w4_word_dot_pre(w2.z, e2, o2, d);
        d = straight::w4_word_dot_pre(w2.w, e3, o3, d);
        d -= sx8[b2];
        x2 = fmaf(static_cast<float>(d), straight::f16_to_f32(static_cast<uint16_t>(q2)) * xs[b2], 0.0f);
    }
    // xor-16 step of the baseline tree: lane l holds x[l] + x[l+16] (x[l+16] = 0 when out of range).
    const float y0 = x0 + x2;

    float x1 = 0.0f;
    if (h1) {
        const uint4 w1 = buf_b128_nt(sw, roff + (b1 << 4));
        const uint32_t q1 = buf_b16_nt(ssc, soff + (b1 << 1));
        const uint32_t e0 = sq[b1],             o0 = sq[MAXNB + b1];
        const uint32_t e1 = sq[2u * MAXNB + b1], o1 = sq[3u * MAXNB + b1];
        const uint32_t e2 = sq[4u * MAXNB + b1], o2 = sq[5u * MAXNB + b1];
        const uint32_t e3 = sq[6u * MAXNB + b1], o3 = sq[7u * MAXNB + b1];
        int32_t d = straight::w4_word_dot_pre(w1.x, e0, o0, 0);
        d = straight::w4_word_dot_pre(w1.y, e1, o1, d);
        d = straight::w4_word_dot_pre(w1.z, e2, o2, d);
        d = straight::w4_word_dot_pre(w1.w, e3, o3, d);
        d -= sx8[b1];
        x1 = fmaf(static_cast<float>(d), straight::f16_to_f32(static_cast<uint16_t>(q1)) * xs[b1], 0.0f);
    }
    // xor-16 value of partner lane l+8 (its own x[l+8] plus the zero partner lane l+24), then the xor-8 step.
    const float y1 = x1 + 0.0f;
    float v = y0 + y1;
    v += kq_xor_f32<4>(v);
    v += kq_xor_f32<2>(v);
    return v + kq_xor_f32<1>(v);
}
#endif  // VJ_LING_DENSE_W4

// vj_ling_kq_down_<TY> + vj_ling_ffn_post_q8 (_w4 under -DVJ_LING_DENSE_W4=1), bit for bit, one 1024-thread work-group per AllReduce tile.
//   1. shared SwiGLU (+ SiluClampPost) -> Q8_1 in LDS                         (ffn_post stage 1, 32 blocks per pass)
//   2. down_row<TY>() of this tile's rows for every expert slot -> LDS        (wave & 7 = slot, 8 rows per wave, 8 lanes/row)
//   3. shared down row, then acc = fmaf(wt[e], ed[e][r], acc) for e ascending (ffn_post stage 2) -> partial
//      (_w4: 8 lanes/row = 8 rows/Wave64, 3 blocks/lane with 2 MUBUF loads in flight, DPP xor-4/2/1 tree).
//      On the FP16-wire 3-card fast path the finished row pair is pushed straight from the combining registers
//      into every card's BAR0 payload slot as soon as the row pair is done, so the payload stores overlap the
//      remaining shared-down work instead of waiting for a separate global partial reload + push phase.
//   4. flag / wait / reduce of the same tile into the block output             (ffn_post stage 3)
// The partial stores are kept (identical scratch image to v16), but the fast path never reads them back; only the
// generic non-3-card/odd-tail geometry still runs push_tile(). The barriers drain the push stores before the flag is
// published. No work-group reads what another one writes, so there is no grid barrier, no arrival counter and
// nothing for a buffer_wbinvl1 to invalidate.
template <uint32_t TY>
__device__ __forceinline__ void ffn_post_kq_body(const straight::FfnPostKqArgs& k) {
    namespace st = straight;
    const st::FfnPostArgs& a = k.post;
#if defined(VJ_LING_DENSE_W4)
    __shared__ uint32_t s_q[8u * st::kMaxNbFfn];   // permuted SoA codes (vj_ling_w4.hiph)
    __shared__ int32_t  s_xsum[st::kMaxNbFfn];
#if defined(VJ_LING_MOE_W4_SUPPORT)
    // VEGAJET_MOE_W4_DOT8=1: per-slot permuted SoA staging of the routed down input (eq, es) for the VJ_Q4_DOT8
    // down decoder. kMaxNbFfn = 24 blocks covers K <= 768 per rank.
    __shared__ uint32_t s_dnq[st::kPostKqMaxTopK][8u * st::kMaxNbFfn];
    __shared__ float    s_dnsc[st::kPostKqMaxTopK][st::kMaxNbFfn];
    __shared__ int32_t  s_dnsx[st::kPostKqMaxTopK][st::kMaxNbFfn];
#endif
#else
    __shared__ int8_t   s_q[st::kMaxFfnInner];
#endif
    __shared__ float    s_sc[st::kMaxFfnInner / 32u];
    __shared__ float    s_ed[st::kPostKqMaxTopK * st::kPostKqMaxTile];
    __shared__ uint32_t s_ok;

    const uint32_t tid = threadIdx.x, wg = blockIdx.x;
    const uint32_t r0 = wg * a.ar.tile_rows;
    if (r0 >= a.rows) return;   // uniform per work-group
    const uint32_t r1 = (r0 + a.ar.tile_rows < a.rows) ? (r0 + a.ar.tile_rows) : a.rows;
    const uint32_t inner = a.inner, nb = inner >> 5;

    // ---- 1. shared SwiGLU + clamp -> Q8_1 ----------------------------------------------------------------
    const float L = a.clamp;
    for (uint32_t b = tid >> 5; b < nb; b += st::kPostKqThreads / 32u) {
        const uint32_t sub = tid & 31u;
        const uint32_t c = (b << 5) + sub;
        const float g = a.gy[c];
        float u = a.uy[c];
        float act = g / (1.0f + __expf(-g));
        if (L != 0.0f) {
            act = fminf(act, L);
            u = fmaxf(-L, fminf(u, L));
        }
#if defined(VJ_LING_DENSE_W4)
        st::q8_block_soa<st::kMaxNbFfn>(act * u, c, inner, 1.0f, sub, b, s_q, s_sc, s_xsum);
#else
        st::quant_block(act * u, c, inner, 1.0f, sub, s_q, s_sc, b);
#endif
    }
#if defined(VJ_LING_DENSE_W4) && defined(VJ_LING_MOE_W4_SUPPORT)
    const bool dn_dot8 = (TY == 12u) && ((k.dn.pad0 & kMoeW4Marker) != 0u);
    if (dn_dot8) {
        const uint32_t dnb = k.dn.k >> 5;
        for (uint32_t sl = 0; sl < a.top_k; ++sl)
            st::stage_q8_linear_soa<st::kMaxNbFfn>(
                k.dn.mid_q8 + uint64_t(sl) * k.dn.mid_stride,
                k.dn.mid_d + uint64_t(sl) * k.dn.mid_d_stride, dnb,
                s_dnq[sl], s_dnsc[sl], s_dnsx[sl], tid, st::kPostKqThreads);
        __syncthreads();
    }
#endif

    // ---- 2. routed down rows of this tile ----------------------------------------------------------------
    // wave = tid >> 6 is the same in all 64 lanes: in SGPRs the slot's expert / activation pointers and the row-block
    // counter stay scalar (as blockIdx keeps them in vj_ling_kq_down_*) instead of costing a dozen VGPRs.
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t slot = wave & 7u;
    if (slot < a.top_k) {
        // slot (hence ids[slot]) is wave-uniform: hoist the expert row-0 pointer out of the row-block loop. The
        // expert offset is a 24-bit-safe 32-bit product (Ling expert images are < 2^32 bytes), so the loop carries
        // no 64-bit v_mul_lo_u32 address arithmetic.
        const int32_t e = static_cast<int32_t>(
            __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(k.dn.ids[slot])));
        const uint32_t eoff = __umul24(static_cast<uint32_t>(e), static_cast<uint32_t>(k.dn.expert_stride));
        const uint8_t* wbase = reinterpret_cast<const uint8_t*>(k.dn.w) + eoff + k.dn.k_off_bytes;
#if defined(VJ_LING_DENSE_W4) && defined(VJ_LING_MOE_W4_SUPPORT)
        if constexpr (TY == 12u) {
            if (dn_dot8) {
                const uint32_t total = k.dn.pad0 & ~kMoeW4Marker;
                const uint32_t ew = static_cast<uint32_t>(k.dn.expert_stride);
                const uint8_t* sbase = reinterpret_cast<const uint8_t*>(k.dn.w) + __umul24(total, ew) +
                                       __umul24(static_cast<uint32_t>(e), ew >> 3);
                for (uint32_t ib = (wave >> 3) << 3; r0 + ib < r1; ib += 16u) {
                    uint32_t t = tid;
                    asm volatile("" : "+v"(t));
                    const uint32_t lane = t & 7u, i = ib + ((t >> 3) & 7u);
                    if (r0 + i < r1) {
                        const float v = down_w4_row_e<st::kMaxNbFfn>(k.dn, wbase, sbase, r0 + i, lane,
                                                                     s_dnq[slot], s_dnsc[slot], s_dnsx[slot]);
                        if (lane == 0u) s_ed[slot * st::kPostKqMaxTile + i] = v;
                    }
                }
                goto routed_done;
            }
        }
#endif
        for (uint32_t ib = (wave >> 3) << 3; r0 + ib < r1; ib += 16u) {
            // Opaque copy of the thread id: keeps the ~20 lane-derived shifts and addresses of the row decoder inside
            // this loop (three passes). Hoisted, they stay live across it and the kernel spills.
            uint32_t t = tid;
            asm volatile("" : "+v"(t));
            const uint32_t lane = t & 7u, i = ib + ((t >> 3) & 7u);
            if (r0 + i < r1) {
                const float v = down_row_e<TY>(k.dn, wbase, slot, r0 + i, lane);
                if (lane == 0u) s_ed[slot * st::kPostKqMaxTile + i] = v;
            }
        }
#if defined(VJ_LING_DENSE_W4) && defined(VJ_LING_MOE_W4_SUPPORT)
    routed_done:;
#endif
    }
    __syncthreads();

    // ---- 3. shared down + routed combine -> partial / direct BAR0 push -----------------------------------
    // `dp` is evaluated after the routed-down barrier so its live range never overlaps the K-quant decoder.
    const bool dp = direct_push_3(a, r0, r1);
#if defined(VJ_LING_DENSE_W4)
    {
        const uint32_t lane8 = tid & 7u, i = tid >> 3;
        const __amdgpu_buffer_rsrc_t sw = make_srd(reinterpret_cast<uint64_t>(a.dw));
        const __amdgpu_buffer_rsrc_t ssc = make_srd(reinterpret_cast<uint64_t>(a.ds));
        float acc = 0.0f;
        if (r0 + i < r1) {
            const uint32_t r = r0 + i;
            const uint32_t roff = __umul24(r, inner >> 1);
            const uint32_t soff = roff >> 3;   // (cols/2)/8 == (cols/32)*2 bytes of FP16 scales per row
            acc = ffn_shared_down_row8<st::kMaxNbFfn>(sw, ssc, roff, soff, nb, s_q, s_sc, s_xsum, lane8);
            if (lane8 == 0u) {
                for (uint32_t e = 0; e < a.top_k; ++e) acc = fmaf(a.wt[e], s_ed[e * st::kPostKqMaxTile + i], acc);
                st::ar::stg_f32(a.partial, r, acc);
            }
        }
        if (dp) {
            // Each Wave64 owns 8 consecutive rows (8 lanes/row); rows (2k, 2k+1) are the lane-0 values of two
            // adjacent 8-lane groups, exchanged with one DPP xor-8.  Lanes 0/16/32/48 then push one packed FP16
            // pair each into every card's receive slot as soon as their row pair is combined, overlapping the
            // BAR0 payload writes with the shared-down rows still being computed by the other warps.
            const float odd = kq_xor_f32<8>(acc);
            if ((tid & 15u) == 0u && r0 + i < r1)
                push_pair_3(a, r0 + i, acc, odd);
        }
    }
#else
    const uint32_t sub = tid & 31u;
    for (uint32_t i = tid >> 5; r0 + i < r1; i += st::kPostKqThreads / 32u) {
        const uint32_t r = r0 + i;
        float acc = st::gemv_q8_row(a.dw + __umul24(r, inner), a.ds + __umul24(r, nb), s_q, s_sc, nb, sub);
        if (sub == 0u) {
            for (uint32_t e = 0; e < a.top_k; ++e) acc = fmaf(a.wt[e], s_ed[e * st::kPostKqMaxTile + i], acc);
            st::ar::stg_f32(a.partial, r, acc);
        }
        if (dp) {
            // Both rows of a pair are the two half-waves of the same Wave64: one cross-half shuffle hands
            // the odd row to lane 0, which pushes the packed FP16 pair into every card's receive slot.
            const float odd = __shfl_xor(acc, 32, 64);
            if ((tid & 63u) == 0u)
                push_pair_3(a, r, acc, odd);
        }
    }
#endif
    drain_stores();
    __syncthreads();

    // ---- 4. inline AllReduce of this tile into the block output ------------------------------------------
    if (!dp) {
        st::ar::push_tile(a.ar, wg, tid, st::kPostKqThreads);
        __syncthreads();
    }
    if (tid == 0u) {
        st::ar::post_flags(a.ar, wg);
        s_ok = st::ar::wait_tile(a.ar, wg) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_ok) {   // a timed-out peer is an IO error (status bit 1), never a block output
        if (tid == 0u && a.status) atomicOr(a.status, 2u);
        return;
    }
    st::ar::reduce_tile(a.ar, wg, tid, st::kPostKqThreads);
}

}  // namespace vjling

// A 1024-thread group is 4 waves per SIMD, so 64 VGPRs would be free; hold it to the family's `stream` limit anyway.
// TheRock 7.12: 31 / 38 / 40 / 30 / 30 VGPR for types 12 / 13 / 14 / 08 / 02, 0 spill, 0 v_mul_lo_u32.
#if defined(__HIP_DEVICE_COMPILE__)
#define VJ_POST_KQ_VGPR __attribute__((amdgpu_num_vgpr(48)))
#else
#define VJ_POST_KQ_VGPR
#endif

#if defined(VJ_LING_DENSE_W4)
#define VJ_POST_KQ_NAME(TY) vj_ling_ffn_post_kq_w4_##TY
#else
#define VJ_POST_KQ_NAME(TY) vj_ling_ffn_post_kq_##TY
#endif

extern "C" __global__ void __launch_bounds__(1024, 1) VJ_POST_KQ_VGPR
VJ_POST_KQ_NAME(12)(vjling::straight::FfnPostKqArgs k) { vjling::ffn_post_kq_body<12u>(k); }

extern "C" __global__ void __launch_bounds__(1024, 1) VJ_POST_KQ_VGPR
VJ_POST_KQ_NAME(13)(vjling::straight::FfnPostKqArgs k) { vjling::ffn_post_kq_body<13u>(k); }

extern "C" __global__ void __launch_bounds__(1024, 1) VJ_POST_KQ_VGPR
VJ_POST_KQ_NAME(14)(vjling::straight::FfnPostKqArgs k) { vjling::ffn_post_kq_body<14u>(k); }

extern "C" __global__ void __launch_bounds__(1024, 1) VJ_POST_KQ_VGPR
VJ_POST_KQ_NAME(08)(vjling::straight::FfnPostKqArgs k) { vjling::ffn_post_kq_body<8u>(k); }

extern "C" __global__ void __launch_bounds__(1024, 1) VJ_POST_KQ_VGPR
VJ_POST_KQ_NAME(02)(vjling::straight::FfnPostKqArgs k) { vjling::ffn_post_kq_body<2u>(k); }
#endif  // VJ_LING_FFN_POST_KQ
