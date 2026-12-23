// SPDX-License-Identifier: AGPL-3.0-only
// DS4.1-1214 unified k=7 MoE, Opus Spec 1:
//   * vj_ds41_k7_gu   : slots 0..5 routed VJ_Q3_DOT8 gate/up, slot 6 shared VJ_Q4_DOT8 gate/up,
//                       SwiGLU silu(min(g,L))*clamp(u,-L,L), Q8 quantise, pre-permuted eaq + eas + easum.
//                       The fused twin vj_ds41_k7_gu_fused (VJ_DS41_K7_FUSE_Q=1) also quantises fr[dim] in its LDS
//                       prologue, replacing the separate k7_quant launch and its Q8 HBM round-trip.
//   * vj_ds41_k7_quant: the FFN activation producer for k7_gu: fp32 x[dim] -> Q8 codes + f32 scale + i32 code sum per 32
//                       (the Sub4Activation int4 pair of the plan's Dot8 GEMVs is NOT what k7_gu reads).
//   * vj_ds41_k7_down : 59 BAR0 tiles x 88 rows, K=768/rank, slot 0..6 combine in order, FP16-wire
//                       direct_push_3 epilogue (publish_and_wait) + card-order 0,1,2 reduce.
//                       VJ_DS41_K7_HC_POST=1 (hc != 0): after each reduced output row r, update the four
//                       hc streams in place (hc[s][r] = fpost[s]*fo[r] + sum_j fcomb[j][s]*hc[j][r]).
//
// The codec / SwiGLU / combine / FP16-wire math below is host+device shared so the CPU parity test in
// tests/test_ds41_k7_moe.cpp exercises the same decoder and arithmetic as the gfx906 kernels.
#ifndef VJ_DS41_K7_MOE_HIP
#define VJ_DS41_K7_MOE_HIP

#include <stdint.h>
#include <stddef.h>
#include <math.h>

#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define VJ_K7_HD __host__ __device__ __forceinline__
#define VJ_K7_DEV __device__ __forceinline__
#else
#define VJ_K7_HD inline
#endif

#include "ops/kernels/vj_vm_ar.hpp"
#if defined(VJ_DS41_K7_ULTRA_ENTRIES)
#include <type_traits>
#include "ops/kernels/vj_ds41_k7_ultra.hpp"
#endif
#if defined(__HIP__) || defined(__HIPCC__)
#include "ops/kernels/vj_bar0_direct_push.hiph"
#endif

namespace vjds41spec {
using ArTileDesc = vegajet::vmar::ArTileDesc;

struct alignas(16) K7GuArgs {            // kernel 1a, grid = kSlots * (inter/32) work-groups of 512
    uint64_t gate_img, up_img;           // routed Q3 row-interleaved images, expert 0
    uint64_t expert_stride;              // bytes between experts, 64-bit on purpose
    uint64_t sh_gate_img, sh_up_img;     // shared expert, W4 row-interleaved
    uint64_t xq, xs, xsum;               // Q8 codes [dim], scale [dim/32] f32, block sum [dim/32] i32
    uint64_t idx;                        // i32 local expert id [topk]
    uint64_t eaq, eas, easum;            // out: [slot][inter] permuted i8, [slot][inter/32] f32 / i32
    uint64_t status;
    uint32_t dim, inter, q3_stride, w4_stride, experts;
    float swiglu_limit;
};
static_assert(sizeof(K7GuArgs) == 128 && offsetof(K7GuArgs, dim) == 104, "K7GuArgs");

// Kernel 1a fused (VJ_DS41_K7_FUSE_Q=1): replaces k7_quant + k7_gu with one launch. The work-group quantises
// fr[dim] (fp32) into its padded LDS staging; no Q8 image round-trips through HBM.
struct alignas(16) K7GuFusedArgs {
    uint64_t gate_img, up_img;
    uint64_t expert_stride;
    uint64_t sh_gate_img, sh_up_img;
    uint64_t x;                          // fr fp32 [dim]
    uint64_t idx;                        // i32 local expert id [topk]
    uint64_t eaq, eas, easum;            // out: [slot][inter] permuted i8, [slot][inter/32] f32 / i32
    uint64_t status;
    uint32_t dim, inter, q3_stride, w4_stride, experts;
    float swiglu_limit;
};
static_assert(sizeof(K7GuFusedArgs) == 112 && offsetof(K7GuFusedArgs, dim) == 88, "K7GuFusedArgs");

struct alignas(16) K7QuantArgs {         // kernel 0, grid = ceil(dim / 32 / 8) work-groups of 256 (one 32-lane half-wave per block)
    uint64_t x;                          // fp32 [dim]
    uint64_t xq, xs, xsum;               // out: i8 [dim], f32 [dim/32], i32 [dim/32]
    uint64_t status;
    uint32_t dim, pad;
};
static_assert(sizeof(K7QuantArgs) == 48 && offsetof(K7QuantArgs, dim) == 40, "K7QuantArgs");

struct alignas(16) K7DownArgs {          // kernel 1b, grid = ceil(ar.rows / ar.tile_rows) work-groups of 1024
    uint64_t down_img, expert_stride, sh_down_img;
    uint64_t eaq, eas, easum, idx, w;    // w: f32 [topk], already normalised and route-scaled
    uint64_t status;
    uint32_t inter, q3_stride, w4_stride, experts, flags, pad;
    ArTileDesc ar;
    uint64_t hc, post, comb;             // optional VJ_DS41_K7_HC_POST=1 epilogue: hc f32 [4][dim] in place, post [4], comb [16]
};
static_assert(sizeof(K7DownArgs) == 256 && offsetof(K7DownArgs, ar) == 96 && offsetof(K7DownArgs, hc) == 224, "K7DownArgs");

// Fused FFN->Attn boundary (VJ_DS41_FUSE_ATTN_BOUNDARY=1): vj_ds41_k7_down's down+combine+FP16-wire AllReduce and
// FFN hc_post, followed by the next layer's Attn hc_pre (HcNorm + 24-mix GEMV + Sinkhorn + collapse + RMSNorm +
// Q8 image), in ONE launch. 256 B by-value kernarg; the six per-card BAR0 pointers live in a static 48 B peer table.
// Layout is duplicated byte-identically in ops/kernels/vj_ds41_spec_abi.hpp for host dispatch / tests.
struct alignas(16) K7AttnBoundaryArgs {
    uint64_t down_img, expert_stride, sh_down_img;  // 0, 8, 16
    uint64_t eaq, eas, easum, idx, w;               // 24, 32, 40, 48, 56
    uint64_t status;                                // 64
    uint64_t ar_out;                                // 72: fo fp32 [dim] (k7_down AllReduce output)
    uint64_t peer_tbl;                              // 80: [rx0,rx1,rx2,flag0,flag1,flag2] static peer table
    uint64_t hc, post, comb;                        // 88, 96, 104: FFN hc_post in place over [4][dim]
    uint64_t hc_fn, hc_scale, hc_base;              // 112, 120, 128: next layer Attn mix weights
    uint64_t pre_in, norm_w;                        // 136, 144: carried ffn_pre [4], Attn norm gamma (0 = absorbed)
    uint64_t pre_out, post_out, comb_out;           // 152, 160, 168: next layer Attn site coefficients
    uint64_t yq8, yq8s;                             // 176, 184: next layer Attn RMSNorm Q8 codes + scales
    uint64_t scratch;                               // 192: 256 B grid barrier + mix arrival scratch
    uint32_t inter, q3_stride, w4_stride, experts;  // 200, 204, 208, 212
    uint32_t me, nranks, epoch, tile_rows;          // 216, 220, 224, 228
    uint32_t dim, iters, flags, pad;                // 232, 236, 240, 244
    float hc_eps, norm_eps;                         // 248, 252
};
static_assert(sizeof(K7AttnBoundaryArgs) == 256 && offsetof(K7AttnBoundaryArgs, epoch) == 224 &&
              offsetof(K7AttnBoundaryArgs, scratch) == 192 && offsetof(K7AttnBoundaryArgs, dim) == 232 &&
              offsetof(K7AttnBoundaryArgs, hc_eps) == 248, "K7AttnBoundaryArgs");
}  // namespace vjds41spec

namespace vegajet {
namespace ds41k7 {

// ------------------------------------------------------------------------------------------------
// Shared codec / activation / combine / wire math (host and device)
// ------------------------------------------------------------------------------------------------
VJ_K7_HD uint32_t k7_bfi(uint32_t m, uint32_t a, uint32_t b) { return (m & a) | (~m & b); }

// VJ_Q3_DOT8 block unpack: 32 weights in 3 words -> 8 stripe words, each holding four unsigned codes
// (bytes in the order the sdot4 activation words consume).
VJ_K7_HD void k7_q3_lanes(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t s[8]) {
    const uint32_t M = 0x33333333u, F = 0x07070707u;
    const uint32_t p = k7_bfi(M, w0, w2 << 2);
    const uint32_t q = k7_bfi(M, w0 >> 2, w2 << 1);
    const uint32_t a = k7_bfi(M, w1, w2);
    const uint32_t b = k7_bfi(M, w1 >> 2, w2 >> 1);
    s[0] = p & F;
    s[1] = q & F;
    s[2] = (p >> 4) & F;
    s[3] = (q >> 4) & F;
    s[4] = a & F;
    s[5] = b & F;
    s[6] = (a >> 4) & F;
    s[7] = (b >> 4) & F;
}

// Element definition of the same Q3 block (reference for the bit-parallel unpack above).
VJ_K7_HD uint32_t k7_q3_code(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t e) {
    const uint32_t lo = (e < 16u) ? ((w0 >> (2u * e)) & 3u) : ((w1 >> (2u * (e - 16u))) & 3u);
    const uint32_t hi = (w2 >> (4u * ((e & 15u) >> 1) + 2u * (e >> 4) + (e & 1u))) & 1u;
    return lo | (hi << 2);
}

VJ_K7_HD uint32_t k7_q3_elem(uint32_t j, uint32_t k) {
    return (j & 3u) + (j >= 4u ? 16u : 0u) + 4u * k;
}
VJ_K7_HD uint32_t k7_q4_elem(uint32_t j, uint32_t k) {
    return 8u * (j >> 1) + (j & 1u) + 2u * k;
}
// Inverse permutations: source element -> byte position in the pre-permuted 32-code block.
VJ_K7_HD uint32_t k7_perm_stripe(uint32_t e) {
    const uint32_t j = (e & 3u) + 4u * (e >> 4);
    const uint32_t k = (e & 15u) >> 2;
    return 4u * j + k;
}
VJ_K7_HD uint32_t k7_perm_nibble(uint32_t e) {
    const uint32_t j = 2u * (e >> 3) + (e & 1u);
    const uint32_t k = (e >> 1) & 3u;
    return 4u * j + k;
}

// VJ_Q4_DOT8 natural nibble order: word u holds elements 4*? no: word u holds elements 8u+0..7,
// low nibble first.  Sign-extend four nibbles (one per byte) to four signed int8 bytes.
VJ_K7_HD uint32_t k7_s4x4_s8(uint32_t nib4) {
    const uint32_t lo = nib4 & 0x0F0F0F0Fu;
    const uint32_t s = lo & 0x08080808u;
    return lo | (((s << 4) - s) << 1);
}
VJ_K7_HD int32_t k7_q4_code(uint32_t word, uint32_t e) {
    const uint32_t nib = (word >> (4u * (e & 7u))) & 0xFu;
    return (nib >= 8u) ? static_cast<int32_t>(nib) - 16 : static_cast<int32_t>(nib);
}
VJ_K7_HD void k7_q4_codes(const uint32_t w[4], int8_t out[32]) {
    for (uint32_t u = 0; u < 4u; ++u)
        for (uint32_t k = 0; k < 8u; ++k) out[u * 8u + k] = static_cast<int8_t>(k7_q4_code(w[u], k));
}

// SwiGLU clamp form required by DS41: silu(min(g, L)) * clamp(u, -L, L), L > 0.
VJ_K7_HD float k7_swiglu(float g, float u, float limit) {
    const float gc = (g < limit) ? g : limit;
    const float uc = (u > limit) ? limit : ((u < -limit) ? -limit : u);
#if defined(__HIP_DEVICE_COMPILE__)
    return (gc / (1.0f + __expf(-gc))) * uc;
#else
    return (gc / (1.0f + expf(-gc))) * uc;
#endif
}

VJ_K7_HD int32_t k7_q8_round(float v, float inv) {
#if defined(__HIP_DEVICE_COMPILE__)
    int32_t q = __float2int_rn(v * inv);
#else
    int32_t q = static_cast<int32_t>(nearbyintf(v * inv));
#endif
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}
VJ_K7_HD float k7_q8_scale(float mx) { return mx * (1.0f / 127.0f); }
VJ_K7_HD float k7_q8_inv(float mx) { return (mx > 0.0f) ? (127.0f / mx) : 0.0f; }

// One 32-element block of the FFN activation: Q8 codes, scale = max|x| / 127, and the plain i32 sum of the codes (the zero-point term
// of the Q3 / W4 dot products). Same arithmetic the gu epilogue applies to the SwiGLU output, shared by the quant kernel and its CPU twin.
VJ_K7_HD void k7_quant_block(const float x[32], int8_t q[32], float* scale, int32_t* sum) {
    float mx = 0.0f;
    for (uint32_t i = 0; i < 32u; ++i) {
        const float a = x[i] < 0.0f ? -x[i] : x[i];
        mx = (a > mx) ? a : mx;
    }
    const float inv = k7_q8_inv(mx);
    int32_t s = 0;
    for (uint32_t i = 0; i < 32u; ++i) {
        const int32_t c = k7_q8_round(x[i], inv);
        q[i] = static_cast<int8_t>(c);
        s += c;
    }
    *scale = k7_q8_scale(mx);
    *sum = s;
}

// Dynamic nucleus top-p tail-expert skip (VEGAJET_DS41_TOPP): a router slot marked inactive carries expert_id = -1
// and/or weight = 0.0f; the k7 kernels skip its HBM weight reads instead of failing the status gate or contributing 0.
VJ_K7_HD bool k7_slot_active(int32_t expert_id, float weight) { return expert_id >= 0 && weight != 0.0f; }

// Slot combine order is part of the parity contract: slot 0 + 1 + ... + 6, left to right.
VJ_K7_HD float k7_combine7(float s0, float s1, float s2, float s3, float s4, float s5, float s6) {
    float s = s0;
    s += s1;
    s += s2;
    s += s3;
    s += s4;
    s += s5;
    s += s6;
    return s;
}

// hc_post: y[k] = post[k] * f + sum_j comb[j][k] * res[j] (comb row j, column k). Left-associative sum on both host
// and device so the CPU parity gate exercises the same arithmetic as the fused k7_down epilogue.
VJ_K7_HD float k7_hc_post_elem(float f, float r0, float r1, float r2, float r3,
                               float post_k, float c0, float c1, float c2, float c3) {
    float s = c0 * r0;
    s += c1 * r1;
    s += c2 * r2;
    s += c3 * r3;
    return post_k * f + s;
}

// FP16 helpers (bit-exact round-to-nearest-even on host and device).
VJ_K7_HD float k7_f16_to_f32(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((frac & 0x400u) == 0u) {
                frac <<= 1;
                --exp;
            }
            frac &= 0x3FFu;
            bits = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out;
    __builtin_memcpy(&out, &bits, 4);
    return out;
#endif
}

VJ_K7_HD uint16_t k7_f32_to_f16(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __half_as_ushort(__float2half_rn(f));
#else
    uint32_t x;
    __builtin_memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    if ((x & 0x7F800000u) == 0x7F800000u)
        return static_cast<uint16_t>(sign | 0x7C00u | ((x & 0x7FFFFFu) ? 0x200u : 0u));
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t r = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u), half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return static_cast<uint16_t>(sign | r);
    }
    uint32_t r = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    if (r >= 0x7C00u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | r);
#endif
}

VJ_K7_HD uint32_t k7_pack_pair_f16(float v_even, float v_odd) {
    return static_cast<uint32_t>(k7_f32_to_f16(v_even)) |
           (static_cast<uint32_t>(k7_f32_to_f16(v_odd)) << 16);
}
VJ_K7_HD uint64_t k7_rx_word_index(uint32_t epoch, uint32_t n, uint32_t half, uint32_t me, uint32_t row_even) {
    return static_cast<uint64_t>(epoch & 1u) * n * half + static_cast<uint64_t>(me) * half + (row_even >> 1);
}
// Reduce one half (0 = even, 1 = odd) of a FP16-wire row pair, cards summed in order 0, 1, 2.
VJ_K7_HD float k7_wire_reduce3(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t hi_half) {
    const uint32_t sh = hi_half ? 16u : 0u;
    const float a = k7_f16_to_f32(static_cast<uint16_t>((w0 >> sh) & 0xFFFFu));
    const float b = k7_f16_to_f32(static_cast<uint16_t>((w1 >> sh) & 0xFFFFu));
    const float c = k7_f16_to_f32(static_cast<uint16_t>((w2 >> sh) & 0xFFFFu));
    return (a + b) + c;
}

}  // namespace ds41k7
}  // namespace vegajet

// ================================================================================================
// gfx906 device code
// ================================================================================================
#if defined(__HIP__) || defined(__HIPCC__)

namespace vegajet {
namespace ds41k7 {
namespace dev {

using vegajet::vmar::ArTileDesc;
using vegajet::vmar::ar_row_stride;

template <typename T>
using GPtr = T __attribute__((address_space(1)))*;

template <typename T>
VJ_K7_DEV GPtr<T> gptr(uint64_t va) {
    return reinterpret_cast<GPtr<T>>(va);
}

VJ_K7_DEV uint64_t uniform_u64(uint64_t v) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32));
    return (static_cast<uint64_t>(hi) << 32) | lo;
}
VJ_K7_DEV float uniform_f32(float v) {
    return __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(v)));
}
VJ_K7_DEV __amdgpu_buffer_rsrc_t make_srd(uint64_t base) {
    const uint64_t u = uniform_u64(base);
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF,
                                             0x00027000);
}

typedef uint32_t u32x3 __attribute__((ext_vector_type(3)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

template <uint32_t kAux>
VJ_K7_DEV u32x3 ld_b96(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_bit_cast(u32x3, __builtin_amdgcn_raw_buffer_load_b96(r, off, 0u, kAux));
}
template <uint32_t kAux>
VJ_K7_DEV uint4 ld_b128(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    const uint4 v = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0u, kAux));
    return v;
}
template <uint32_t kAux>
VJ_K7_DEV uint32_t ld_b32(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, off, 0u, kAux);
}
template <uint32_t kAux>
VJ_K7_DEV uint32_t ld_b16(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, off, 0u, kAux);
}

VJ_K7_DEV int32_t sdot4(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}

VJ_K7_DEV int32_t dot_q3(uint32_t w0, uint32_t w1, uint32_t w2, const uint4 xa, const uint4 xb) {
    uint32_t s[8];
    k7_q3_lanes(w0, w1, w2, s);
    int32_t d = sdot4(s[0], xa.x, 0);
    d = sdot4(s[1], xa.y, d);
    d = sdot4(s[2], xa.z, d);
    d = sdot4(s[3], xa.w, d);
    d = sdot4(s[4], xb.x, d);
    d = sdot4(s[5], xb.y, d);
    d = sdot4(s[6], xb.z, d);
    d = sdot4(s[7], xb.w, d);
    return d;
}
// Half-dot forms used by the down kernel: consume one 16 B activation vector (4 stripes) at a time so the
// two halves of the 32-byte block never have to be live in VGPRs together.
VJ_K7_DEV int32_t dot_q3_lo(uint32_t w0, uint32_t w2, const uint4 xa) {
    const uint32_t M = 0x33333333u, F = 0x07070707u;
    const uint32_t p = k7_bfi(M, w0, w2 << 2);
    const uint32_t q = k7_bfi(M, w0 >> 2, w2 << 1);
    int32_t d = sdot4(p & F, xa.x, 0);
    d = sdot4(q & F, xa.y, d);
    d = sdot4((p >> 4) & F, xa.z, d);
    d = sdot4((q >> 4) & F, xa.w, d);
    return d;
}
VJ_K7_DEV int32_t dot_q3_hi(uint32_t w1, uint32_t w2, const uint4 xb, int32_t d) {
    const uint32_t M = 0x33333333u, F = 0x07070707u;
    const uint32_t a = k7_bfi(M, w1, w2);
    const uint32_t b = k7_bfi(M, w1 >> 2, w2 >> 1);
    d = sdot4(a & F, xb.x, d);
    d = sdot4(b & F, xb.y, d);
    d = sdot4((a >> 4) & F, xb.z, d);
    d = sdot4((b >> 4) & F, xb.w, d);
    return d;
}

// XOR-8 identity: signed nibble c in [-8,7] maps to unsigned byte c+8 in [0,15], so
// dot(c, x) = dot(c+8, x) - 8 * sum(x).  No sign-extension multiply in the inner loop.
VJ_K7_DEV int32_t dot_q4_bias(const uint4 w, const uint4 xa, const uint4 xb) {
    const uint32_t x0 = w.x ^ 0x88888888u, x1 = w.y ^ 0x88888888u;
    const uint32_t x2 = w.z ^ 0x88888888u, x3 = w.w ^ 0x88888888u;
    int32_t d = sdot4(x0 & 0x0F0F0F0Fu, xa.x, 0);
    d = sdot4((x0 >> 4) & 0x0F0F0F0Fu, xa.y, d);
    d = sdot4(x1 & 0x0F0F0F0Fu, xa.z, d);
    d = sdot4((x1 >> 4) & 0x0F0F0F0Fu, xa.w, d);
    d = sdot4(x2 & 0x0F0F0F0Fu, xb.x, d);
    d = sdot4((x2 >> 4) & 0x0F0F0F0Fu, xb.y, d);
    d = sdot4(x3 & 0x0F0F0F0Fu, xb.z, d);
    d = sdot4((x3 >> 4) & 0x0F0F0F0Fu, xb.w, d);
    return d;
}
VJ_K7_DEV int32_t dot_q4_bias_lo(const uint4 w, const uint4 xa) {
    const uint32_t x0 = w.x ^ 0x88888888u, x1 = w.y ^ 0x88888888u;
    int32_t d = sdot4(x0 & 0x0F0F0F0Fu, xa.x, 0);
    d = sdot4((x0 >> 4) & 0x0F0F0F0Fu, xa.y, d);
    d = sdot4(x1 & 0x0F0F0F0Fu, xa.z, d);
    d = sdot4((x1 >> 4) & 0x0F0F0F0Fu, xa.w, d);
    return d;
}
VJ_K7_DEV int32_t dot_q4_bias_hi(const uint4 w, const uint4 xb, int32_t d) {
    const uint32_t x2 = w.z ^ 0x88888888u, x3 = w.w ^ 0x88888888u;
    d = sdot4(x2 & 0x0F0F0F0Fu, xb.x, d);
    d = sdot4((x2 >> 4) & 0x0F0F0F0Fu, xb.y, d);
    d = sdot4(x3 & 0x0F0F0F0Fu, xb.z, d);
    d = sdot4((x3 >> 4) & 0x0F0F0F0Fu, xb.w, d);
    return d;
}

VJ_K7_DEV float sum8(float v) {
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
    return v;
}
VJ_K7_DEV float sum32(float v) {
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x081F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x041F));
    return v;
}
VJ_K7_DEV float max32(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x081F)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x041F)));
    return v;
}
VJ_K7_DEV int32_t sum32_i32(int32_t v) {
    v += __builtin_amdgcn_ds_swizzle(v, 0x401F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x201F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x101F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x081F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x041F);
    return v;
}

VJ_K7_DEV void mark_status(uint64_t status_va) {
    if (status_va != 0ull) {
        GPtr<uint32_t> s = gptr<uint32_t>(status_va);
        atomicOr(s, 1u);
    }
}

VJ_K7_DEV float h2f(uint32_t h) { return k7_f16_to_f32(static_cast<uint16_t>(h & 0xFFFFu)); }

// Mutable global loads of the hc_post residual / coefficients must bypass L1 (glc slc): a previous launch wrote them.
VJ_K7_DEV float ld_nt_f32(GPtr<const float> p) { return __builtin_nontemporal_load(p); }

// ------------------------------------------------------------------------------------------------
// 0: FFN activation Q8 quantise (grid = ceil(dim/32/8), block = 256: one 32-lane half-wave per block of 32 inputs)
// ------------------------------------------------------------------------------------------------
VJ_K7_DEV void quant_body(const vjds41spec::K7QuantArgs& a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t dim = a.dim;
    if (dim == 0u || dim > 5120u || (dim & 31u) != 0u || a.x == 0ull || a.xq == 0ull || a.xs == 0ull || a.xsum == 0ull) {
        if (tid == 0u && blockIdx.x == 0u) mark_status(a.status);
        return;
    }
    const uint32_t nblk = dim >> 5;
    const uint32_t blk = blockIdx.x * 8u + (tid >> 5);
    if (blk >= nblk) return;  // whole half-waves retire together: max32 / sum32_i32 never see a partial 32-lane group
    const uint32_t lane32 = tid & 31u;
    const float v = gptr<const float>(a.x)[blk * 32u + lane32];
    const float mx = max32(fabsf(v));
    const float inv = k7_q8_inv(mx);
    const int32_t code = k7_q8_round(v, inv);
    const int32_t isum = sum32_i32(code);
    gptr<int8_t>(a.xq)[blk * 32u + lane32] = static_cast<int8_t>(code);
    if (lane32 == 0u) {
        gptr<float>(a.xs)[blk] = k7_q8_scale(mx);
        gptr<int32_t>(a.xsum)[blk] = isum;
    }
}

// ------------------------------------------------------------------------------------------------
// 1a: Gate + Up + activation + Q8 quantise (grid = 7 * inter/32, block = 512, 6 blocks/CU -> <=40 VGPR)
// kFuseQ = true: quantise fr[dim] (fp32) directly into the padded LDS staging (no k7_quant launch / HBM image).
// ------------------------------------------------------------------------------------------------
#if defined(VJ_DS41_K7_ULTRA_ENTRIES)
#include "ops/kernels/vj_ds41_k7_ultra.hiph"
#endif

template<bool Pair>
VJ_K7_DEV uint4 shared_codes(__amdgpu_buffer_rsrc_t rs, uint32_t offset) {
    if constexpr (!Pair) return ld_b128<3u>(rs, offset);
    uint2 lo=__builtin_bit_cast(uint2,__builtin_amdgcn_raw_buffer_load_b64(rs,offset,0,3));
    asm("" : "+v"(offset)); // keep the two independent 64-bit requests
    uint2 hi=__builtin_bit_cast(uint2,__builtin_amdgcn_raw_buffer_load_b64(rs,offset+8,0,3));
    return make_uint4(lo.x,lo.y,hi.x,hi.y);
}
struct alignas(16) GuLds {
    uint32_t pack[160 * 12];
    float act[32];
};

// Four-wave shared specialization: each half-wave owns four rows rather
// than two. The 32-lane K traversal and output quantizer are unchanged.
template <bool kFuseQ, typename Args, bool kUltra, bool kSharedOnly, bool kVerifyShared, unsigned Threads>
VJ_K7_DEV void gu_impl(const Args& a, uint32_t block, GuLds& sm) {
    static_assert(Threads == 512 || (Threads == 256 && kFuseQ && kSharedOnly && !kUltra));
    constexpr unsigned half_waves = Threads / 32, rows_per_half = 32 / half_waves;
    const uint32_t tid = threadIdx.x;
    const uint32_t dim = a.dim, inter = a.inter;
    bool bad_operand;
    if constexpr (kFuseQ) bad_operand = (a.x == 0ull);
    else bad_operand = (a.xq == 0ull || a.xs == 0ull || a.xsum == 0ull);
    if (dim == 0u || dim > 5120u || (dim & 31u) != 0u || inter == 0u || (inter & 31u) != 0u ||
        !(a.swiglu_limit > 0.0f) || bad_operand) {
        if (tid == 0u) mark_status(a.status);
        return;
    }
    const uint32_t nblk = dim >> 5;
    const uint32_t nblk_out = inter >> 5;
    const uint32_t slot = kSharedOnly ? 6u : blockIdx.x / nblk_out;
    const uint32_t oblk = kSharedOnly ? block : block - slot * nblk_out;
    if (slot >= 7u || oblk >= nblk_out) {
        if (tid == 0u) mark_status(a.status);
        return;
    }
    const bool shared = (slot == 6u);
    uint32_t eid = 0u;
    if (!shared) {
        const int32_t eid_raw = gptr<const int32_t>(a.idx)[slot];
        if (eid_raw < 0) {
            // VEGAJET_DS41_TOPP nucleus tail-skip: inactive slot. Zero this slot's activation block so the down
            // kernel sees a clean zero contributor, and do NOT read the expert weight slabs or mark an error.
            if (tid < 32u) gptr<int8_t>(a.eaq)[static_cast<uint64_t>(slot) * inter + oblk * 32u + tid] = 0;
            if (tid == 0u) {
                const uint64_t oi = static_cast<uint64_t>(slot) * nblk_out + oblk;
                gptr<float>(a.eas)[oi] = 0.0f;
                gptr<int32_t>(a.easum)[oi] = 0;
            }
            return;
        }
        eid = static_cast<uint32_t>(eid_raw);
        if (eid >= a.experts) {
            if (tid == 0u) mark_status(a.status);
            return;
        }
    }

    // Padded LDS block layout: 32 B codes + f32 xs + i32 xsum + 8 B pad = 48 B (12 words) per 32-element
    // block.  A stride of 12 words maps the eight lane8 values onto eight disjoint 4-bank groups:
    // 12*b mod 32 = 0,12,24,4,16,28,8,20, so the b128 activation reads are bank-conflict free.
    auto& s_pack = sm.pack;
    auto& s_act = sm.act;

    const uint32_t lane32 = tid & 31u;
    if constexpr (kFuseQ) {
        // Cooperative Q8 quantise of fr[dim] straight into the padded codec staging (stripe for routed Q3,
        // nibble for shared W4). 512 threads = 16 half-waves; each half-wave owns one 32-element block.
        GPtr<const float> xp = gptr<const float>(a.x);
        uint8_t* spb = reinterpret_cast<uint8_t*>(s_pack);
        const uint32_t hw = tid >> 5;
#pragma unroll 1
        for (uint32_t blk = hw, bytes = (hw << 5) + (hw << 4); blk < nblk; blk += half_waves, bytes += half_waves * 48u) {
            const float v = xp[blk * 32u + lane32];
            const float mx = max32(fabsf(v));
            const float inv = k7_q8_inv(mx);
            const int32_t code = k7_q8_round(v, inv);
            const int32_t isum = sum32_i32(code);
            const uint32_t p = shared ? k7_perm_nibble(lane32) : k7_perm_stripe(lane32);
            const uint32_t off = kUltra ? bytes : blk * 48u;
            spb[off + p] = static_cast<uint8_t>(code);
            if (lane32 == 0u) {
                s_pack[(off >> 2) + 8u] = __float_as_uint(k7_q8_scale(mx));
                s_pack[(off >> 2) + 9u] = static_cast<uint32_t>(isum);
            }
        }
    } else {
        // Stage x once in this slot's codec order (stripe for Q3 routed, nibble for W4 shared).
        const uint32_t nwords = nblk * 8u;
        GPtr<const uint8_t> xp = gptr<const uint8_t>(a.xq);
        for (uint32_t w = tid; w < nwords; w += 512u) {
            const uint32_t b = w >> 3;
            const uint32_t j = w & 7u;
            uint32_t e0, e1, e2, e3;
            if (shared) {
                const uint32_t base = 8u * (j >> 1) + (j & 1u);
                e0 = base; e1 = base + 2u; e2 = base + 4u; e3 = base + 6u;
            } else {
                const uint32_t base = (j & 3u) + (j >= 4u ? 16u : 0u);
                e0 = base; e1 = base + 4u; e2 = base + 8u; e3 = base + 12u;
            }
            const uint32_t off = b * 32u;
            const uint32_t p0 = xp[off + e0], p1 = xp[off + e1], p2 = xp[off + e2], p3 = xp[off + e3];
            s_pack[b * 12u + j] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
        }
        if (tid < nblk) {
            s_pack[tid * 12u + 8u] = __float_as_uint(gptr<const float>(a.xs)[tid]);
            s_pack[tid * 12u + 9u] = static_cast<uint32_t>(gptr<const int32_t>(a.xsum)[tid]);
        }
    }
    __syncthreads();

    // 512 threads = 16 half-waves of 32 lanes.  Each half-wave owns two of the 32 output rows and sweeps
    // the full K dimension with 32 lanes per row: one block (12 B Q3 / 16 B W4) per lane, so every MUBUF
    // request is a contiguous 384 B (Q3) / 512 B (W4) stripe instead of an 8-lane 96 B fragment.
    // Doubling the block (8 waves / 2 per SIMD) fills the grid to ~6 waves/SIMD across the 60 MI50 CUs.
    const uint32_t half = tid >> 5;
    const uint32_t ridx0 = half * rows_per_half;
    const uint4* sb4 = reinterpret_cast<const uint4*>(s_pack);

#if defined(VJ_DS41_K7_ULTRA_ENTRIES)
    if constexpr (kUltra) {
        if (shared) ultra_gu_rows<true>(a, oblk * 32u + ridx0, nblk, lane32, ridx0, 0u, s_pack, s_act);
        else        ultra_gu_rows<false>(a, oblk * 32u + ridx0, nblk, lane32, ridx0, eid, s_pack, s_act);
    } else
#endif
    if (shared) {
        const uint32_t code_bytes = nblk * 16u;
        const __amdgpu_buffer_rsrc_t rs_g = make_srd(a.sh_gate_img);
        const __amdgpu_buffer_rsrc_t rs_u = make_srd(a.sh_up_img);
#pragma unroll 1
        for (uint32_t e = 0u; e < rows_per_half; ++e) {
            const uint32_t ridx = ridx0 + e;
            uint32_t roff = (oblk * 32u + ridx) * a.w4_stride;
            if constexpr (kVerifyShared || Threads == 256)
                asm("v_mul_u32_u24 %0, %1, %2" : "=v"(roff) : "v"(oblk*32u+ridx), "s"(a.w4_stride));
            float gv = 0.0f;
            // Gate then up as two single-stream passes keeps the register file <= 40 VGPR
            // (3 work-groups / 6 waves per SIMD on 512 threads) while each stripe streams a full 512 B.
#pragma unroll 1
            for (uint32_t phase = 0u; phase < 2u; ++phase) {
                const __amdgpu_buffer_rsrc_t rs = (phase == 0u) ? rs_g : rs_u;
                float acc = 0.0f;
                uint32_t b = lane32;
                uint4 wc = make_uint4(0u, 0u, 0u, 0u);
                uint32_t mc = 0u;
                if (b < nblk) {
                    wc = shared_codes<kVerifyShared>(rs, roff + b * 16u);
                    mc = ld_b16<3u>(rs, roff + code_bytes + b * 2u);
                }
                #pragma unroll 1
                while (b < nblk) {
                    const uint32_t bn = b + 32u;
                    uint4 wn = wc;
                    uint32_t mn = mc;
                    if (bn < nblk) {
                        wn = shared_codes<kVerifyShared>(rs, roff + bn * 16u);
                        mn = ld_b16<3u>(rs, roff + code_bytes + bn * 2u);
                    }
                    int32_t dg = dot_q4_bias_lo(wc, sb4[3u * b]);
                    asm volatile("" ::: "memory");
                    dg = dot_q4_bias_hi(wc, sb4[3u * b + 1u], dg);
                    asm volatile("" ::: "memory");
                    const uint2 xm = *reinterpret_cast<const uint2*>(&s_pack[b * 12u + 8u]);
                    const float xs = __uint_as_float(xm.x);
                    dg -= 8 * static_cast<int32_t>(xm.y);
                    acc = fmaf(h2f(mc) * xs, static_cast<float>(dg), acc);
                    wc = wn; mc = mn; b = bn;
                }
                const float rv = sum32(acc);
                if (phase == 0u) {
                    gv = rv;
                } else if (lane32 == 0u) {
                    s_act[ridx] = k7_swiglu(gv, rv, a.swiglu_limit);
                }
            }
        }
    } else {
        const uint32_t code_bytes = nblk * 12u;
        const __amdgpu_buffer_rsrc_t rs_g = make_srd(a.gate_img + static_cast<uint64_t>(eid) * a.expert_stride);
        const __amdgpu_buffer_rsrc_t rs_u = make_srd(a.up_img + static_cast<uint64_t>(eid) * a.expert_stride);
#pragma unroll 1
        for (uint32_t e = 0u; e < 2u; ++e) {
            const uint32_t ridx = ridx0 + e;
            const uint32_t roff = (oblk * 32u + ridx) * a.q3_stride;
            float gv = 0.0f;
#pragma unroll 1
            for (uint32_t phase = 0u; phase < 2u; ++phase) {
                const __amdgpu_buffer_rsrc_t rs = (phase == 0u) ? rs_g : rs_u;
                float acc = 0.0f;
                uint32_t b = lane32;
                u32x3 wc = {0u, 0u, 0u};
                uint32_t mc = 0u;
                if (b < nblk) {
                    wc = ld_b96<3u>(rs, roff + b * 12u);
                    mc = ld_b32<3u>(rs, roff + code_bytes + (b >> 1) * 4u);
                }
                #pragma unroll 1
                while (b < nblk) {
                    const uint32_t bn = b + 32u;
                    u32x3 wn = wc;
                    uint32_t mn = mc;
                    if (bn < nblk) {
                        wn = ld_b96<3u>(rs, roff + bn * 12u);
                        mn = ld_b32<3u>(rs, roff + code_bytes + (bn >> 1) * 4u);
                    }
                    int32_t dot = dot_q3_lo(wc.x, wc.z, sb4[3u * b]);
                    asm volatile("" ::: "memory");
                    dot = dot_q3_hi(wc.y, wc.z, sb4[3u * b + 1u], dot);
                    asm volatile("" ::: "memory");
                    const uint2 xm = *reinterpret_cast<const uint2*>(&s_pack[b * 12u + 8u]);
                    const float xs = __uint_as_float(xm.x);
                    const int32_t xsum = static_cast<int32_t>(xm.y);
                    const float sc = h2f(mc & 0xFFFFu);
                    const float zp = h2f(mc >> 16);
                    acc = fmaf(sc * xs, static_cast<float>(dot) - zp * static_cast<float>(xsum), acc);
                    wc = wn; mc = mn; b = bn;
                }
                const float rv = sum32(acc);
                if (phase == 0u) {
                    gv = rv;
                } else if (lane32 == 0u) {
                    s_act[ridx] = k7_swiglu(gv, rv, a.swiglu_limit);
                }
            }
        }
    }
    __syncthreads();

    const float v = s_act[lane32];
    const float mx = max32(fabsf(v));
    const float scale = k7_q8_scale(mx);
    const float inv = k7_q8_inv(mx);
    const int32_t code = k7_q8_round(v, inv);
    const int32_t isum = sum32_i32(code);
    if (tid < 32u) {
        const uint32_t p = shared ? k7_perm_nibble(tid) : k7_perm_stripe(tid);
        gptr<int8_t>(a.eaq)[static_cast<uint64_t>(slot) * inter + oblk * 32u + p] = static_cast<int8_t>(code);
        if (tid == 0u) {
            const uint64_t oi = static_cast<uint64_t>(slot) * nblk_out + oblk;
            gptr<float>(a.eas)[oi] = scale;
            gptr<int32_t>(a.easum)[oi] = isum;
        }
    }
}

template <bool kFuseQ, typename Args, bool kUltra = false, bool kSharedOnly = false, bool kVerifyShared = false>
VJ_K7_DEV void gu_body(const Args& a) {
    __shared__ GuLds sm;
    gu_impl<kFuseQ, Args, kUltra, kSharedOnly, kVerifyShared, 512>(a, blockIdx.x, sm);
}

// ------------------------------------------------------------------------------------------------
// 1b: Down + combine + direct_push_3 epilogue (grid = ceil(ar.rows / ar.tile_rows), block = 1024)
// ------------------------------------------------------------------------------------------------
VJ_K7_DEV void load_rx3(const GPtr<const uint32_t> p0, const GPtr<const uint32_t> p1,
                        const GPtr<const uint32_t> p2, uint32_t& w0, uint32_t& w1, uint32_t& w2) {
    // Tracked shared loader (ops/kernels/vj_bar0_direct_push.hiph): glc slc, never served from L1. The in-kernel inline asm this
    // replaces tripped tools/vj_strict_gate.py's banned-inline-asm scan; the three loads are now issued one after the other.
    w0 = vegajet::bar0::load_nt4(reinterpret_cast<uint64_t>(p0));
    w1 = vegajet::bar0::load_nt4(reinterpret_cast<uint64_t>(p1));
    w2 = vegajet::bar0::load_nt4(reinterpret_cast<uint64_t>(p2));
}

struct alignas(16) K7DownSmem {
    // Raw M=1 K7 uses inter=768 (24 Q8 blocks); 32 blocks keeps LDS <= 13.4 KiB
    // and still covers inter up to 1024 while fitting two work-groups per CU.
    uint32_t s_pack[7u * 32u * 12u];
    float sed[7][88];
    int32_t s_idx[6];
    float s_w[6];
    float s_post[4];
    float s_comb[16];
};

VJ_K7_DEV float q3_accum_lds(float acc, uint4 w, uint32_t m, const uint4* spk4,
                            const uint32_t* s_pack, uint32_t idx) {
    const uint4 lo = spk4[idx * 3u];
    const uint4 hi = spk4[idx * 3u + 1u];
    const uint2 xm = *reinterpret_cast<const uint2*>(&s_pack[idx * 12u + 8u]);
    int32_t dot = dot_q3_lo(w.x, w.z, lo);
    dot = dot_q3_hi(w.y, w.z, hi, dot);
    const float sc = h2f(m & 0xFFFFu);
    const float zp = h2f(m >> 16);
    const float xs = __uint_as_float(xm.x);
    const int32_t xsum = static_cast<int32_t>(xm.y);
    return fmaf(sc * xs, static_cast<float>(dot) - zp * static_cast<float>(xsum), acc);
}

VJ_K7_DEV float q4_accum_lds(float acc, uint4 w, uint32_t m, const uint4* spk4,
                            const uint32_t* s_pack, uint32_t idx) {
    const uint4 lo = spk4[idx * 3u];
    const uint4 hi = spk4[idx * 3u + 1u];
    const uint2 xm = *reinterpret_cast<const uint2*>(&s_pack[idx * 12u + 8u]);
    int32_t dot = dot_q4_bias_lo(w, lo);
    dot = dot_q4_bias_hi(w, hi, dot);
    dot -= 8 * static_cast<int32_t>(xm.y);
    const float sc = h2f(m);
    const float xs = __uint_as_float(xm.x);
    return fmaf(sc * xs, static_cast<float>(dot), acc);
}

// The 40-register boundary and compute probe cannot keep three weights
// live. The boundary also holds a peer table, so load one block at a time.
template <bool kUltra = false, bool kComputeOnly = false, bool kFitq = false, bool kPair = false,
          bool kShortPipeline = false, class Args>
VJ_K7_DEV bool down_body_with_ar(const Args& a, K7DownSmem& sm, const ArTileDesc& ar) {
    const uint32_t tid = threadIdx.x;
    const uint32_t nblk = a.inter >> 5;
    constexpr uint32_t kDownMaxNblk = 32u;
    if (a.inter == 0u || (a.inter & 31u) != 0u || nblk > kDownMaxNblk || a.experts == 0u ||
        ar.tile_rows == 0u || ar.tile_rows > 88u || (ar.tile_rows & 7u) != 0u || ar.rows == 0u ||
        a.eaq == 0ull || a.eas == 0ull || a.easum == 0ull || a.idx == 0ull || a.w == 0ull ||
        (a.hc != 0ull && (a.post == 0ull || a.comb == 0ull))) {
        if (tid == 0u) mark_status(a.status);
        return false;
    }
    if (!kComputeOnly && !vegajet::bar0::direct_push_3(ar, 0u, ar.rows, 0u)) {
        if (tid == 0u) mark_status(a.status);
        return false;
    }
    const uint32_t tile = blockIdx.x;
    const uint32_t tile_rows = ar.tile_rows;
    const uint32_t r0 = tile * tile_rows;
    if (r0 >= ar.rows) return false;
    const uint32_t r_end = (r0 + tile_rows < ar.rows) ? (r0 + tile_rows) : ar.rows;
    const uint32_t valid_rows = r_end - r0;
    const uint32_t q3_code_bytes = nblk * 12u;
    const uint32_t w4_code_bytes = nblk * 16u;
    const uint32_t total_blocks = 7u * nblk;

    // Padded LDS activation blocks (48 B: 32 B pre-permuted codes + f32 scale + i32 sum + pad), stride 12 words
    // for the same conflict-free bank mapping as gu.  Staged once per work-group instead of 88 global row loads.
    uint32_t* s_pack = sm.s_pack;
    float (*sed)[88] = sm.sed;
    int32_t* s_idx = sm.s_idx;
    float* s_w = sm.s_w;
    float* s_post = sm.s_post;
    float* s_comb = sm.s_comb;

    const uint32_t wave = tid >> 6;
    const uint32_t lane64 = tid & 63u;
    const uint32_t roww = lane64 >> 3;
    const uint32_t klane = lane64 & 7u;

    GPtr<const uint4> eaq4 = gptr<const uint4>(a.eaq);
    GPtr<const float> easp = gptr<const float>(a.eas);
    GPtr<const int32_t> easump = gptr<const int32_t>(a.easum);
    GPtr<const int32_t> idxp = gptr<const int32_t>(a.idx);
    GPtr<const float> wp = gptr<const float>(a.w);
    uint4* spk4 = reinterpret_cast<uint4*>(s_pack);

    // Issue every prologue load before the first LDS store; one wait covers
    // the scalar, activation-code and scale/sum batches together.
    int32_t idx_v = 0;
    float w_v = 0.0f;
    if (tid < 6u) {
        idx_v = idxp[tid];
        w_v = wp[tid];
    }
    float post_v = 0.0f, comb_v = 0.0f;
    const bool hc_on = (a.hc != 0ull);
    if (hc_on) {
        if (tid < 4u) post_v = ld_nt_f32(gptr<const float>(a.post) + tid);
        if (tid < 16u) comb_v = ld_nt_f32(gptr<const float>(a.comb) + tid);
    }
    const uint32_t code_count = total_blocks * 2u;
    const bool do_code = (tid < code_count) && (!kFitq || tid >= 12u*nblk);
    const bool do_meta = (tid < total_blocks) && (!kFitq || tid >= 6u*nblk);
    uint4 code_v = make_uint4(0u, 0u, 0u, 0u);
    if (do_code) code_v = eaq4[tid];
    uint32_t eas_v = 0u, easum_v = 0u;
    if (do_meta) {
        eas_v = __float_as_uint(easp[tid]);
        easum_v = static_cast<uint32_t>(easump[tid]);
    }
    // Group all prologue loads before the first LDS store (compiler dependency only).
    asm volatile("" :: "v"(static_cast<uint32_t>(idx_v)), "v"(__float_as_uint(w_v)),
                       "v"(__float_as_uint(post_v)), "v"(__float_as_uint(comb_v)),
                       "v"(__builtin_bit_cast(u32x4, code_v)), "v"(eas_v), "v"(easum_v));
    if (tid < 6u) {
        s_idx[tid] = idx_v;
        s_w[tid] = w_v;
    }
    if (hc_on) {
        if (tid < 4u) s_post[tid] = post_v;
        if (tid < 16u) s_comb[tid] = comb_v;
    }
    if (do_code) {
        const uint32_t idx = tid >> 1;
        const uint32_t half = tid & 1u;
#if defined(VJ_DS41_K7_ULTRA_ENTRIES)
        if constexpr (kUltra) spk4[ultra_triple(idx) + half] = code_v;
        else
#endif
        spk4[idx * 3u + half] = code_v;
    }
    if (do_meta) {
        uint32_t off;
#if defined(VJ_DS41_K7_ULTRA_ENTRIES)
        if constexpr (kUltra) off = ultra_triple(tid) << 2;
        else
#endif
        off = tid * 12u;
        s_pack[off + 8u] = eas_v;
        s_pack[off + 9u] = easum_v;
    }
    __syncthreads();

    const uint32_t nblock_tile = tile_rows >> 3;
    static_assert(!kPair || kFitq);
    // Scalar FITQ: 11 waves own the unchanged W4 dot products. The other
    // five gather 6 x 44 adjacent row pairs, not 66 sparse eight-lane loads.
    // Keep the LDS rounding point and the original ordered reduction below.
    if constexpr (kPair) {
        const uint32_t p = tid - 11u * 64u;
        if (p < 6u * 44u) {
            const uint32_t slot = p / 44u, row = (p % 44u) * 2u;
            if (row < valid_rows) {
                const int32_t id = s_idx[slot];
                const float weight = s_w[slot];
                float lo = 0.f, hi = 0.f;
                if (k7_slot_active(id, weight)) {
                    if (static_cast<uint32_t>(id) >= a.experts) mark_status(a.status);
                    else {
                        const auto src = gptr<const float>(a.down_img) + slot * ar.rows + r0 + row;
                        lo = src[0] * weight;
                        hi = src[1] * weight;
                    }
                }
                sed[slot][row] = lo;
                sed[slot][row + 1] = hi;
            }
        }
    }
    const uint32_t total_units = kPair ? nblock_tile : 7u * nblock_tile;
    #pragma nounroll
    for (uint32_t unit = wave; unit < total_units; unit += 16u) {
        const uint32_t u = kUltra ? __builtin_amdgcn_readfirstlane(unit) : unit;
        const uint32_t slot = kPair ? 6u : u % 7u;
        const uint32_t blk8 = kPair ? u : u / 7u;
        const uint32_t local_row = (blk8 << 3) + roww;
        if (local_row >= valid_rows) continue;
        const uint32_t gr = r0 + local_row;
        const uint32_t slot_base = slot * nblk;
        float acc = 0.0f;
        if (slot < 6u) {
            const int32_t eid_raw = s_idx[slot];
            const float rw = uniform_f32(s_w[slot]);
            if (!k7_slot_active(eid_raw, rw)) {
                // VEGAJET_DS41_TOPP nucleus tail-skip: skip all down weight reads for the inactive slot; the
                // combine still sees a zero contribution.
                if (klane == 0u) sed[slot][local_row] = 0.0f;
                continue;
            }
            const uint32_t eid = static_cast<uint32_t>(eid_raw);
            if (eid >= a.experts) {
                if (lane64 == 0u) mark_status(a.status);
                continue;
            }
            if constexpr (kFitq) {
                // The indexed GEMV + inverse already produced one local FP32 row per slot.
                if (!klane) sed[slot][local_row] = gptr<const float>(a.down_img)[slot * ar.rows + gr] * rw;
                continue;
            }
            const uint64_t base = a.down_img + static_cast<uint64_t>(eid) * a.expert_stride;
            const __amdgpu_buffer_rsrc_t rs = make_srd(base);
            const uint32_t roff = gr * a.q3_stride;
#if defined(VJ_DS41_K7_ULTRA_ENTRIES)
            if constexpr (kUltra) {
                acc = ultra_stream<false, 8u>(rs, roff, nblk, klane, ultra_triple(slot_base) << 4, s_pack);
            } else
#endif
            if constexpr (kShortPipeline && !kComputeOnly) {
#pragma nounroll
                for (uint32_t b = klane; b < nblk; b += 8u) {
                    const uint4 w = ld_b128<3u>(rs, roff + b * 12u);
                    const uint32_t m = ld_b32<3u>(rs, roff + q3_code_bytes + (b >> 1) * 4u);
                    acc = q3_accum_lds(acc, w, m, spk4, s_pack, slot_base + b);
                }
            } else if (!kShortPipeline && nblk == 24u) {
                // Raw M=1 geometry: each klane owns exactly 3 K blocks. Issue all
                // three dwordx4 weights and their pair-scale words together, then
                // consume in the original b=klane, +8, +16 FMA order.
                const uint32_t b0 = klane, b1 = klane + 8u, b2 = klane + 16u;
                const uint4 w0 = ld_b128<3u>(rs, roff + b0 * 12u);
                const uint4 w1 = ld_b128<3u>(rs, roff + b1 * 12u);
                const uint4 w2 = ld_b128<3u>(rs, roff + b2 * 12u);
                const uint32_t m0 = ld_b32<3u>(rs, roff + q3_code_bytes + (b0 >> 1) * 4u);
                const uint32_t m1 = ld_b32<3u>(rs, roff + q3_code_bytes + (b1 >> 1) * 4u);
                const uint32_t m2 = ld_b32<3u>(rs, roff + q3_code_bytes + (b2 >> 1) * 4u);
                asm volatile("" :: "v"(__builtin_bit_cast(u32x4, w0)), "v"(__builtin_bit_cast(u32x4, w1)),
                                   "v"(__builtin_bit_cast(u32x4, w2)), "v"(m0), "v"(m1), "v"(m2));
                acc = q3_accum_lds(acc, w0, m0, spk4, s_pack, slot_base + b0);
                acc = q3_accum_lds(acc, w1, m1, spk4, s_pack, slot_base + b1);
                acc = q3_accum_lds(acc, w2, m2, spk4, s_pack, slot_base + b2);
            } else {
                uint32_t b = klane;
                uint4 wc = make_uint4(0u, 0u, 0u, 0u);
                uint32_t mc = 0u;
                if (b < nblk) {
                    wc = ld_b128<3u>(rs, roff + b * 12u);
                    mc = ld_b32<3u>(rs, roff + q3_code_bytes + (b >> 1) * 4u);
                }
                #pragma unroll 1
                while (b < nblk) {
                    const uint32_t bn = b + 8u;
                    uint4 wn = wc;
                    uint32_t mn = mc;
                    if (bn < nblk) {
                        wn = ld_b128<3u>(rs, roff + bn * 12u);
                        mn = ld_b32<3u>(rs, roff + q3_code_bytes + (bn >> 1) * 4u);
                    }
                    acc = q3_accum_lds(acc, wc, mc, spk4, s_pack, slot_base + b);
                    wc = wn; mc = mn; b = bn;
                }
            }
            const float r8 = sum8(acc) * rw;
            if (klane == 0u) sed[slot][local_row] = r8;
        } else {
            const __amdgpu_buffer_rsrc_t rs = make_srd(a.sh_down_img);
            const uint32_t roff = gr * a.w4_stride;
#if defined(VJ_DS41_K7_ULTRA_ENTRIES)
            if constexpr (kUltra) {
                acc = ultra_stream<true, 8u>(rs, roff, nblk, klane, ultra_triple(slot_base) << 4, s_pack);
            } else
#endif
            if constexpr (kShortPipeline && !kComputeOnly) {
#pragma nounroll
                for (uint32_t b = klane; b < nblk; b += 8u) {
                    const uint4 w = ld_b128<3u>(rs, roff + b * 16u);
                    const uint32_t m = ld_b16<3u>(rs, roff + w4_code_bytes + b * 2u);
                    acc = q4_accum_lds(acc, w, m, spk4, s_pack, slot_base + b);
                }
            } else if (!kShortPipeline && nblk == 24u) {
                const uint32_t b0 = klane, b1 = klane + 8u, b2 = klane + 16u;
                const uint4 w0 = ld_b128<3u>(rs, roff + b0 * 16u);
                const uint4 w1 = ld_b128<3u>(rs, roff + b1 * 16u);
                const uint4 w2 = ld_b128<3u>(rs, roff + b2 * 16u);
                const uint32_t m0 = ld_b16<3u>(rs, roff + w4_code_bytes + b0 * 2u);
                const uint32_t m1 = ld_b16<3u>(rs, roff + w4_code_bytes + b1 * 2u);
                const uint32_t m2 = ld_b16<3u>(rs, roff + w4_code_bytes + b2 * 2u);
                asm volatile("" :: "v"(__builtin_bit_cast(u32x4, w0)), "v"(__builtin_bit_cast(u32x4, w1)),
                                   "v"(__builtin_bit_cast(u32x4, w2)), "v"(m0), "v"(m1), "v"(m2));
                acc = q4_accum_lds(acc, w0, m0, spk4, s_pack, slot_base + b0);
                acc = q4_accum_lds(acc, w1, m1, spk4, s_pack, slot_base + b1);
                acc = q4_accum_lds(acc, w2, m2, spk4, s_pack, slot_base + b2);
            } else {
                uint32_t b = klane;
                uint4 wc = make_uint4(0u, 0u, 0u, 0u);
                uint32_t mc = 0u;
                if (b < nblk) {
                    wc = ld_b128<3u>(rs, roff + b * 16u);
                    mc = ld_b16<3u>(rs, roff + w4_code_bytes + b * 2u);
                }
                #pragma unroll 1
                while (b < nblk) {
                    const uint32_t bn = b + 8u;
                    uint4 wn = wc;
                    uint32_t mn = mc;
                    if (bn < nblk) {
                        wn = ld_b128<3u>(rs, roff + bn * 16u);
                        mn = ld_b16<3u>(rs, roff + w4_code_bytes + bn * 2u);
                    }
                    acc = q4_accum_lds(acc, wc, mc, spk4, s_pack, slot_base + b);
                    wc = wn; mc = mn; b = bn;
                }
            }
            const float r8 = sum8(acc);
            if (klane == 0u) sed[6u][local_row] = r8;
        }
    }
    __syncthreads();

    bool invalid_wire = false;
    const uint32_t npairs = valid_rows >> 1;
    if (tid < npairs) {
        const uint32_t rl = tid << 1;
        const float v0 = k7_combine7(sed[0][rl], sed[1][rl], sed[2][rl], sed[3][rl], sed[4][rl], sed[5][rl], sed[6][rl]);
        const float v1 = k7_combine7(sed[0][rl + 1u], sed[1][rl + 1u], sed[2][rl + 1u], sed[3][rl + 1u],
                                     sed[4][rl + 1u], sed[5][rl + 1u], sed[6][rl + 1u]);
        if constexpr (kComputeOnly) {
            gptr<float>(ar.out)[r0 + rl] = v0;
            gptr<float>(ar.out)[r0 + rl + 1u] = v1;
        } else {
            invalid_wire = !vegajet::bar0::push_pair_3(ar, r0 + rl, v0, v1);
        }
    }
    if constexpr (kComputeOnly) return true;
    // tile_rows <= 88 above: all 44 producers belong to the leader's gfx906 wave.
    // Only the leader consumes this vote; publish_and_wait broadcasts via LDS.
    const bool reject = kFitq && __any(invalid_wire);
    if (!vegajet::bar0::publish_and_wait<kUltra>(ar, tile, tid, reinterpret_cast<uint32_t*>(a.status), reject)) return false;

    const uint32_t pairs_row = ar_row_stride(ar) >> 1;
    const uint64_t bank_p = static_cast<uint64_t>(ar.epoch & 1u) * ar.n * pairs_row;
    const GPtr<const uint32_t> rx = gptr<const uint32_t>(ar.rx) + bank_p;
    GPtr<float> outp = gptr<float>(ar.out);
    const bool hc_post = (a.hc != 0ull);
    const uint32_t hc_dim = ar.rows;
    GPtr<float> hcp = gptr<float>(a.hc);
    const uint32_t p0 = r0 >> 1, p1 = r_end >> 1;
    for (uint32_t p = p0 + tid; p < p1; p += 1024u) {
        // Nontemporal builtin loads let the compiler issue all three peer reads
        // together instead of three serial inline-asm waits.
        const uint32_t w0 = __builtin_nontemporal_load(rx + p);
        const uint32_t w1 = __builtin_nontemporal_load(rx + pairs_row + p);
        const uint32_t w2 = __builtin_nontemporal_load(rx + 2ull * pairs_row + p);
        asm volatile("" :: "v"(w0), "v"(w1), "v"(w2));
        const float f0 = k7_wire_reduce3(w0, w1, w2, 0u);
        const float f1 = k7_wire_reduce3(w0, w1, w2, 1u);
        outp[p * 2u] = f0;
        outp[p * 2u + 1u] = f1;
        if (!hc_post) continue;
        // Reduce a 2-row pair, then update the four hc streams while fo stays in registers. Rows are updated one
        // at a time: every residual of the row is loaded before any of its outputs is stored (aliasing contract),
        // and the loops stay rolled so the epilogue holds <= 40 VGPR alongside the 88-row streaming prologue.
#pragma unroll 1
        for (uint32_t e = 0u; e < 2u; ++e) {
            const uint32_t rr = (p << 1) + e;
            const float fv = e ? f1 : f0;
            float res[4];
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) res[j] = ld_nt_f32(hcp + static_cast<uint64_t>(j) * hc_dim + rr);
#pragma unroll 1
            for (uint32_t k = 0; k < 4u; ++k) {
                const float pk = s_post[k];
                const float c0 = s_comb[k], c1 = s_comb[4u + k], c2 = s_comb[8u + k], c3 = s_comb[12u + k];
                hcp[static_cast<uint64_t>(k) * hc_dim + rr] =
                    k7_hc_post_elem(fv, res[0], res[1], res[2], res[3], pk, c0, c1, c2, c3);
            }
        }
    }
    return true;
}

template<bool Ultra=false, bool Compute=false, bool Fitq=false, bool Pair=false>
VJ_K7_DEV bool down_body_impl(const vjds41spec::K7DownArgs& a, K7DownSmem& sm) {
    return down_body_with_ar<Ultra, Compute, Fitq, Pair, Compute>(a, sm, a.ar);
}
}  // namespace dev
}  // namespace ds41k7
}  // namespace vegajet

#ifndef VJ_DS41_K7_NO_ENTRIES
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_k7_quant(const vjds41spec::K7QuantArgs a) {
    vegajet::ds41k7::dev::quant_body(a);
    vegajet::bar0::drain_own_stores();
}

extern "C" __global__ __launch_bounds__(512, 3)
void vj_ds41_k7_gu(const vjds41spec::K7GuArgs a) {
    vegajet::ds41k7::dev::gu_body<false>(a);
    vegajet::bar0::drain_own_stores();
}

extern "C" __global__ __launch_bounds__(512, 3)
void vj_ds41_k7_gu_fused(const vjds41spec::K7GuFusedArgs a) {
    vegajet::ds41k7::dev::gu_body<true>(a);
    vegajet::bar0::drain_own_stores();
}

extern "C" __global__ __launch_bounds__(1024, 1)
void vj_ds41_k7_down(const vjds41spec::K7DownArgs a) {
    __shared__ vegajet::ds41k7::dev::K7DownSmem sm;
    (void)vegajet::ds41k7::dev::down_body_impl(a, sm);
    vegajet::bar0::drain_own_stores();
}
#endif  // VJ_DS41_K7_NO_ENTRIES

#undef VJ_K7_HD
#undef VJ_K7_DEV
#endif  // __HIP__ || __HIPCC__

#endif  // VJ_DS41_K7_MOE_HIP
