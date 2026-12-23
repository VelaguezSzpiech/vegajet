// SPDX-License-Identifier: AGPL-3.0-only
// Token-bucketed grouped-MoE prefill for the Q3_DOT8 (routed) + W4_DOT8 (shared) MoE codec, gfx906.
//
// A host-built CSR cuts each expert's routed selection list into tiles of T = 4 or 8 selections and
// appends one shared-expert bucket over all tokens. Every workgroup unit decodes an expert's weight
// blocks ONCE per tile and dots them against every selection of the tile (weight reuse = tile width):
//
//   vj_prefill_moe_q3_prep    f32 x -> Q8 codes in stripe order (Q3) and canonical/nibble order (W4),
//                             f32 scale + i32 code sum per 32 block
//   vj_prefill_moe_q3_gu4/8   gate + up + clamped SwiGLU + Q8 quant -> eaq/eas/easum
//   vj_prefill_moe_q3_dn4/8   down -> ed[sel][drows]
//   vj_prefill_moe_q3_combine out[m][d] = sum_j wts[m][j] * ed[slot_of[m][j]][d] (j ascending)
//
// Numerics per 32-weight block and selection:
//   Q3_DOT8: dot = sum_j sdot4(s[j], x[j])            (exact int32)
//            acc = fmaf(wscale * xs, float(dot) - wzero * float(xsum), acc)
//   W4_DOT8: acc = fmaf(wscale * xs, float(dot), acc) (no zero point)
// SwiGLU clamp: e = silu(min(g, L)) * clamp(u, -L, L) with L = swiglu_limit (10.0 for this geometry),
// evaluated in that exact order (clamp the gate before silu; silu is min(g,L)*sigmoid(min(g,L))).
// Every plane access is a tracked MUBUF buffer load/store (no AS0 flat ops, no direct-to-LDS loads).
#ifndef VJ_MOE_Q3_CPU_EMU
#include <hip/hip_runtime.h>
#endif
#include <stdint.h>
#ifdef __HIPCC__
#include <hip/hip_fp16.h>
#endif

#include "vj_moe_q3_grouped_abi.hpp"

using namespace vjq3;

namespace {

#ifdef __HIPCC__
#define DEV __device__ __forceinline__
#else
#define DEV inline
#endif

// ---- descriptor field offsets (GroupedQ3Desc, 256 B) ----------------------------------------------
enum : uint32_t {
    kOffGuW1 = 0, kOffGuW3 = 8, kOffShW1 = 16, kOffShW3 = 24, kOffDnW2 = 32, kOffShW2 = 40,
    kOffXqStripe = 48, kOffXqNibble = 56, kOffXs = 64, kOffXsum = 72,
    kOffIdx = 80, kOffWts = 88, kOffEaq = 96, kOffEas = 104,
    kOffEd = 112, kOffOut = 120,
    kOffExpertIds = 128, kOffTokenOff = 136, kOffTokenIdx = 144, kOffTokenWts = 152,
    kOffSlotOf = 160, kOffTileMeta = 168, kOffX = 176,
    kOffRelOffsets = 184,
    kOffGuRowStride = 192, kOffGuExpertStride = 196, kOffShGuStride = 200,
    kOffDnRowStride = 204, kOffDnExpertStride = 208, kOffShDnStride = 212,
    kOffDim = 216, kOffInter = 220, kOffDrows = 224, kOffTopK = 228,
    kOffExperts = 232, kOffNb = 236, kOffNtiles = 240, kOffTile = 244,
    kOffAflags = 248, kOffLimit = 252,
};

// ---- model-free scalar leaves (also emulated by the CPU test) -------------------------------------
DEV float h2f(uint32_t h16) {
#ifdef __HIPCC__
    // Hardware IEEE binary16 -> binary32 (v_cvt_f32_f16). Bit-identical to the branchy software decode below for
    // every non-NaN half (exhaustively checked, 63,490 patterns); the software form compiled to a 3-way divergent
    // exec-mask sequence (with a data-dependent denormal-normalisation loop) inside the per-block hot loops.
    return __half2float(__ushort_as_half(static_cast<uint16_t>(h16)));
#else
    const uint32_t sign = (h16 & 0x8000u) << 16;
    const uint32_t expo = (h16 >> 10) & 0x1Fu;
    const uint32_t mant = h16 & 0x3FFu;
    uint32_t bits;
    if (expo == 0u) {
        if (mant == 0u) bits = sign;
        else {
            uint32_t m = mant, e = 127u - 15u + 1u;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            bits = sign | (e << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (expo == 31u) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((expo + 127u - 15u) << 23) | (mant << 13);
    return __builtin_bit_cast(float, bits);
#endif
}
// Full-rate 24-bit unsigned multiply (v_mul_u32_u24_e32, 1 cycle) instead of quarter-rate v_mul_lo_u32 (4 cycles).
// REQUIRED at every call site: both operands must be < 2^24, because the instruction truncates each input to 24 bits.
// On gfx906 the 24x24->48 product low 32 is then identical to the full 32x32 low 32. Bounds are noted per use.
DEV uint32_t mul24(uint32_t a, uint32_t b) {
#ifdef __HIPCC__
    uint32_t r;
    asm("v_mul_u32_u24_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
#else
    return a * b;
#endif
}
DEV uint32_t bfi_m(uint32_t m, uint32_t a, uint32_t b) { return (m & a) | (~m & b); }
// Q3_DOT8 32-weight block -> 8 words of 4 unsigned 3-bit codes (bytes 0..7)
DEV void unpack_q3(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t s[8]) {
    const uint32_t M = 0x33333333u, F = 0x07070707u;
    const uint32_t p = bfi_m(M, w0, w2 << 2);
    const uint32_t q = bfi_m(M, w0 >> 2, w2 << 1);
    const uint32_t a = bfi_m(M, w1, w2);
    const uint32_t b = bfi_m(M, w1 >> 2, w2 >> 1);
    s[0] = p & F;
    s[1] = q & F;
    s[2] = (p >> 4) & F;
    s[3] = (q >> 4) & F;
    s[4] = a & F;
    s[5] = b & F;
    s[6] = (a >> 4) & F;
    s[7] = (b >> 4) & F;
}
// Expand 8 signed int4 nibbles of one code dword into two 4-byte int8 words.
DEV void expand_int4x8(uint32_t w, uint32_t& lo, uint32_t& hi) {
    uint32_t t = w & 0xFFFFu;
    uint32_t e0 = (t & 0xFu) | ((t & 0xF0u) << 4) | ((t & 0xF00u) << 8) | ((t & 0xF000u) << 12);
    uint32_t s0 = e0 & 0x08080808u;
    e0 |= (s0 << 1) | (s0 << 2) | (s0 << 3) | (s0 << 4);
    lo = e0;
    t = (w >> 16) & 0xFFFFu;
    uint32_t e1 = (t & 0xFu) | ((t & 0xF0u) << 4) | ((t & 0xF00u) << 8) | ((t & 0xF000u) << 12);
    uint32_t s1 = e1 & 0x08080808u;
    e1 |= (s1 << 1) | (s1 << 2) | (s1 << 3) | (s1 << 4);
    hi = e1;
}
// W4_DOT8 32-weight block (4 code dwords) -> 8 words of 4 signed int8 weights (canonical order)
DEV void unpack_w4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t s[8]) {
    expand_int4x8(w0, s[0], s[1]);
    expand_int4x8(w1, s[2], s[3]);
    expand_int4x8(w2, s[4], s[5]);
    expand_int4x8(w3, s[6], s[7]);
}
DEV uint32_t q3_stripe_pos(uint32_t e) { return ((e >= 16u ? 4u : 0u) + (e & 3u)) * 4u + ((e & 15u) >> 2); }
DEV float swiglu_clamped(float g, float u, float L) {
    const float gl = fminf(g, L);
    const float ul = fmaxf(-L, fminf(u, L));
#ifdef __HIPCC__
    const float a = gl * __builtin_amdgcn_rcp(1.0f + __expf(-gl));
#else
    const float a = gl / (1.0f + expf(-gl));
#endif
    return a * ul;
}

DEV int32_t sdot4(uint32_t a, uint32_t b, int32_t c) {
#ifdef __HIPCC__
    return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), c, false);
#else
    int32_t s = c;
    for (uint32_t k = 0; k < 4u; ++k)
        s += static_cast<int32_t>(static_cast<int8_t>((a >> (8u * k)) & 0xFFu)) *
             static_cast<int32_t>(static_cast<int8_t>((b >> (8u * k)) & 0xFFu));
    return s;
#endif
}

#ifdef __HIPCC__
// ---- MUBUF plane view (tracked buffer loads/stores, never AS0 flat) --------------------------------
struct Buf {
    __amdgpu_buffer_rsrc_t r;
    __device__ __forceinline__ explicit Buf(uint64_t va)
        : r(__builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(va), static_cast<short>(0), 0x7fffffff,
                                             0x00027000)) {}
    __device__ __forceinline__ uint32_t u32(uint32_t o) const {
        return __builtin_amdgcn_raw_buffer_load_b32(r, o, 0u, 0u);
    }
    __device__ __forceinline__ uint32_t u16(uint32_t o) const {
        return __builtin_amdgcn_raw_buffer_load_b16(r, o, 0u, 0u);
    }
    __device__ __forceinline__ uint32_t u8(uint32_t o) const {
        return __builtin_amdgcn_raw_buffer_load_b8(r, o, 0u, 0u);
    }
    __device__ __forceinline__ float f32(uint32_t o) const { return __uint_as_float(u32(o)); }
    __device__ __forceinline__ uint4 v4(uint32_t o) const {
        return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, o, 0u, 0u));
    }
    __device__ __forceinline__ void st32(uint32_t o, uint32_t v) const {
        __builtin_amdgcn_raw_buffer_store_b32(v, r, o, 0u, 0u);
    }
    __device__ __forceinline__ void stf32(uint32_t o, float v) const { st32(o, __float_as_uint(v)); }
    __device__ __forceinline__ void st8(uint32_t o, uint32_t v) const {
        __builtin_amdgcn_raw_buffer_store_b8(v, r, o, 0u, 0u);
    }
};
struct VArgs {
    uint64_t desc;
};
using CU32 = const uint32_t __attribute__((address_space(4)))*;
using CU64 = const uint64_t __attribute__((address_space(4)))*;
__device__ __forceinline__ uint32_t cu32(uint64_t b, uint32_t o) {
    return *reinterpret_cast<CU32>(b + o);
}
__device__ __forceinline__ uint64_t cu64(uint64_t b, uint32_t o) {
    return *reinterpret_cast<CU64>(b + o);
}
__device__ __forceinline__ float cf32(uint64_t b, uint32_t o) { return __uint_as_float(cu32(b, o)); }
// Pin a scalar constant into a VGPR: keeps the SGPR budget under the gfx906 104-register ceiling
// when a kernel keeps several MUBUF resource descriptors (4 SGPR each) live at once.
__device__ __forceinline__ uint32_t pin32(uint32_t x) {
    asm volatile("" : "+v"(x));
    return x;
}
__device__ __forceinline__ void refuse(uint64_t status_va, uint32_t bit) {
    if (threadIdx.x == 0u && status_va) {
        __amdgpu_buffer_rsrc_t r = __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(status_va),
                                                                     static_cast<short>(0), 0x7fffffff, 0x00027000);
        __builtin_amdgcn_raw_buffer_store_b32(bit, r, 0u, 0u, 0u);
    }
}
template <int PAT>
DEV float swz_f(float v) { return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), PAT)); }
DEV float red32_max(float v) {
    v = fmaxf(v, swz_f<0x401F>(v));
    v = fmaxf(v, swz_f<0x201F>(v));
    v = fmaxf(v, swz_f<0x101F>(v));
    v = fmaxf(v, swz_f<0x081F>(v));
    return fmaxf(v, swz_f<0x041F>(v));
}
DEV float red8_sum(float v) {
    v += swz_f<0x041F>(v);
    v += swz_f<0x081F>(v);
    return v + swz_f<0x101F>(v);
}
DEV float red4_sum(float v) {
    v += swz_f<0x041F>(v);
    return v + swz_f<0x081F>(v);
}
template <int PAT>
DEV int32_t swz_i(int32_t v) { return __builtin_amdgcn_ds_swizzle(v, PAT); }
DEV int32_t red32_sum_i(int32_t v) {
    v += swz_i<0x401F>(v);
    v += swz_i<0x201F>(v);
    v += swz_i<0x101F>(v);
    v += swz_i<0x081F>(v);
    return v + swz_i<0x041F>(v);
}
#endif  // __HIPCC__

}  // namespace

// ====================================================================================================
// prep: f32 x[M][dim] -> xq_stripe, xq_nibble (i8 codes), xs (f32), xsum (i32)
// ====================================================================================================
#ifndef VJ_MOE_TURBO_ONLY
extern "C" __global__ __launch_bounds__(128, 4) void vj_prefill_moe_q3_prep(Args a) {
#ifdef __HIPCC__
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 63u;
    const uint32_t half = lane >> 5;      // 0/1 -> 32-lane block group
    const uint32_t sub = lane & 31u;      // element in the 32-block
    const uint32_t wave = tid >> 6;       // 0..1
    const uint32_t grp = wave * 2u + half;
    const uint32_t M = a.M, dim = cu32(a.desc, kOffDim), nb = dim >> 5;
    if (M == 0u || M > kMaxM || dim == 0u || (dim % 256u) != 0u || gridDim.x == 0u) {
        refuse(a.status, 1u);
        return;
    }
    const uint32_t blocks = M * nb;
    const uint32_t g = blockIdx.x * 4u + grp;
    if (g >= blocks) return;
    // m < kMaxM <= 512, nb <= dim/32 <= 512, dim <= 16384: all mul24 operands are far below 2^24.
    const uint32_t m = g / nb, b = g - mul24(m, nb);
    const Buf rx(cu64(a.desc, kOffX));
    const Buf rqs(cu64(a.desc, kOffXqStripe));
    const Buf rqn(cu64(a.desc, kOffXqNibble));
    const Buf rxs(cu64(a.desc, kOffXs));
    const Buf rxsum(cu64(a.desc, kOffXsum));
    const float xv = rx.f32((mul24(m, dim) + b * 32u + sub) * 4u);
    const float amax = red32_max(fabsf(xv));
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const float d = amax * (1.0f / 127.0f);
    int32_t code = max(-127, min(127, __float2int_rn(xv * inv)));
    const uint32_t cb = code & 0xFFu;
    rqn.st8(mul24(m, dim) + b * 32u + sub, cb);
    rqs.st8(mul24(m, dim) + b * 32u + q3_stripe_pos(sub), cb);
    const int32_t isum = red32_sum_i(code);
    if (sub == 0u) {
        rxs.stf32((mul24(m, nb) + b) * 4u, d);
        rxsum.st32((mul24(m, nb) + b) * 4u, static_cast<uint32_t>(isum));
    }
#endif
}

// ====================================================================================================
// gate + up + SwiGLU + Q8 quant (bucketed tiles)
// ====================================================================================================
#ifdef __HIPCC__
namespace {

// Load one 32-weight block of an expert row for either codec. Returns wscale and wzero.
template <bool kW4>
__device__ __forceinline__ void decode_weight_block(const Buf& wplane, uint32_t row_base, uint32_t K,
                                                    uint32_t b, uint32_t s[8], float& wscale, float& wzero) {
    const uint32_t codes_base = row_base;
    if constexpr (kW4) {
        const uint32_t o = codes_base + b * 16u;
        unpack_w4(wplane.u32(o), wplane.u32(o + 4u), wplane.u32(o + 8u), wplane.u32(o + 12u), s);
        const uint32_t meta_base = row_base + K / 2u;
        wscale = h2f(wplane.u16(meta_base + b * 2u));
        wzero = 0.0f;
    } else {
        const uint32_t o = codes_base + b * 12u;
        unpack_q3(wplane.u32(o), wplane.u32(o + 4u), wplane.u32(o + 8u), s);
        const uint32_t meta_base = row_base + (K * 3u) / 8u;
        const uint32_t meta = wplane.u32(meta_base + (b >> 1) * 4u);
        wscale = h2f(meta & 0xFFFFu);
        wzero = h2f(meta >> 16);
    }
}

template <uint32_t MAXT>
__device__ __forceinline__ void gu_impl(Args a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t rowl = tid >> 3;   // 0..31 rows per block
    const uint32_t sub8 = tid & 7u;   // 8 lanes per row
    const uint32_t M = a.M;
    const uint32_t dim = cu32(a.desc, kOffDim), inter = cu32(a.desc, kOffInter);
    const uint32_t ntiles = cu32(a.desc, kOffNtiles), tile_w = cu32(a.desc, kOffTile);
    const uint32_t gu_row = cu32(a.desc, kOffGuRowStride), gu_exp = cu32(a.desc, kOffGuExpertStride);
    const uint32_t sh_row = cu32(a.desc, kOffShGuStride);
    const float L = cf32(a.desc, kOffLimit);
    if (M == 0u || M > kMaxM || dim == 0u || (dim % 256u) != 0u || inter == 0u || (inter % 32u) != 0u ||
        ntiles == 0u || gridDim.x == 0u || !(L > 0.0f) || (tile_w != kTile4 && tile_w != kTile8)) {
        refuse(a.status, 1u);
        return;
    }
    const uint64_t w1_va = cu64(a.desc, kOffGuW1), w3_va = cu64(a.desc, kOffGuW3);
    const uint64_t sh1_va = cu64(a.desc, kOffShW1), sh3_va = cu64(a.desc, kOffShW3);
    const uint64_t qst_va = cu64(a.desc, kOffXqStripe), qnb_va = cu64(a.desc, kOffXqNibble);
    const Buf rxs(cu64(a.desc, kOffXs)), rxsum(cu64(a.desc, kOffXsum));
    const Buf rexp(cu64(a.desc, kOffExpertIds)), rtok(cu64(a.desc, kOffTokenIdx));
    const Buf rmeta(cu64(a.desc, kOffTileMeta));
    const uint64_t act_va = cu64(a.desc, kOffEaq);
    const uint32_t off_eas = cu32(a.desc, kOffRelOffsets);
    const Buf ract(act_va);
    __shared__ float s_g[32][8];
    __shared__ float s_ea[32][8];
    // Per-selection activation bases, staged once per tile: x code row base (token * dim) and x scale/sum row
    // base (token * nblocks * 4). Replaces a per-b-iteration rtok load + 2 quarter-rate v_mul_lo_u32 per selection.
    __shared__ uint32_t s_xab[8];
    __shared__ uint32_t s_xsb[8];
    const uint32_t nblocks = dim >> 5;
    const uint32_t nb_inter = inter >> 5;

    for (uint32_t ti = blockIdx.x; ti < ntiles; ti += gridDim.x) {
        const uint32_t tbase = ti * 16u;
        const uint32_t bucket = rmeta.u32(tbase);
        const uint32_t sel0 = rmeta.u32(tbase + 4u);
        const uint32_t cnt = rmeta.u32(tbase + 8u);
        const bool shared = (rmeta.u32(tbase + 12u) & 1u) != 0u;
        if (cnt == 0u || cnt > MAXT || cnt > tile_w) {
            refuse(a.status, 1u);
            return;
        }
        const uint32_t eid = shared ? 0u : rexp.u32(bucket * 4u);
        const Buf rxq(shared ? qnb_va : qst_va);
        if (tid < MAXT) {
            // mv0 < M <= kMaxM (512), dim <= 16384, nblocks*4 = dim/8 <= 2048: mul24 operands < 2^24.
            const uint32_t mv0 = (tid < cnt) ? rtok.u32((sel0 + tid) * 4u) : 0u;
            s_xab[tid] = mul24(mv0, dim);
            s_xsb[tid] = mul24(mv0, nblocks * 4u);
        }
        __syncthreads();

        for (uint32_t row0 = 0u; row0 < inter; row0 += 32u) {
            const uint32_t row = row0 + rowl;
            // row < inter <= 16384, sh_row/gu_row <= w4/q3_row_bytes(16384) <= 9216: row*stride is mul24-safe.
            // eid * gu_exp is kept as v_mul_lo_u32: gu_expert_stride can exceed 2^24 for the widest legal shapes.
            const uint32_t row_base = shared ? mul24(row, sh_row) : eid * gu_exp + mul24(row, gu_row);
            // pass 0 = gate (w1) -> s_g; pass 1 = up (w3) -> clamp SwiGLU -> s_ea
#pragma unroll 1
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                float acc[MAXT];
#pragma unroll
                for (uint32_t t = 0; t < MAXT; ++t) acc[t] = 0.0f;
                const Buf wp(shared ? (pass == 0u ? sh1_va : sh3_va) : (pass == 0u ? w1_va : w3_va));
                for (uint32_t b = sub8; b < nblocks; b += 8u) {
                    uint32_t s[8];
                    float wscale, wzero;
                    if (shared) {
                        const uint32_t o = row_base + b * 16u;
                        unpack_w4(wp.u32(o), wp.u32(o + 4u), wp.u32(o + 8u), wp.u32(o + 12u), s);
                        wscale = h2f(wp.u16(row_base + dim / 2u + b * 2u));
                        wzero = 0.0f;
                    } else {
                        const uint32_t o = row_base + b * 12u;
                        unpack_q3(wp.u32(o), wp.u32(o + 4u), wp.u32(o + 8u), s);
                        const uint32_t meta = wp.u32(row_base + (dim * 3u) / 8u + (b >> 1) * 4u);
                        wscale = h2f(meta & 0xFFFFu);
                        wzero = h2f(meta >> 16);
                    }
#pragma unroll
                    for (uint32_t t = 0; t < MAXT; ++t) {
                        if (t < cnt) {
                            const uint32_t ab = s_xab[t] + b * 32u;
                            const uint32_t sb = s_xsb[t] + b * 4u;
                            int32_t dot = 0;
                            {
                                const uint4 xa = rxq.v4(ab);
                                dot = sdot4(s[0], xa.x, dot);
                                dot = sdot4(s[1], xa.y, dot);
                                dot = sdot4(s[2], xa.z, dot);
                                dot = sdot4(s[3], xa.w, dot);
                            }
                            {
                                const uint4 xb = rxq.v4(ab + 16u);
                                dot = sdot4(s[4], xb.x, dot);
                                dot = sdot4(s[5], xb.y, dot);
                                dot = sdot4(s[6], xb.z, dot);
                                dot = sdot4(s[7], xb.w, dot);
                            }
                            const float xs = rxs.f32(sb);
                            float term = static_cast<float>(dot);
                            if (!shared) {
                                const int32_t xs_i = static_cast<int32_t>(rxsum.u32(sb));
                                term -= wzero * static_cast<float>(xs_i);
                            }
                            acc[t] = fmaf(wscale * xs, term, acc[t]);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
                if (sub8 == 0u) {
#pragma unroll
                    for (uint32_t t = 0; t < MAXT; ++t) {
                        if (t >= cnt) continue;
                        const float v = red8_sum(acc[t]);
                        if (pass == 0u) s_g[rowl][t] = v;
                        else s_ea[rowl][t] = swiglu_clamped(s_g[rowl][t], v, L);
                    }
                }
            }
            __syncthreads();
            // Quantise the 32-row block per selection: 8 groups of 32 lanes, grp = selection slot.
            const uint32_t grp = tid >> 5;
            const uint32_t e = tid & 31u;
            if (grp < cnt) {
                const uint32_t sel = sel0 + grp;
                const float v = s_ea[e][grp];
                const float amax = red32_max(fabsf(v));
                const float d = amax * (1.0f / 127.0f);
                const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                const int32_t code = max(-127, min(127, __float2int_rn(v * inv)));
                const int32_t isum = red32_sum_i(code);
                const uint32_t pos = shared ? e : q3_stripe_pos(e);
                // sel = sel0 + grp < M * top_k <= kMaxSel (4096); inter <= 16384, nb_inter <= 512: mul24-safe.
                ract.st8(mul24(sel, inter) + row0 + pos, static_cast<uint32_t>(code) & 0xFFu);
                if (e == 0u) {
                    const uint32_t eo = off_eas + (mul24(sel, nb_inter) + (row0 >> 5)) * 8u;
                    ract.stf32(eo, d);
                    ract.st32(eo + 4u, static_cast<uint32_t>(isum));
                }
            }
            __syncthreads();
        }
    }
}
}  // namespace
#endif  // __HIPCC__

extern "C" __global__ __launch_bounds__(256, 4) void vj_prefill_moe_q3_gu4(Args a) {
#ifdef __HIPCC__
    gu_impl<4>(a);
#endif
}
extern "C" __global__ __launch_bounds__(256, 4) void vj_prefill_moe_q3_gu8(Args a) {
#ifdef __HIPCC__
    gu_impl<8>(a);
#endif
}

// ====================================================================================================
#endif // !VJ_MOE_TURBO_ONLY
// down (bucketed tiles): ed[sel][drows] = down_row . eaq[sel]
// ====================================================================================================
#if defined(__HIPCC__) || defined(VJ_MOE_TURBO_ONLY)
namespace {
template <uint32_t MAXT, bool kW4, bool Turbo = false>
__device__ __forceinline__ void dn_impl(Args a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t rowl = tid >> 2;   // 0..63 rows per block
    const uint32_t sub4 = tid & 3u;   // 4 lanes per row
    const uint32_t M = a.M;
    const uint32_t inter = cu32(a.desc, kOffInter), drows = cu32(a.desc, kOffDrows);
    const uint32_t ntiles = cu32(a.desc, kOffNtiles), tile_w = cu32(a.desc, kOffTile);
    // Turbo: CSR publishes the routed tile count in the last reserved token_off word.
    // Shared starts immediately after routed, so no workgroup scans or skips tiles.
    const uint32_t routed = Turbo ? Buf(cu64(a.desc, kOffTokenOff)).u32(4096) : 0u;
    const uint32_t tiles = !Turbo ? ntiles : kW4 ? (M + 7u) / 8u : routed;
    const uint32_t dn_row = kW4 ? cu32(a.desc, kOffShDnStride) : cu32(a.desc, kOffDnRowStride);
    const uint32_t dn_exp = cu32(a.desc, kOffDnExpertStride);
    if (M == 0u || M > kMaxM || inter == 0u || (inter % 128u) != 0u || drows == 0u || (drows % 64u) != 0u ||
        ntiles == 0u || gridDim.x == 0u || (tile_w != kTile4 && tile_w != kTile8)) {
        refuse(a.status, 1u);
        return;
    }
    const uint64_t w_va = kW4 ? cu64(a.desc, kOffShW2) : cu64(a.desc, kOffDnW2);
    const uint64_t act_va = cu64(a.desc, kOffEaq);
    const uint32_t off_eas = cu32(a.desc, kOffRelOffsets);
    const uint32_t off_ed = cu32(a.desc, kOffRelOffsets + 4u);
    const uint32_t nblocks = inter >> 5;

    const uint32_t parts = Turbo && kW4 ? 7u : 1u;
    for (uint32_t unit = blockIdx.x; unit < tiles * parts; unit += gridDim.x) {
        const uint32_t ti = unit / parts + (Turbo && kW4 ? routed : 0u);
        uint32_t sel0, cnt, eid;
        {
            const Buf rmeta(cu64(a.desc, kOffTileMeta));
            const uint32_t tbase = ti * 16u;
            const uint32_t bucket = rmeta.u32(tbase);
            sel0 = rmeta.u32(tbase + 4u);
            cnt = rmeta.u32(tbase + 8u);
            const bool shared = (rmeta.u32(tbase + 12u) & 1u) != 0u;
            if (shared != kW4) continue;  // the other codec's bucket is handled by its own kernel
            eid = kW4 ? 0u : Buf(cu64(a.desc, kOffExpertIds)).u32(bucket * 4u);
        }
        if (cnt == 0u || cnt > MAXT || cnt > tile_w) {
            refuse(a.status, 1u);
            return;
        }
        const Buf rw(w_va);
        const Buf ract(act_va);
        for (uint32_t row0 = (unit % parts) * 64u; row0 < drows; row0 += 64u * parts) {
            const uint32_t row = row0 + rowl;
            // Plain arithmetic here: the compiler already keeps the b-loop free of v_mul_lo_u32 (0 quarter-rate
            // ops) and schedules the scalar row_base multiplies outside it; a "v"-constrained mul24 asm forces
            // extra VGPR moves and costs +4..16 VALU cycles in the hot loop.
            const uint32_t row_base = kW4 ? row * dn_row : eid * dn_exp + row * dn_row;
            float acc[MAXT];
#pragma unroll
            for (uint32_t t = 0; t < MAXT; ++t) acc[t] = 0.0f;
            for (uint32_t b = sub4; b < nblocks; b += 4u) {
                uint32_t s[8];
                float wscale, wzero;
                if constexpr (kW4) {
                    const uint32_t o = row_base + b * 16u;
                    unpack_w4(rw.u32(o), rw.u32(o + 4u), rw.u32(o + 8u), rw.u32(o + 12u), s);
                    wscale = h2f(rw.u16(row_base + inter / 2u + b * 2u));
                    wzero = 0.0f;
                } else {
                    const uint32_t o = row_base + b * 12u;
                    unpack_q3(rw.u32(o), rw.u32(o + 4u), rw.u32(o + 8u), s);
                    const uint32_t meta = rw.u32(row_base + (inter * 3u) / 8u + (b >> 1) * 4u);
                    wscale = h2f(meta & 0xFFFFu);
                    wzero = h2f(meta >> 16);
                }
#pragma unroll
                for (uint32_t t = 0; t < MAXT; ++t) {
                    if (t < cnt) {
                        const uint32_t sel = sel0 + t;
                        // Keep the plain source arithmetic here: with the unrolled tile the compiler strength-reduces
                        // sel*inter / sel*nblocks across t into adds (0 quarter-rate ops in the b-loop). An opaque
                        // mul24 asm blocks that and adds 25 VALU instructions to the loop.
                        const uint32_t ab = sel * inter + b * 32u;
                        int32_t dot = 0;
                        {
                            const uint4 xa = ract.v4(ab);
                            dot = sdot4(s[0], xa.x, dot);
                            dot = sdot4(s[1], xa.y, dot);
                            dot = sdot4(s[2], xa.z, dot);
                            dot = sdot4(s[3], xa.w, dot);
                        }
                        {
                            const uint4 xb = ract.v4(ab + 16u);
                            dot = sdot4(s[4], xb.x, dot);
                            dot = sdot4(s[5], xb.y, dot);
                            dot = sdot4(s[6], xb.z, dot);
                            dot = sdot4(s[7], xb.w, dot);
                        }
                        const uint32_t eo = off_eas + (sel * nblocks + b) * 8u;
                        const float xs = ract.f32(eo);
                        float term = static_cast<float>(dot);
                        if constexpr (!kW4) {
                            const int32_t xs_i = static_cast<int32_t>(ract.u32(eo + 4u));
                            term -= wzero * static_cast<float>(xs_i);
                        }
                        acc[t] = fmaf(wscale * xs, term, acc[t]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            if (Turbo || sub4 == 0u) {
#pragma unroll
                for (uint32_t t = 0; t < MAXT; ++t) {
                    if (t >= cnt) continue;
                    const float v = red4_sum(acc[t]);
                    const uint32_t sel = sel0 + t;
                    if (sub4 == 0u) ract.stf32(off_ed + (sel * drows + row) * 4u, v);
                }
            }
        }
    }
}
}  // namespace
#endif  // __HIPCC__

#ifndef VJ_MOE_TURBO_ONLY
extern "C" __global__ __launch_bounds__(256, 4) void vj_prefill_moe_q3_dn4(Args a) {
#ifdef __HIPCC__
    dn_impl<4, false>(a);
#endif
}
extern "C" __global__ __launch_bounds__(256, 4) void vj_prefill_moe_q3_dn8(Args a) {
#ifdef __HIPCC__
    dn_impl<8, false>(a);
#endif
}
extern "C" __global__ __launch_bounds__(256, 4) void vj_prefill_moe_q3_dns4(Args a) {
#ifdef __HIPCC__
    dn_impl<4, true>(a);
#endif
}
extern "C" __global__ __launch_bounds__(256, 4) void vj_prefill_moe_q3_dns8(Args a) {
#ifdef __HIPCC__
    dn_impl<8, true>(a);
#endif
}

// ====================================================================================================
// combine (fixed slot order 0..top_k-1)
// ====================================================================================================
extern "C" __global__ __launch_bounds__(256, 4) void vj_prefill_moe_q3_combine(Args a) {
#ifdef __HIPCC__
    const uint32_t tid = threadIdx.x;
    const uint32_t M = a.M, drows = cu32(a.desc, kOffDrows), top_k = cu32(a.desc, kOffTopK);
    if (M == 0u || M > kMaxM || drows == 0u || top_k < 2u || top_k > 8u || gridDim.x == 0u) {
        refuse(a.status, 1u);
        return;
    }
    const Buf rslot(cu64(a.desc, kOffSlotOf)), rwts(cu64(a.desc, kOffTokenWts));
    const Buf red(cu64(a.desc, kOffEd)), rout(cu64(a.desc, kOffOut));
    const uint32_t total = M * drows;
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t i = blockIdx.x * 256u + tid; i < total; i += stride) {
        // m < M <= kMaxM (512), drows <= 16384, top_k <= 8, slot < kMaxSel (4096): mul24-safe.
        const uint32_t m = i / drows, d = i - mul24(m, drows);
        float acc = 0.0f;
        for (uint32_t j = 0u; j < top_k; ++j) {
            const uint32_t slot = rslot.u32((mul24(m, top_k) + j) * 4u);
            const float w = rwts.f32(slot * 4u);  // token_wts is CSR slot-order (build_csr scatter)
            acc = fmaf(w, red.f32((mul24(slot, drows) + d) * 4u), acc);
        }
        rout.stf32(i * 4u, acc);
    }
#endif
}
#endif // !VJ_MOE_TURBO_ONLY
