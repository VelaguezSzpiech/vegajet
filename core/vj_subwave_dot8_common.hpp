// SPDX-License-Identifier: AGPL-3.0-only
// vj_subwave_dot8_common.hpp -- host + device shared core for the gfx906 sub-wave lane-packing
// GEMV family (DS41-1214, w8 Item #8).  Nothing here talks to the GPU: the same source is compiled
// by hipcc into the kernels and by a plain host compiler into test_subwave_cpu.cpp, so the CPU
// parity test runs bit-for-bit the arithmetic the kernel instantiates (same decode, same load
// order, same accumulate order, same butterfly reduction order).
//
// WHY A SHARED FILE
//   The three DS41-1214 "small K/TP" roles differ only in the weight code and in how many lanes a
//   row deserves:
//     routed w2  VJ_Q3_DOT8  K=768   3.5 b/w   336 B/row  ->  8 lanes/row
//     shared w2  W4A4_dot8   K=768   4.5 b/w   432 B/row  ->  4 or 8 lanes/row
//     wq_b       E4M3 (FP8)  K=1280  8.0 b/w  1280 B/row  -> 16 lanes/row
//   The lane partition, the reduce and the arithmetic are format independent; only the per-unit
//   decode differs.  Everything below is written against a 32-weight "block" (Q3/W4) or a 16-byte
//   "quad" (F8) as the unit one lane owns, and a lane owns units sl, sl+LANES, sl+2*LANES, ...
//   (unit-stride interleave, so every load instruction in a sub-wave stays inside one 128 B line).
//
// LANE-UTILISATION MODEL (identical to w8 PREEMPTIVE_OPT_CHECKLIST Item #8)
//   units = row_bytes / 16 (the dwordx4-equivalent unit count), rounds = ceil(units / LANES),
//   utilisation = units / (LANES * rounds).  At 64 lanes/row the whole row is one partially filled
//   instruction, hence 21/64 = 33% for routed w2, 27/64 = 42% for W4A4 K=768 and 80/128 = 62% for
//   FP8 K=1280 -- exactly the numbers in Item #8.  `lane_util_permille()` below reproduces both the
//   item's idealised accounting over 16 B units and the format-native accounting the kernel
//   actually executes.
#pragma once

#include <stdint.h>
#include <math.h>

#if defined(__HIP__) || defined(__HIPCC__)
#define VJSW_HD __host__ __device__ __forceinline__
#define VJSW_DEV __device__ __forceinline__
#define VJSW_RESTRICT __restrict__
#else
#define VJSW_HD inline
#define VJSW_DEV inline
#define VJSW_RESTRICT __restrict__
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#define VJSW_SCHED_BARRIER() __builtin_amdgcn_sched_barrier(0)
#else
#define VJSW_SCHED_BARRIER() ((void)0)
#endif

// Unroll pragmas only exist for the device pass; the host build of the same source just loops.
#if defined(__HIP__) || defined(__HIPCC__)
#define VJSW_UNROLL _Pragma("unroll")
#define VJSW_UNROLL_1 _Pragma("unroll 1")
#else
#define VJSW_UNROLL
#define VJSW_UNROLL_1
#endif

#if !defined(__HIP__) && !defined(VJSW_HOST_FLOAT2)
// Minimal stand-ins for the two HIP vector types this header uses, so the identical source builds
// with a plain host compiler.
#define VJSW_HOST_FLOAT2
struct float2 { float x, y; };
struct uint4 { uint32_t x, y, z, w; };
inline float2 make_float2(float a, float b) { float2 r; r.x = a; r.y = b; return r; }
inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    uint4 r; r.x = a; r.y = b; r.z = c; r.w = d; return r;
}
#endif

namespace vjsw {

// ================================================================================================
// Bit-exact scalar primitives (no intrinsics, so host and device cannot drift)
// ================================================================================================
VJSW_HD float f32_from_bits(uint32_t b) {
#if defined(__HIP__) || defined(__HIPCC__)
    return __uint_as_float(b);
#else
    union { uint32_t u; float f; } c;
    c.u = b;
    return c.f;
#endif
}

VJSW_HD uint32_t bits_from_f32(float f) {
#if defined(__HIP__) || defined(__HIPCC__)
    return __float_as_uint(f);
#else
    union { uint32_t u; float f; } c;
    c.f = f;
    return c.u;
#endif
}

// IEEE binary16 -> binary32, exact for every bit pattern (subnormals, +-0, inf, NaN).  Written
// branch-free so it lowers to shifts/selects and cannot create a basic block per call.
VJSW_HD float h2f(uint32_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    // normals: exponent field e+112, mantissa m<<13.  inf/NaN fall out of the same expression
    // (e = 31 -> 0xFF exponent field) because 31 + 112 = 143 = 0x8F and 0x8F << 23 keeps bit 30 set.
    const float nrm = f32_from_bits(sign | ((e + 112u) << 23) | (m << 13));
    // subnormals (and zero): |v| = m * 2^-24, exactly representable
    const float sub = static_cast<float>(m) * (1.0f / 16777216.0f);
    const float sgn = (h & 0x8000u) ? -sub : sub;
    return (e == 0u) ? sgn : nrm;
}

// E4M3 (e4m3fn, the DS41 FP8 weight code) -> binary32.  Exact, and identical in value to the
// engine's core/quant_repacker.cpp fp8_e4m3_to_f32:
//   e == 0 : ldexp(m, -9)                      e != 0 : ldexp(1 + m/8, e - 7)
// The packer never stores 0x7F / 0xFF (NaN), which decode as 480.0f / -480.0f here.
VJSW_HD float f8_e4m3(uint32_t b) {
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    const float    nrm = f32_from_bits(((b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20));
    const float    sub = static_cast<float>(m) * (1.0f / 512.0f) * ((b & 0x80u) ? -1.0f : 1.0f);
    return (e == 0u) ? sub : nrm;
}

// ================================================================================================
// Formats and row geometry
// ================================================================================================
enum Fmt { kQ3 = 0, kW4 = 1, kF8 = 2 };

// 32 columns per "block" for the two integer codes, 16 columns per dwordx4 unit for FP8.
constexpr int  n_blocks(int K) { return K / 32; }
constexpr int  n_quads(int K) { return K / 16; }

// Bytes of the code plane (no metadata).
constexpr int code_bytes(Fmt f, int K) {
    return f == kQ3 ? (K * 3 / 8) : (f == kW4 ? (K / 2) : K);
}
// Bytes of the metadata plane: Q3 group-64 {fp16 scale | fp16 zero} = 4 B / 2 blocks,
// W4 fp16 scale per block = 2 B / block -> both K/16.  FP8 keeps its row scale in a side array so
// the row stays exactly K bytes.
constexpr int meta_bytes(Fmt f, int K) { return f == kF8 ? 0 : (K / 16); }
constexpr int row_bytes(Fmt f, int K) { return code_bytes(f, K) + meta_bytes(f, K); }

// 16-byte units in the row image (what the item counts when it says "21 dwordx4").
constexpr int row_units(Fmt f, int K) { return row_bytes(f, K) / 16; }

// Units one lane owns: a 32-weight block for Q3/W4, a 16-byte quad for F8.
constexpr int work_units(Fmt f, int K) { return f == kF8 ? n_quads(K) : n_blocks(K); }
constexpr int rounds_of(Fmt f, int K, int L) { return (work_units(f, K) + L - 1) / L; }

// Permille lane utilisation, rounded down.  `idealised` = the Item #8 accounting (16 B units in
// one stream over the whole row); otherwise the unit width the kernel actually loads.
constexpr int lane_util_permille(Fmt f, int K, int L, bool idealised) {
    const int u = idealised ? row_units(f, K) : work_units(f, K);
    const int r = (u + L - 1) / L;
    return (u * 1000) / (L * r);
}

// Static-assert-able layout invariants (16 B alignment of the code plane is what makes the
// dwordx4 loads in the W4/F8 kernels legal; Q3 loads at 12 B stride only need 4 B).
constexpr bool layout_ok(Fmt f, int K) {
    return (f == kQ3) ? ((K % 128) == 0)
         : (f == kW4) ? ((K % 256) == 0)
                      : ((K % 16) == 0);
}

// ================================================================================================
// Loads: weights are one-hit streams (nontemporal), activations stay cached (they are the same
// vector for every row, so after the first row they are L1 hits).
// ================================================================================================
VJSW_HD uint32_t ld_w32(const uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}
VJSW_HD uint16_t ld_w16(const uint16_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}
VJSW_HD uint4 ld_w128(const uint4* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *p;
#endif
}
VJSW_HD uint4 ld_x128(const uint4* p) { return *p; }
// A dword inside the striped activation plane for Q3 is a plain cached dword load; exposing it
// through a named helper keeps the activation load policy in one place.
VJSW_HD uint32_t ld_x32(const uint32_t* p) { return *p; }

// v_dot4_i32_i8 (4 int8 MACs / instruction) and v_dot8_i32_i4 (8 int4 MACs / instruction).
// Both accumulate exactly in int32; the host forms are the definitions the hardware implements.
VJSW_HD int32_t dot4(uint32_t w, uint32_t x, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(w), static_cast<int32_t>(x), acc, false);
#else
    int32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        const int32_t wi = static_cast<int8_t>((w >> (8 * i)) & 0xFFu);
        const int32_t xi = static_cast<int8_t>((x >> (8 * i)) & 0xFFu);
        s += wi * xi;
    }
    return s;
#endif
}
VJSW_HD int32_t dot8(uint32_t w, uint32_t x, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot8(static_cast<int32_t>(w), static_cast<int32_t>(x), acc, false);
#else
    int32_t s = acc;
    for (int i = 0; i < 8; ++i) {
        int32_t wi = static_cast<int32_t>((w >> (4 * i)) & 0xFu);
        int32_t xi = static_cast<int32_t>((x >> (4 * i)) & 0xFu);
        if (wi & 8) wi -= 16;  // signed 4-bit two's complement
        if (xi & 8) xi -= 16;
        s += wi * xi;
    }
    return s;
#endif
}

// ================================================================================================
// VJ_Q3_DOT8 (3.5 bpw) -- one 32-weight block is 3 code words + half a group word.
//   word 0 : bits [1:0] of weights  0..15 at bit 2p
//   word 1 : bits [1:0] of weights 16..31 at bit 2(p-16)
//   word 2 : bit [2]    of weight  e     at bit 4*((e%16)/2) + 2*(e/16) + (e%2)
//   meta   : w_dm[code_bytes/4 + (b>>1)] = fp16(scale) | fp16(zero)
// dequant  : scale * (code - zero); integer dot + affine epilogue is exact (no rounding in the
//            integer path, one fma pair in fp32 in the order the engine's routed w2 uses).
// The 8 stripe words below are int8x4 groups, each of which pairs with one *striped* activation
// dword: element e(j,k) = (j & 3) + (j >= 4 ? 16 : 0) + 4*k  for byte k of stripe j.  The
// activation repack (vj_subwave_q3_act_repack) produces that order once per token, which is why
// the kernel needs no v_perm_b32 and no LDS at all.
struct Q3Stripes { uint32_t s[8]; };

VJSW_HD Q3Stripes q3_stripes(uint32_t w0, uint32_t w1, uint32_t w2) {
    uint32_t p = w0 & 0x33333333u;   // byte k: w[4k] in [1:0], w[4k+2] in [5:4]
    uint32_t q = (w0 >> 2) & 0x33333333u;  // byte k: w[4k+1], w[4k+3]
    uint32_t r = w1 & 0x33333333u;   // byte k: w[16+4k], w[16+4k+2]
    uint32_t s = (w1 >> 2) & 0x33333333u;  // byte k: w[16+4k+1], w[16+4k+3]
    p |= (w2 << 2) & 0x44444444u;    // bit-2 stripe, placed at the per-weight bit-2 slot
    q |= (w2 << 1) & 0x44444444u;
    r |= w2 & 0x44444444u;
    s |= (w2 >> 1) & 0x44444444u;
    Q3Stripes o;
    o.s[0] = p & 0x0F0F0F0Fu;             // w0,  w4,  w8,  w12
    o.s[1] = q & 0x0F0F0F0Fu;             // w1,  w5,  w9,  w13
    o.s[2] = (p >> 4) & 0x0F0F0F0Fu;      // w2,  w6,  w10, w14
    o.s[3] = (q >> 4) & 0x0F0F0F0Fu;      // w3,  w7,  w11, w15
    o.s[4] = r & 0x0F0F0F0Fu;             // w16, w20, w24, w28
    o.s[5] = s & 0x0F0F0F0Fu;             // w17, w21, w25, w29
    o.s[6] = (r >> 4) & 0x0F0F0F0Fu;      // w18, w22, w26, w30
    o.s[7] = (s >> 4) & 0x0F0F0F0Fu;      // w19, w23, w27, w31
    return o;
}

// Element index inside the 32-weight block for stripe j, byte k (the activation repack contract).
constexpr int q3_act_elem(int j, int k) { return (j & 3) + ((j >= 4) ? 16 : 0) + 4 * k; }

// Naive per-element code of weight e (the scalar definition q3_stripes must reproduce).
VJSW_HD int q3_code(uint32_t w0, uint32_t w1, uint32_t w2, int e) {
    const uint32_t lo2 = (e < 16) ? ((w0 >> (2 * e)) & 3u) : ((w1 >> (2 * (e - 16))) & 3u);
    const uint32_t hi1 = (w2 >> (4 * ((e % 16) / 2) + 2 * (e / 16) + (e % 2))) & 1u;
    return static_cast<int>(lo2 | (hi1 << 2));
}

// ================================================================================================
// Per-lane partial: the whole kernel body, format-parameterised.
//
// Rounds are issued in batches of BATCH units: the batch's weight loads are all in flight before the
// first dot (one sched_barrier separates the phases, the same trick the engine's dot8 tiles use),
// which bounds live registers at BATCH x (unit words + activation words) while still giving each
// wave BATCH x (64/LANES) x LANES outstanding 12/16 B requests.  Units are still accumulated in
// ascending order, so batching cannot change a single rounding.
// ================================================================================================
struct UnitImage { uint32_t w0, w1, w2, w3; };

template <Fmt F, int K>
VJSW_HD UnitImage load_unit(const uint8_t* VJSW_RESTRICT row, int u) {
    UnitImage r;
    if constexpr (F == kQ3) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(row + 12 * u);
        r.w0 = ld_w32(p + 0);
        r.w1 = ld_w32(p + 1);
        r.w2 = ld_w32(p + 2);
        r.w3 = 0u;
    } else {
        const uint4 v = ld_w128(reinterpret_cast<const uint4*>(row + 16 * u));
        r.w0 = v.x; r.w1 = v.y; r.w2 = v.z; r.w3 = v.w;
    }
    return r;
}

// 4 E4M3 weight bytes x 4 int8 activation bytes -> fp32 partial (exact: both decodes are exact
// and the fp32 product of an E4M3 value and an |int8| <= 127 is representable).
VJSW_HD float f8_dot4(uint32_t w, uint32_t x, float acc) {
    float q = acc;
VJSW_UNROLL
    for (int i = 0; i < 4; ++i) {
        const float wf = f8_e4m3((w >> (8 * i)) & 0xFFu);
        const float af = static_cast<float>(static_cast<int8_t>((x >> (8 * i)) & 0xFFu));
        q = fmaf(wf, af, q);
    }
    return q;
}

template <Fmt F, int K>
VJSW_HD float accum_unit(const UnitImage& ur, const uint8_t* VJSW_RESTRICT row,
                         const uint8_t* VJSW_RESTRICT act, const float2* VJSW_RESTRICT ads,
                         int u, float acc) {
    constexpr int CB = code_bytes(F, K);
    if constexpr (F == kQ3) {
        const Q3Stripes st = q3_stripes(ur.w0, ur.w1, ur.w2);
        const uint32_t* xs = reinterpret_cast<const uint32_t*>(act + 32 * u);
        int32_t dp = 0;
VJSW_UNROLL
        for (int j = 0; j < 8; ++j) dp = dot4(st.s[j], ld_x32(xs + j), dp);
        const uint32_t meta = ld_w32(reinterpret_cast<const uint32_t*>(row + CB) + (u >> 1));
        const float sc = h2f(meta & 0xFFFFu);
        const float zp = h2f(meta >> 16);
        const float2 a = ads[u];
        // Integer dot + fractional-zero affine epilogue, the algebra of the engine's CPU reference
        // gemv_vj_sub4 (core/quant_repacker.cpp):  scale_w * x_scale * (dot - zero * sum_x),
        // where sum_x is the *raw* int8 block sum (ggml Q8_1 `s`).  Two multiplies and one fma.
        acc = fmaf(sc * a.x, static_cast<float>(dp) - zp * a.y, acc);
    } else if constexpr (F == kW4) {
        // VJ_Q4_DOT8 / W4A4: nibble k of word w is element 8w+k, signed i4 two's complement, in both
        // the weight and the activation plane -> v_dot8_i32_i4 consumes them with no unpacking.
        const uint4 xv = ld_x128(reinterpret_cast<const uint4*>(act + 16 * u));
        int32_t dp = dot8(ur.w0, xv.x, 0);
        dp = dot8(ur.w1, xv.y, dp);
        dp = dot8(ur.w2, xv.z, dp);
        dp = dot8(ur.w3, xv.w, dp);
        const float sc = h2f(ld_w16(reinterpret_cast<const uint16_t*>(row + CB) + u));
        const float2 a = ads[u];
        acc = fmaf(sc * a.x, static_cast<float>(dp), acc);
    } else {
        // E4M3 weights, A8 activations, one fp32 activation scale per 32-weight block (2 quads).
        const uint4 xv = ld_x128(reinterpret_cast<const uint4*>(act + 16 * u));
        float q = f8_dot4(ur.w0, xv.x, 0.0f);
        q = f8_dot4(ur.w1, xv.y, q);
        q = f8_dot4(ur.w2, xv.z, q);
        q = f8_dot4(ur.w3, xv.w, q);
        acc = fmaf(ads[u >> 1].x, q, acc);
    }
    return acc;
}

template <bool GUARD>
VJSW_HD bool unit_ok(int u, int WU) {
    if constexpr (GUARD) {
        return u < WU;
    } else {
        (void)u; (void)WU;
        return true;
    }
}

template <Fmt F, int K, int LANES>
VJSW_HD float lane_partial(const uint8_t* VJSW_RESTRICT row,
                           const uint8_t* VJSW_RESTRICT act,
                           const float2* VJSW_RESTRICT ads,
                           int sl) {
    static_assert(layout_ok(F, K), "K must be a multiple of 128 (Q3) / 256 (W4) / 16 (F8)");
    constexpr int WU = work_units(F, K);
    constexpr int R = rounds_of(F, K, LANES);
    constexpr bool GUARD = (WU % LANES) != 0;
    float acc = 0.0f;

    // Depth-2 software pipeline: one unit's weight loads are in flight while the previous unit is
    // decoded and dotted.  The barrier keeps the scheduler from sinking the prefetch next to its
    // first use (which serialises the memory latency) and from hoisting every round's loads at once
    // (which is what pushes a 6-round Q3 row past the 64 VGPR ceiling).
    UnitImage cur;
    if (unit_ok<GUARD>(sl, WU)) cur = load_unit<F, K>(row, sl);
VJSW_UNROLL_1
    for (int r = 0; r < R; ++r) {
        VJSW_SCHED_BARRIER();
        UnitImage nxt;
        const int un = sl + (r + 1) * LANES;
        if (r + 1 < R && unit_ok<GUARD>(un, WU)) nxt = load_unit<F, K>(row, un);
        const int u = sl + r * LANES;
        if (unit_ok<GUARD>(u, WU)) acc = accum_unit<F, K>(cur, row, act, ads, u, acc);
        cur = nxt;
    }
    return acc;
}

// ================================================================================================
// Butterfly reduction over LANES: offsets LANES/2 .. 1, the order the device reduce uses
// (ds_swizzle xor 8/4 within the 16-lane row, v_mov_b32_dpp xor 2/1).
// ================================================================================================
constexpr int reduce_steps(int L) { return L == 16 ? 4 : (L == 8 ? 3 : (L == 4 ? 2 : 1)); }

// Host-side model of the device reduce, on a full L-lane partial vector.
template <int LANES>
inline float subwave_reduce_host(const float* partial) {
    float v[LANES];
VJSW_UNROLL
    for (int i = 0; i < LANES; ++i) v[i] = partial[i];
VJSW_UNROLL
    for (int off = LANES / 2; off >= 1; off >>= 1) {
        float t[LANES];
VJSW_UNROLL
        for (int i = 0; i < LANES; ++i) t[i] = v[i] + v[i ^ off];
VJSW_UNROLL
        for (int i = 0; i < LANES; ++i) v[i] = t[i];
    }
    return v[0];
}

}  // namespace vjsw
