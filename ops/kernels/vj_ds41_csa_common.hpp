// SPDX-License-Identifier: AGPL-3.0-only
// Shared numeric helpers for ops/kernels/vj_ds41_csa.hip (device + offline CPU replay).
//
// Formats and rounding rules:
//   * E4M3FN (1/4/3, bias 7): round-to-nearest-even, saturating at +-448; 0x7f/0xff are NaN.
//   * UE8M0: 2^(e-127); e=255 is NaN. Quantised scales are powers of two.
//   * E2M1 (1/2/1, bias 1): values +-{0,.5,1,1.5,2,3,4,6}; encode is round-to-nearest-even
//     with ties to the even code (0.25->0, 0.75->1.0, 1.25->1.0, 1.75->2.0, 2.5->2.0,
//     3.5->4.0, 5.0->4.0) and no negative-zero code (matches the reference quantiser).
//   * Window row: D E4M3 codes ++ D/32 UE8M0 scales (528 B at D=512).
//   * Compressed row: D/2 packed E2M1 bytes (low nibble = even element) ++ D/16 E4M3 scales
//     (288 B at D=512). E4M3 scale = e4m3(max(amax, 6*2^-9) / 6).
//   * E8M0-32 row (ikey/iq): E2M1 codes with one UE8M0 scale per 32 elements, stored dequantised
//     in fp32 (exact: E2M1 * 2^k is a BF16/FP32-exact value).
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(VJ_DS41_CSA_CPU_EMU)
#include <math.h>
#define VJ_CSA_HD inline
#else
#include <hip/hip_runtime.h>
#define VJ_CSA_HD __host__ __device__ __forceinline__
#endif

#if defined(VJ_DS41_CSA_CPU_EMU)
using csa_gf32 = float;
using csa_gcf32 = const float;
using csa_gu8 = uint8_t;
using csa_gcu8 = const uint8_t;
using csa_gu16 = uint16_t;
using csa_gi32 = int32_t;
using csa_gu32 = uint32_t;
#else
typedef __attribute__((address_space(1))) float csa_gf32;
typedef __attribute__((address_space(1))) const float csa_gcf32;
typedef __attribute__((address_space(1))) uint8_t csa_gu8;
typedef __attribute__((address_space(1))) const uint8_t csa_gcu8;
typedef __attribute__((address_space(1))) uint16_t csa_gu16;
typedef __attribute__((address_space(1))) int32_t csa_gi32;
typedef __attribute__((address_space(1))) uint32_t csa_gu32;
#endif

// Clang (including the HIP device compiler) accepts these loop hints. Hosts
// using GCC compile the identical math without an unsupported pragma.
#if defined(__clang__)
#define VJ_CSA_UNROLL _Pragma("unroll")
#define VJ_CSA_UNROLL_1 _Pragma("unroll 1")
#else
#define VJ_CSA_UNROLL
#define VJ_CSA_UNROLL_1
#endif

namespace vj_csa {

#if defined(VJ_VERIFY_TREE) && !defined(VJ_DS41_CSA_CPU_EMU)
// Tree attention consumes just one KV quartet or two Q quartets per lane,
// interleaved with scalar gathers. Issue exact pairs, not isolated x4 bursts.
// Keep the float alignment contract and prevent LLVM from re-merging pairs.
template <unsigned N>
__device__ __forceinline__ void tree_load_pairs(csa_gcf32* src, float (&dst)[N]) {
    static_assert(N % 2 == 0);
    typedef float Pair __attribute__((ext_vector_type(2), aligned(4), may_alias));
    typedef __attribute__((address_space(1))) const Pair GlobalPair;
VJ_CSA_UNROLL
    for (unsigned j = 0; j < N / 2; ++j) {
        if (j) __atomic_signal_fence(__ATOMIC_ACQ_REL); // compiler only; no GLC or per-load waits
        const Pair v = reinterpret_cast<GlobalPair*>(src)[j];
        dst[2 * j] = v.x;
        dst[2 * j + 1] = v.y;
    }
}
#endif

VJ_CSA_HD uint32_t f2u(float f) { return __builtin_bit_cast(uint32_t, f); }
VJ_CSA_HD float u2f(uint32_t u) { return __builtin_bit_cast(float, u); }
VJ_CSA_HD float neg_inf_f() { return u2f(0xff800000u); }
VJ_CSA_HD float pos_inf_f() { return u2f(0x7f800000u); }
VJ_CSA_HD float nan_f() { return u2f(0x7fc00000u); }
VJ_CSA_HD float absf(float x) { return u2f(f2u(x) & 0x7fffffffu); }
VJ_CSA_HD float pow2i(int e) { return u2f((uint32_t)(e + 127) << 23); }

VJ_CSA_HD float rintf_local(float x) {
#if defined(VJ_DS41_CSA_CPU_EMU)
    return rintf(x);
#else
    return __builtin_rintf(x);
#endif
}

VJ_CSA_HD float rsqrtf_local(float x) { return 1.0f / sqrtf(x); }

VJ_CSA_HD void sincosf_local(float angle, float* s, float* c) {
#if defined(VJ_DS41_CSA_CPU_EMU)
    *s = sinf(angle);
    *c = cosf(angle);
#else
    sincosf(angle, s, c);
#endif
}

// ---- BF16 storage rounding (RNE, NaN quieted), matches vj_ds41_f32_to_bf16 / model bf16 storage ----
VJ_CSA_HD uint16_t f32_to_bf16(float f) {
    uint32_t u = f2u(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
VJ_CSA_HD float bf16_to_f32(uint16_t h) { return u2f((uint32_t)h << 16); }
VJ_CSA_HD float bf16_round(float f) { return bf16_to_f32(f32_to_bf16(f)); }

// ---- E4M3FN ----
VJ_CSA_HD float e4m3_dec(uint8_t b) {
    if ((b & 0x7fu) == 0x7fu) return nan_f();
    const uint32_t e = (b >> 3) & 15u;
    const uint32_t m = b & 7u;
    const float mag = (e == 0u) ? ((float)m * (1.0f / 512.0f))
                                : ((1.0f + (float)m * 0.125f) * pow2i((int)e - 7));
    return (b & 0x80u) ? -mag : mag;
}

VJ_CSA_HD uint8_t e4m3_enc(float v) {
    const uint32_t bits = f2u(v);
    const uint32_t sign = (bits >> 31) & 1u;
    float a = absf(v);
    if (a != a) return (uint8_t)(0x7fu | (sign << 7));
    if (a > 448.0f) a = 448.0f;
    if (a == 0.0f) return (uint8_t)(sign << 7);
    const uint32_t ab = f2u(a);
    const int e = (int)((ab >> 23) & 0xffu) - 127;
    uint32_t mag;
    if (e < -6) {
        const int scaled = (int)rintf_local(a * 512.0f);
        if (scaled <= 0) return (uint8_t)(sign << 7);
        mag = (scaled >= 8) ? 8u : (uint32_t)scaled;
    } else {
        const float q = pow2i(e - 3);
        int scaled = (int)rintf_local(a / q);
        if (scaled < 8) scaled = 8;
        if (scaled >= 16) {
            mag = (uint32_t)((e + 8) << 3);
        } else {
            mag = (uint32_t)((e + 7) << 3) + (uint32_t)(scaled - 8);
        }
    }
    if (mag > 126u) mag = 126u;
    return (uint8_t)((sign << 7) | mag);
}

// Exact ring-writer E4M3 helpers (vj_mla_olora_sliding_delta.hip vj_ds41_ring_fuse): RNE to e4m3fn, clamp to +-448.
VJ_CSA_HD float e4m3_rne_ring(float v) {
    const float a = absf(v);
    const uint32_t bits = f2u(a);
    int e = (int)((bits >> 23) & 0xffu) - 127;
    int qe = e - 3;
    if (qe < -9) qe = -9;
    const float q = pow2i(qe);
    const float r = __builtin_rintf(a / q) * q;
    return v < 0.0f ? -r : r;
}
VJ_CSA_HD uint8_t e4m3_code_ring(float r) {
    const uint32_t s = r < 0.0f ? 0x80u : 0u;
    const float a = absf(r);
    if (a == 0.0f) return (uint8_t)s;
    const int e = (int)((f2u(a) >> 23) & 0xffu) - 127;
    if (e < -6) return (uint8_t)(s | (uint32_t)__builtin_rintf(a * 512.0f));
    const uint32_t m = (uint32_t)__builtin_rintf((a / pow2i(e) - 1.0f) * 8.0f);
    return (uint8_t)(s | ((uint32_t)(e + 7) << 3) | m);
}

// ---- UE8M0 ----
VJ_CSA_HD float e8m0_dec(uint8_t b) {
    if (b == 0xffu) return nan_f();
    return u2f(b == 0u ? 0x00400000u : ((uint32_t)b << 23));
}

// 2^ceil(log2(x)) for positive x, returned as the float power of two and encoded byte.
VJ_CSA_HD uint8_t e8m0_ceil_byte(float x, float* s_out) {
    const uint32_t b = f2u(x);
    int ce = (int)((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    if (ce < -127) ce = -127;
    if (ce > 127) ce = 127;
    const float s = u2f(((uint32_t)(ce + 127)) << 23);
    if (s_out) *s_out = s;
    return (uint8_t)(ce + 127);
}

// ---- E2M1 ----
VJ_CSA_HD float e2m1_dec(uint32_t code) {
    const uint32_t m = code & 7u;
    float mag;
    switch (m) {
        case 0u: mag = 0.0f; break;
        case 1u: mag = 0.5f; break;
        case 2u: mag = 1.0f; break;
        case 3u: mag = 1.5f; break;
        case 4u: mag = 2.0f; break;
        case 5u: mag = 3.0f; break;
        case 6u: mag = 4.0f; break;
        default: mag = 6.0f; break;
    }
    return (code & 8u) ? -mag : mag;
}

// Round-to-nearest-even E2M1 code for an already clamped (+-6) value.
VJ_CSA_HD uint8_t e2m1_enc(float v) {
    const bool neg = v < 0.0f;
    float a = absf(v);
    if (a > 6.0f) a = 6.0f;
    uint32_t code;
    if (a <= 0.25f) code = 0u;
    else if (a < 0.75f) code = 1u;
    else if (a <= 1.25f) code = 2u;
    else if (a < 1.75f) code = 3u;
    else if (a <= 2.5f) code = 4u;
    else if (a < 3.5f) code = 5u;
    else if (a <= 5.0f) code = 6u;
    else code = 7u;
    if (neg && code != 0u) code |= 8u;
    return (uint8_t)code;
}

// ---- block quantisers ----
// Window (act_quant block 32, UE8M0 scale): s = 2^ceil(log2(max(amax,1e-4)/448)), E4M3 code.
VJ_CSA_HD void window_quant_block(const float* x, uint8_t* codes, uint8_t* scale_byte) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = absf(x[i]);
        if (a > amax) amax = a;
    }
    if (amax < 1e-4f) amax = 1e-4f;
    float s;
    const uint8_t sc = e8m0_ceil_byte(amax * (1.0f / 448.0f), &s);
    for (int i = 0; i < 32; ++i) {
        float t = x[i] / s;
        if (t > 448.0f) t = 448.0f;
        if (t < -448.0f) t = -448.0f;
        codes[i] = e4m3_enc(t);
    }
    *scale_byte = sc;
}

// Pack a D-wide fp32 row into the window format: [D E4M3][D/32 UE8M0].
VJ_CSA_HD void window_encode_row(const float* x, uint8_t* row, uint32_t D) {
    const uint32_t nb = D >> 5;
    for (uint32_t b = 0; b < nb; ++b)
        window_quant_block(x + b * 32u, row + b * 32u, row + D + b);
}

// E8M0-32 FP4 quantise + dequantise one block to fp32 (exact ref inplace result).
VJ_CSA_HD void fp4_e8m0_block(const float* x, float* out, uint8_t* scale_byte) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = absf(x[i]);
        if (a > amax) amax = a;
    }
    const float floor_v = 6.0f * pow2i(-126);
    if (amax < floor_v) amax = floor_v;
    float s;
    const uint8_t sc = e8m0_ceil_byte(amax * (1.0f / 6.0f), &s);
    for (int i = 0; i < 32; ++i) {
        float t = x[i] / s;
        if (t > 6.0f) t = 6.0f;
        if (t < -6.0f) t = -6.0f;
        out[i] = e2m1_dec(e2m1_enc(t)) * s;
    }
    if (scale_byte) *scale_byte = sc;
}

// E8M0-32 quantise + dequantise a D-wide fp32 row (D multiple of 32), fp32 output.
VJ_CSA_HD void fp4_e8m0_row(const float* x, float* out, uint32_t D) {
    const uint32_t nb = D >> 5;
    for (uint32_t b = 0; b < nb; ++b)
        fp4_e8m0_block(x + b * 32u, out + b * 32u, nullptr);
}

// ---- MXFP4 ikey rows (opt-in VJ_DS41_IKEY_MXFP4=1) ----
// The E8M0-32 ikey row above is stored dequantised (4 B / element). Every stored value is exactly
// e2m1_dec(code) * 2^k, so the packed MXFP4 image
//     [D/2 E2M1 bytes (low nibble = even element)] ++ [D/32 UE8M0 scale bytes]   (68 B at D = 128, 7.53x smaller)
// decodes to the identical fp32 bits: e2m1_dec_lut(code) * e8m0_dec(byte) == fp4_e8m0_block's out[i]. The
// encoder below is fp4_e8m0_block with the codes kept instead of the dequantised product.
inline constexpr uint32_t kIkeyFmtF32 = 0u;  // fp32 [n][D] dequantised rows (4*D B / row, default)
inline constexpr uint32_t kIkeyFmtMx4 = 1u;  // packed MXFP4 [n][D/2 + D/32] rows (D % 128 == 0: dword-aligned rows)
VJ_CSA_HD uint32_t ikey_mx4_row_bytes(uint32_t D) { return (D >> 1) + (D >> 5); }
VJ_CSA_HD uint32_t ikey_row_bytes(uint32_t D, uint32_t fmt) { return fmt == kIkeyFmtMx4 ? ikey_mx4_row_bytes(D) : D * 4u; }

// Branch-free E2M1 decode (2 * magnitude nibble table {0,1,2,3,4,6,8,12}); equals e2m1_dec for all 16 codes.
VJ_CSA_HD float e2m1_dec_lut(uint32_t code) {
    const float mag = (float)((0xC8643210u >> ((code & 7u) << 2)) & 15u) * 0.5f;
    return (code & 8u) ? -mag : mag;
}

// fp4_e8m0_block, emitting E2M1 codes + the UE8M0 scale byte instead of the dequantised fp32 values.
VJ_CSA_HD void fp4_e8m0_block_codes(const float* x, uint8_t* codes, uint8_t* scale_byte) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = absf(x[i]);
        if (a > amax) amax = a;
    }
    const float floor_v = 6.0f * pow2i(-126);
    if (amax < floor_v) amax = floor_v;
    float s;
    *scale_byte = e8m0_ceil_byte(amax * (1.0f / 6.0f), &s);
    for (int i = 0; i < 32; ++i) {
        float t = x[i] / s;
        if (t > 6.0f) t = 6.0f;
        if (t < -6.0f) t = -6.0f;
        codes[i] = e2m1_enc(t);
    }
}

// Quantise a D-wide fp32 row (D % 32 == 0) straight into the packed MXFP4 ikey row.
VJ_CSA_HD void ikey_mx4_pack_row(const float* x, uint8_t* row, uint32_t D) {
    const uint32_t nb = D >> 5;
    for (uint32_t b = 0; b < nb; ++b) {
        uint8_t codes[32];
        fp4_e8m0_block_codes(x + b * 32u, codes, row + (D >> 1) + b);
        for (uint32_t j = 0; j < 16u; ++j)
            row[b * 16u + j] = (uint8_t)((codes[2u * j] & 0x0fu) | ((codes[2u * j + 1u] & 0x0fu) << 4));
    }
}

// Element d of a packed MXFP4 ikey row (bit-identical to the fp32 row element).
template <typename P>
VJ_CSA_HD float decode_ikey_mx4_elem(P row, uint32_t d, uint32_t D) {
    const uint8_t byte = (uint8_t)row[d >> 1];
    const uint32_t code = (d & 1u) ? (uint32_t)(byte >> 4) : (uint32_t)(byte & 0x0fu);
    return e2m1_dec_lut(code) * e8m0_dec((uint8_t)row[(D >> 1) + (d >> 5)]);
}

// The 8-lane-per-head partial dot of vj_ds41_idx_score / raw_idx_score_select over a packed row:
//   sum_{j} q[lane8 + 8 j] * key[lane8 + 8 j], j ascending (the exact fp32 loop order of the fp32 path).
// Element lane8 + 8 j lives in 32-bit word j at nibble lane8 (byte lane8 / 2, high nibble when odd), its
// UE8M0 scale is byte j / 4 of the scale tail. `words` is the row as dwords: a row is 17 D / 32 bytes, 4 B aligned
// only for D % 128 == 0, so packed ikey rows require D % 128 == 0 (DS4.1: D = 128, 68 B).
template <typename QP, typename WP>
VJ_CSA_HD float ikey_mx4_dot_lane8(QP q, WP words, uint32_t lane8, uint32_t D) {
    float dot = 0.0f;
    const uint32_t sh = lane8 << 2;
    const uint32_t nw = D >> 3;           // code words per row
    for (uint32_t j0 = 0u; j0 < nw; j0 += 4u) {
        const uint32_t sb = (D >> 1) + (j0 >> 2);  // scale byte index
        const float s = e8m0_dec((uint8_t)((uint32_t)words[sb >> 2] >> ((sb & 3u) << 3)));
VJ_CSA_UNROLL
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t j = j0 + i;
            const float k = e2m1_dec_lut(((uint32_t)words[j] >> sh) & 15u) * s;
            dot += q[lane8 + 8u * j] * k;
        }
    }
    return dot;
}

// raw_idx_score_select head-pass interchange: lane group hl of a wave owns heads hl, hl+8, hl+16, hl+24 (the four
// sequential hb passes of the fp32 kernel). Each key element is decoded ONCE and fed to the four per-head
// accumulators; every head still accumulates q[h][lane8 + 8 j] * key[lane8 + 8 j] for j ascending, so each
// dot[g] is bit-identical to the fp32 kernel's per-pass dot. Heads >= `heads` keep dot = 0 (never loaded).
// q0 = iq + hl * D (head hl); head hl + 8 g is q0 + 8 g D. D is a compile-time row width (128 for DS4.1).
template <uint32_t D, typename QP, typename WP>
VJ_CSA_HD void ikey_mx4_dot4_lane8(QP q0, WP words, uint32_t lane8, uint32_t hl, uint32_t heads, float dot[4]) {
    static_assert(D % 128u == 0u, "dword-aligned MXFP4 ikey rows need D % 128 == 0");
    const uint32_t sh = lane8 << 2;
    const bool v1 = hl + 8u < heads, v2 = hl + 16u < heads, v3 = hl + 24u < heads;
VJ_CSA_UNROLL_1
    for (uint32_t j0 = 0u; j0 < (D >> 3); j0 += 4u) {
        const uint32_t sb = (D >> 1) + (j0 >> 2);
        const float s = e8m0_dec((uint8_t)((uint32_t)words[sb >> 2] >> ((sb & 3u) << 3)));
VJ_CSA_UNROLL
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t j = j0 + i;
            const float k = e2m1_dec_lut(((uint32_t)words[j] >> sh) & 15u) * s;
            const uint32_t d = lane8 + 8u * j;
            if (hl < heads) dot[0] += q0[d] * k;
            if (v1) dot[1] += q0[8u * D + d] * k;
            if (v2) dot[2] += q0[16u * D + d] * k;
            if (v3) dot[3] += q0[24u * D + d] * k;
        }
    }
}

// E4M3-16 FP4 quantise one 16 block into packed nibbles + E4M3 scale.
VJ_CSA_HD void fp4_e4m3_block(const float* x, uint8_t* packed8, uint8_t* scale_byte) {
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const float a = absf(x[i]);
        if (a > amax) amax = a;
    }
    const float floor_v = 6.0f * pow2i(-9);  // 6 * 2^-9
    if (amax < floor_v) amax = floor_v;
    const uint8_t sc = e4m3_enc(amax / 6.0f);
    const float s = e4m3_dec(sc);
    for (int j = 0; j < 8; ++j) {
        float t0 = x[2 * j] / s;
        float t1 = x[2 * j + 1] / s;
        if (t0 > 6.0f) t0 = 6.0f;
        if (t0 < -6.0f) t0 = -6.0f;
        if (t1 > 6.0f) t1 = 6.0f;
        if (t1 < -6.0f) t1 = -6.0f;
        const uint8_t c0 = e2m1_enc(t0);
        const uint8_t c1 = e2m1_enc(t1);
        packed8[j] = (uint8_t)((c0 & 0x0fu) | ((c1 & 0x0fu) << 4));
    }
    *scale_byte = sc;
}

// Pack a D-wide fp32 row into the compressed format: [D/2 packed][D/16 E4M3 scales].
VJ_CSA_HD void fp4_e4m3_pack_row(const float* x, uint8_t* row, uint32_t D) {
    const uint32_t nb = D >> 4;
    const uint32_t code_bytes = D >> 1;
    for (uint32_t b = 0; b < nb; ++b)
        fp4_e4m3_block(x + b * 16u, row + b * 8u, row + code_bytes + b);
}

// ---- decode row elements (templated so device address-space pointers keep global_load) ----
template <typename P>
VJ_CSA_HD float decode_window_elem(P row, uint32_t d, uint32_t lat) {
    return e4m3_dec(row[d]) * e8m0_dec(row[lat + (d >> 5)]);
}
template <typename P>
VJ_CSA_HD float decode_cmp_elem(P row, uint32_t d, uint32_t lat) {
    const uint8_t byte = (uint8_t)row[d >> 1];
    const uint32_t code = (d & 1u) ? (uint32_t)(byte >> 4) : (uint32_t)(byte & 0x0fu);
    return e2m1_dec(code) * e4m3_dec((uint8_t)row[(lat >> 1) + (d >> 4)]);
}

// ---- RoPE adjacent-pair rotation (tail 64 dims), sign +1 forward / -1 inverse ----
VJ_CSA_HD void rope_pair(float x0, float x1, float c, float s, int32_t sign, float* o0, float* o1) {
    const float sn = (sign < 0) ? -s : s;
    *o0 = x0 * c - x1 * sn;
    *o1 = x0 * sn + x1 * c;
}

VJ_CSA_HD void rope_tail_row(float* row, uint32_t dim, uint32_t pos, const float* inv_freq, int32_t sign) {
    if (dim < 64u) return;
    const uint32_t base = dim - 64u;
    for (uint32_t p = 0; p < 32u; ++p) {
        const float angle = (float)pos * inv_freq[p];
        float s, c;
        sincosf_local(angle, &s, &c);
        const float x0 = row[base + 2u * p];
        const float x1 = row[base + 2u * p + 1u];
        float o0, o1;
        rope_pair(x0, x1, c, s, sign, &o0, &o1);
        row[base + 2u * p] = o0;
        row[base + 2u * p + 1u] = o1;
    }
}

// ---- float score -> monotone unsigned key (higher key = larger score; lower index wins ties) ----
VJ_CSA_HD uint32_t float_key(float f) {
    uint32_t u = f2u(f);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

}  // namespace vj_csa

#undef VJ_CSA_UNROLL
#undef VJ_CSA_UNROLL_1
