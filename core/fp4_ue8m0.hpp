// SPDX-License-Identifier: AGPL-3.0-only
// OCP MX FP4 (E2M1) codes with UE8M0 block scales: the arithmetic of a block-FP4 checkpoint.
//
// A block-FP4 tensor stores two streams: weight codes packed two per byte (a 4-bit float each) and one
// 8-bit unsigned exponent per block of `block` weights. The value of element i is
//     code_i * 2^(e_{i/block} - 127)
// where code_i is the signed E2M1 value of its nibble. Nothing here knows which model or which tensor it is
// looking at: E2M1 and UE8M0 are number formats, so the same routines decode every FP4 tensor of every
// checkpoint that uses them.
//
// E2M1 is sign(1) exponent(2, bias 1) mantissa(1); its sixteen values are ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}. The
// format is exact for every one of them, so decode -> encode is the identity on all sixteen codes
// (tests/test_fp4_ue8m0.cpp checks that, and bit-exactness of the whole block decode against an
// independently derived table).
//
// UE8M0 is exponent-only: e = 0 is 2^-127, e = 254 is 2^127, e = 255 is NaN. It is a pure power of two, so a
// UE8M0 scale never rounds a product: a block's FP32 reference is exact to the code it came from.
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

namespace vegajet::quant {

// The eight magnitudes of E2M1, indexed by (exponent, mantissa).
inline constexpr float kFp4E2M1Magnitude[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

// Nibble order inside a packed byte. Checkpoints disagree; the caller states which one it holds instead of
// this header guessing. LowFirst = the even element sits in bits 0..3.
enum class NibbleOrder { LowFirst = 0, HighFirst = 1 };

// One 4-bit code -> its exact value.
inline float fp4_e2m1_to_f32(uint8_t code) {
    const float v = kFp4E2M1Magnitude[code & 0x7u];
    return (code & 0x8u) ? -v : v;
}

// One 8-bit unsigned exponent -> 2^(e-127), NaN at 255.
inline float ue8m0_to_f32(uint8_t e) {
    if (e == 0xFFu) return std::numeric_limits<float>::quiet_NaN();
    return std::ldexp(1.0f, static_cast<int>(e) - 127);
}

// Exact value of one code under one block scale.
inline float fp4_ue8m0_to_f32(uint8_t code, uint8_t scale) {
    return fp4_e2m1_to_f32(code) * ue8m0_to_f32(scale);
}

// Nearest E2M1 code for a value already divided by its block scale. Ties resolve to the smaller magnitude so
// the encoder is deterministic and round-trips every representable value exactly. Saturation is reported, not
// clamped silently: a block whose scale is too small loses range, and the caller can count it.
inline uint8_t fp4_e2m1_from_f32(float v, bool* saturated = nullptr) {
    const bool neg = std::signbit(v);
    const float a = std::fabs(v);
    uint8_t best = 0;
    float best_err = std::fabs(a - kFp4E2M1Magnitude[0]);
    for (uint8_t k = 1; k < 8; ++k) {
        const float err = std::fabs(a - kFp4E2M1Magnitude[k]);
        if (err < best_err) {
            best_err = err;
            best = k;
        }
    }
    if (saturated) *saturated = a > kFp4E2M1Magnitude[7];
    return static_cast<uint8_t>(best | (neg ? 0x8u : 0x0u));
}

// The smallest UE8M0 exponent whose power of two is >= v (v > 0). 0 when v is not positive or out of range:
// UE8M0 cannot represent anything but a positive power of two.
inline uint8_t ue8m0_from_f32_exact(float v) {
    if (!(v > 0.0f) || !std::isfinite(v)) return 0;
    int e = 0;
    const float m = std::frexp(v, &e);  // v = m * 2^e, m in [0.5, 1)
    if (m != 0.5f) return 0;            // not a power of two
    const int biased = e - 1 + 127;     // v = 2^(e-1)
    if (biased < 0 || biased > 254) return 0;
    return static_cast<uint8_t>(biased);
}

// Decode `n_blocks` consecutive block-32 FP4 blocks: `codes` holds `n_blocks * 16` bytes (two codes per byte),
// `scales` holds `n_blocks` UE8M0 bytes, and `out` receives `n_blocks * 32` FP32 values.
inline void decode_fp4_ue8m0_blocks(const uint8_t* codes, const uint8_t* scales, uint32_t n_blocks, float* out,
                                    NibbleOrder order = NibbleOrder::LowFirst) {
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const float s = ue8m0_to_f32(scales[b]);
        const uint8_t* src = codes + static_cast<size_t>(b) * 16;
        float* dst = out + static_cast<size_t>(b) * 32;
        for (uint32_t j = 0; j < 16; ++j) {
            const uint8_t lo = static_cast<uint8_t>(src[j] & 0x0Fu);
            const uint8_t hi = static_cast<uint8_t>(src[j] >> 4);
            const bool low_first = order == NibbleOrder::LowFirst;
            dst[2 * j] = fp4_e2m1_to_f32(low_first ? lo : hi) * s;
            dst[2 * j + 1] = fp4_e2m1_to_f32(low_first ? hi : lo) * s;
        }
    }
}

// Pack `n_blocks` blocks of FP32 values back into codes, given one already-decoded scale byte per block.
// Used by the encoder side of the tests and by tools that synthesise FP4 fixtures.
inline void encode_fp4_ue8m0_blocks(const float* in, const uint8_t* scales, uint32_t n_blocks, uint8_t* codes,
                                    NibbleOrder order = NibbleOrder::LowFirst) {
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const float s = ue8m0_to_f32(scales[b]);
        const float inv = s > 0.0f && std::isfinite(s) ? 1.0f / s : 0.0f;
        const float* src = in + static_cast<size_t>(b) * 32;
        uint8_t* dst = codes + static_cast<size_t>(b) * 16;
        for (uint32_t j = 0; j < 16; ++j) {
            const uint8_t c0 = fp4_e2m1_from_f32(src[2 * j] * inv);
            const uint8_t c1 = fp4_e2m1_from_f32(src[2 * j + 1] * inv);
            const bool low_first = order == NibbleOrder::LowFirst;
            dst[j] = low_first ? static_cast<uint8_t>(c0 | (c1 << 4)) : static_cast<uint8_t>(c1 | (c0 << 4));
        }
    }
}

}  // namespace vegajet::quant
