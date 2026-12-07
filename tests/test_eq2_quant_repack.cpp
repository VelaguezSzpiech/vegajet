// SPDX-License-Identifier: AGPL-3.0-only
// Independent reference + refusal suite for core/eq2_quant_repack.*
//
// The reference side of this file is written from the GGUF block spec and from the frozen ABI header
// (ops/kernels/vj_moe_eq2_desc.hpp) only. It never asks the code under test for an expected value:
//   * ref_f16_to_f32 / ref_f32_to_f16 : a second FP16 implementation (value based, ldexp + nearbyint)
//   * ref_decode_block                : one decoder per source type (Q4_K, Q3_K, IQ4_XS, IQ4_NL, IQ3_XXS)
//   * ref_decode_plane                : the documented VJ_Q4_DOT8 / VJ_Q3_DOT8 32-weight slot layout
//   * ref_nearest_code                : the nearest-code map of a decoded group for a given FP16 scale
//   * synth_plane                     : source blocks generated in the CODE domain (block parameters and
//                                       codes are drawn, then decoded by ref_decode_block), so the FP32
//                                       reference is exactly what a real GGUF file would decode to
//
// What the target grids can hold (this is why some checks assert exact equality and others a bound):
//   VJ_Q4_DOT8 = one FP16 d per 32 weights times a signed int4 code -> 16 evenly spaced levels,
//   VJ_Q3_DOT8 = one FP16 d per 32 weights times a code in [-4,3]  ->  8 evenly spaced levels.
// Q4_K (affine d*sc*q - dmin*m) and Q3_K (codes already in [-4,3]) can therefore be reproduced bit for
// bit when the offset cancels / the two 16-weight sub-scales agree, and that is checked with exact float
// comparison. IQ4_XS / IQ4_NL carry 16 non-uniform kvalues_iq4nl levels and IQ3_XXS carries 16 levels (8
// grid magnitudes x sign, and only 8 codes are available), so those re-quantisations are bounded, not
// exact; they are checked for code-domain agreement, a half-step error bound and a cosine floor.
#include "core/eq2_quant_repack.hpp"

#include "core/ggml_iq_tables.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

namespace eq2 = vegajet::eq2;
namespace T = vegajet::ggml_tables;

int g_checks = 0;
int g_failed = 0;
double g_worst_rms = 0.0;
double g_worst_max_rel = 0.0;
const char* g_worst_rms_name = "-";
uint64_t g_promoted_bytes = 0;
uint64_t g_promoted_delta = 0;

void check_impl(bool ok, const char* expr, int line) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::printf("FAIL line %d: %s\n", line, expr);
    }
}
#define CHECK(cond) check_impl((cond), #cond, __LINE__)

// ---------------------------------------------------------------------------------------------------
// FP16, second implementation
// ---------------------------------------------------------------------------------------------------
float ref_f16_to_f32(uint16_t h) {
    const float sign = (h & 0x8000u) ? -1.0f : 1.0f;
    const int exponent = (h >> 10) & 0x1F;
    const int mantissa = h & 0x3FF;
    if (exponent == 0) return sign * std::ldexp(static_cast<float>(mantissa), -24);
    if (exponent == 31) {
        if (mantissa) return std::numeric_limits<float>::quiet_NaN();
        return sign * std::numeric_limits<float>::infinity();
    }
    return sign * std::ldexp(static_cast<float>(1024 + mantissa), exponent - 25);
}

uint16_t ref_f32_to_f16(float f) {
    if (std::isnan(f)) return 0x7E00u;
    const uint16_t s = std::signbit(f) ? 0x8000u : 0u;
    const double a = std::fabs(static_cast<double>(f));
    if (std::isinf(a)) return static_cast<uint16_t>(s | 0x7C00u);
    if (a > 65519.9999) return static_cast<uint16_t>(s | 0x7C00u);   // rounds past 65504
    if (a < 6.103515625e-05) {                                       // subnormal, quantum 2^-24
        const double r = std::nearbyint(a * 16777216.0);
        return static_cast<uint16_t>(s | static_cast<uint16_t>(r));
    }
    int e2 = 0;
    const double m2 = std::frexp(a, &e2);   // a == m2 * 2^e2, 0.5 <= m2 < 1
    int e = e2 - 1;                          // a == (2*m2) * 2^e, 1 <= 2*m2 < 2
    double sig = std::nearbyint(std::ldexp(m2 * 2.0, 10));   // ties to even, [1024, 2048]
    if (sig >= 2048.0) {
        sig = 1024.0;
        ++e;
    }
    if (e > 15) return static_cast<uint16_t>(s | 0x7C00u);
    const int bits = ((e + 15) << 10) | (static_cast<int>(sig) - 1024);
    return static_cast<uint16_t>(s | static_cast<uint16_t>(bits));
}

// ---------------------------------------------------------------------------------------------------
// Source block decoders (GGUF spec)
// ---------------------------------------------------------------------------------------------------
uint16_t ld16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}
uint32_t ld32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

// Q4_K: d(fp16), dmin(fp16), 8 x (6-bit scale, 6-bit min) packed in 12 B, 128 nibble bytes.
void ref_q4_K_scale_min(uint32_t j, const uint8_t* q, uint32_t* sc, uint32_t* mn) {
    if (j < 4u) {
        *sc = static_cast<uint32_t>(q[j] & 0x3Fu);
        *mn = static_cast<uint32_t>(q[j + 4u] & 0x3Fu);
    } else {
        *sc = static_cast<uint32_t>((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4));
        *mn = static_cast<uint32_t>((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
    }
}

void ref_decode_q4_K(const uint8_t* blk, float* y) {
    const float d = ref_f16_to_f32(ld16(blk + 0));
    const float dmin = ref_f16_to_f32(ld16(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* q = blk + 16;
    uint32_t is = 0;
    for (uint32_t chunk = 0; chunk < 4u; ++chunk) {
        uint32_t sc = 0, mn = 0;
        ref_q4_K_scale_min(is + 0u, scales, &sc, &mn);
        const float dl = d * static_cast<float>(sc);
        const float ml = dmin * static_cast<float>(mn);
        ref_q4_K_scale_min(is + 1u, scales, &sc, &mn);
        const float dh = d * static_cast<float>(sc);
        const float mh = dmin * static_cast<float>(mn);
        for (uint32_t l = 0; l < 32u; ++l) {
            const float a = dl * static_cast<float>(q[l] & 0x0Fu);
            y[chunk * 64u + l] = a - ml;
        }
        for (uint32_t l = 0; l < 32u; ++l) {
            const float a = dh * static_cast<float>(q[l] >> 4);
            y[chunk * 64u + 32u + l] = a - mh;
        }
        q += 32;
        is += 2u;
    }
}

// Q3_K: hmask[32], qs[64], 16 x 6-bit sub-scale in 12 B, d(fp16) at the end of the 110 B block.
void ref_decode_q3_K(const uint8_t* blk, float* y) {
    const float d_all = ref_f16_to_f32(ld16(blk + 108));
    const uint8_t* hm = blk + 0;
    const uint8_t* qs = blk + 32;
    uint32_t packed[4] = {};
    std::memcpy(packed, blk + 96, 12);
    const uint32_t t = packed[2];
    int8_t sc[16];
    for (uint32_t b = 0; b < 4u; ++b) {
        sc[b] = static_cast<int8_t>((packed[0] >> (8u * b)) & 0x0Fu);
        sc[4u + b] = static_cast<int8_t>((packed[1] >> (8u * b)) & 0x0Fu);
        sc[8u + b] = static_cast<int8_t>((packed[0] >> (8u * b + 4u)) & 0x0Fu);
        sc[12u + b] = static_cast<int8_t>((packed[1] >> (8u * b + 4u)) & 0x0Fu);
        // ... plus the two high bits of each 6-bit scale, taken from byte b of the third word.
        sc[b] = static_cast<int8_t>(sc[b] | (((t >> (8u * b + 0u)) & 0x03u) << 4));
        sc[4u + b] = static_cast<int8_t>(sc[4u + b] | (((t >> (8u * b + 2u)) & 0x03u) << 4));
        sc[8u + b] = static_cast<int8_t>(sc[8u + b] | (((t >> (8u * b + 4u)) & 0x03u) << 4));
        sc[12u + b] = static_cast<int8_t>(sc[12u + b] | (((t >> (8u * b + 6u)) & 0x03u) << 4));
    }
    uint32_t o = 0;
    uint32_t is = 0;
    for (uint32_t kb = 0; kb < 2u; ++kb) {
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t shift = 2u * j;
            const uint32_t bit = 1u << (j + 4u * kb);
            const float d_lo = d_all * static_cast<float>(static_cast<int32_t>(sc[is++]) - 32);
            for (uint32_t l = 0; l < 16u; ++l) {
                const int32_t code = static_cast<int32_t>((qs[32u * kb + l] >> shift) & 3u);
                const int32_t hb = (hm[l] & bit) ? 0 : 4;
                y[o++] = d_lo * static_cast<float>(code - hb);
            }
            const float d_hi = d_all * static_cast<float>(static_cast<int32_t>(sc[is++]) - 32);
            for (uint32_t l = 0; l < 16u; ++l) {
                const int32_t code = static_cast<int32_t>((qs[32u * kb + 16u + l] >> shift) & 3u);
                const int32_t hb = (hm[16u + l] & bit) ? 0 : 4;
                y[o++] = d_hi * static_cast<float>(code - hb);
            }
        }
    }
}

// IQ3_XXS: d(fp16), 64 grid bytes, 32 bytes of (4-bit sub-scale | 4 x 7-bit sign code).
void ref_decode_iq3_xxs(const uint8_t* blk, float* y) {
    const float d = ref_f16_to_f32(ld16(blk + 0));
    const uint8_t* grid = blk + 2;
    const uint8_t* ss = blk + 66;
    for (uint32_t ib = 0; ib < 8u; ++ib) {
        const uint32_t aux = ld32(ss + 4u * ib);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        for (uint32_t l = 0; l < 4u; ++l) {
            const uint32_t signs = T::ksigns_iq2xs[(aux >> (7u * l)) & 127u];
            const uint32_t g0 = T::iq3xxs_grid[grid[8u * ib + 2u * l + 0u]];
            const uint32_t g1 = T::iq3xxs_grid[grid[8u * ib + 2u * l + 1u]];
            for (uint32_t j = 0; j < 4u; ++j) {
                const float v0 = db * static_cast<float>((g0 >> (8u * j)) & 0xFFu);
                y[32u * ib + 8u * l + j] = (signs & T::kmask_iq2xs[j]) ? -v0 : v0;
                const float v1 = db * static_cast<float>((g1 >> (8u * j)) & 0xFFu);
                y[32u * ib + 8u * l + 4u + j] = (signs & T::kmask_iq2xs[j + 4u]) ? -v1 : v1;
            }
        }
    }
}

// IQ4_XS: d(fp16), scales_h(2 B), scales_l(4 B), 128 nibble bytes; one 6-bit sub-scale per 32 weights.
void ref_decode_iq4_xs(const uint8_t* blk, float* y) {
    const float d = ref_f16_to_f32(ld16(blk + 0));
    const uint32_t scales_h = static_cast<uint32_t>(ld16(blk + 2));
    const uint8_t* qs = blk + 8;
    for (uint32_t ib = 0; ib < 8u; ++ib) {
        const int32_t lo = static_cast<int32_t>((blk[4u + ib / 2u] >> (4u * (ib % 2u))) & 0x0Fu);
        const int32_t hi = static_cast<int32_t>((scales_h >> (2u * ib)) & 3u);
        const float dl = d * static_cast<float>((lo | (hi << 4)) - 32);
        for (uint32_t j = 0; j < 16u; ++j) {
            y[32u * ib + j] = dl * static_cast<float>(T::kvalues_iq4nl[qs[j] & 0x0Fu]);
            y[32u * ib + j + 16u] = dl * static_cast<float>(T::kvalues_iq4nl[qs[j] >> 4]);
        }
        qs += 16;
    }
}

// IQ4_NL: d(fp16) + 16 nibble bytes per 32 weights.
void ref_decode_iq4_nl(const uint8_t* blk, float* y) {
    const float d = ref_f16_to_f32(ld16(blk + 0));
    for (uint32_t j = 0; j < 16u; ++j) {
        y[j] = d * static_cast<float>(T::kvalues_iq4nl[blk[2u + j] & 0x0Fu]);
        y[j + 16u] = d * static_cast<float>(T::kvalues_iq4nl[blk[2u + j] >> 4]);
    }
}

uint32_t block_elems_of(uint32_t ggml_type) {
    switch (ggml_type) {
        case 12u: case 11u: case 23u: case 18u: return 256u;
        case 20u: return 32u;
        default: return 0u;
    }
}
uint32_t block_bytes_of(uint32_t ggml_type) {
    switch (ggml_type) {
        case 12u: return 144u;
        case 11u: return 110u;
        case 23u: return 136u;
        case 20u: return 18u;
        case 18u: return 98u;
        default: return 0u;
    }
}

void ref_decode_block(uint32_t ggml_type, const uint8_t* blk, float* y) {
    switch (ggml_type) {
        case 12u: ref_decode_q4_K(blk, y); break;
        case 11u: ref_decode_q3_K(blk, y); break;
        case 23u: ref_decode_iq4_xs(blk, y); break;
        case 20u: ref_decode_iq4_nl(blk, y); break;
        case 18u: ref_decode_iq3_xxs(blk, y); break;
        default: break;
    }
}

// ---------------------------------------------------------------------------------------------------
// Plane decode from the frozen ABI's documented slot layout
// ---------------------------------------------------------------------------------------------------
uint32_t ref_code_row_bytes(uint32_t format, uint32_t cols) {
    if (format == 0u) return (cols / 8u) * 4u;
    return ((cols + 31u) / 32u) * 12u;
}

// Decodes one plane row. `format` 0 == VJ_Q4_DOT8, 1 == VJ_Q3_DOT8.
void ref_decode_plane_row(uint32_t format, uint32_t cols, const uint8_t* codes, const uint8_t* scales,
                          float* out) {
    const uint32_t slots = cols / 32u;
    for (uint32_t s = 0; s < slots; ++s) {
        const float d = ref_f16_to_f32(ld16(scales + 2u * s));
        const uint32_t base = 32u * s;
        if (format == 0u) {
            const uint8_t* p = codes + 16u * s;
            for (uint32_t j = 0; j < 4u; ++j) {
                for (uint32_t b = 0; b < 4u; ++b) {
                    const uint32_t lo = p[4u * j + b] & 0x0Fu;
                    const uint32_t hi = p[4u * j + b] >> 4;
                    out[base + 4u * j + b] =
                        d * static_cast<float>(static_cast<int32_t>(lo) - (lo >= 8u ? 16 : 0));
                    out[base + 16u + 4u * j + b] =
                        d * static_cast<float>(static_cast<int32_t>(hi) - (hi >= 8u ? 16 : 0));
                }
            }
        } else {
            const uint8_t* p = codes + 12u * s;
            const uint32_t low0 = ld32(p + 0);
            const uint32_t low1 = ld32(p + 4);
            const uint32_t msb = ld32(p + 8);
            for (uint32_t w = 0; w < 32u; ++w) {
                const uint32_t low = (w < 16u) ? (low0 >> (2u * w)) : (low1 >> (2u * (w - 16u)));
                const uint32_t nib = (low & 3u) | (((msb >> w) & 1u) << 2);
                const int32_t code = static_cast<int32_t>(nib) - static_cast<int32_t>(eq2::kQ3CodeBias);
                out[base + w] = d * static_cast<float>(code);
            }
        }
    }
}

// Nearest integer code of `v` for scale `d`, clamped to [lo, hi] (ties away from zero, the rule the
// repacker documents).
int32_t ref_nearest_code(float v, float d, int32_t lo, int32_t hi) {
    const double t = static_cast<double>(v) / static_cast<double>(d);
    const int32_t r = t >= 0.0 ? static_cast<int32_t>(std::floor(t + 0.5))
                              : static_cast<int32_t>(std::ceil(t - 0.5));
    return r < lo ? lo : (r > hi ? hi : r);
}

// ---------------------------------------------------------------------------------------------------
// Synthetic source planes, generated in the code domain
// ---------------------------------------------------------------------------------------------------
struct Rng {
    std::mt19937_64 g;
    explicit Rng(uint64_t seed) : g(seed) {}
    uint32_t below(uint32_t n) { return static_cast<uint32_t>(g() % n); }
    uint32_t span(uint32_t lo, uint32_t hi) { return lo + below(hi - lo + 1u); }   // inclusive
    // finite FP16 with a plausible FFN weight-scale exponent
    uint16_t scale_fp16() { return static_cast<uint16_t>((span(3u, 20u) << 10) | below(1024u)); }
};

void put16(uint8_t* p, uint16_t h) {
    p[0] = static_cast<uint8_t>(h & 0xFFu);
    p[1] = static_cast<uint8_t>(h >> 8);
}

// Q4_K block. mode 1 ("representable"): every 32-weight sub-block shares (scale, min) with min == 8*scale
// and d == dmin == 2^-7, so the values are d*scale*(q-8) and land exactly on the VJ_Q4_DOT8 grid.
// mode 0: realistic affine blocks -- dmin == d, m ~ 8*sc*(d/dmin) with a few percent of encoder slack,
// so the affine offset is close to, but not exactly, the target's 8*step.
void synth_q4_K(Rng& r, uint32_t mode, uint32_t seed, uint8_t* blk) {
    std::memset(blk, 0, 144);
    const uint16_t d = (mode == 1u) ? static_cast<uint16_t>(0x2000u) : r.scale_fp16();
    const uint16_t dmin = (mode == 1u) ? static_cast<uint16_t>(0x2000u) : d;
    put16(blk + 0, d);
    put16(blk + 2, dmin);
    const float dval = ref_f16_to_f32(d);
    const float dmval = ref_f16_to_f32(dmin);
    uint32_t sc[8], mn[8];
    for (uint32_t j = 0; j < 8u; ++j) {
        if (mode == 1u) {
            sc[j] = 1u + (j % 7u);
            mn[j] = 8u * sc[j];
        } else if (mode == 2u) {
            sc[j] = r.span(1u, 63u);       // adversarial: the affine offset lands anywhere
            mn[j] = r.below(64u);
        } else {
            // Realistic: dmin == d and the 6-bit min puts the affine offset at code -8 (m ~ 8*scale, the
            // regime a Q4_K encoder produces for sub-blocks of comparable range), with +-3% slack.
            sc[j] = r.span(1u, 7u);
            const float want = 8.0f * static_cast<float>(sc[j]) * dval / dmval;
            const float jittered = want * (0.97f + 0.06f * static_cast<float>(r.below(100u)) / 100.0f);
            const float clamped = jittered < 0.0f ? 0.0f : (jittered > 63.0f ? 63.0f : jittered);
            mn[j] = static_cast<uint32_t>(clamped + 0.5f);
            if (mn[j] > 63u) mn[j] = 63u;
        }
    }
    uint8_t* q = blk + 4;
    for (uint32_t j = 0; j < 4u; ++j) q[j] = static_cast<uint8_t>(sc[j]);
    for (uint32_t j = 0; j < 4u; ++j) q[4u + j] = static_cast<uint8_t>(mn[j]);
    for (uint32_t j = 4u; j < 8u; ++j) {
        const uint32_t i = j - 4u;
        q[i] = static_cast<uint8_t>((q[i] & 0x3Fu) | ((sc[j] >> 4) << 6));
        q[4u + i] = static_cast<uint8_t>((q[4u + i] & 0x3Fu) | ((mn[j] >> 4) << 6));
        q[8u + i] = static_cast<uint8_t>((sc[j] & 0x0Fu) | ((mn[j] & 0x0Fu) << 4));
    }
    uint8_t* qs = blk + 16;
    for (uint32_t chunk = 0; chunk < 4u; ++chunk) {
        for (uint32_t l = 0; l < 32u; ++l) {
            uint32_t lo, hi;
            if (mode == 1u) {   // every 32-weight group spans the whole 0..15 code range
                lo = (seed + chunk * 64u + l) % 16u;
                hi = (seed + chunk * 64u + 32u + l) % 16u;
            } else {
                lo = r.below(16u);
                hi = r.below(16u);
            }
            qs[32u * chunk + l] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

// Q3_K block. mode 1: one shared 6-bit scale per 32-weight slot and d == 2^-7, so the values are
// d*(s-32)*c with c in {-4..3}: exactly representable in VJ_Q3_DOT8. mode 0: the two 16-weight halves of
// a slot differ by a few percent, which is the only error a 3-bit target can introduce.
void synth_q3_K(Rng& r, uint32_t mode, uint32_t seed, uint8_t* blk) {
    std::memset(blk, 0, 110);
    put16(blk + 108, (mode == 1u) ? static_cast<uint16_t>(0x2000u) : r.scale_fp16());
    uint32_t stored[16];
    for (uint32_t s = 0; s < 8u; ++s) {
        if (mode == 1u) {
            const uint32_t v = 32u + 1u + (s % 15u);
            stored[2u * s + 0u] = v;
            stored[2u * s + 1u] = v;
        } else if (mode == 2u) {
            stored[2u * s + 0u] = 1u + r.below(63u);   // adversarial: halves unrelated
            stored[2u * s + 1u] = 1u + r.below(63u);
        } else {
            const uint32_t base = r.span(6u, 26u);      // realistic: halves within +-1 of each other
            stored[2u * s + 0u] = 32u + base;
            stored[2u * s + 1u] = 32u + base + r.span(0u, 2u) - 1u;
        }
    }
    uint8_t* sc = blk + 96;
    for (uint32_t b = 0; b < 4u; ++b) {
        sc[b] = static_cast<uint8_t>((stored[b] & 0x0Fu) | ((stored[8u + b] & 0x0Fu) << 4));
        sc[4u + b] = static_cast<uint8_t>((stored[4u + b] & 0x0Fu) | ((stored[12u + b] & 0x0Fu) << 4));
        sc[8u + b] = static_cast<uint8_t>((stored[b] >> 4) | ((stored[4u + b] >> 4) << 2) |
                                          ((stored[8u + b] >> 4) << 4) | ((stored[12u + b] >> 4) << 6));
    }
    uint8_t* hm = blk + 0;
    uint8_t* qs = blk + 32;
    for (uint32_t kb = 0; kb < 2u; ++kb) {
        for (uint32_t j = 0; j < 4u; ++j) {
            for (uint32_t l = 0; l < 16u; ++l) {
                for (uint32_t half = 0; half < 2u; ++half) {
                    const uint32_t w = 32u * kb + 32u * j + 16u * half + l;
                    const int32_t c = (mode == 1u) ? static_cast<int32_t>((seed + w) % 8u) - 4
                                                   : static_cast<int32_t>(r.below(8u)) - 4;
                    const uint32_t q2 = static_cast<uint32_t>(c >= 0 ? c : c + 4);
                    const uint32_t byte = 32u * kb + 16u * half + l;
                    const uint32_t shift = 2u * j;
                    qs[byte] = static_cast<uint8_t>((qs[byte] & ~(3u << shift)) | (q2 << shift));
                    if (c >= 0) hm[16u * half + l] |= static_cast<uint8_t>(1u << (j + 4u * kb));
                }
            }
        }
    }
}

// IQ4_XS block. mode 1: one shared sub-scale for the whole block.
void synth_iq4_xs(Rng& r, uint32_t mode, uint32_t seed, uint8_t* blk) {
    std::memset(blk, 0, 136);
    put16(blk + 0, r.scale_fp16());
    const uint32_t shared = 26u + (seed % 6u);
    uint16_t sh = 0;
    for (uint32_t ib = 0; ib < 8u; ++ib) {
        const uint32_t ls = (mode == 1u) ? shared : (mode == 2u ? r.span(1u, 31u) : r.span(20u, 31u));
        blk[4u + ib / 2u] = static_cast<uint8_t>(
            blk[4u + ib / 2u] | static_cast<uint8_t>((ls & 0x0Fu) << (4u * (ib % 2u))));
        sh = static_cast<uint16_t>(sh | static_cast<uint16_t>(((ls >> 4) & 3u) << (2u * ib)));
    }
    put16(blk + 2, sh);
    for (uint32_t i = 0; i < 128u; ++i) blk[8u + i] = static_cast<uint8_t>(r.below(256u));
}

// IQ4_NL block (32 weights).
void synth_iq4_nl(Rng& r, uint32_t mode, uint32_t seed, uint8_t* blk) {
    (void)mode;
    (void)seed;
    std::memset(blk, 0, 18);
    put16(blk + 0, r.scale_fp16());
    for (uint32_t i = 0; i < 16u; ++i) blk[2u + i] = static_cast<uint8_t>(r.below(256u));
}

// IQ3_XXS block: 16 non-uniform levels per 32 weights, so no mode can make it exact.
void synth_iq3_xxs(Rng& r, uint32_t mode, uint32_t seed, uint8_t* blk) {
    (void)seed;
    std::memset(blk, 0, 98);
    put16(blk + 0, r.scale_fp16());
    for (uint32_t i = 0; i < 64u; ++i) blk[2u + i] = static_cast<uint8_t>(r.below(256u));
    for (uint32_t ib = 0; ib < 8u; ++ib) {
        const uint32_t s4 = (mode == 2u) ? r.span(0u, 15u) : r.span(4u, 15u);
        uint32_t aux = s4 << 28;
        for (uint32_t l = 0; l < 4u; ++l) aux |= (r.below(128u) << (7u * l));
        put16(blk + 66u + 4u * ib + 0u, static_cast<uint16_t>(aux & 0xFFFFu));
        put16(blk + 66u + 4u * ib + 2u, static_cast<uint16_t>((aux >> 16) & 0xFFFFu));
    }
}

std::vector<uint8_t> synth_plane(uint32_t ggml_type, uint32_t rows, uint32_t cols, uint32_t mode,
                                 uint64_t seed) {
    const uint32_t be = block_elems_of(ggml_type);
    const uint32_t bb = block_bytes_of(ggml_type);
    const uint32_t blocks_per_row = cols / be;
    const uint32_t row_bytes = blocks_per_row * bb;
    std::vector<uint8_t> plane(static_cast<size_t>(row_bytes) * rows, 0u);
    Rng r(seed);
    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t b = 0; b < blocks_per_row; ++b) {
            uint8_t* blk = plane.data() + static_cast<size_t>(row) * row_bytes + b * bb;
            switch (ggml_type) {
                case 12u: synth_q4_K(r, mode, row + b, blk); break;
                case 11u: synth_q3_K(r, mode, row + b, blk); break;
                case 23u: synth_iq4_xs(r, mode, row + b, blk); break;
                case 20u: synth_iq4_nl(r, mode, row + b, blk); break;
                case 18u: synth_iq3_xxs(r, mode, row + b, blk); break;
                default: break;
            }
        }
    }
    return plane;
}

std::vector<float> ref_decode_plane(uint32_t ggml_type, const std::vector<uint8_t>& plane, uint32_t rows,
                                    uint32_t cols) {
    const uint32_t be = block_elems_of(ggml_type);
    const uint32_t bb = block_bytes_of(ggml_type);
    const uint32_t blocks_per_row = cols / be;
    std::vector<float> out(static_cast<size_t>(rows) * cols, 0.0f);
    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = plane.data() + (static_cast<size_t>(row) * blocks_per_row + b) * bb;
            ref_decode_block(ggml_type, blk, out.data() + static_cast<size_t>(row) * cols + b * be);
        }
    }
    return out;
}

std::vector<float> ref_decode_native(const eq2::Eq2Plane& p) {
    std::vector<float> out(static_cast<size_t>(p.layout.rows) * p.layout.cols, 0.0f);
    for (uint32_t r = 0; r < p.layout.rows; ++r) {
        ref_decode_plane_row(p.layout.format, p.layout.cols,
                             p.codes.data() + static_cast<size_t>(r) * p.layout.code_row_stride,
                             p.scales.data() + static_cast<size_t>(r) * p.layout.scale_row_stride,
                             out.data() + static_cast<size_t>(r) * p.layout.cols);
    }
    return out;
}

float plane_scale_at(const eq2::Eq2Plane& p, uint32_t row, uint32_t col) {
    return ref_f16_to_f32(ld16(p.scales.data() + static_cast<size_t>(row) * p.layout.scale_row_stride +
                               2u * (col / 32u)));
}

struct Metrics {
    double cos = 1.0;
    double max_rel = 0.0;   // max |err| / max |ref|
    double rms_rel = 0.0;   // rms(err) / rms(ref): the stable figure of merit
    double max_abs = 0.0;
};

Metrics compare(const std::vector<float>& ref, const std::vector<float>& got) {
    double dot = 0.0, na = 0.0, nb = 0.0, peak = 0.0, maxerr = 0.0, err2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i];
        const double b = got[i];
        const double e = a - b;
        dot += a * b;
        na += a * a;
        nb += b * b;
        err2 += e * e;
        peak = std::max(peak, std::fabs(a));
        maxerr = std::max(maxerr, std::fabs(e));
    }
    Metrics m;
    m.cos = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 1.0;
    m.max_rel = peak > 0.0 ? maxerr / peak : 0.0;
    m.rms_rel = (na > 0.0) ? std::sqrt(err2 / na) : 0.0;
    m.max_abs = maxerr;
    return m;
}

const char* type_name(uint32_t t) {
    switch (t) {
        case 12u: return "Q4_K";
        case 11u: return "Q3_K";
        case 23u: return "IQ4_XS";
        case 20u: return "IQ4_NL";
        case 18u: return "IQ3_XXS";
        default: return "?";
    }
}

constexpr uint32_t kCols = 512u;
constexpr uint64_t kGiB = 1ull << 30;
const uint32_t kIds[5] = {12u, 11u, 23u, 20u, 18u};

eq2::Eq2PlaneRequest req_of(uint32_t ggml_type, uint32_t rows, uint32_t cols, uint32_t tp_rank = 0u,
                            uint32_t tp_world = 1u, uint32_t n_experts = 1u) {
    eq2::Eq2PlaneRequest q{};
    q.ggml_type = ggml_type;
    q.role = eq2::Eq2Role::MoeRoutedGateUp;
    q.rows = rows;
    q.cols = cols;
    q.n_experts = n_experts;
    q.tp_rank = tp_rank;
    q.tp_world = tp_world;
    return q;
}

// ---------------------------------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------------------------------
void check_fp16() {
    CHECK(eq2::eq2_fp16_to_f32(0x0000u) == 0.0f);
    CHECK(eq2::eq2_fp16_to_f32(0x8000u) == 0.0f && std::signbit(eq2::eq2_fp16_to_f32(0x8000u)));
    CHECK(eq2::eq2_fp16_to_f32(0x3C00u) == 1.0f);
    CHECK(eq2::eq2_fp16_to_f32(0xC000u) == -2.0f);
    CHECK(eq2::eq2_fp16_to_f32(0x7BFFu) == 65504.0f);
    CHECK(eq2::eq2_fp16_to_f32(0x0001u) == std::ldexp(1.0f, -24));
    CHECK(std::isinf(eq2::eq2_fp16_to_f32(0x7C00u)));
    CHECK(std::isnan(eq2::eq2_fp16_to_f32(0x7E00u)));
    CHECK(eq2::eq2_f32_to_fp16(1.0f) == 0x3C00u);
    CHECK(eq2::eq2_f32_to_fp16(-2.0f) == 0xC000u);
    CHECK(eq2::eq2_f32_to_fp16(65504.0f) == 0x7BFFu);
    CHECK(eq2::eq2_f32_to_fp16(1.0e9f) == 0x7C00u);
    CHECK(eq2::eq2_f32_to_fp16(0.0f) == 0x0000u);
    CHECK(eq2::eq2_f32_to_fp16(-0.0f) == 0x8000u);
    CHECK(std::isnan(eq2::eq2_fp16_to_f32(eq2::eq2_f32_to_fp16(std::nanf("")))));
    CHECK(!eq2::eq2_fp16_finite(0x7C00u) && !eq2::eq2_fp16_finite(0xFC00u) &&
          !eq2::eq2_fp16_finite(0x7E00u) && eq2::eq2_fp16_finite(0x7BFFu));

    // Every finite FP16 pattern must survive the round trip and agree with the independent implementation.
    uint32_t bad = 0;
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint16_t hv = static_cast<uint16_t>(h);
        const float mine = eq2::eq2_fp16_to_f32(hv);
        const float ref = ref_f16_to_f32(hv);
        if (std::isnan(ref)) {
            if (!std::isnan(mine)) ++bad;
            continue;
        }
        if (std::memcmp(&mine, &ref, 4) != 0) ++bad;
        if (ref_f32_to_f16(ref) != hv) ++bad;
        if (eq2::eq2_f32_to_fp16(ref) != hv) ++bad;
    }
    CHECK(bad == 0u);

    // Random bit patterns: the two converters must agree exactly.
    Rng r(0x9E3779B97F4A7C15ull);
    uint32_t bad2 = 0;
    for (uint32_t i = 0; i < 200000u; ++i) {
        const uint32_t bits = r.below(0xFFFFFFFFu);
        float f;
        std::memcpy(&f, &bits, 4);
        if (std::isnan(f) || std::isinf(f)) continue;
        if (eq2::eq2_f32_to_fp16(f) != ref_f32_to_f16(f)) ++bad2;
    }
    CHECK(bad2 == 0u);
}

void check_traits() {
    for (uint32_t id : kIds) {
        eq2::Eq2SourceTraits t{};
        CHECK(eq2::eq2_source_traits(id, &t));
        const vegajet::GgmlTypeTraits g = vegajet::ggml_type_traits(id);
        CHECK(t.block_elems == g.block_elems);
        CHECK(t.block_bytes == g.block_bytes);
        CHECK(t.ggml_type == id);
        CHECK(t.block_elems == block_elems_of(id) && t.block_bytes == block_bytes_of(id));
        CHECK(std::string(t.name) == std::string(type_name(id)));
    }
    eq2::Eq2SourceTraits t{};
    CHECK(eq2::eq2_source_traits(12u, &t) && t.target == eq2::WeightFormat::VJ_Q4_DOT8);
    CHECK(eq2::eq2_source_traits(11u, &t) && t.target == eq2::WeightFormat::VJ_Q3_DOT8);
    CHECK(eq2::eq2_source_traits(23u, &t) && t.target == eq2::WeightFormat::VJ_Q4_DOT8);
    CHECK(eq2::eq2_source_traits(20u, &t) && t.target == eq2::WeightFormat::VJ_Q4_DOT8);
    CHECK(eq2::eq2_source_traits(18u, &t) && t.target == eq2::WeightFormat::VJ_Q3_DOT8);
    // Every other ggml id is refused by type (Q6_K is the non-Q4_K half of a mixed UD-Q4_K_XL style file).
    const uint32_t refused[10] = {0u, 1u, 2u, 3u, 13u, 14u, 15u, 21u, 99u, 43u};
    for (uint32_t id : refused) {
        eq2::Eq2SourceTraits bad{};
        CHECK(!eq2::eq2_source_traits(id, &bad));
    }
    CHECK(!eq2::eq2_source_traits(12u, nullptr));
    CHECK(eq2::eq2_source_lattice_exact(eq2::Eq2Source::Q4_K));
    CHECK(eq2::eq2_source_lattice_exact(eq2::Eq2Source::Q3_K));
    CHECK(!eq2::eq2_source_lattice_exact(eq2::Eq2Source::IQ4_XS));
    CHECK(!eq2::eq2_source_lattice_exact(eq2::Eq2Source::IQ4_NL));
    CHECK(!eq2::eq2_source_lattice_exact(eq2::Eq2Source::IQ3_XXS));
    CHECK(std::string(eq2::eq2_role_name(eq2::Eq2Role::MoeRoutedDown)) == "MoeRoutedDown");
    CHECK(std::string(eq2::eq2_source_name(eq2::Eq2Source::IQ3_XXS)) == "IQ3_XXS");
}

// Both decoders (the repacker's and this file's, written separately from the spec) must agree bit for bit.
void check_source_decoders() {
    const uint32_t rows = 4u;
    for (uint32_t id : kIds) {
        eq2::Eq2SourceTraits t{};
        CHECK(eq2::eq2_source_traits(id, &t));
        const std::vector<uint8_t> src = synth_plane(id, rows, kCols, 0u, 0xDEC0DE00ull + id);
        const uint32_t be = block_elems_of(id);
        const uint32_t bb = block_bytes_of(id);
        const uint32_t nblocks = rows * kCols / be;
        uint32_t bad = 0;
        for (uint32_t b = 0; b < nblocks; ++b) {
            float mine[256] = {};
            float ref[256] = {};
            std::string why;
            const bool ok = eq2::eq2_decode_source_block(t, src.data() + static_cast<size_t>(b) * bb, mine, &why);
            CHECK(ok);
            if (!ok) {
                std::printf("  %s block %u: %s\n", type_name(id), b, why.c_str());
                continue;
            }
            ref_decode_block(id, src.data() + static_cast<size_t>(b) * bb, ref);
            for (uint32_t i = 0; i < be; ++i) {
                if (std::memcmp(&mine[i], &ref[i], 4) != 0) {
                    if (bad < 4u) {
                        std::printf("  %s block %u elem %u: repacker %g vs reference %g\n", type_name(id), b,
                                    i, static_cast<double>(mine[i]), static_cast<double>(ref[i]));
                    }
                    ++bad;
                }
            }
        }
        CHECK(bad == 0u);
    }
}

void check_layout_contract() {
    eq2::Eq2WeightLayout l{};
    std::string why;

    // TP=1 512 columns, both formats.
    CHECK(eq2::eq2_plane_layout(req_of(12u, 256u, kCols), &l, &why));
    CHECK(l.format == static_cast<uint32_t>(eq2::WeightFormat::VJ_Q4_DOT8));
    CHECK(l.code_row_bytes == kCols / 2u);
    CHECK(l.code_row_bytes == ref_code_row_bytes(0u, kCols));
    CHECK(l.code_row_stride == eq2::align16(l.code_row_bytes));
    CHECK(l.scale_row_bytes == (kCols / 32u) * 2u);
    CHECK(l.scale_row_stride == eq2::align16(l.scale_row_bytes));
    CHECK(l.num_k_tiles == (l.code_row_stride + 255u) / 256u);
    CHECK(l.tp_rank == 0u && l.tp_world == 1u && l.col_offset == 0u);
    CHECK(l.scale_first_group == 0u);
    CHECK(eq2::layout_ok(l));

    // Watchpoint C: VJ_Q3_DOT8 is a 3-bit plane and is only legal on routed MoE experts. Every other role --
    // LM head, router, shared expert, dense mixer, MTP draft -- must be refused outright, never silently requantized.
    {
        const eq2::Eq2Role q3_legal[2] = {eq2::Eq2Role::MoeRoutedGateUp, eq2::Eq2Role::MoeRoutedDown};
        for (eq2::Eq2Role role : q3_legal) {
            eq2::Eq2PlaneRequest q = req_of(11u, 256u, kCols);
            q.role = role;
            why.clear();
            CHECK(eq2::eq2_plane_layout(q, &l, &why));
            CHECK(l.format == static_cast<uint32_t>(eq2::WeightFormat::VJ_Q3_DOT8));
            CHECK(why.empty());
        }
        // Three plane roles carry a real weight plane and are refused for the 3-bit format itself; role Other is
        // refused earlier as "not a weight plane", so it only has to be refused at all.
        const eq2::Eq2Role q3_illegal[3] = {eq2::Eq2Role::MoeShared, eq2::Eq2Role::Dense, eq2::Eq2Role::MtpDraft};
        for (eq2::Eq2Role role : q3_illegal) {
            for (uint32_t id : {11u, 18u}) {   // Q3_K and IQ3_XXS both target VJ_Q3_DOT8
                eq2::Eq2PlaneRequest q = req_of(id, 256u, kCols);
                q.role = role;
                why.clear();
                CHECK(!eq2::eq2_plane_layout(q, &l, &why));
                CHECK(why.find("VJ_Q3_DOT8 is only legal on routed MoE expert planes") != std::string::npos);
            }
        }
        eq2::Eq2PlaneRequest q3_other = req_of(11u, 256u, kCols);
        q3_other.role = eq2::Eq2Role::Other;
        why.clear();
        CHECK(!eq2::eq2_plane_layout(q3_other, &l, &why));
        CHECK(!why.empty());
        // The 4-bit plane is unaffected: a dense layer may still carry VJ_Q4_DOT8.
        eq2::Eq2PlaneRequest dense_q4 = req_of(12u, 256u, kCols);
        dense_q4.role = eq2::Eq2Role::Dense;
        why.clear();
        CHECK(eq2::eq2_plane_layout(dense_q4, &l, &why));
        CHECK(l.format == static_cast<uint32_t>(eq2::WeightFormat::VJ_Q4_DOT8));
    }

    CHECK(eq2::eq2_plane_layout(req_of(11u, 256u, kCols), &l, &why));
    CHECK(l.code_row_bytes == ref_code_row_bytes(1u, kCols));
    CHECK(l.code_row_bytes == (kCols / 32u) * 12u);
    CHECK(l.code_row_stride == eq2::align16(l.code_row_bytes));
    CHECK(eq2::layout_ok(l));

    // The ABI's TP=3 split: whole 32-column quanta, so no scale group is ever split.
    CHECK(eq2::kTp3TotalCols == kCols);
    uint32_t sum_cols = 0u;
    for (uint32_t rank = 0; rank < 3u; ++rank) {
        const uint32_t width = eq2::kTp3ShardCols[rank];
        const uint32_t begin = eq2::tp3_shard_begin(rank);
        CHECK(width % eq2::kQuantumCols == 0u);
        CHECK(begin % eq2::kQuantumCols == 0u);
        CHECK(begin == sum_cols);
        CHECK(eq2::tp3_shard_cols(rank) == width);
        CHECK(eq2::tp3_shard_quanta(rank) == width / eq2::kQuantumCols);
        sum_cols += width;
        for (uint32_t id : {12u, 11u}) {
            CHECK(eq2::eq2_plane_layout(req_of(id, 96u, kCols, rank, 3u, 3u), &l, &why));
            CHECK(l.cols == width);
            CHECK(l.col_offset == begin);
            CHECK(l.tp_rank == rank && l.tp_world == 3u);
            CHECK(l.scale_first_group == begin / 32u);
            CHECK(l.code_row_stride % 16u == 0u && l.scale_row_stride % 16u == 0u);
            CHECK(l.code_row_stride == eq2::align16(l.code_row_bytes));
            CHECK(l.code_row_bytes == ref_code_row_bytes(l.format, width));
            CHECK(l.scale_row_bytes == (width / 32u) * 2u);
            CHECK(l.num_k_tiles == (l.code_row_stride + 255u) / 256u);
            CHECK(eq2::layout_ok(l));
            // No padding of any kind in the code plane: a VJ_Q4_DOT8 row is exactly cols/2 B.
            if (id == 12u) CHECK(l.code_row_bytes == width / 2u);
        }
    }
    CHECK(sum_cols == kCols);
    std::printf("  TP=3 shard widths %u / %u / %u (quantum %u, total %u)\n", eq2::kTp3ShardCols[0],
                eq2::kTp3ShardCols[1], eq2::kTp3ShardCols[2], eq2::kQuantumCols, eq2::kTp3TotalCols);

    // Every legal plane width: a VJ_Q4_DOT8 row is exactly cols/2 B (never padded towards an odd 256 B
    // tile count) and both formats keep 16-byte aligned strides.
    // IQ4_NL is a 32-weight source, so it can feed a plane of any 32-column width: sweep them all and check
    // that VJ_Q4_DOT8 rows are exactly cols/2 B with 16-byte aligned strides (no odd-256 B padding).
    for (uint32_t cols = eq2::kQuantumCols; cols <= kCols; cols += eq2::kQuantumCols) {
        CHECK(eq2::eq2_plane_layout(req_of(20u, 4u, cols), &l, &why));
        CHECK(l.code_row_bytes == ref_code_row_bytes(l.format, cols));
        CHECK(l.code_row_bytes == cols / 2u);
        CHECK(l.code_row_stride == eq2::align16(l.code_row_bytes));
        CHECK(l.scale_row_bytes == (cols / 32u) * 2u);
        CHECK(l.scale_row_stride == eq2::align16(l.scale_row_bytes));
        CHECK(l.num_k_tiles == (l.code_row_stride + 255u) / 256u);
        CHECK(eq2::layout_ok(l));
    }
    // 256-block sources can only feed whole 256-column multiples; anything else is refused by name.
    for (uint32_t cols : {32u, 128u, 384u, 640u}) {
        for (uint32_t id : {12u, 11u, 23u, 18u}) {
            why.clear();
            CHECK(!eq2::eq2_plane_layout(req_of(id, 4u, cols), &l, &why));
            CHECK(!why.empty());
        }
    }
    for (uint32_t cols : {256u, 512u, 768u}) {
        for (uint32_t id : {12u, 11u, 23u, 18u}) {
            CHECK(eq2::eq2_plane_layout(req_of(id, 4u, cols), &l, &why));
            CHECK(l.code_row_bytes == ref_code_row_bytes(l.format, cols));
            CHECK(eq2::layout_ok(l));
        }
    }

    // layout_ok() rejects the variants the ABI forbids (both are silent-wrong-answer traps).
    eq2::Eq2WeightLayout bad = eq2::make_layout(eq2::WeightFormat::VJ_Q4_DOT8, 4u, kCols);
    bad.code_row_stride = bad.code_row_bytes + 8u;   // not 16 B aligned
    CHECK(!eq2::layout_ok(bad));
    bad = eq2::make_layout(eq2::WeightFormat::VJ_Q4_DOT8, 4u, kCols);
    bad.num_k_tiles = 5u;                            // invented tile count
    CHECK(!eq2::layout_ok(bad));
    bad = eq2::make_layout(eq2::WeightFormat::VJ_Q4_DOT8, 4u, 496u);   // not a whole 32-column quantum
    CHECK(!eq2::layout_ok(bad));
    bad = eq2::make_layout(eq2::WeightFormat::VJ_Q4_DOT8, 4u, kCols, 1u, 3u, 176u);   // 16-aligned shard
    CHECK(!eq2::layout_ok(bad));
}

void check_fit_properties() {
    // (a) A group that already sits on the target grid must be recovered bit for bit.
    // (b) A generic group must never be worse than a naive span/steps fit of the same values.
    Rng r(0x5EEDBEEFull);
    uint32_t failures = 0;
    for (uint32_t trial = 0; trial < 256u; ++trial) {
        const uint16_t step_h = static_cast<uint16_t>(0x0800u + (trial % 64u) * 0x0010u);
        const float step = ref_f16_to_f32(step_h);
        float v[32];
        int8_t codes[32];
        uint16_t d = 0;
        for (uint32_t i = 0; i < 32u; ++i) v[i] = step * static_cast<float>(static_cast<int32_t>(i % 16u) - 8);
        if (!eq2::eq2_fit_group_q4(v, codes, &d)) ++failures;
        if (ref_f16_to_f32(d) != step) ++failures;
        for (uint32_t i = 0; i < 32u; ++i) {
            if (static_cast<int32_t>(codes[i]) != static_cast<int32_t>(i % 16u) - 8) ++failures;
        }
        for (uint32_t i = 0; i < 32u; ++i) v[i] = step * static_cast<float>(static_cast<int32_t>(i % 8u) - 4);
        if (!eq2::eq2_fit_group_q3(v, codes, &d)) ++failures;
        if (ref_f16_to_f32(d) != step) ++failures;
        for (uint32_t i = 0; i < 32u; ++i) {
            if (static_cast<int32_t>(codes[i]) != static_cast<int32_t>(i % 8u) - 4) ++failures;
        }

        // Generic group: the repacker's fit must beat the naive one in squared error.
        for (uint32_t i = 0; i < 32u; ++i) {
            v[i] = ref_f16_to_f32(r.scale_fp16()) * (static_cast<float>(r.below(16u)) - 8.0f);
        }
        if (!eq2::eq2_fit_group_q4(v, codes, &d)) ++failures;
        const float dm = ref_f16_to_f32(d);
        double mine = 0.0;
        for (uint32_t i = 0; i < 32u; ++i) {
            const double e = static_cast<double>(v[i]) - static_cast<double>(dm) * codes[i];
            mine += e * e;
        }
        float lo = v[0], hi = v[0];
        for (uint32_t i = 0; i < 32u; ++i) {
            lo = std::min(lo, v[i]);
            hi = std::max(hi, v[i]);
        }
        const float naive = (hi - lo) / 15.0f;
        double theirs = 0.0;
        for (uint32_t i = 0; i < 32u; ++i) {
            const int32_t c = ref_nearest_code(v[i], naive, -8, 7);
            const double e = static_cast<double>(v[i]) - static_cast<double>(naive) * c;
            theirs += e * e;
        }
        if (mine > theirs + 1e-9 * (1.0 + theirs)) ++failures;

        // The stored codes must be the nearest codes for the stored scale (self-consistency).
        for (uint32_t i = 0; i < 32u; ++i) {
            if (static_cast<int32_t>(codes[i]) != ref_nearest_code(v[i], dm, -8, 7)) ++failures;
        }
    }

    // Degenerate groups: all-zero, constant, and non-finite.
    float zero[32] = {};
    int8_t codes[32];
    uint16_t d = 1u;
    CHECK(eq2::eq2_fit_group_q4(zero, codes, &d));
    CHECK(d == 0u);
    for (uint32_t i = 0; i < 32u; ++i) CHECK(codes[i] == 0);
    CHECK(eq2::eq2_fit_group_q3(zero, codes, &d));
    CHECK(d == 0u);
    float konst[32];
    for (uint32_t i = 0; i < 32u; ++i) konst[i] = 3.0f;
    CHECK(eq2::eq2_fit_group_q4(konst, codes, &d));
    for (uint32_t i = 0; i < 32u; ++i) {
        CHECK(ref_f16_to_f32(d) * static_cast<float>(codes[i]) == 3.0f);   // exact reconstruction
        CHECK(codes[i] != 0);
    }
    float nan_group[32] = {};
    nan_group[7] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!eq2::eq2_fit_group_q4(nan_group, codes, &d));
    nan_group[7] = std::numeric_limits<float>::infinity();
    CHECK(!eq2::eq2_fit_group_q3(nan_group, codes, &d));
    CHECK(!eq2::eq2_fit_group_q4(konst, nullptr, &d));
    CHECK(!eq2::eq2_fit_group_q4(konst, codes, nullptr));
    CHECK(failures == 0u);
}

void check_exact_sources() {
    // Representable configurations: the repacked plane must decode to the source decode bit for bit.
    const uint32_t rows = 8u;
    for (uint32_t id : {12u, 11u}) {   // Q4_K (min == 8*scale), Q3_K (equal 16-weight sub-scales)
        const std::vector<uint8_t> src = synth_plane(id, rows, kCols, 1u, 0xB17E0000ull + id);
        eq2::Eq2Plane plane;
        std::string why;
        CHECK(eq2::eq2_repack_plane(req_of(id, rows, kCols), src.data(), src.size() / rows, &plane, &why));
        const std::vector<float> ref = ref_decode_plane(id, src, rows, kCols);
        const std::vector<float> got = ref_decode_native(plane);
        uint32_t exact = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (std::memcmp(&ref[i], &got[i], 4) == 0) ++exact;
        }
        std::printf("  %-8s representable: bit-exact %u / %zu\n", type_name(id), exact, ref.size());
        CHECK(exact == ref.size());

        // The repacker's own kernel-side decoder must agree with the independent one.
        std::vector<float> via_api(static_cast<size_t>(rows) * kCols, 0.0f);
        for (uint32_t r = 0; r < rows; ++r) {
            eq2::eq2_decode_row(plane.layout,
                                plane.codes.data() + static_cast<size_t>(r) * plane.layout.code_row_stride,
                                plane.scales.data() + static_cast<size_t>(r) * plane.layout.scale_row_stride,
                                via_api.data() + static_cast<size_t>(r) * kCols);
        }
        uint32_t same = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (std::memcmp(&got[i], &via_api[i], 4) == 0) ++same;
        }
        CHECK(same == got.size());
    }
}

void check_code_domain() {
    // For every source type: each stored code must be the nearest code of the decoded group for the stored
    // scale. This is a pure code-domain statement, checked against this file's own decoder.
    for (uint32_t id : kIds) {
        const uint32_t rows = 4u;
        // Adversarial parameters: sub-scales and code offsets that no encoder would choose. The fit still
        // has to be the nearest-code map of the stored scale and stay inside half a step.
        const std::vector<uint8_t> src = synth_plane(id, rows, kCols, 2u, 0x51ED0000ull + id);
        eq2::Eq2Plane plane;
        std::string why;
        CHECK(eq2::eq2_repack_plane(req_of(id, rows, kCols), src.data(), src.size() / rows, &plane, &why));
        const std::vector<float> ref = ref_decode_plane(id, src, rows, kCols);
        const std::vector<float> got = ref_decode_native(plane);
        const int32_t lo = (id == 18u || id == 11u) ? -4 : -8;
        const int32_t hi = (id == 18u || id == 11u) ? 3 : 7;
        uint32_t mismatches = 0, clamped = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < kCols; ++c) {
                const float d = plane_scale_at(plane, r, c);
                const float v = ref[static_cast<size_t>(r) * kCols + c];
                const float g = got[static_cast<size_t>(r) * kCols + c];
                if (d == 0.0f) {
                    if (v != 0.0f || g != 0.0f) ++mismatches;
                    continue;
                }
                const int32_t want = ref_nearest_code(v, d, lo, hi);
                if (std::fabs(d * static_cast<float>(want) - g) > 0.0f) ++mismatches;
                // A code at the clamp boundary is allowed to exceed the half-step bound.
                if (want == lo || want == hi) {
                    ++clamped;
                    continue;
                }
                if (std::fabs(static_cast<double>(v) - static_cast<double>(g)) >
                    static_cast<double>(d) * 0.5 + 1e-30) {
                    ++mismatches;
                }
            }
        }
        if (mismatches != 0) {
            std::printf("  %-8s code-domain mismatches %u (clamped %u)\n", type_name(id), mismatches,
                        clamped);
        }
        CHECK(mismatches == 0u);
    }
}

void check_cosine(std::vector<std::pair<std::string, double>>* measured) {
    // Structural floors. The target grids are linear (16 levels for VJ_Q4_DOT8, 8 for VJ_Q3_DOT8), so a
    // source whose own level set is not an arithmetic progression cannot be reproduced exactly: IQ4_XS and
    // IQ4_NL use the non-uniform kvalues_iq4nl table, IQ3_XXS must fold 16 levels (8 grid magnitudes x
    // sign) into 8. Those floors are the least-squares optimum of the documented fit, with headroom.
    // Each target slot has ONE scale and no zero point, so an asymmetric source group cannot be centred on
    // the code grid: its extreme code clips and that element can be up to one grid step away while the peak
    // of the plane is only ~15 (Q4) / ~7 (Q3) steps. The meaningful accuracy figures are therefore the cosine
    // and the rms-relative error; max_rel is reported and bounded loosely as a clip sanity check.
    struct Floor {
        uint32_t id;
        double cos;
        double rms_rel;
        double max_rel;
    };
    const Floor floors[5] = {
        {12u, 0.9990, 0.040, 0.250},   // Q4_K: 16 uniform levels, only the affine min offset rounds off
        {11u, 0.9990, 0.040, 0.250},   // Q3_K: 8 uniform levels, only the per-16 sub-scale merge rounds
        {23u, 0.9970, 0.080, 0.250},   // IQ4_XS: non-AP LUT into a 16-level linear grid
        {20u, 0.9970, 0.080, 0.250},   // IQ4_NL: same LUT
        {18u, 0.9850, 0.160, 0.250},   // IQ3_XXS: 16 source levels folded into 8 linear levels
    };
    for (uint32_t id : kIds) {
        const uint32_t rows = 256u;
        const std::vector<uint8_t> src = synth_plane(id, rows, kCols, 0u, 0xC0510000ull + id);
        eq2::Eq2Plane plane;
        std::string why;
        const bool ok =
            eq2::eq2_repack_plane(req_of(id, rows, kCols), src.data(), src.size() / rows, &plane, &why);
        CHECK(ok);
        if (!ok) {
            std::printf("  %-8s repack refused: %s\n", type_name(id), why.c_str());
            continue;
        }
        const std::vector<float> ref = ref_decode_plane(id, src, rows, kCols);
        const std::vector<float> got = ref_decode_native(plane);
        const Metrics m = compare(ref, got);
        std::printf("  cos %-8s = %.8f  rms_rel = %.5f  max_rel = %.5f  max|err| = %.6g\n", type_name(id),
                    m.cos, m.rms_rel, m.max_rel, m.max_abs);
        if (measured != nullptr) measured->push_back({type_name(id), m.cos});
        if (m.rms_rel > g_worst_rms) {
            g_worst_rms = m.rms_rel;
            g_worst_rms_name = type_name(id);
        }
        g_worst_max_rel = std::max(g_worst_max_rel, m.max_rel);
        double want_cos = 0.0, want_rms = 1.0, want_rel = 1.0;
        for (const Floor& f : floors) {
            if (f.id == id) {
                want_cos = f.cos;
                want_rms = f.rms_rel;
                want_rel = f.max_rel;
            }
        }
        CHECK(m.cos >= want_cos);
        CHECK(m.rms_rel <= want_rms);
        CHECK(m.max_rel <= want_rel);
    }

    // Representable 512x256 matrices: the cosine must be exactly 1 and the values bit-identical.
    for (uint32_t id : {12u, 11u}) {
        const uint32_t rows = 256u;
        const std::vector<uint8_t> src = synth_plane(id, rows, kCols, 1u, 0x1DEA0000ull + id);
        eq2::Eq2Plane plane;
        std::string why;
        CHECK(eq2::eq2_repack_plane(req_of(id, rows, kCols), src.data(), src.size() / rows, &plane, &why));
        const std::vector<float> ref = ref_decode_plane(id, src, rows, kCols);
        const std::vector<float> got = ref_decode_native(plane);
        const Metrics m = compare(ref, got);
        std::printf("  cos %-8s (representable) = %.8f  rms_rel = %.5f  max_rel = %.5f\n", type_name(id),
                    m.cos, m.rms_rel, m.max_rel);
        CHECK(m.cos >= 0.9999999);
        CHECK(m.max_rel == 0.0);
    }
}

void check_tp3_split() {
    // 512-column plane, three 32-aligned shards: decode each, concatenate by col_offset, compare with the
    // single-rank plane. Because every shard boundary is a whole 32-weight scale group, the concatenation
    // must reproduce the single-rank plane bit-exactly for EVERY source type, not only a uniform one.
    const uint32_t rows = 96u;   // divisible by the TP world size, as an expert-major plane is
    for (uint32_t id : kIds) {
        for (uint32_t mode = 0u; mode < 2u; ++mode) {
            const std::vector<uint8_t> src = synth_plane(id, rows, kCols, mode, 0x7F3A0000ull + id + 7u * mode);
            eq2::Eq2Plane single;
            std::string why;
            CHECK(eq2::eq2_repack_plane(req_of(id, rows, kCols, 0u, 1u, 3u), src.data(), src.size() / rows,
                                       &single, &why));
            const std::vector<float> ref = ref_decode_native(single);
            std::vector<float> joined(static_cast<size_t>(rows) * kCols, 0.0f);
            uint32_t covered = 0u;
            for (uint32_t rank = 0; rank < 3u; ++rank) {
                eq2::Eq2Plane shard;
                CHECK(eq2::eq2_repack_plane(req_of(id, rows, kCols, rank, 3u, 3u), src.data(),
                                            src.size() / rows, &shard, &why));
                CHECK(shard.layout.cols == eq2::tp3_shard_cols(rank));
                CHECK(shard.layout.col_offset == eq2::tp3_shard_begin(rank));
                CHECK(shard.layout.cols == eq2::kTp3ShardCols[rank]);
                CHECK(shard.layout.tp_rank == rank && shard.layout.tp_world == 3u);
                CHECK(shard.layout.code_row_stride % 16u == 0u);
                CHECK(shard.layout.code_row_stride == eq2::align16(shard.layout.code_row_bytes));
                CHECK(shard.layout.num_k_tiles == (shard.layout.code_row_stride + 255u) / 256u);
                if (id == 12u) CHECK(shard.layout.code_row_bytes == shard.layout.cols / 2u);
                CHECK(shard.codes.size() == static_cast<size_t>(shard.layout.code_row_stride) * rows);
                covered += shard.layout.cols;
                const std::vector<float> part = ref_decode_native(shard);
                for (uint32_t r = 0; r < rows; ++r) {
                    std::memcpy(joined.data() + static_cast<size_t>(r) * kCols + shard.layout.col_offset,
                                part.data() + static_cast<size_t>(r) * shard.layout.cols,
                                static_cast<size_t>(shard.layout.cols) * sizeof(float));
                }
            }
            CHECK(covered == kCols);
            uint32_t differ = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (std::memcmp(&ref[i], &joined[i], 4) != 0) ++differ;
            }
            if (differ != 0) {
                std::printf("  %-8s TP=3 (mode %u) concatenation mismatches %u\n", type_name(id), mode,
                            differ);
            }
            CHECK(differ == 0u);
        }
    }
}

void check_merge_and_padding() {
    // The frozen header's device merge, applied to the nibble-lane form of a packed VJ_Q3_DOT8 slot.
    float v[32];
    for (uint32_t i = 0; i < 32u; ++i) v[i] = static_cast<float>(static_cast<int32_t>(i % 8u) - 4);
    int8_t codes[32];
    uint16_t d = 0;
    CHECK(eq2::eq2_fit_group_q3(v, codes, &d));
    CHECK(eq2::eq2_fp16_finite(d));
    uint32_t low_lane[4] = {}, msb_lane[4] = {};
    for (uint32_t w = 0; w < 32u; ++w) {
        const uint32_t stored = static_cast<uint32_t>(codes[w] + static_cast<int8_t>(eq2::kQ3CodeBias)) & 7u;
        const uint32_t word = w / 8u, lane = w % 8u;
        low_lane[word] |= (stored & 3u) << (4u * lane);
        msb_lane[word] |= ((stored >> 2) & 1u) << (4u * lane + 2u);
    }
    for (uint32_t word = 0; word < 4u; ++word) {
        const uint32_t merged = eq2::eq2_q3_merge(msb_lane[word], low_lane[word]);
        CHECK((merged & eq2::kQ3MsbMergeMask) == (msb_lane[word] & eq2::kQ3MsbMergeMask));
        CHECK((merged & eq2::kQ3LowLaneMask) == (low_lane[word] & eq2::kQ3LowLaneMask));
        for (uint32_t lane = 0; lane < 8u; ++lane) {
            const uint32_t got = (merged >> (4u * lane)) & 0x7u;
            CHECK(got == (static_cast<uint32_t>(codes[word * 8u + lane] + 4) & 7u));
        }
        // The merged nibble's sign is the offset-binary code minus kQ3CodeBias.
        for (uint32_t lane = 0; lane < 8u; ++lane) {
            const int32_t signed_code = static_cast<int32_t>((merged >> (4u * lane)) & 0x7u) -
                                        static_cast<int32_t>(eq2::kQ3CodeBias);
            CHECK(signed_code == static_cast<int32_t>(codes[word * 8u + lane]));
        }
    }

    // Row stride padding must be zero everywhere, for both formats, every shard width and TP=1.
    const uint32_t rows = 6u;
    for (uint32_t id : {12u, 11u}) {
        const std::vector<uint8_t> src = synth_plane(id, rows * 3u, kCols, 0u, 0x3AD0000ull + id);
        for (uint32_t rank = 0; rank < 4u; ++rank) {
            eq2::Eq2PlaneRequest q = (rank < 3u) ? req_of(id, rows * 3u, kCols, rank, 3u, 3u)
                                                : req_of(id, rows * 3u, kCols, 0u, 1u, 3u);
            eq2::Eq2Plane plane;
            std::string why;
            CHECK(eq2::eq2_repack_plane(q, src.data(), src.size() / (rows * 3u), &plane, &why));
            uint32_t nonzero_pad = 0;
            for (uint32_t r = 0; r < plane.layout.rows; ++r) {
                for (uint32_t b = plane.layout.code_row_bytes; b < plane.layout.code_row_stride; ++b) {
                    if (plane.codes[static_cast<size_t>(r) * plane.layout.code_row_stride + b] != 0u) {
                        ++nonzero_pad;
                    }
                }
                for (uint32_t b = plane.layout.scale_row_bytes; b < plane.layout.scale_row_stride; ++b) {
                    if (plane.scales[static_cast<size_t>(r) * plane.layout.scale_row_stride + b] != 0u) {
                        ++nonzero_pad;
                    }
                }
            }
            CHECK(nonzero_pad == 0u);
            CHECK(plane.total_bytes() == plane.code_bytes() + plane.scale_bytes());
            CHECK(plane.codes.size() ==
                  static_cast<size_t>(plane.layout.code_row_stride) * plane.layout.rows);
            CHECK(plane.scales.size() ==
                  static_cast<size_t>(plane.layout.scale_row_stride) * plane.layout.rows);
        }
    }
}

void check_refusals() {
    eq2::Eq2Plane plane;
    std::string why;
    const uint32_t rows = 6u;
    const std::vector<uint8_t> good = synth_plane(12u, rows, kCols, 0u, 0x7EF0000ull);
    const uint64_t stride = good.size() / rows;

    // Unsupported ggml types: Q6_K (the other half of a mixed file), Q5_K, Q4_0, F16, IQ3_S, F32.
    for (uint32_t id : {14u, 13u, 2u, 1u, 21u, 0u}) {
        why.clear();
        CHECK(!eq2::eq2_repack_plane(req_of(id, rows, kCols), good.data(), stride, &plane, &why));
        CHECK(!why.empty());
        CHECK(why.find("ggml type") != std::string::npos);
    }
    // Role Other is not a weight plane.
    {
        eq2::Eq2PlaneRequest q = req_of(12u, rows, kCols);
        q.role = eq2::Eq2Role::Other;
        why.clear();
        CHECK(!eq2::eq2_repack_plane(q, good.data(), stride, &plane, &why));
        CHECK(!why.empty());
    }
    // Bad geometry, refusals from both entry points.
    std::vector<eq2::Eq2PlaneRequest> bads;
    bads.push_back(req_of(12u, rows, 500u));                   // not a multiple of the 256-weight block
    bads.push_back(req_of(12u, rows, 48u));                    // block aligned but not a 32-column quantum
    bads.push_back(req_of(12u, 0u, kCols));                    // rows == 0
    bads.push_back(req_of(12u, rows, 0u));                     // cols == 0
    bads.push_back(req_of(12u, rows, kCols, 0u, 2u));          // tp_world must be 1 or 3
    bads.push_back(req_of(12u, rows, kCols, 3u, 3u, 3u));      // tp_rank out of range
    bads.push_back(req_of(12u, rows, kCols, 0u, 1u, 0u));      // n_experts == 0
    bads.push_back(req_of(12u, rows, kCols, 0u, 1u, 4u));      // rows not a multiple of n_experts
    bads.push_back(req_of(12u, rows * 3u, kCols, 0u, 3u, 5u)); // uneven expert count for TP=3
    bads.push_back(req_of(12u, rows * 3u, 256u, 0u, 3u, 3u));  // TP=3 needs the 512-column plane
    for (const eq2::Eq2PlaneRequest& q : bads) {
        why.clear();
        eq2::Eq2WeightLayout lay{};
        CHECK(!eq2::eq2_plane_layout(q, &lay, &why));
        CHECK(!why.empty());
        why.clear();
        CHECK(!eq2::eq2_repack_plane(q, good.data(), stride, &plane, &why));
        CHECK(!why.empty());
    }
    // Null / short inputs.
    why.clear();
    CHECK(!eq2::eq2_repack_plane(req_of(12u, rows, kCols), good.data(), stride - 1u, &plane, &why));
    CHECK(!why.empty());
    why.clear();
    CHECK(!eq2::eq2_repack_plane(req_of(12u, rows, kCols), nullptr, stride, &plane, &why));
    CHECK(!why.empty());
    why.clear();
    CHECK(!eq2::eq2_repack_plane(req_of(12u, rows, kCols), good.data(), stride, nullptr, &why));
    CHECK(!why.empty());
    why.clear();
    CHECK(!eq2::eq2_plane_layout(req_of(12u, rows, kCols), nullptr, &why));

    // NaN / Inf scales are refused with a reason (never zeroed, never propagated), for every source type,
    // in the first and in the last block of the plane.
    const uint16_t poisons[2] = {0x7C00u, 0x7E00u};   // +Inf, quiet NaN
    for (uint32_t id : kIds) {
        for (uint16_t poison : poisons) {
            for (uint32_t field = 0; field < 2u; ++field) {
                std::vector<uint8_t> src = synth_plane(id, rows, kCols, 0u, 0xDEAD0000ull + id);
                const uint32_t bb = block_bytes_of(id);
                uint32_t off = 0u;
                if (id == 12u && field == 1u) off = 2u;        // the min scale of a Q4_K block
                if (id == 11u) off = 108u;                     // Q3_K keeps d at the end of the block
                uint8_t* blk = (field == 0u) ? (src.data() + bb) : (src.data() + src.size() - bb);
                put16(blk + off, poison);
                why.clear();
                const bool ok = eq2::eq2_repack_plane(req_of(id, rows, kCols), src.data(), src.size() / rows,
                                                     &plane, &why);
                CHECK(!ok);
                CHECK(!why.empty());
            }
        }
    }
    // eq2_decode_source_block refuses the same blocks directly.
    {
        eq2::Eq2SourceTraits t{};
        CHECK(eq2::eq2_source_traits(12u, &t));
        std::vector<uint8_t> blk(144u, 0u);
        float out[256];
        put16(blk.data(), 0x7E00u);
        why.clear();
        CHECK(!eq2::eq2_decode_source_block(t, blk.data(), out, &why));
        CHECK(!why.empty());
        CHECK(!eq2::eq2_decode_source_block(t, nullptr, out, &why));
        CHECK(!eq2::eq2_decode_source_block(t, blk.data(), nullptr, &why));
        put16(blk.data(), 0x2000u);
        put16(blk.data() + 2u, 0x7C00u);   // dmin poisoned
        CHECK(!eq2::eq2_decode_source_block(t, blk.data(), out, &why));
        put16(blk.data() + 2u, 0x2000u);   // clean now
        CHECK(eq2::eq2_decode_source_block(t, blk.data(), out, &why));
    }
}

void check_planner() {
    using eq2::Eq2PromotionClass;
    using eq2::Eq2Role;
    const uint64_t plane_bytes = 512ull * 1024ull * 1024ull;

    // In-budget promotion: byte neutral (Q4_K and VJ_Q4_DOT8 are both 4.5 bpw) but 12% faster to stream.
    Eq2PromotionClass c{};
    c.name = "routed_gateup_q4k";
    c.ggml_type = 12u;
    c.role = Eq2Role::MoeRoutedGateUp;
    c.layers = 8u;
    c.old_bytes_per_layer = plane_bytes;
    c.new_bytes_per_layer = plane_bytes;
    c.bw_old_gbs = 750.0;
    c.bw_new_gbs = 840.0;
    eq2::Eq2PromotionPlan plan = eq2::plan_eq2_promotion({c}, 88ull * kGiB, 40ull * kGiB);
    CHECK(!plan.refused);
    CHECK(plan.verdicts.size() == 1u);
    CHECK(plan.verdicts[0].promote);
    CHECK(plan.verdicts[0].delta_bytes == 0);
    CHECK(plan.promoted_bytes == plane_bytes * 8u);
    CHECK(plan.used_bytes == 40ull * kGiB);
    g_promoted_bytes = plan.promoted_bytes;
    g_promoted_delta = static_cast<uint64_t>(plan.used_bytes) - 40ull * kGiB;
    CHECK(!plan.verdicts[0].reason.empty());
    CHECK(plan.verdicts[0].bw_ratio > plan.verdicts[0].bpw_ratio);
    CHECK(!plan.verdicts[0].lossy);   // Q4_K has representable configurations

    // A bigger repacked plane charges the exact delta (1.5x bytes, 1.8x bandwidth -> it wins).
    Eq2PromotionClass grow = c;
    grow.name = "routed_gateup_iq4xs";
    grow.ggml_type = 23u;
    grow.new_bytes_per_layer = plane_bytes * 3u / 2u;
    grow.bw_old_gbs = 700.0;
    grow.bw_new_gbs = 1260.0;   // 1.8x > 1.5x bytes
    plan = eq2::plan_eq2_promotion({grow}, 88ull * kGiB, 40ull * kGiB);
    CHECK(plan.verdicts[0].promote);
    CHECK(plan.verdicts[0].delta_bytes == static_cast<int64_t>(plane_bytes / 2u * 8u));
    CHECK(plan.promoted_bytes == grow.new_bytes_per_layer * 8u);
    CHECK(plan.used_bytes == 40ull * kGiB + plane_bytes / 2u * 8u);
    CHECK(plan.verdicts[0].lossy);   // IQ4_XS -> VJ_Q4_DOT8 is a requantisation

    // Over-budget requests are refused wholesale, with a reason and no promotions.
    for (uint64_t budget : {89ull * kGiB, 0ull, 200ull * kGiB}) {
        plan = eq2::plan_eq2_promotion({c}, budget, 40ull * kGiB);
        CHECK(plan.refused);
        CHECK(!plan.reason.empty());
        CHECK(!plan.verdicts[0].promote);
        CHECK(plan.promoted_bytes == 0u);
    }
    CHECK(88ull * kGiB == eq2::kEq2AggregateBudgetBytes);

    // Unwinnable class: bandwidth ratio does not beat the read-bytes ratio.
    Eq2PromotionClass slow = grow;
    slow.name = "slow";
    slow.bw_new_gbs = 720.0;   // 1.03x bandwidth, 1.5x bytes
    plan = eq2::plan_eq2_promotion({slow}, 88ull * kGiB, 40ull * kGiB);
    CHECK(!plan.verdicts[0].promote);
    CHECK(!plan.verdicts[0].reason.empty());
    CHECK(plan.promoted_bytes == 0u);

    // No silent lossy downgrade: the class asks for it, or the role is accuracy critical.
    Eq2PromotionClass lossless = grow;
    lossless.name = "lossless_iq4xs";
    lossless.require_lossless = true;
    plan = eq2::plan_eq2_promotion({lossless}, 88ull * kGiB, 40ull * kGiB);
    CHECK(!plan.verdicts[0].promote);
    CHECK(plan.verdicts[0].lossy);
    CHECK(!plan.verdicts[0].reason.empty());
    Eq2PromotionClass dense = grow;
    dense.name = "dense_iq4xs";
    dense.role = Eq2Role::Dense;   // same numbers, but a dense layer's error is not averaged away
    plan = eq2::plan_eq2_promotion({dense}, 88ull * kGiB, 40ull * kGiB);
    CHECK(!plan.verdicts[0].promote);
    CHECK(plan.verdicts[0].lossy);
    CHECK(!plan.verdicts[0].reason.empty());
    Eq2PromotionClass dense_q4k = c;
    dense_q4k.name = "dense_q4k";
    dense_q4k.role = Eq2Role::Dense;   // Q4_K is representable, so this one is admitted
    plan = eq2::plan_eq2_promotion({dense_q4k}, 88ull * kGiB, 40ull * kGiB);
    CHECK(plan.verdicts[0].promote);

    // Budget exhaustion: the large delta is refused, the small one is admitted.
    Eq2PromotionClass huge = c;
    huge.name = "huge";
    huge.new_bytes_per_layer = 30ull * kGiB;
    huge.old_bytes_per_layer = 2ull * kGiB;
    huge.layers = 1u;
    Eq2PromotionClass small = c;
    small.name = "small";
    small.new_bytes_per_layer = 64ull * 1024ull * 1024ull;
    small.old_bytes_per_layer = 32ull * 1024ull * 1024ull;
    small.layers = 4u;
    small.bw_new_gbs = 2200.0;   // 2.9x bandwidth vs 2x bytes
    plan = eq2::plan_eq2_promotion({huge, small}, 88ull * kGiB, 80ull * kGiB);
    bool huge_promoted = false, small_promoted = false;
    for (const auto& v : plan.verdicts) {
        if (v.name == "huge") huge_promoted = v.promote;
        if (v.name == "small") small_promoted = v.promote;
        CHECK(!v.reason.empty());
    }
    CHECK(!huge_promoted);   // 80 + 28 GiB > 88 GiB
    CHECK(small_promoted);
    CHECK(plan.promoted_bytes == small.new_bytes_per_layer * 4u);

    // Unsupported type / role Other / unmeasured bandwidth: refused with a reason.
    Eq2PromotionClass q6k = c;
    q6k.name = "q6k";
    q6k.ggml_type = 14u;
    Eq2PromotionClass other = c;
    other.name = "other";
    other.role = Eq2Role::Other;
    Eq2PromotionClass unmeasured = c;
    unmeasured.name = "unmeasured";
    unmeasured.bw_new_gbs = 0.0;
    Eq2PromotionClass nolayers = c;
    nolayers.name = "nolayers";
    nolayers.layers = 0u;
    plan = eq2::plan_eq2_promotion({q6k, other, unmeasured, nolayers}, 88ull * kGiB, 0u);
    CHECK(plan.verdicts.size() == 4u);
    for (const auto& v : plan.verdicts) {
        CHECK(!v.promote);
        CHECK(!v.reason.empty());
    }
    // An empty request is a valid empty plan.
    plan = eq2::plan_eq2_promotion({}, 88ull * kGiB, 0u);
    CHECK(!plan.refused);
    CHECK(plan.verdicts.empty());
    CHECK(plan.promoted_bytes == 0u);
}

} // namespace

int main() {
    std::printf("eq2 split-plane repacker: independent reference + refusal suite\n");
    check_fp16();
    check_traits();
    check_source_decoders();
    check_layout_contract();
    check_fit_properties();
    check_exact_sources();
    check_code_domain();
    std::vector<std::pair<std::string, double>> measured;
    check_cosine(&measured);
    check_tp3_split();
    check_merge_and_padding();
    check_refusals();
    check_planner();

    double min_cos = 1.0;
    std::string worst_name = "-";
    for (const auto& row : measured) {
        if (row.second < min_cos) {
            min_cos = row.second;
            worst_name = row.first;
        }
    }
    std::printf("METRICS min_cos=%.8f (%s) worst_rms_rel=%.5f (%s) worst_max_rel=%.5f "
                "promoted_bytes=%llu delta_bytes=%llu\n",
                min_cos, worst_name.c_str(), g_worst_rms, g_worst_rms_name, g_worst_max_rel,
                static_cast<unsigned long long>(g_promoted_bytes),
                static_cast<unsigned long long>(g_promoted_delta));
    if (g_failed == 0) {
        std::printf("PASS %d/%d\n", g_checks, g_checks);
        return 0;
    }
    std::printf("FAILED %d/%d checks\n", g_checks - g_failed, g_checks);
    return 1;
}
