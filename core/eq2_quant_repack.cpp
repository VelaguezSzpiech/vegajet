// SPDX-License-Identifier: AGPL-3.0-only
// Equation 2 load-time split-plane repacker - implementation.
//
// Layout of this file:
//   1. FP16 bit helpers
//   2. GGUF source block decoders (Q4_K / Q3_K / IQ4_XS / IQ4_NL / IQ3_XXS) by the spec
//   3. The 32-weight group fit (the quantization rule stated in the header)
//   4. Slot packers (VJ_Q4_DOT8 / VJ_Q3_DOT8)
//   5. Geometry, load-time guards, plane repack, kernel-identical plane decode
//   6. VramBudgetPlanner hook
#include "core/eq2_quant_repack.hpp"

#include "core/ggml_iq_tables.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace vegajet::eq2 {
namespace {

namespace T = vegajet::ggml_tables;

constexpr uint32_t QK_K = 256u;   // weights per 256-weight source super-block

// -----------------------------------------------------------------------------------------------
// Byte helpers (GGUF payloads are little endian; nothing here depends on host layout)
// -----------------------------------------------------------------------------------------------
uint16_t rd16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}
uint32_t rd32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
void wr32(uint8_t* p, uint32_t w) {
    p[0] = static_cast<uint8_t>(w & 0xFFu);
    p[1] = static_cast<uint8_t>((w >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((w >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((w >> 24) & 0xFFu);
}
void wr16(uint8_t* p, uint16_t h) {
    p[0] = static_cast<uint8_t>(h & 0xFFu);
    p[1] = static_cast<uint8_t>((h >> 8) & 0xFFu);
}
bool refuse(std::string* why, const std::string& msg) {
    if (why != nullptr) *why = msg;
    return false;
}
std::string num(uint64_t v) { return std::to_string(v); }

// Finite FP16 scale read straight out of a block field (bit test, no float conversion first).
bool block_scale_finite(const uint8_t* p) { return eq2_fp16_finite(rd16(p)); }
float block_scale(const uint8_t* p) { return eq2_fp16_to_f32(rd16(p)); }

// -----------------------------------------------------------------------------------------------
// 2. Source block decoders. Every expression mirrors the GGUF reference dequantiser operation for
//    operation (same rounding, same order) so the repacked plane can be compared bit-exactly.
// -----------------------------------------------------------------------------------------------
// Q4_K: 6-bit sub-block scale + 6-bit sub-block min, 4-bit codes, one fp16 d + fp16 dmin per 256.
void get_scale_min_k4(uint32_t j, const uint8_t* q, uint32_t* sc, uint32_t* mn) {
    if (j < 4u) {
        *sc = static_cast<uint32_t>(q[j] & 63u);
        *mn = static_cast<uint32_t>(q[j + 4u] & 63u);
    } else {
        *sc = static_cast<uint32_t>((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4));
        *mn = static_cast<uint32_t>((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
    }
}

void dec_q4_K(const uint8_t* blk, float* y) {
    const float d = block_scale(blk + 0);
    const float mn = block_scale(blk + 2);
    const uint8_t* scales = blk + 4;
    const uint8_t* q = blk + 16;
    uint32_t is = 0;
    for (uint32_t j = 0; j < QK_K; j += 64u) {
        uint32_t sc = 0, m = 0;
        get_scale_min_k4(is + 0u, scales, &sc, &m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = mn * static_cast<float>(m);
        get_scale_min_k4(is + 1u, scales, &sc, &m);
        const float d2 = d * static_cast<float>(sc);
        const float m2 = mn * static_cast<float>(m);
        for (uint32_t l = 0; l < 32u; ++l) {
            const float t = d1 * static_cast<float>(q[l] & 0x0Fu);
            y[j + l] = t - m1;
        }
        for (uint32_t l = 0; l < 32u; ++l) {
            const float t = d2 * static_cast<float>(q[l] >> 4);
            y[j + 32u + l] = t - m2;
        }
        q += 32;
        is += 2u;
    }
}

// Q3_K: 6-bit sub-scale per 16 weights (16 of them per 256), 2-bit codes + one high-bit plane.
void dec_q3_K(const uint8_t* blk, float* y) {
    const float d_all = block_scale(blk + 108);
    const uint8_t* hm = blk + 0;
    const uint8_t* q = blk + 32;
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4];
    std::memcpy(aux, blk + 96, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    int8_t scales[16];
    std::memcpy(scales, aux, 16);
    uint32_t o = 0;
    uint32_t is = 0;
    uint32_t m = 1u;
    for (uint32_t k = 0; k < QK_K; k += 128u) {
        uint32_t shift = 0;
        for (uint32_t j = 0; j < 4u; ++j) {
            const float dl0 = d_all * static_cast<float>(static_cast<int32_t>(scales[is++]) - 32);
            for (uint32_t l = 0; l < 16u; ++l) {
                const int32_t qv = static_cast<int32_t>((q[l] >> shift) & 3u);
                const int32_t hv = (hm[l] & m) ? 0 : 4;
                y[o++] = dl0 * static_cast<float>(qv - hv);
            }
            const float dl1 = d_all * static_cast<float>(static_cast<int32_t>(scales[is++]) - 32);
            for (uint32_t l = 0; l < 16u; ++l) {
                const int32_t qv = static_cast<int32_t>((q[l + 16u] >> shift) & 3u);
                const int32_t hv = (hm[l + 16u] & m) ? 0 : 4;
                y[o++] = dl1 * static_cast<float>(qv - hv);
            }
            shift += 2u;
            m <<= 1;
        }
        q += 32;
    }
}

// IQ3_XXS: fp16 d per 256, 4-bit sub-scale per 32, 8 grid magnitudes, one sign bit per weight.
void dec_iq3_xxs(const uint8_t* blk, float* y) {
    const float d = block_scale(blk + 0);
    const uint8_t* qs = blk + 2;
    const uint8_t* signs_and_scales = blk + 2 + QK_K / 4u;
    uint32_t o = 0;
    for (uint32_t ib32 = 0; ib32 < QK_K / 32u; ++ib32) {
        const uint32_t aux32 = rd32(signs_and_scales + 4u * ib32);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        for (uint32_t l = 0; l < 4u; ++l) {
            const uint32_t signs = T::ksigns_iq2xs[(aux32 >> (7u * l)) & 127u];
            const uint32_t g1 = T::iq3xxs_grid[qs[2u * l + 0u]];
            const uint32_t g2 = T::iq3xxs_grid[qs[2u * l + 1u]];
            for (uint32_t j = 0; j < 4u; ++j) {
                const float s1 = (signs & T::kmask_iq2xs[j]) ? -1.0f : 1.0f;
                const float t1 = db * static_cast<float>((g1 >> (8u * j)) & 0xFFu);
                y[o + j] = t1 * s1;
                const float s2 = (signs & T::kmask_iq2xs[j + 4u]) ? -1.0f : 1.0f;
                const float t2 = db * static_cast<float>((g2 >> (8u * j)) & 0xFFu);
                y[o + j + 4u] = t2 * s2;
            }
            o += 8u;
        }
        qs += 8;
    }
}

// IQ4_XS: fp16 d per 256, 6-bit sub-scale per 32 (6 bits spread over scales_l/scales_h), kvalues_iq4nl.
void dec_iq4_xs(const uint8_t* blk, float* y) {
    const float d = block_scale(blk + 0);
    const uint32_t scales_h = rd32(blk + 2) & 0xFFFFu;   // 2 bytes of high scale bits
    const uint8_t* qs = blk + 8;
    uint32_t o = 0;
    for (uint32_t ib = 0; ib < QK_K / 32u; ++ib) {
        const uint32_t lo = (static_cast<uint32_t>(blk[4u + ib / 2u]) >> (4u * (ib % 2u))) & 0x0Fu;
        const uint32_t hi = (scales_h >> (2u * ib)) & 3u;
        const int32_t ls = static_cast<int32_t>(lo | (hi << 4));
        const float dl = d * static_cast<float>(ls - 32);
        for (uint32_t j = 0; j < 16u; ++j) {
            y[o + j] = dl * static_cast<float>(T::kvalues_iq4nl[qs[j] & 0x0Fu]);
            y[o + j + 16u] = dl * static_cast<float>(T::kvalues_iq4nl[qs[j] >> 4]);
        }
        o += 32u;
        qs += 16;
    }
}

// IQ4_NL: fp16 d per 32 weights + kvalues_iq4nl.
void dec_iq4_nl(const uint8_t* blk, float* y) {
    const float d = block_scale(blk + 0);
    const uint8_t* qs = blk + 2;
    for (uint32_t j = 0; j < 16u; ++j) {
        y[j] = d * static_cast<float>(T::kvalues_iq4nl[qs[j] & 0x0Fu]);
        y[j + 16u] = d * static_cast<float>(T::kvalues_iq4nl[qs[j] >> 4]);
    }
}

// -----------------------------------------------------------------------------------------------
// 3. The 32-weight group fit
// -----------------------------------------------------------------------------------------------
int32_t qround_away(double x) {
    return x >= 0.0 ? static_cast<int32_t>(std::floor(x + 0.5)) : static_cast<int32_t>(std::ceil(x - 0.5));
}
int32_t clamp_code(int32_t c, int32_t lo, int32_t hi) { return c < lo ? lo : (c > hi ? hi : c); }

struct GroupFit {
    double  sse = std::numeric_limits<double>::infinity();
    uint16_t d = 0;
    int32_t codes[32] = {};
    bool    ok = false;
};

// Scores one candidate scale: round it to FP16 first (the grid the kernel will actually use), then take
// the nearest code per weight.
GroupFit eval_scale(const float v[32], double cand, int32_t c_lo, int32_t c_hi) {
    GroupFit r;
    if (!(cand > 0.0) || !std::isfinite(cand)) return r;
    const uint16_t h = eq2_f32_to_fp16(static_cast<float>(cand));
    if (!eq2_fp16_finite(h)) return r;
    const float d = eq2_fp16_to_f32(h);
    r.d = h;
    if (d == 0.0f) {
        for (uint32_t i = 0; i < 32u; ++i) {
            if (v[i] != 0.0f) return r;   // a zero scale can only hold an all-zero group
        }
        r.sse = 0.0;
        r.ok = true;
        return r;
    }
    double sse = 0.0;
    for (uint32_t i = 0; i < 32u; ++i) {
        const double t = static_cast<double>(v[i]) / static_cast<double>(d);
        const int32_t c = clamp_code(qround_away(t), c_lo, c_hi);
        r.codes[i] = c;
        const double rec = static_cast<double>(d) * static_cast<double>(c);
        const double e = static_cast<double>(v[i]) - rec;
        sse += e * e;
    }
    r.sse = sse;
    r.ok = true;
    return r;
}

bool fit_group(const float v[32], int32_t c_lo, int32_t c_hi, int8_t codes[32], uint16_t* d_fp16) {
    if (d_fp16 == nullptr || codes == nullptr) return false;
    for (uint32_t i = 0; i < 32u; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    float lo = v[0], hi = v[0];
    for (uint32_t i = 1; i < 32u; ++i) {
        if (v[i] < lo) lo = v[i];
        if (v[i] > hi) hi = v[i];
    }
    const double span = static_cast<double>(hi) - static_cast<double>(lo);
    if (span == 0.0 && hi == 0.0f) {   // all-zero group
        for (uint32_t i = 0; i < 32u; ++i) codes[i] = 0;
        *d_fp16 = 0u;
        return true;
    }
    const double negc = static_cast<double>(-c_lo);            // 8 (Q4) or 4 (Q3)
    const double posc = static_cast<double>(c_hi);             // 7 (Q4) or 3 (Q3)
    const double steps = posc - static_cast<double>(c_lo);     // 15 (Q4) or 7 (Q3)
    double cand[40];
    uint32_t nc = 0;
    auto push = [&](double c) {
        if (nc < 40u && c > 0.0 && std::isfinite(c)) cand[nc++] = c;
    };
    if (span > 0.0) {
        push(span / steps);
        push(span / (steps - 1.0));
        push(span / (steps + 1.0));
        push(span / (steps - 2.0));
    }
    if (hi > 0.0f) {
        push(static_cast<double>(hi) / posc);
        push(static_cast<double>(hi) / (posc - 1.0));
        push(static_cast<double>(hi) / (posc + 1.0));
    }
    if (lo < 0.0f) {
        push(-static_cast<double>(lo) / negc);
        push(-static_cast<double>(lo) / (negc - 1.0));
        push(-static_cast<double>(lo) / (negc + 1.0));
    }
    const double mx = std::max(std::fabs(static_cast<double>(lo)), std::fabs(static_cast<double>(hi)));
    if (mx > 0.0) push(mx / (posc + 0.5));
    if (span == 0.0) {   // constant non-zero group: try every integer code that can hold it
        for (int32_t c = c_lo; c <= c_hi; ++c) {
            if (c != 0) push(static_cast<double>(hi) / static_cast<double>(c));
        }
    }

    GroupFit best;
    for (uint32_t k = 0; k < nc; ++k) {
        const GroupFit r = eval_scale(v, cand[k], c_lo, c_hi);
        if (r.ok && (!best.ok || r.sse < best.sse)) best = r;
    }
    if (!best.ok) return false;

    // Three least-squares fixed-point refinements: d <- sum(v*c) / sum(c*c).
    for (uint32_t it = 0; it < 3u; ++it) {
        double num = 0.0, den = 0.0;
        for (uint32_t i = 0; i < 32u; ++i) {
            const double p = static_cast<double>(v[i]) * static_cast<double>(best.codes[i]);
            const double q = static_cast<double>(best.codes[i]) * static_cast<double>(best.codes[i]);
            num += p;
            den += q;
        }
        if (!(den > 0.0)) break;
        const double next = num / den;
        if (!(next > 0.0)) break;
        const GroupFit r = eval_scale(v, next, c_lo, c_hi);
        if (!r.ok || !(r.sse < best.sse)) break;
        best = r;
    }
    for (uint32_t i = 0; i < 32u; ++i) codes[i] = static_cast<int8_t>(best.codes[i]);
    *d_fp16 = best.d;
    return true;
}

// -----------------------------------------------------------------------------------------------
// 4. Slot packers
// -----------------------------------------------------------------------------------------------
// Full 32-weight VJ_Q4_DOT8 slot: word j, byte b -> low nibble weight 4j+b, high nibble 16+4j+b.
void pack_q4_full(const int8_t c[32], uint8_t out[16]) {
    for (uint32_t j = 0; j < 4u; ++j) {
        for (uint32_t b = 0; b < 4u; ++b) {
            const uint32_t lo = static_cast<uint32_t>(c[4u * j + b]) & 0x0Fu;
            const uint32_t hi = static_cast<uint32_t>(c[16u + 4u * j + b]) & 0x0Fu;
            out[4u * j + b] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}
// VJ_Q3_DOT8 slot: 12 B = 2 packed 2-bit low words (weights 0..15, 16..31) + 1 MSB word.
void pack_q3(const int8_t c[32], uint8_t out[12]) {
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
    for (uint32_t w = 0; w < 32u; ++w) {
        const uint32_t nib = static_cast<uint32_t>(c[w] + static_cast<int8_t>(kQ3CodeBias)) & 7u;
        const uint32_t low2 = nib & 3u;
        const uint32_t msb = (nib >> 2) & 1u;
        if (w < 16u) {
            w0 |= low2 << (2u * w);
        } else {
            w1 |= low2 << (2u * (w - 16u));
        }
        w2 |= msb << w;
    }
    wr32(out + 0, w0);
    wr32(out + 4, w1);
    wr32(out + 8, w2);
}

// Code region offset of slot `s` inside a row: 16 B per 32-weight slot for VJ_Q4_DOT8, 12 B for
// VJ_Q3_DOT8. layout_ok() requires cols and col_offset to be whole 32-column quanta, so every slot of
// every plane (including every TP=3 shard) is a full 32-weight slot.
uint32_t slot_code_offset(WeightFormat f, uint32_t s) {
    return (f == WeightFormat::VJ_Q4_DOT8 ? 16u : 12u) * s;
}

} // namespace

// -----------------------------------------------------------------------------------------------
// 1. FP16 bit helpers
// -----------------------------------------------------------------------------------------------
float eq2_fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>(h >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h & 0x3FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t e = 127u - 15u + 1u;
            uint32_t m = mant;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t eq2_f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    x &= 0x7FFFFFFFu;
    if (x >= 0x7F800000u) {   // Inf / NaN
        return static_cast<uint16_t>(sign | (x > 0x7F800000u ? 0x7E00u : 0x7C00u));
    }
    if (x >= 0x47800000u) {   // overflows the FP16 range
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (x < 0x38800000u) {    // subnormal result (below 2^-14)
        if (x < 0x33000000u) return static_cast<uint16_t>(sign);   // rounds to zero
        const uint32_t expo = x >> 23;                              // 102..112
        const uint32_t mant = (x & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 126u - expo;                         // 14..24
        uint32_t half = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half & 1u) != 0u)) ++half;
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = (x - 0x38000000u) >> 13;
    const uint32_t rem = x & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u) != 0u)) ++half;   // carry is correct
    return static_cast<uint16_t>(sign | half);
}

// -----------------------------------------------------------------------------------------------
// Source traits / roles
// -----------------------------------------------------------------------------------------------
bool eq2_source_traits(uint32_t ggml_type, Eq2SourceTraits* out) {
    if (out == nullptr) return false;
    Eq2SourceTraits t{};
    switch (ggml_type) {
        case 12u: t = {Eq2Source::Q4_K,    12u, 256u, 144u, WeightFormat::VJ_Q4_DOT8, "Q4_K"}; break;
        case 11u: t = {Eq2Source::Q3_K,    11u, 256u, 110u, WeightFormat::VJ_Q3_DOT8, "Q3_K"}; break;
        case 23u: t = {Eq2Source::IQ4_XS,  23u, 256u, 136u, WeightFormat::VJ_Q4_DOT8, "IQ4_XS"}; break;
        case 20u: t = {Eq2Source::IQ4_NL,  20u,  32u,  18u, WeightFormat::VJ_Q4_DOT8, "IQ4_NL"}; break;
        case 18u: t = {Eq2Source::IQ3_XXS, 18u, 256u,  98u, WeightFormat::VJ_Q3_DOT8, "IQ3_XXS"}; break;
        default: return false;
    }
    // Cross-check the hard-coded geometry against the shared type table so the two cannot desync.
    const GgmlTypeTraits g = ggml_type_traits(ggml_type);
    if (g.block_elems != t.block_elems || g.block_bytes != t.block_bytes) return false;
    *out = t;
    return true;
}

bool eq2_source_lattice_exact(Eq2Source s) {
    // Q4_K carries an affine (scale, min) pair and Q3_K a signed {-4..3} code set, so a representable
    // configuration exists for both. The IQ sources put 16 non-uniform LUT levels in a 32-weight group
    // (IQ3_XXS must even fit 16 levels into the 8 levels VJ_Q3_DOT8 offers), so they never are exact.
    switch (s) {
        case Eq2Source::Q4_K:
        case Eq2Source::Q3_K: return true;
        default: return false;
    }
}

const char* eq2_source_name(Eq2Source s) {
    switch (s) {
        case Eq2Source::Q4_K: return "Q4_K";
        case Eq2Source::Q3_K: return "Q3_K";
        case Eq2Source::IQ4_XS: return "IQ4_XS";
        case Eq2Source::IQ4_NL: return "IQ4_NL";
        case Eq2Source::IQ3_XXS: return "IQ3_XXS";
    }
    return "UNKNOWN";
}

const char* eq2_role_name(Eq2Role r) {
    switch (r) {
        case Eq2Role::MoeRoutedGateUp: return "MoeRoutedGateUp";
        case Eq2Role::MoeRoutedDown: return "MoeRoutedDown";
        case Eq2Role::MoeShared: return "MoeShared";
        case Eq2Role::Dense: return "Dense";
        case Eq2Role::MtpDraft: return "MtpDraft";
        case Eq2Role::Other: return "Other";
    }
    return "UNKNOWN";
}

// -----------------------------------------------------------------------------------------------
// Source block decode (guarded) and column-range decode
// -----------------------------------------------------------------------------------------------
bool eq2_decode_source_block(const Eq2SourceTraits& traits, const uint8_t* blk, float* out,
                             std::string* why) {
    if (blk == nullptr || out == nullptr) return refuse(why, "null block or output");
    if (traits.block_elems == 0u || traits.block_bytes == 0u) return refuse(why, "empty source block");
    // Every block scale must be finite: a NaN/Inf d poisons all 32 values and must be refused, never
    // zeroed (zeroing would silently drop a row) and never propagated into the plane.
    const char* where = nullptr;
    switch (traits.source) {
        case Eq2Source::Q4_K:
            if (!block_scale_finite(blk + 0)) where = "Q4_K d";
            else if (!block_scale_finite(blk + 2)) where = "Q4_K dmin";
            break;
        case Eq2Source::Q3_K:
            if (!block_scale_finite(blk + 108)) where = "Q3_K d";
            break;
        case Eq2Source::IQ4_XS:
            if (!block_scale_finite(blk + 0)) where = "IQ4_XS d";
            break;
        case Eq2Source::IQ4_NL:
            if (!block_scale_finite(blk + 0)) where = "IQ4_NL d";
            break;
        case Eq2Source::IQ3_XXS:
            if (!block_scale_finite(blk + 0)) where = "IQ3_XXS d";
            break;
    }
    if (where != nullptr) {
        return refuse(why, std::string("non-finite ") + where + " scale in a " + traits.name + " block");
    }
    switch (traits.source) {
        case Eq2Source::Q4_K: dec_q4_K(blk, out); break;
        case Eq2Source::Q3_K: dec_q3_K(blk, out); break;
        case Eq2Source::IQ4_XS: dec_iq4_xs(blk, out); break;
        case Eq2Source::IQ4_NL: dec_iq4_nl(blk, out); break;
        case Eq2Source::IQ3_XXS: dec_iq3_xxs(blk, out); break;
    }
    for (uint32_t i = 0; i < traits.block_elems; ++i) {
        if (!std::isfinite(out[i])) return refuse(why, std::string(traits.name) + " block decodes a non-finite value");
    }
    return true;
}

namespace {

// Decodes global columns [col_begin, col_end) of one source row into out[0 .. col_end-col_begin).
bool decode_source_columns(const Eq2SourceTraits& t, const uint8_t* row, uint32_t col_begin,
                           uint32_t col_end, float* out, std::string* why) {
    if (col_end <= col_begin) return refuse(why, "empty column range");
    const uint32_t be = t.block_elems;
    const uint32_t b0 = col_begin / be;
    const uint32_t b1 = (col_end + be - 1u) / be;
    float blk[256];
    for (uint32_t b = b0; b < b1; ++b) {
        if (be > 256u) return refuse(why, "source block too large");
        if (!eq2_decode_source_block(t, row + static_cast<uint64_t>(b) * t.block_bytes, blk, why)) {
            return false;
        }
        const uint32_t base = b * be;
        const uint32_t first = (b == b0) ? (col_begin - base) : 0u;
        const uint32_t last = (b + 1u == b1) ? (col_end - base) : be;
        for (uint32_t i = first; i < last; ++i) out[base + i - col_begin] = blk[i];
    }
    return true;
}

} // namespace

// -----------------------------------------------------------------------------------------------
// Group fits (public wrappers)
// -----------------------------------------------------------------------------------------------
bool eq2_fit_group_q4(const float v[32], int8_t codes[32], uint16_t* d_fp16) {
    return fit_group(v, -8, 7, codes, d_fp16);
}
bool eq2_fit_group_q3(const float v[32], int8_t codes[32], uint16_t* d_fp16) {
    return fit_group(v, -4, 3, codes, d_fp16);
}

// -----------------------------------------------------------------------------------------------
// 5. Geometry, guards, repack, decode
// -----------------------------------------------------------------------------------------------
bool eq2_plane_layout(const Eq2PlaneRequest& req, Eq2WeightLayout* out, std::string* why) {
    if (out == nullptr) return refuse(why, "null layout output");
    Eq2SourceTraits t{};
    if (!eq2_source_traits(req.ggml_type, &t)) {
        return refuse(why, "unsupported ggml type " + num(req.ggml_type) + " (" +
                               ggml_type_name(req.ggml_type) +
                               "): no VJ_Q4_DOT8 / VJ_Q3_DOT8 source for it");
    }
    if (req.role == Eq2Role::Other) {
        return refuse(why, "role Other is not a weight plane (it keeps its F32/F16 form)");
    }
    // VJ_Q3_DOT8 is 3 bits per weight. On a routed expert plane the extra error is one term of a top-k weighted
    // combine, so it averages out across experts; anywhere else it lands straight in the logits or in a dense
    // residual. The role guard is therefore a hard refusal: no LM head, router, shared expert, dense mixer or MTP
    // draft tensor may request the 3-bit plane, whatever budget it would save.
    if (t.target == WeightFormat::VJ_Q3_DOT8 && req.role != Eq2Role::MoeRoutedGateUp &&
        req.role != Eq2Role::MoeRoutedDown) {
        return refuse(why, std::string("VJ_Q3_DOT8 is only legal on routed MoE expert planes, not on role ") +
                               eq2_role_name(req.role) + " (use VJ_Q4_DOT8 there)");
    }
    if (req.rows == 0u) return refuse(why, "rows == 0");
    if (req.cols == 0u) return refuse(why, "cols == 0");
    if (req.cols % t.block_elems != 0u) {
        return refuse(why, "cols " + num(req.cols) + " is not a multiple of the " + t.name + " block (" +
                               num(t.block_elems) + ")");
    }
    if (req.n_experts == 0u || req.n_experts > kMaxExpertId) {
        return refuse(why, "n_experts " + num(req.n_experts) + " out of range (1.." + num(kMaxExpertId) + ")");
    }
    if (req.rows % req.n_experts != 0u) {
        return refuse(why, "rows " + num(req.rows) + " is not a multiple of n_experts " + num(req.n_experts));
    }
    if (req.tp_world != 1u && req.tp_world != 3u) return refuse(why, "tp_world must be 1 or 3");
    if (req.tp_rank >= req.tp_world) return refuse(why, "tp_rank out of range");

    uint32_t cols = req.cols;
    uint32_t col_offset = 0u;
    if (req.tp_world == 3u) {
        if (req.n_experts % 3u != 0u) {
            return refuse(why, "TP=3 needs an expert count divisible by 3, got " + num(req.n_experts));
        }
        if (req.cols != kTp3TotalCols) {
            return refuse(why, "TP=3 needs the " + num(kTp3TotalCols) + "-column quantum-16 plane, got " +
                                   num(req.cols));
        }
        cols = tp3_shard_cols(req.tp_rank);
        col_offset = tp3_shard_begin(req.tp_rank);
    }
    const Eq2WeightLayout lay =
        make_layout(t.target, req.rows, cols, req.tp_rank, req.tp_world, col_offset);
    if (!layout_ok(lay)) {
        return refuse(why, std::string("layout_ok() rejected the ") + t.name + " -> " +
                               (t.target == WeightFormat::VJ_Q4_DOT8 ? "VJ_Q4_DOT8" : "VJ_Q3_DOT8") +
                               " plane (" + num(lay.rows) + "x" + num(lay.cols) + ", tp " +
                               num(req.tp_rank) + "/" + num(req.tp_world) + ")");
    }
    *out = lay;
    return true;
}

bool eq2_repack_plane(const Eq2PlaneRequest& req, const uint8_t* src, uint64_t src_row_stride_bytes,
                      Eq2Plane* out, std::string* why) {
    if (out == nullptr) return refuse(why, "null plane output");
    Eq2WeightLayout lay{};
    if (!eq2_plane_layout(req, &lay, why)) return false;
    Eq2SourceTraits t{};
    if (!eq2_source_traits(req.ggml_type, &t)) return refuse(why, "unsupported ggml type");
    if (src == nullptr) return refuse(why, "null source");
    const uint64_t need = ggml_row_bytes(req.ggml_type, req.cols);
    if (need == 0u) return refuse(why, "source row is not block aligned");
    if (src_row_stride_bytes < need) {
        return refuse(why, "source row stride " + num(src_row_stride_bytes) + " < " + num(need) + " B per row");
    }

    // layout_ok() guarantees the plane is a whole number of 32-column quanta and that col_offset is 32-aligned,
    // so every 32-weight slot is exactly one global scale group: no slot is ever partial and a shard's slot s
    // is the same source group the single-rank plane would fit. The scale plane is global-group aligned
    // (scale_first_group), so local slot s is scale entry s of the row.
    if (lay.cols % 32u != 0u || lay.col_offset % 32u != 0u) {
        return refuse(why, "layout is not a whole number of 32-column scale groups");
    }
    const uint32_t slots = lay.cols / 32u;
    const uint32_t win_begin = lay.col_offset;
    const uint32_t win_end = lay.col_offset + lay.cols;
    std::vector<float> win(win_end - win_begin);

    out->layout = lay;
    out->codes.assign(static_cast<size_t>(lay.code_row_stride) * lay.rows, 0u);
    out->scales.assign(static_cast<size_t>(lay.scale_row_stride) * lay.rows, 0u);

    for (uint32_t r = 0; r < lay.rows; ++r) {
        const uint8_t* row = src + static_cast<uint64_t>(r) * src_row_stride_bytes;
        if (!decode_source_columns(t, row, win_begin, win_end, win.data(), why)) return false;
        uint8_t* crow = out->codes.data() + static_cast<uint64_t>(r) * lay.code_row_stride;
        uint8_t* srow = out->scales.data() + static_cast<uint64_t>(r) * lay.scale_row_stride;
        for (uint32_t s = 0; s < slots; ++s) {
            const uint32_t lstart = 32u * s;
            float v[32];
            for (uint32_t i = 0; i < 32u; ++i) v[i] = win[lstart + i];
            int8_t codes[32];
            uint16_t dh = 0u;
            const bool ok = (t.target == WeightFormat::VJ_Q4_DOT8) ? eq2_fit_group_q4(v, codes, &dh)
                                                                   : eq2_fit_group_q3(v, codes, &dh);
            if (!ok) {
                return refuse(why, std::string("failed to fit a ") + t.name + " slot at row " + num(r) +
                                       ", column " + num(lay.col_offset + lstart));
            }
            uint8_t* cp = crow + slot_code_offset(t.target, s);
            if (t.target == WeightFormat::VJ_Q4_DOT8) {
                pack_q4_full(codes, cp);
            } else {
                pack_q3(codes, cp);
            }
            wr16(srow + 2u * s, dh);
        }
    }
    return true;
}

void eq2_decode_row(const Eq2WeightLayout& lay, const uint8_t* codes_row, const uint8_t* scales_row,
                    float* out) {
    if (codes_row == nullptr || scales_row == nullptr || out == nullptr || lay.cols == 0u) return;
    const uint32_t slots = lay.cols / 32u;
    const WeightFormat f = static_cast<WeightFormat>(lay.format);
    for (uint32_t s = 0; s < slots; ++s) {
        const float d = eq2_fp16_to_f32(rd16(scales_row + 2u * s));
        const uint32_t base = 32u * s;
        const uint8_t* p = codes_row + slot_code_offset(f, s);
        if (f == WeightFormat::VJ_Q4_DOT8) {
            for (uint32_t j = 0; j < 4u; ++j) {
                for (uint32_t b = 0; b < 4u; ++b) {
                    const uint32_t lo = static_cast<uint32_t>(p[4u * j + b]) & 0x0Fu;
                    const uint32_t hi = static_cast<uint32_t>(p[4u * j + b]) >> 4;
                    const int32_t clo = static_cast<int32_t>(lo) - (lo >= 8u ? 16 : 0);
                    const int32_t chi = static_cast<int32_t>(hi) - (hi >= 8u ? 16 : 0);
                    const float tlo = d * static_cast<float>(clo);
                    const float thi = d * static_cast<float>(chi);
                    out[base + 4u * j + b] = tlo;
                    out[base + 16u + 4u * j + b] = thi;
                }
            }
        } else {
            const uint32_t low0 = rd32(p + 0);
            const uint32_t low1 = rd32(p + 4);
            const uint32_t msb = rd32(p + 8);
            for (uint32_t w = 0; w < 32u; ++w) {
                const uint32_t low = (w < 16u) ? (low0 >> (2u * w)) : (low1 >> (2u * (w - 16u)));
                const uint32_t nib = (low & 3u) | (((msb >> w) & 1u) << 2);
                const int32_t c = static_cast<int32_t>(nib) - static_cast<int32_t>(kQ3CodeBias);
                out[base + w] = d * static_cast<float>(c);
            }
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 6. VramBudgetPlanner hook
// -----------------------------------------------------------------------------------------------
Eq2PromotionPlan plan_eq2_promotion(const std::vector<Eq2PromotionClass>& classes, uint64_t budget_bytes,
                                    uint64_t resident_bytes) {
    Eq2PromotionPlan plan;
    plan.budget_bytes = budget_bytes;
    plan.resident_bytes = resident_bytes;
    plan.used_bytes = resident_bytes;
    plan.verdicts.resize(classes.size());
    for (size_t i = 0; i < classes.size(); ++i) {
        plan.verdicts[i].name = classes[i].name;
        plan.verdicts[i].priority = static_cast<uint32_t>(classes[i].role);
    }
    if (budget_bytes == 0u || budget_bytes > kEq2AggregateBudgetBytes) {
        plan.refused = true;
        plan.reason = "aggregate budget " + num(budget_bytes) + " B is outside the HBM2 domain (0, " +
                      num(kEq2AggregateBudgetBytes) + "]";
        for (auto& v : plan.verdicts) v.reason = plan.reason;
        return plan;
    }

    // Priority order (routed gate/up, routed down, shared, dense, MTP, other); stable inside a tier.
    std::vector<size_t> order(classes.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return static_cast<uint32_t>(classes[a].role) < static_cast<uint32_t>(classes[b].role);
    });

    int64_t used = static_cast<int64_t>(resident_bytes);
    for (size_t idx : order) {
        const Eq2PromotionClass& c = classes[idx];
        Eq2ClassVerdict& v = plan.verdicts[idx];
        Eq2SourceTraits t{};
        if (!eq2_source_traits(c.ggml_type, &t)) {
            v.reason = "unsupported ggml type " + num(c.ggml_type) + " (" + ggml_type_name(c.ggml_type) + ")";
            continue;
        }
        if (c.role == Eq2Role::Other) {
            v.reason = "role Other is not a promotable weight plane";
            continue;
        }
        if (c.layers == 0u) {
            v.reason = "class has no layers";
            continue;
        }
        if (c.old_bytes_per_layer == 0u || c.new_bytes_per_layer == 0u) {
            v.reason = "class bytes are not declared";
            continue;
        }
        v.lossy = !eq2_source_lattice_exact(t.source);
        if (!(c.bw_old_gbs > 0.0) || !(c.bw_new_gbs > 0.0)) {
            v.reason = "declared bandwidth missing (a zero is unknown, not fast)";
            continue;
        }
        v.bw_ratio = c.bw_new_gbs / c.bw_old_gbs;
        v.bpw_ratio = static_cast<double>(c.new_bytes_per_layer) / static_cast<double>(c.old_bytes_per_layer);
        // Accuracy-critical roles are protected by default: a routed expert's requantisation error is mixed
        // by the router and averaged over top_k, a dense / MTP layer's error is not. There is no silent
        // downgrade path - either the source is exactly representable or the class is refused.
        const bool critical = (c.role == Eq2Role::Dense || c.role == Eq2Role::MtpDraft);
        if (v.lossy && (c.require_lossless || critical)) {
            v.reason = std::string("lossy repack of ") + t.name + " refused (" +
                       (c.require_lossless ? "require_lossless" : "accuracy-critical role");
            v.reason += ")";
            continue;
        }
        if (!(v.bw_ratio > v.bpw_ratio)) {
            v.reason = "bandwidth ratio " + std::to_string(v.bw_ratio) + " does not beat the read-bytes ratio " +
                       std::to_string(v.bpw_ratio);
            continue;
        }
        if (c.new_bytes_per_layer > std::numeric_limits<uint64_t>::max() / c.layers ||
            c.old_bytes_per_layer > std::numeric_limits<uint64_t>::max() / c.layers) {
            v.reason = "class size overflows 64 bits";
            continue;
        }
        const uint64_t new_total = c.new_bytes_per_layer * c.layers;
        const uint64_t old_total = c.old_bytes_per_layer * c.layers;
        const int64_t delta = static_cast<int64_t>(new_total) -
                              (c.frees_old ? static_cast<int64_t>(old_total) : 0);
        if (delta > 0 && used + delta > static_cast<int64_t>(budget_bytes)) {
            v.reason = "delta " + num(static_cast<uint64_t>(delta)) + " B does not fit the aggregate budget";
            continue;
        }
        used += delta;
        v.promote = true;
        v.delta_bytes = delta;
        plan.promoted_bytes += new_total;
        v.reason = "admitted: bandwidth ratio beats the read-bytes ratio and the delta fits";
    }
    plan.used_bytes = static_cast<uint64_t>(used);
    return plan;
}

} // namespace vegajet::eq2
