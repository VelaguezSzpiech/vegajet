// SPDX-License-Identifier: AGPL-3.0-only
// Synthetic weights of Hy4.1 Flash: every value is a pure function of (seed, tensor, row, column) in the coordinates of the FILE, so whole
// tensors are equal on all cards, shares belong together, and CPU and card make the same bytes. For timing and for fast against plain; the
// output of the model means nothing. Kernel: ops/kernels/vj_hy41_synth.hip. Tests: tests/test_hy41_synth.cpp, tests/test_hy41_synth_flow.cpp.
//   IQ formats: every bit pattern is a valid block (all grids have 2^n entries), only the block scale is chosen: a normal fp16 between
//   base and 1.25 * base. Q8_0: int8 in -127..127. F32, BF16: offset + amp * u, u uniform in (-1, 1). Nothing denormal, products stay near 1.
#pragma once
#include "core/hy41_layout.hpp"

#include <string.h>

namespace vegajet::hy41 {

struct SynthKA {
    uint64_t dst, words;                       // u32 words of the share
    uint32_t seed, fmt;
    uint32_t mat0, file_rows, row0, rows;      // share row i = matrix mat0 + i / rows, row row0 + i % rows; the file has file_rows per matrix
    uint32_t col0, cols, scale, pad;           // scale: fp16 bits of the block scale
    float offset, amp;
};
static_assert(sizeof(SynthKA) == 64);

HY41_HD constexpr uint32_t synth_hash(uint32_t seed, uint32_t row, uint32_t at) {
    uint32_t h = seed ^ row * 0x9E3779B1u;
    h ^= h >> 15, h *= 0x85EBCA77u, h ^= at * 0xC2B2AE3Du;
    h ^= h >> 13, h *= 0x27D4EB2Fu, h ^= h >> 16, h *= 0x165667B1u;
    return h ^ h >> 15;
}
HY41_HD inline float synth_float(uint32_t h, float offset, float amp) { return offset + amp * (float(int32_t(h) >> 8) * (1.0f / 8388608.0f)); }
HY41_HD inline uint32_t synth_bits(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }

// 16 bits at byte `o` (even) of share row `r`.
HY41_HD inline uint32_t synth_half(const SynthKA& a, uint32_t r, uint32_t o) {
    const uint32_t row = (a.mat0 + r / a.rows) * a.file_rows + a.row0 + r % a.rows;
    if (a.fmt == kF32) return synth_bits(synth_float(synth_hash(a.seed, row, a.col0 + o / 4u), a.offset, a.amp)) >> (o & 2u) * 8u & 0xFFFFu;
    if (a.fmt == kBF16) return synth_bits(synth_float(synth_hash(a.seed, row, a.col0 + o / 2u), a.offset, a.amp)) >> 16;
    if (a.fmt == kQ8_0) {                      // card format: int8 q[cols] | fp16 scale[cols / 32]
        if (o >= a.cols) return a.scale + (synth_hash(a.seed ^ 0x5CA1Eu, row, (a.col0 + (o - a.cols) * 16u) / 32u) & 255u);
        uint32_t h = synth_hash(a.seed, row, (a.col0 + o) / 2u) & 0xFFFFu;
        if ((h & 255u) == 128u) h ^= 1u;       // no -128
        if (h >> 8 == 128u) h ^= 256u;
        return h;
    }
    const uint32_t bytes = block_bytes(a.fmt), b = o / bytes, i = o - b * bytes, h = synth_hash(a.seed, row, (a.col0 / 256u + b) * 128u + i / 2u);
    return i ? h & 0xFFFFu : a.scale + (h & 255u);
}
HY41_HD inline uint32_t synth_word(const SynthKA& a, uint32_t w) {
    const uint32_t stride = uint32_t(a.fmt == kQ8_0 ? q8_stride(a.cols) : row_bytes(a.fmt, a.cols)), o = w * 4u;     // shares are below 4 GiB
    const uint32_t r = o / stride, x = o - r * stride;
    if (a.fmt == kF32) return synth_bits(synth_float(synth_hash(a.seed, (a.mat0 + r / a.rows) * a.file_rows + a.row0 + r % a.rows, a.col0 + x / 4u), a.offset, a.amp));
    const bool wrap = x + 2u == stride;
    return synth_half(a, r, x) | synth_half(a, wrap ? r + 1u : r, wrap ? 0u : x + 2u) << 16;
}

// ---------------------------------------------------------------- the same values in the orders of the fused kernels
//   kSynthRows   rows of a and b in turn                                                     (sh_gu, kJoinShared)
//   kSynthSide   Q8 row r = row r of a | row r of b: int8 [a | b], fp16 scales [a | b]       (up_down, kJoinUpDown)
//   kSynthThree  units of three Q8 rows of a: int8 [3][cols], scales [3][cols / 32], last unit filled with zeros    (q_b3, kJoinQ3)
//   kSynthUnits  expert units of vj_hy41_exp_abi.hpp: row r of a (blocks) | row r of b (blocks, if any), IQ4_XS, IQ3_S, IQ3_XXS or uniform IQ2 (pack_exp_unit)
enum SynthOrder : uint32_t { kSynthRows = 1, kSynthSide = 2, kSynthThree = 3, kSynthUnits = 4 };
struct SynthJoinKA { SynthKA a, b; uint64_t dst, words; uint32_t order, pad; };
static_assert(sizeof(SynthJoinKA) == 152);

HY41_HD constexpr uint32_t synth_stride(const SynthKA& a) { return uint32_t(a.fmt == kQ8_0 ? q8_stride(a.cols) : row_bytes(a.fmt, a.cols)); }
// 16 bits at byte `o` (even) of share row `r` of a Q8_0 or IQ matrix, with a copy of the hash only once in the code.
HY41_HD inline uint32_t synth_raw(const SynthKA& a, uint32_t r, uint32_t o) {
    const uint32_t row = (a.mat0 + r / a.rows) * a.file_rows + a.row0 + r % a.rows;
    uint32_t seed = a.seed, at;
    const bool q8 = a.fmt == kQ8_0;
    bool scale;
    if (q8) { scale = o >= a.cols; at = scale ? (a.col0 + (o - a.cols) * 16u) / 32u : (a.col0 + o) / 2u; if (scale) seed ^= 0x5CA1Eu; }
    else { const uint32_t bytes = block_bytes(a.fmt), b = o / bytes, i = o - b * bytes; scale = i == 0u; at = (a.col0 / 256u + b) * 128u + i / 2u; }
    uint32_t h = synth_hash(seed, row, at);
    if (scale) return a.scale + (h & 255u);
    h &= 0xFFFFu;
    if (q8 && (h & 255u) == 128u) h ^= 1u;
    if (q8 && h >> 8 == 128u) h ^= 256u;
    return h;
}
// Where the bytes of a joined matrix come from: up to nine places of 16 bits, read one after the other (one copy of the generator in the code).
struct SynthPlace { bool second; uint32_t row, at; };
HY41_HD inline uint32_t synth_join_half(const SynthJoinKA& k, uint32_t o) {      // at byte o of the matrix
    const uint32_t sa = synth_stride(k.a), sb = k.b.words ? synth_stride(k.b) : 0u, ca = k.a.cols, bb = block_bytes(k.a.fmt);
    uint32_t n = 1u, form = 0u, blk = 0u, x = 0u, r = 0u, hi = 0u;              // form 0: the 16 bits as they are; 1: nibbles; 2: part A; 3: header
    SynthPlace one{false, 0u, 0u};
    if (k.order == kSynthRows) { r = o / sa; one = {(r & 1u) != 0u, r / 2u, o - r * sa}; }
    else if (k.order == kSynthThree) {
        const uint32_t u = o / (3u * sa), q = 3u * ca, y = o - u * 3u * sa, i = y < q ? y / ca : (y - q) / (ca / 16u);
        one = {false, u * 3u + i, y < q ? y - i * ca : ca + (y - q) - i * (ca / 16u)};
        if (uint64_t(one.row) * sa >= k.a.words * 4u) return 0u;
    } else {
        const uint32_t s = sa + sb;
        r = o / s, x = o - r * s;
        if (k.order == kSynthSide) {
            const uint32_t all = ca + k.b.cols;
            if (x < all) one = x < ca ? SynthPlace{false, r, x} : SynthPlace{true, r, x - ca};
            else one = x - all < ca / 16u ? SynthPlace{false, r, ca + x - all} : SynthPlace{true, r, k.b.cols + x - all - ca / 16u};
        } else {
            const uint32_t nb = ca / 256u + (k.b.words ? k.b.cols / 256u : 0u);
            uint32_t at = 0u;
            if (k.a.fmt == kIQ4_XS) {
                if (x >= nb * 128u) blk = (x - nb * 128u) / 8u, at = (x - nb * 128u) % 8u;
                else blk = x / 128u, x %= 128u, n = 2u, form = 1u;
            } else if (k.a.fmt==kIQ2_XXS || k.a.fmt==kIQ2_S) {
                const bool small=k.a.fmt==kIQ2_XXS;
                if (x<nb*64u) {
                    blk=x/64u;
                    const unsigned lane=(x%64u)/4u;
                    if (small) {
                        if (x&2u) {at=6u+8u*(lane/2u); hi=lane&1u; form=4; n=2;}
                        else at=2u+8u*(lane/2u)+2u*(lane&1u);
                    } else {
                        at=2u+2u*lane;
                        if (x&2u) {at+=32; form=5;}
                    }
                } else if (!small && x<nb*80u) {
                    x-=nb*64u; blk=x/16u; at=66u+(x%16u)/2u; form=6; n=2;
                } else blk=(x-nb*(small?64u:80u))/2u;
            } else if (k.a.fmt == kIQ3_XXS) {
                if (x < nb * 64u) blk = x / 64u, at = 2u + x % 64u;
                else if (x < nb * 96u) {
                    x -= nb * 64u;
                    blk = x / 32u; hi = x / 2u % 2u;
                    at = 66u + x % 32u / 4u * 4u;
                    n = 2u; form = 4u; // two sign codes and half a scale
                } else blk = (x - nb * 96u) / 2u;
            } else if (x < nb * 64u) blk = x / 64u, x %= 64u, hi = x >> 1 & 1u, n = 2u, form = 2u;
            else if (x < nb * 96u) x -= nb * 64u, blk = x / 32u, at = 4u + 4u * (x % 32u / 2u);
            else { x -= nb * 96u, blk = x / 14u, x %= 14u; if (x != 12u) n = 2u, form = 3u; }
            one = {false, r, at};
        }
    }
    const uint32_t na = ca / 256u;
    uint32_t v = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t i = 0; i < n; ++i) {
        SynthPlace p = one;
        uint32_t at = p.at;
        if (form == 6u) at += i * 8u;
        else if (form == 4u) at += i * 2u;
        else if (form == 1u) at = 8u + ((x + i) & ~15u) + 2u * ((x + i) & 7u);
        else if (form == 2u) at = i ? 74u + 2u * (x / 4u) : 2u + 4u * (x / 4u) + hi;
        else if (form == 3u) { const uint32_t t = x + i; at = t % 3u == 2u ? 106u + t / 3u : 66u + 2u * (t / 3u) + t % 3u; }
        if (k.order == kSynthUnits) p.second = blk >= na, p.at = (p.second ? blk - na : blk) * bb + (at & ~1u);
        const SynthKA& s = p.second ? k.b : k.a;
        const uint32_t h = synth_raw(s, p.row, p.at);
        if (form==5u) {
            for (unsigned j=0;j<16;++j) v|=((h>>j)&1u)<<(7u-j/2u+8u*(j&1u));
        } else if (form==6u) {
            const unsigned data=(h>>((at&1u)*8u))&255u;
            v|=((data&15u)|((data&240u)<<4u))<<(4u*i);
        } else if (form == 4u) v |= h << (16u * i);
        else if (form == 0u) v = h;
        else if (form == 1u) { const uint32_t sh = (x + i) & 8u ? 4u : 0u; v |= ((h >> sh & 15u) | (h >> (8u + sh) & 15u) << 4) << 8u * i; }   // at is even
        else if (form == 3u) v |= (h >> (at & 1u) * 8u & 255u) << 8u * i;
        else if (i == 0u) v = h >> (at & 1u) * 8u & 255u;
        else for (uint32_t j = 0; j < 8u; ++j) v |= (h >> (2u * j + hi) & 1u) << (15u - j);
    }
    if (form == 4u) return ((v >> (14u * hi)) & 16383u) | (((v >> (28u + 2u * hi)) & 3u) << 14u);
    return v;
}
HY41_HD inline uint32_t synth_join_word(const SynthJoinKA& k, uint32_t w) {
    uint32_t v = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t i = 0; i < 2u; ++i) v |= synth_join_half(k, w * 4u + 2u * i) << 16u * i;
    return v;
}
}  // namespace vegajet::hy41

#if !defined(__HIP__)
#include "core/hy41_loader.hpp"
namespace vegajet::hy41 {
struct SynthJob { std::string name; TensorSpec spec; uint32_t layer; };       // layer kLayers: head
inline std::vector<SynthJob> synth_jobs(uint32_t layers = kLayers) {
    std::vector<SynthJob> v;
    for (uint32_t l = 0; l < layers; ++l) for (const TensorSpec& t : layer_specs()) if (applies(t, l)) v.push_back({"blk." + std::to_string(l) + "." + t.name, expected(t, l), l});
    const auto every = TensorSpec::every;
    v.push_back({"output.weight", {"output", nullptr, Split::vocab_rows, kDim, kVocab, 1, kBF16, every}, kLayers});
    v.push_back({"output_norm.weight", {"norm", nullptr, Split::all, kDim, 1, 1, kF32, every}, kLayers});
    v.push_back({"output_hc_fn.weight", {"hc_fn", nullptr, Split::all, kWide, 4, 1, kF32, every}, kLayers});
    v.push_back({"output_hc_scale.weight", {"hc_scale", nullptr, Split::all, 1, 1, 1, kF32, every}, kLayers});
    v.push_back({"output_hc_base.weight", {"hc_base", nullptr, Split::all, 4, 1, 1, kF32, every}, kLayers});
    return v;
}
inline uint64_t& synth_slot(CardWeights& w, const SynthJob& j) {
    if (j.layer < kLayers) return w.layer[j.layer].*(j.spec.field);
    return j.name == "output.weight" ? w.head : j.name == "output_norm.weight" ? w.head_norm : j.name == "output_hc_fn.weight" ? w.head_fn
         : j.name == "output_hc_scale.weight" ? w.head_scale : w.head_base;
}
// The share of one card. Scales: a product with an input of rms 1 gives about rms 1, norms are 1 +- 0.1, router logits have rms 1 and the
// bias +- 0.02, so the choice of the experts follows the token and is another one in every layer.
inline SynthKA synth_share(const SynthJob& j, uint32_t card, uint64_t dst, uint32_t seed) {
    const TensorSpec& t = j.spec;
    const Cut c = cut_of(t, j.layer < kLayers ? j.layer : 0u, card);
    const uint64_t bytes = c.bytes(t.fmt);
    if (bytes % 4u || bytes >> 32) return {};
    uint32_t h = 2166136261u ^ seed;
    for (char x : j.name) h = (h ^ uint8_t(x)) * 16777619u;
    SynthKA a{dst, bytes / 4u, h, t.fmt, c.m0, t.rows, c.r0, c.rows, c.c0, c.cols, 0, 0, 0.0f, 0.0f};
    const std::string n = t.name;
    const auto has = [&](const char* s) { return n.find(s) != std::string::npos; };
    switch (t.fmt) {                          // fp16 exponents: 0x1400 2^-10, 0x1000 2^-11, 0x0C00 2^-12, 0x0800 2^-13, 0x0400 2^-14
    case kQ8_0: a.scale = t.cols >= 8192u ? 0x0800u : t.cols >= 2048u ? 0x0C00u : t.cols >= 512u ? 0x1000u : 0x1400u; break;
    case kIQ2_XXS: case kIQ2_S: a.scale = 0x1000u; break;
    case kIQ3_XXS: a.scale = 0x0C00u; break;
    case kIQ3_S: a.scale = 0x0800u; break;
    case kIQ4_XS: a.scale = 0x0400u; break;
    default:
        if (has("exp_probs")) a.amp = 0.02f;
        else if (has("sinks") || has("base")) a.amp = 0.5f;
        else if (has("norm") || (has("hc_scale") && !has("engram")) || has("gamma") || has("engram_gate")) a.offset = 1.0f, a.amp = 0.1f;
        else if (has("ape") || has("engram_hc_scale") || has("kv_b")) a.amp = 0.1f;
        else a.amp = t.cols >= kWide ? 0.015625f : t.cols >= kDim ? 0.03125f : 0.15f;      // sqrt(3 / columns)
    }
    return a;
}
inline uint64_t synth_join_words(uint32_t order, const SynthKA& a, const SynthKA& b) {
    if (order == kSynthThree) { const uint64_t s = q8_stride(a.cols); return (a.words * 4u / s + 2u) / 3u * 3u * s / 4u; }
    return a.words + b.words;
}
// Inputs of a step that come from tables in the real model.
inline void synth_inputs(uint32_t seed, uint32_t token, float* embedding, float (*engram)[16 * 96]) {
    for (uint32_t i = 0; i < kDim; ++i) embedding[i] = synth_float(synth_hash(seed ^ 0xE3Bu, token, i), 0.0f, 1.75f);
    for (uint32_t e = 0; e < 4u; ++e) for (uint32_t i = 0; i < 16u * 96u; ++i) engram[e][i] = synth_float(synth_hash(seed ^ 0xE9A3u, token * 4u + e, i), 0.0f, 1.0f);
}
inline uint32_t synth_token(uint32_t seed, uint32_t pos) { return synth_hash(seed, pos, 77u) % kVocab; }
}  // namespace vegajet::hy41
#endif
