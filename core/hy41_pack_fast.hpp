// SPDX-License-Identifier: AGPL-3.0-only
// The expert tiles of pack_gu_row64_expert and pack_down_x64_expert, byte for byte, with the bit loops as SSE2 (every x86-64 has it).
// tests/test_hy41_pack_fast.cpp compares both on random bytes. Used by the loader with VJ_HY41_LOAD=fast. Also pack_down (units).
#pragma once
#include "core/hy41_ffn.hpp"
#include "ops/kernels/hy41/vj_hy41_down_x64_abi.hpp"
#include <array>
#include <emmintrin.h>
namespace vegajet::hy41 {
// perm_sg32_fdot2 on 64 words in place: even bits 2 k to 15 - k, odd bits 2 k + 1 to 31 - k.
inline void perm_sg32_x64(uint8_t* p) {
    const auto swap = [](__m128i x, uint32_t mask, int s) {      // exchanges the bits under mask with those s higher
        const __m128i t = _mm_and_si128(_mm_xor_si128(x, _mm_srli_epi32(x, s)), _mm_set1_epi32(int(mask)));
        return _mm_xor_si128(_mm_xor_si128(x, t), _mm_slli_epi32(t, s));
    };
    const auto flip = [](__m128i x, uint32_t mask, int s) {
        const __m128i m = _mm_set1_epi32(int(mask));
        return _mm_or_si128(_mm_and_si128(_mm_srli_epi32(x, s), m), _mm_slli_epi32(_mm_and_si128(x, m), s));
    };
    for (uint32_t i = 0; i < 16u; ++i) {
        __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16u * i));
        x = swap(x, 0x22222222u, 1), x = swap(x, 0x0C0C0C0Cu, 2), x = swap(x, 0x00F000F0u, 4), x = swap(x, 0x0000FF00u, 8);   // even bits low, odd bits high
        x = flip(x, 0x55555555u, 1), x = flip(x, 0x33333333u, 2), x = flip(x, 0x0F0F0F0Fu, 4), x = flip(x, 0x00FF00FFu, 8);   // each half reversed
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p + 16u * i), x);
    }
}
inline void pack_gu_row64_tile_fast(uint8_t* dst, const uint8_t* raw, uint32_t row_stride, uint32_t fmt) {
    pack_gu_lut_tile(dst, raw, row_stride, fmt);
    if (fmt == 22u) for (uint32_t g = 0; g < 8u; ++g) perm_sg32_x64(dst + 128u + g * 640u + 256u);
    else if (fmt == 21u) for (uint32_t g = 0; g < 8u; ++g) perm_sg32_x64(dst + 896u + g * 768u + 512u);
}
// Weights 2 j and 2 j + 1 of each 32 as one byte: the low nibbles of 16 bytes for j < 8, then the high ones (IQ4_XS).
inline __m128i iq4_pairs(const uint8_t* p) {
    const __m128i a = _mm_set1_epi16(0x000F), b = _mm_set1_epi16(0x00F0), x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), y = _mm_srli_epi16(x, 4);
    return _mm_packus_epi16(_mm_or_si128(_mm_and_si128(x, a), _mm_and_si128(y, b)), _mm_or_si128(_mm_and_si128(y, a), _mm_and_si128(_mm_srli_epi16(x, 8), b)));
}
inline void pack_x64_tile_fast(uint8_t* dst, const uint8_t* raw, uint32_t row_stride, uint32_t fmt) {
    if (fmt != 23u) return pack_gu_row64_tile_fast(dst, raw, row_stride, fmt);
    for (uint32_t r = 0; r < 64u; ++r) {
        const uint8_t* p = raw + size_t(r) * row_stride;
        std::memcpy(dst + r * 2u, p, 2);
        std::memcpy(dst + 128u + r * 2u, p + 2u, 2);
        std::memcpy(dst + 256u + r * 4u, p + 4u, 4);
        for (uint32_t g = 0; g < 8u; ++g) {
            alignas(16) uint8_t v[16];
            _mm_store_si128(reinterpret_cast<__m128i*>(v), iq4_pairs(p + 8u + g * 16u));
            for (uint32_t j = 0; j < 4u; ++j) std::memcpy(dst + 512u + g * 1024u + j * 256u + r * 4u, v + 4u * j, 4);
        }
    }
}
inline void pack_gu_row64_expert_fast(uint8_t* dst, const uint8_t* gate, const uint8_t* up, uint32_t gf, uint32_t uf) {
    const uint32_t gb = gu_lut_bb(gf), ub = gu_lut_bb(uf), gt = gu_lut_tile_bytes(gf), ut = gu_lut_tile_bytes(uf), sb = gu_lut_sb_bytes(gf, uf);
    for (uint32_t s = 0; s < kGuLutSbs; ++s) for (uint32_t t = 0; t < kGuLutHalfTiles; ++t) {
        uint8_t* d = dst + size_t(s) * sb;
        pack_gu_row64_tile_fast(d + size_t(t) * gt, gate + size_t(t * 64u) * 6u * gb + size_t(s) * gb, 6u * gb, gf);
        pack_gu_row64_tile_fast(d + size_t(kGuLutHalfTiles) * gt + size_t(t) * ut, up + size_t(t * 64u) * 6u * ub + size_t(s) * ub, 6u * ub, uf);
    }
}
inline void pack_down_x64_expert_fast(uint8_t* dst, const uint8_t* raw, uint32_t fmt) {
    const uint32_t bb = gu_lut_bb(fmt), tb = down_x64_tile(fmt);
    for (uint32_t b = 0; b < 2u; ++b) for (uint32_t t = 0; t < kDownX64Tiles; ++t)
        pack_x64_tile_fast(dst + size_t(b * kDownX64Tiles + t) * tb, raw + (size_t(t) * 64u * 2u + b) * bb, 2u * bb, fmt);
}
// Even bits 0 2 4 6 of a byte to 7 6 5 4, odd bits 1 3 5 7 to 23 22 21 20.
inline constexpr std::array<uint32_t, 256> kSignSplit = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t v = 0; v < 256u; ++v) for (uint32_t k = 0; k < 4u; ++k) t[v] |= ((v >> (2u * k)) & 1u) << (7u - k) | ((v >> (2u * k + 1u)) & 1u) << (23u - k);
    return t;
}();
// pack_exp_unit for IQ4_XS and IQ3_S; the other formats have no slow loop here.
inline void pack_exp_unit_fast(uint8_t* dst, const uint8_t* raw, uint32_t nb, uint32_t fmt) {
    if (fmt != 23u && fmt != 21u) return pack_exp_unit(dst, raw, nb, fmt);
    for (uint32_t i = 0; i < nb; ++i) {
        const uint8_t* p = raw + i * exp_block_bytes(fmt);
        const ExpOff o0 = exp_off(fmt, nb, i, 0);
        if (fmt == 23u) {
            for (uint32_t g = 0; g < 8u; ++g) _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + o0.a + 16u * g), iq4_pairs(p + 8u + 16u * g));
            std::memcpy(dst + o0.h, p, 8);
            continue;
        }
        const uint8_t *qs = p + 2, *qh = p + 66, *sg = p + 74, *sc = p + 106;
        uint8_t* h = dst + o0.h;
        for (uint32_t k = 0; k < 4u; ++k) h[3u * k] = qh[2u * k], h[3u * k + 1u] = qh[2u * k + 1u], h[3u * k + 2u] = sc[k];
        h[12] = p[0], h[13] = p[1];
        for (uint32_t l = 0; l < 16u; ++l) {
            const uint32_t A = uint32_t(qs[4u * l]) | uint32_t(qs[4u * l + 1u]) << 16 | (kSignSplit[sg[2u * l]] | kSignSplit[sg[2u * l + 1u]] >> 4) << 8;
            const ExpOff o = exp_off(fmt, nb, i, l);
            std::memcpy(dst + o.a, &A, 4), std::memcpy(dst + o.b, qs + 4u * l + 2u, 2);
        }
    }
}
inline void pack_down_fast(uint8_t* dst, const uint8_t* down, uint32_t fmt) {
    const size_t rb = row_bytes(fmt, kInterShare);
    for (uint32_t r = 0; r < kLatent; ++r) pack_exp_unit_fast(dst + r * rb, down + r * rb, kDownBlocks, fmt);
}
}  // namespace vegajet::hy41
