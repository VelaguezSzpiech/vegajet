// SPDX-License-Identifier: AGPL-3.0-only
// CPU reference decoders and one-row GEMV for the Hy4.1 Flash small expert formats
// (IQ2_S=22, IQ2_XXS=16, IQ3_XXS=18). Reads pristine ggml blocks and uses
// core/ggml_iq_tables.hpp (copied from ggml). Kept bit-exact with dequantize_row_*
// in tests/hy41_test_dsexp_ref.cpp.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include "core/ggml_iq_tables.hpp"
#include "core/ggml_types.hpp"

namespace vegajet::hy41::dsexp {

namespace iqt = vegajet::ggml_tables;

inline float fps16(const uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 31u, m = h & 1023u, u;
    if (!e) {
        if (!m) u = sign;
        else {
            int shift = 0;
            while (!(m & 1024u)) { m <<= 1; ++shift; }
            u = sign | (uint32_t(113 - shift) << 23) | ((m & 1023u) << 13);
        }
    } else {
        u = sign | ((e == 31u ? 255u : e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint32_t ld_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline uint16_t ld_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

constexpr uint32_t dsexp_block_bytes(uint32_t fmt) {
    return fmt == 22u ? 82u : fmt == 16u ? 66u : fmt == 18u ? 98u : 0u;
}
constexpr const char* dsexp_fmt_name(uint32_t fmt) {
    return fmt == 22u ? "IQ2_S" : fmt == 16u ? "IQ2_XXS" : fmt == 18u ? "IQ3_XXS" : "?";
}

// Decode one 256-weight ggml block to FP32, in weight order (t=0..31, j=0..7).
inline void decode_block(uint32_t fmt, const uint8_t* blk, float* y) {
    const float d = fps16(ld_u16(blk));
    if (fmt == 22u) {  // IQ2_S
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t qh = blk[66u + ib];
            const uint32_t sc = blk[74u + ib];
            for (uint32_t l = 0; l < 4u; ++l) {
                const uint32_t idx = uint32_t(blk[2u + 4u * ib + l]) |
                                     (((qh >> (2u * l)) & 3u) << 8);
                const uint32_t signs = blk[34u + 4u * ib + l];
                const float db = d * fmaf(float((sc >> ((l & 2u) * 2u)) & 15u), 0.25f, 0.125f);
                const uint64_t g = iqt::iq2s_grid[idx];
                for (uint32_t j = 0; j < 8u; ++j) {
                    const float mag = float((g >> (8u * j)) & 0xFFu);
                    y[0] = db * ((signs & (1u << j)) ? -mag : mag);
                    ++y;
                }
            }
        }
    } else if (fmt == 16u) {  // IQ2_XXS
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t aux = ld_u32(blk + 6u + 8u * ib);
            const float db = d * fmaf(float(aux >> 28), 0.25f, 0.125f);
            for (uint32_t l = 0; l < 4u; ++l) {
                const uint32_t idx = blk[2u + 8u * ib + l];
                const uint8_t signs = iqt::ksigns_iq2xs[(aux >> (7u * l)) & 127u];
                const uint64_t g = iqt::iq2xxs_grid[idx];
                for (uint32_t j = 0; j < 8u; ++j) {
                    const float mag = float((g >> (8u * j)) & 0xFFu);
                    y[0] = db * ((signs & (1u << j)) ? -mag : mag);
                    ++y;
                }
            }
        }
    } else if (fmt == 18u) {  // IQ3_XXS
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t aux = ld_u32(blk + 66u + 4u * ib);
            const float db = d * fmaf(float(aux >> 28), 0.5f, 0.25f);
            for (uint32_t l = 0; l < 4u; ++l) {
                const uint32_t g1 = iqt::iq3xxs_grid[blk[2u + 8u * ib + 2u * l + 0u]];
                const uint32_t g2 = iqt::iq3xxs_grid[blk[2u + 8u * ib + 2u * l + 1u]];
                const uint8_t signs = iqt::ksigns_iq2xs[(aux >> (7u * l)) & 127u];
                for (uint32_t j = 0; j < 4u; ++j) {
                    const float m1 = float((g1 >> (8u * j)) & 0xFFu);
                    const float m2 = float((g2 >> (8u * j)) & 0xFFu);
                    y[j + 0u] = db * ((signs & (1u << j)) ? -m1 : m1);
                    y[j + 4u] = db * ((signs & (1u << (j + 4u))) ? -m2 : m2);
                }
                y += 8;
            }
        }
    } else {
        for (uint32_t j = 0; j < 256u; ++j) y[j] = 0.0f;
    }
}

// Naive double-accumulated reference dot for one output row of `cols` weights.
// Exact sequential FP32-accumulated variant mirrors a single-lane scalar loop.
inline float row_dot_f32(uint32_t fmt, const uint8_t* row, uint32_t cols, const float* x,
                         float* tmp256 = nullptr) {
    const uint32_t bb = dsexp_block_bytes(fmt);
    const uint32_t nb = cols / 256u;
    float w[256];
    float* wp = tmp256 ? tmp256 : w;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        decode_block(fmt, row + b * bb, wp);
        for (uint32_t j = 0; j < 256u; ++j)
            acc = std::fma(wp[j], x[b * 256u + j], acc);
    }
    return acc;
}

// Reference decode of a whole row into y[cols].
inline void decode_row(uint32_t fmt, const uint8_t* row, uint32_t cols, float* y) {
    const uint32_t bb = dsexp_block_bytes(fmt);
    for (uint32_t b = 0; b < cols / 256u; ++b)
        decode_block(fmt, row + b * bb, y + b * 256u);
}

}  // namespace vegajet::hy41::dsexp
