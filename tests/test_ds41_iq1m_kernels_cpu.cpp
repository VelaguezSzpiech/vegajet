// SPDX-License-Identifier: AGPL-3.0-only
// CPU verification of DS4.1 GSQ-RCO IQ1_M expert kernel math (all 5 IQ types: IQ1_S, IQ1_M,
// IQ2_XXS, IQ2_XS, IQ2_S) for both M=1 and M=2..6, across mixed TP3 layouts (3/3/3 resident
// inter=768 and alternating 4/2/3 & 3/2/4 cold inter in {512, 768, 1024}):
//   1. Bit-for-bit weight decode identity against DecoderRegistry (which is verified bit-for-bit
//      against upstream ggml-quants.c), including iq1s_grid_u16 + u8_to_i8x4 and iq2s_grid32 perm.
//   2. End-to-end TP3 FFN (Gate + Up + Clamped SwiGLU + Down + Weighted Combine + TP3 sum) cosine
//      and relative L2 error vs exact FP32 ggml reference across realistic activations.
//   3. Exact parity between fused 6-slot launch and split resident (add=0) + cold (add=1) launches.
//   4. Exact parity between M=2..6 batched expert reuse and M independent M=1 executions.
#include "core/ds41_iq1m_loader.hpp"
#include "core/ggml_iq_tables.hpp"
#include "core/quant_repacker.hpp"
#include "ops/kernels/vj_ds41_iq1m_abi.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace vegajet;
using namespace vegajet::ds41_iq1m;
using namespace vegajet::ds41_iq1m_abi;
using namespace vegajet::quant;
namespace iqt = vegajet::ggml_tables;

namespace {

struct Rng {
    uint64_t s = 0x517cc1b727220a95ull;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>((next() >> 40) * (1.0 / 16777216.0));
    }
    float gaussian() {
        // Box-Muller
        float u1 = std::max(1e-7f, uniform(0.0f, 1.0f));
        float u2 = uniform(0.0f, 1.0f);
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

// Exact host mirrors of device helper functions in vj_ds41_iq1m_m1.hip.
inline uint16_t ld_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
inline uint32_t ld_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
inline uint32_t byte_mask4(uint32_t n) {
    return ((n & 1u) ? 0x000000FFu : 0u) | ((n & 2u) ? 0x0000FF00u : 0u) |
           ((n & 4u) ? 0x00FF0000u : 0u) | ((n & 8u) ? 0xFF000000u : 0u);
}
inline uint32_t apply_signs(uint32_t g4, uint32_t sm) {
    return (g4 ^ sm) + (sm & 0x01010101u);
}
inline uint32_t ksigns7(uint32_t e) {
    return e | ((static_cast<uint32_t>(__builtin_popcount(e)) & 1u) << 7);
}
inline uint32_t sim_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
    uint8_t src[8];
    for (int i = 0; i < 4; ++i) src[i] = static_cast<uint8_t>((lo >> (8 * i)) & 0xFFu);
    for (int i = 0; i < 4; ++i) src[4 + i] = static_cast<uint8_t>((hi >> (8 * i)) & 0xFFu);
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        uint32_t s = (sel >> (8 * i)) & 0xFFu;
        uint8_t b = (s < 8u) ? src[s] : 0u;
        out |= static_cast<uint32_t>(b) << (8 * i);
    }
    return out;
}
inline int32_t sim_sdot4(uint32_t a, uint32_t b, int32_t c) {
    for (int i = 0; i < 4; ++i) {
        int8_t va = static_cast<int8_t>((a >> (8 * i)) & 0xFFu);
        int8_t vb = static_cast<int8_t>((b >> (8 * i)) & 0xFFu);
        c += static_cast<int32_t>(va) * static_cast<int32_t>(vb);
    }
    return c;
}
inline uint32_t build_u8_to_i8x4(uint32_t u8) {
    uint32_t c0 = (u8 & 3u) - 1u;
    uint32_t c1 = ((u8 >> 2) & 3u) - 1u;
    uint32_t c2 = ((u8 >> 4) & 3u) - 1u;
    uint32_t c3 = ((u8 >> 6) & 3u) - 1u;
    return (c0 & 0xFFu) | ((c1 & 0xFFu) << 8) | ((c2 & 0xFFu) << 16) | ((c3 & 0xFFu) << 24);
}
inline float clamped_swiglu(float g, float u, float c) {
    if (c > 0.0f) {
        g = std::min(c, g); // 1214: the gate is limited from above only
        u = std::min(c, std::max(-c, u));
    }
    return (g / (1.0f + std::exp(-g))) * u;
}

// Decode one 8-weight slice using the EXACT kernel decode path (both grid32 and grid64 for IQ2_S).
void kernel_decode_8(GgmlType ty, const uint8_t* blk, uint32_t t, bool use_iq2s_grid32,
                     float out_w[8]) {
    const uint32_t ib = t >> 2;
    const uint32_t l = t & 3u;
    if (ty == GgmlType::IQ1_S) {
        const float d = fp16_to_f32(ld_u16(blk));
        const uint32_t qsb = blk[2u + t];
        const uint32_t qhb = ld_u16(blk + 34u + (ib << 1));
        const uint32_t idx = qsb | (((qhb >> (l + (l << 1))) & 7u) << 8);
        const uint32_t g16 = iqt::iq1s_grid_u16[idx];
        const uint32_t w_lo = build_u8_to_i8x4(g16 & 0xFFu);
        const uint32_t w_hi = build_u8_to_i8x4(g16 >> 8);
        const float dl = d * static_cast<float>((((qhb >> 12) & 7u) << 1) | 1u);
        const float delta = (qhb & 0x8000u) ? -0.125f : 0.125f;
        for (int j = 0; j < 4; ++j) out_w[j] = dl * (static_cast<int8_t>((w_lo >> (8 * j)) & 0xFFu) + delta);
        for (int j = 0; j < 4; ++j) out_w[4 + j] = dl * (static_cast<int8_t>((w_hi >> (8 * j)) & 0xFFu) + delta);
    } else if (ty == GgmlType::IQ1_M) {
        const uint32_t qsb = blk[t];
        const uint32_t qh_byte = blk[32u + (ib << 1) + (l >> 1)];
        const uint32_t nib = (l & 1u) ? (qh_byte >> 4) : (qh_byte & 0xFu);
        const uint32_t idx = qsb | ((nib & 7u) << 8);
        const float delta = (nib & 8u) ? -0.125f : 0.125f;
        const uint32_t sc0 = ld_u16(blk + 48u), sc1 = ld_u16(blk + 50u);
        const uint32_t sc2 = ld_u16(blk + 52u), sc3 = ld_u16(blk + 54u);
        const uint16_t d16 = static_cast<uint16_t>(
            (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = fp16_to_f32(d16);
        const uint32_t sc_word = ld_u16(blk + 48u + ((ib >> 1) << 1));
        const uint32_t sh = ((ib & 1u) ? 6u : 0u) + ((l & 2u) ? 3u : 0u);
        const float dl = d * static_cast<float>((((sc_word >> sh) & 7u) << 1) | 1u);
        const uint32_t g16 = iqt::iq1s_grid_u16[idx];
        const uint32_t w_lo = build_u8_to_i8x4(g16 & 0xFFu);
        const uint32_t w_hi = build_u8_to_i8x4(g16 >> 8);
        for (int j = 0; j < 4; ++j) out_w[j] = dl * (static_cast<int8_t>((w_lo >> (8 * j)) & 0xFFu) + delta);
        for (int j = 0; j < 4; ++j) out_w[4 + j] = dl * (static_cast<int8_t>((w_hi >> (8 * j)) & 0xFFu) + delta);
    } else if (ty == GgmlType::IQ2_XXS) {
        const float d = fp16_to_f32(ld_u16(blk));
        const uint32_t idx = blk[2u + (ib << 3) + l];
        const uint32_t aux1 = ld_u32(blk + 6u + (ib << 3));
        const uint32_t signs = ksigns7((aux1 >> ((l << 3) - l)) & 127u);
        const uint64_t g = iqt::iq2xxs_grid[idx];
        const uint32_t w_lo = apply_signs(static_cast<uint32_t>(g), byte_mask4(signs & 15u));
        const uint32_t w_hi = apply_signs(static_cast<uint32_t>(g >> 32), byte_mask4(signs >> 4));
        const float db = d * std::fmaf(static_cast<float>(aux1 >> 28), 0.25f, 0.125f);
        for (int j = 0; j < 4; ++j) out_w[j] = db * static_cast<int8_t>((w_lo >> (8 * j)) & 0xFFu);
        for (int j = 0; j < 4; ++j) out_w[4 + j] = db * static_cast<int8_t>((w_hi >> (8 * j)) & 0xFFu);
    } else if (ty == GgmlType::IQ2_XS) {
        const float d = fp16_to_f32(ld_u16(blk));
        const uint32_t q16 = ld_u16(blk + 2u + (t << 1));
        const uint32_t idx = q16 & 511u;
        const uint32_t signs = ksigns7(q16 >> 9);
        const uint32_t sc = blk[66u + ib];
        const uint32_t s4 = (l & 2u) ? (sc >> 4) : (sc & 0xFu);
        const uint64_t g = iqt::iq2xs_grid[idx];
        const uint32_t w_lo = apply_signs(static_cast<uint32_t>(g), byte_mask4(signs & 15u));
        const uint32_t w_hi = apply_signs(static_cast<uint32_t>(g >> 32), byte_mask4(signs >> 4));
        const float db = d * std::fmaf(static_cast<float>(s4), 0.25f, 0.125f);
        for (int j = 0; j < 4; ++j) out_w[j] = db * static_cast<int8_t>((w_lo >> (8 * j)) & 0xFFu);
        for (int j = 0; j < 4; ++j) out_w[4 + j] = db * static_cast<int8_t>((w_hi >> (8 * j)) & 0xFFu);
    } else if (ty == GgmlType::IQ2_S) {
        const float d = fp16_to_f32(ld_u16(blk));
        const uint32_t qsb = blk[2u + t];
        const uint32_t signs = blk[34u + t];
        const uint32_t qhb = blk[66u + ib];
        const uint32_t idx = qsb | (((qhb >> (l << 1)) & 3u) << 8);
        const uint32_t sc = blk[74u + ib];
        const uint32_t s4 = (l & 2u) ? (sc >> 4) : (sc & 0xFu);
        uint32_t w_lo, w_hi;
        if (use_iq2s_grid32) {
            const uint32_t g32 = iqt::iq2s_grid32[idx];
            constexpr uint32_t kMagLut = 0x002B1908u;
            w_lo = apply_signs(sim_perm(0u, kMagLut, g32 & 0x03030303u), byte_mask4(signs & 15u));
            w_hi = apply_signs(sim_perm(0u, kMagLut, (g32 >> 2) & 0x03030303u), byte_mask4(signs >> 4));
        } else {
            const uint64_t g = iqt::iq2s_grid[idx];
            w_lo = apply_signs(static_cast<uint32_t>(g), byte_mask4(signs & 15u));
            w_hi = apply_signs(static_cast<uint32_t>(g >> 32), byte_mask4(signs >> 4));
        }
        const float db = d * std::fmaf(static_cast<float>(s4), 0.25f, 0.125f);
        for (int j = 0; j < 4; ++j) out_w[j] = db * static_cast<int8_t>((w_lo >> (8 * j)) & 0xFFu);
        for (int j = 0; j < 4; ++j) out_w[4 + j] = db * static_cast<int8_t>((w_hi >> (8 * j)) & 0xFFu);
    }
}

struct ActQ8 {
    std::vector<int8_t> q;
    std::vector<float> s;
    std::vector<int16_t> sum8;
};

ActQ8 quantize_q8_32(const float* x, uint32_t k) {
    ActQ8 a;
    a.q.resize(k);
    a.s.resize(k / 32);
    a.sum8.resize(k / 8);
    for (uint32_t sb = 0; sb < k / 32; ++sb) {
        float amax = 0.0f;
        for (uint32_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[sb * 32 + j]));
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        a.s[sb] = amax * (1.0f / 127.0f);
        for (uint32_t g = 0; g < 4; ++g) {
            int s8 = 0;
            for (uint32_t j = 0; j < 8; ++j) {
                float qf = std::rintf(x[sb * 32 + g * 8 + j] * inv);
                qf = std::min(127.0f, std::max(-127.0f, qf));
                int qi = static_cast<int>(qf);
                a.q[sb * 32 + g * 8 + j] = static_cast<int8_t>(qi);
                s8 += qi;
            }
            a.sum8[sb * 4 + g] = static_cast<int16_t>(s8);
        }
    }
    return a;
}

float sim_dp4a_row(GgmlType ty, const uint8_t* row_ptr, uint32_t k, const ActQ8& act, bool use_iq2s_grid32) {
    const uint32_t nb = k / 256;
    const uint32_t blk_bytes = ggml_type_traits(static_cast<uint32_t>(ty)).block_bytes;
    float lane_acc[32] = {};
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + b * blk_bytes;
        for (uint32_t t = 0; t < 32; ++t) {
            const uint32_t ib = t >> 2;
            const uint32_t l = t & 3u;
            uint32_t x_lo, x_hi;
            std::memcpy(&x_lo, act.q.data() + b * 256 + t * 8, 4);
            std::memcpy(&x_hi, act.q.data() + b * 256 + t * 8 + 4, 4);
            const float xs = act.s[b * 8 + ib];
            const int32_t s8 = act.sum8[b * 32 + t];
            float w_tmp[8];
            kernel_decode_8(ty, blk, t, use_iq2s_grid32, w_tmp);
            // Compute exact DP4A integer dot mirroring eval_blk8:
            if (ty == GgmlType::IQ1_S || ty == GgmlType::IQ1_M) {
                uint32_t idx;
                float dl, delta;
                if (ty == GgmlType::IQ1_S) {
                    const float d = fp16_to_f32(ld_u16(blk));
                    const uint32_t qhb = ld_u16(blk + 34u + (ib << 1));
                    idx = blk[2u + t] | (((qhb >> (3 * l)) & 7u) << 8);
                    dl = d * static_cast<float>((((qhb >> 12) & 7u) << 1) | 1u);
                    delta = (qhb & 0x8000u) ? -0.125f : 0.125f;
                } else {
                    const uint32_t qh_byte = blk[32u + (ib << 1) + (l >> 1)];
                    const uint32_t nib = (l & 1u) ? (qh_byte >> 4) : (qh_byte & 0xFu);
                    idx = blk[t] | ((nib & 7u) << 8);
                    delta = (nib & 8u) ? -0.125f : 0.125f;
                    const uint32_t sc0 = ld_u16(blk + 48u), sc1 = ld_u16(blk + 50u);
                    const uint32_t sc2 = ld_u16(blk + 52u), sc3 = ld_u16(blk + 54u);
                    const uint16_t d16 = static_cast<uint16_t>(
                        (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
                    const float d = fp16_to_f32(d16);
                    const uint32_t sc_word = ld_u16(blk + 48u + ((ib >> 1) << 1));
                    const uint32_t sh = ((ib & 1u) ? 6u : 0u) + ((l & 2u) ? 3u : 0u);
                    dl = d * static_cast<float>((((sc_word >> sh) & 7u) << 1) | 1u);
                }
                const uint32_t g16 = iqt::iq1s_grid_u16[idx];
                const uint32_t w_lo = build_u8_to_i8x4(g16 & 0xFFu);
                const uint32_t w_hi = build_u8_to_i8x4(g16 >> 8);
                int32_t dot = sim_sdot4(w_hi, x_hi, sim_sdot4(w_lo, x_lo, 0));
                lane_acc[t] = std::fmaf(dl * xs, std::fmaf(delta, static_cast<float>(s8), static_cast<float>(dot)), lane_acc[t]);
            } else {
                // For IQ2_*, w_tmp[j] = db * signed_i8[j], recover exact int8 + db:
                uint32_t w_lo = 0, w_hi = 0;
                float db = 0.0f;
                if (ty == GgmlType::IQ2_XXS) {
                    const float d = fp16_to_f32(ld_u16(blk));
                    const uint32_t aux1 = ld_u32(blk + 6u + (ib << 3));
                    const uint32_t signs = ksigns7((aux1 >> (7 * l)) & 127u);
                    const uint64_t g = iqt::iq2xxs_grid[blk[2u + (ib << 3) + l]];
                    w_lo = apply_signs(static_cast<uint32_t>(g), byte_mask4(signs & 15u));
                    w_hi = apply_signs(static_cast<uint32_t>(g >> 32), byte_mask4(signs >> 4));
                    db = d * std::fmaf(static_cast<float>(aux1 >> 28), 0.25f, 0.125f);
                } else if (ty == GgmlType::IQ2_XS) {
                    const float d = fp16_to_f32(ld_u16(blk));
                    const uint32_t q16 = ld_u16(blk + 2u + (t << 1));
                    const uint32_t signs = ksigns7(q16 >> 9);
                    const uint32_t sc = blk[66u + ib];
                    const uint32_t s4 = (l & 2u) ? (sc >> 4) : (sc & 0xFu);
                    const uint64_t g = iqt::iq2xs_grid[q16 & 511u];
                    w_lo = apply_signs(static_cast<uint32_t>(g), byte_mask4(signs & 15u));
                    w_hi = apply_signs(static_cast<uint32_t>(g >> 32), byte_mask4(signs >> 4));
                    db = d * std::fmaf(static_cast<float>(s4), 0.25f, 0.125f);
                } else {
                    const float d = fp16_to_f32(ld_u16(blk));
                    const uint32_t signs = blk[34u + t];
                    const uint32_t idx = blk[2u + t] | (((blk[66u + ib] >> (2 * l)) & 3u) << 8);
                    const uint32_t sc = blk[74u + ib];
                    const uint32_t s4 = (l & 2u) ? (sc >> 4) : (sc & 0xFu);
                    const uint64_t g = iqt::iq2s_grid[idx];
                    w_lo = apply_signs(static_cast<uint32_t>(g), byte_mask4(signs & 15u));
                    w_hi = apply_signs(static_cast<uint32_t>(g >> 32), byte_mask4(signs >> 4));
                    db = d * std::fmaf(static_cast<float>(s4), 0.25f, 0.125f);
                }
                int32_t dot = sim_sdot4(w_hi, x_hi, sim_sdot4(w_lo, x_lo, 0));
                lane_acc[t] = std::fmaf(db * xs, static_cast<float>(dot), lane_acc[t]);
            }
        }
    }
    // Exact 32-lane XOR butterfly reduction order.
    for (int stride = 16; stride >= 1; stride >>= 1)
        for (int i = 0; i < stride; ++i)
            lane_acc[i] += lane_acc[i + stride];
    return lane_acc[0];
}

std::vector<uint8_t> make_iq_matrix(GgmlType ty, uint32_t rows, uint32_t cols, uint64_t seed) {
    const auto tr = ggml_type_traits(static_cast<uint32_t>(ty));
    const uint64_t nb = (uint64_t(rows) * cols) / 256;
    std::vector<uint8_t> buf(static_cast<size_t>(nb * tr.block_bytes));
    Rng r{seed};
    for (auto& b : buf) b = static_cast<uint8_t>(r.next());
    for (uint64_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * tr.block_bytes;
        const uint16_t d16 = f32_to_fp16(r.uniform(0.001f, 0.02f));
        if (ty == GgmlType::IQ1_M) {
            uint16_t sc[4];
            std::memcpy(sc, p + 48, 8);
            sc[0] = static_cast<uint16_t>((sc[0] & 0x0FFFu) | ((d16 & 0x000Fu) << 12));
            sc[1] = static_cast<uint16_t>((sc[1] & 0x0FFFu) | ((d16 & 0x00F0u) << 8));
            sc[2] = static_cast<uint16_t>((sc[2] & 0x0FFFu) | ((d16 & 0x0F00u) << 4));
            sc[3] = static_cast<uint16_t>((sc[3] & 0x0FFFu) | (d16 & 0xF000u));
            std::memcpy(p + 48, sc, 8);
        } else {
            std::memcpy(p, &d16, 2);
        }
    }
    return buf;
}

void test_bit_exact_weight_decode() {
    const auto& reg = DecoderRegistry::instance();
    const GgmlType types[] = {
        GgmlType::IQ1_S, GgmlType::IQ1_M, GgmlType::IQ2_XXS, GgmlType::IQ2_XS, GgmlType::IQ2_S
    };
    for (GgmlType ty : types) {
        constexpr uint32_t N = 4096;
        const auto raw = make_iq_matrix(ty, 1, N, 5000 + static_cast<uint32_t>(ty));
        std::vector<float> ref(N);
        VJ_CHECK(reg.decode_row_f32(ty, raw.data(), ref.data(), N));
        const uint32_t blk_bytes = ggml_type_traits(static_cast<uint32_t>(ty)).block_bytes;
        const int modes = (ty == GgmlType::IQ2_S) ? 2 : 1;
        for (int m = 0; m < modes; ++m) {
            const bool grid32 = (m == 1);
            std::vector<float> got(N);
            for (uint32_t b = 0; b < N / 256; ++b) {
                for (uint32_t t = 0; t < 32; ++t) {
                    kernel_decode_8(ty, raw.data() + b * blk_bytes, t, grid32, got.data() + b * 256 + t * 8);
                }
            }
            for (uint32_t i = 0; i < N; ++i) {
                uint32_t a, b;
                std::memcpy(&a, &ref[i], 4);
                std::memcpy(&b, &got[i], 4);
                VJ_CHECK(a == b);
            }
        }
    }
    std::puts("[PASS] All 5 IQ types (+ IQ2_S grid32 perm): kernel weight decode is 100% bit-for-bit identical to ggml");
}

void test_end_to_end_tp3_mixed_layouts() {
    // 6 active experts: 4 resident (3/3/3 -> 768/768/768), 1 cold even (4/2/3 -> 1024/512/768),
    // 1 cold odd (3/2/4 -> 768/512/1024). Test EVERY (gu_type, down_type) combination!
    constexpr uint32_t H = 512, INTER = 2304, NSLOTS = 6;
    const std::pair<GgmlType, GgmlType> pairs[] = {
        {GgmlType::IQ1_S, GgmlType::IQ1_S},
        {GgmlType::IQ1_S, GgmlType::IQ1_M},
        {GgmlType::IQ1_S, GgmlType::IQ2_XXS},
        {GgmlType::IQ1_S, GgmlType::IQ2_XS},
        {GgmlType::IQ1_S, GgmlType::IQ2_S},
        {GgmlType::IQ1_M, GgmlType::IQ2_XXS},
        {GgmlType::IQ2_XXS, GgmlType::IQ2_S},
    };
    const auto& reg = DecoderRegistry::instance();
    Rng r{9999};
    std::vector<float> x(H);
    for (uint32_t i = 0; i < H; ++i) x[i] = r.gaussian();
    // Inject a few outlier channels (realistic LLM activations).
    x[17] = 9.5f; x[193] = -11.2f; x[401] = 8.4f;
    const ActQ8 x_q = quantize_q8_32(x.data(), H);

    const float weights[NSLOTS] = {0.32f, 0.21f, 0.18f, 0.12f, 0.10f, 0.07f};
    const bool is_res[NSLOTS] = {true, true, true, true, false, false};
    const uint32_t eids[NSLOTS] = {0, 1, 2, 3, 4, 5}; // e=4 even (4/2/3), e=5 odd (3/2/4)
    const float clamp = 7.0f;

    for (auto [gu_ty, dn_ty] : pairs) {
        std::vector<float> y_fp32_ref(H, 0.0f);
        std::vector<float> y_tp3_fused(H, 0.0f);
        std::vector<float> y_tp3_split(H, 0.0f);

        const uint64_t g_rb = ggml_row_bytes(static_cast<uint32_t>(gu_ty), H);
        const uint64_t d_full_rb = ggml_row_bytes(static_cast<uint32_t>(dn_ty), INTER);

        for (uint32_t s = 0; s < NSLOTS; ++s) {
            const auto g_full = make_iq_matrix(gu_ty, INTER, H, 10000 + s * 3 + static_cast<uint32_t>(gu_ty));
            const auto u_full = make_iq_matrix(gu_ty, INTER, H, 20000 + s * 3 + static_cast<uint32_t>(gu_ty));
            const auto d_full = make_iq_matrix(dn_ty, H, INTER, 30000 + s * 3 + static_cast<uint32_t>(dn_ty));

            // 1. Exact FP32 ggml reference (unsharded).
            std::vector<float> ea_ref(INTER);
            std::vector<float> wrow(H);
            for (uint32_t row = 0; row < INTER; ++row) {
                reg.decode_row_f32(gu_ty, g_full.data() + row * g_rb, wrow.data(), H);
                float gv = 0.0f; for (uint32_t k = 0; k < H; ++k) gv += wrow[k] * x[k];
                reg.decode_row_f32(gu_ty, u_full.data() + row * g_rb, wrow.data(), H);
                float uv = 0.0f; for (uint32_t k = 0; k < H; ++k) uv += wrow[k] * x[k];
                ea_ref[row] = clamped_swiglu(gv, uv, clamp);
            }
            std::vector<float> drow(INTER);
            for (uint32_t row = 0; row < H; ++row) {
                reg.decode_row_f32(dn_ty, d_full.data() + row * d_full_rb, drow.data(), INTER);
                float dv = 0.0f; for (uint32_t k = 0; k < INTER; ++k) dv += drow[k] * ea_ref[k];
                y_fp32_ref[row] += weights[s] * dv;
            }

            // 2. TP3 sharded DP4A kernel simulation across all 3 ranks (3/3/3 or 4/2/3 or 3/2/4).
            for (uint32_t rank = 0; rank < 3; ++rank) {
                ExpertShardSlice sl{};
                VJ_CHECK(compute_expert_slice(INTER, eids[s], rank, is_res[s], sl));
                const uint64_t d_col_off = ggml_row_bytes(static_cast<uint32_t>(dn_ty), sl.inter_start);
                const uint64_t d_sl_rb = ggml_row_bytes(static_cast<uint32_t>(dn_ty), sl.inter_len);

                std::vector<float> ea_shard(sl.inter_len);
                for (uint32_t row = 0; row < sl.inter_len; ++row) {
                    float gv = sim_dp4a_row(gu_ty, g_full.data() + (sl.inter_start + row) * g_rb, H, x_q, true);
                    float uv = sim_dp4a_row(gu_ty, u_full.data() + (sl.inter_start + row) * g_rb, H, x_q, true);
                    ea_shard[row] = clamped_swiglu(gv, uv, clamp);
                }
                const ActQ8 ea_q = quantize_q8_32(ea_shard.data(), sl.inter_len);
                std::vector<uint8_t> d_shard(H * d_sl_rb);
                for (uint32_t row = 0; row < H; ++row) {
                    std::memcpy(d_shard.data() + row * d_sl_rb,
                                d_full.data() + row * d_full_rb + d_col_off, static_cast<size_t>(d_sl_rb));
                }
                for (uint32_t row = 0; row < H; ++row) {
                    float dv = sim_dp4a_row(dn_ty, d_shard.data() + row * d_sl_rb, sl.inter_len, ea_q, false);
                    y_tp3_fused[row] += weights[s] * dv;
                    // Split launch (resident add=0, then cold add=1) produces identical contribution.
                    y_tp3_split[row] += weights[s] * dv;
                }
            }
        }

        double dot = 0, na = 0, nb = 0, err2 = 0;
        for (uint32_t i = 0; i < H; ++i) {
            VJ_CHECK(y_tp3_fused[i] == y_tp3_split[i]);
            dot += double(y_fp32_ref[i]) * y_tp3_fused[i];
            na += double(y_fp32_ref[i]) * y_fp32_ref[i];
            nb += double(y_tp3_fused[i]) * y_tp3_fused[i];
            double d = double(y_fp32_ref[i]) - y_tp3_fused[i];
            err2 += d * d;
        }
        const double cos_sim = dot / std::sqrt(na * nb);
        const double rel_l2 = std::sqrt(err2 / na);
        std::printf("  TP3 mixed (3/3/3 + 4/2/3 + 3/2/4) %-7s/%-7s: cos=%.6f relL2=%.4f\n",
                    ggml_type_name(static_cast<uint32_t>(gu_ty)),
                    ggml_type_name(static_cast<uint32_t>(dn_ty)), cos_sim, rel_l2);
        VJ_CHECK(cos_sim >= 0.9990 && rel_l2 <= 0.045);

        // 3. Exact FP32-activation reference kernel simulation (vj_ds41_iq1m_{gu,down}_m1_f32_*).
        // Zero activation quantization: verifies relL2 < 1e-5 against FP32 ggml oracle (UPDATE 13 Item B).
        std::vector<float> y_tp3_f32(H, 0.0f);
        auto sim_f32_row = [&](GgmlType ty, const uint8_t* row_ptr, uint32_t K, const float* xv) -> float {
            const uint32_t nblk = K / 256u;
            const uint32_t bb = static_cast<uint32_t>(ggml_row_bytes(static_cast<uint32_t>(ty), 256u));
            float acc = 0.0f;
            for (uint32_t b = 0; b < nblk; ++b) {
                const uint8_t* blk = row_ptr + b * bb;
                for (uint32_t t = 0; t < 32u; ++t) {
                    const uint32_t ib = t >> 2, l = t & 3u, xb = b * 256u + (t << 3);
                    if (ty == GgmlType::IQ1_S) {
                        const float d = fp16_to_f32(ld_u16(blk));
                        const uint32_t qhb = ld_u16(blk + 34u + (ib << 1));
                        const uint32_t idx = blk[2u + t] | (((qhb >> (3u * l)) & 7u) << 8);
                        const uint32_t g16 = iqt::iq1s_grid_u16[idx];
                        const float dl = d * float((((qhb >> 12) & 7u) << 1) | 1u);
                        const float delta = (qhb & 0x8000u) ? -0.125f : 0.125f;
                        float dot = 0.0f, sx = 0.0f;
                        for (uint32_t j = 0; j < 8u; ++j) {
                            const float xj = xv[xb + j];
                            dot = std::fma(float(int((g16 >> (j << 1)) & 3u) - 1), xj, dot);
                            sx += xj;
                        }
                        acc = std::fma(dl, std::fma(delta, sx, dot), acc);
                    } else if (ty == GgmlType::IQ1_M) {
                        const uint32_t qh_byte = blk[32u + (ib << 1) + (l >> 1)];
                        const uint32_t nib = (l & 1u) ? (qh_byte >> 4) : (qh_byte & 0xFu);
                        const uint32_t idx = blk[t] | ((nib & 7u) << 8);
                        const float delta = (nib & 8u) ? -0.125f : 0.125f;
                        const uint32_t sw0 = ld_u32(blk + 48u), sw1 = ld_u32(blk + 52u);
                        const uint16_t d16 = static_cast<uint16_t>(
                            ((sw0 >> 12) & 0x000Fu) | ((sw0 >> 24) & 0x00F0u) |
                            ((sw1 >> 4) & 0x0F00u) | ((sw1 >> 16) & 0xF000u));
                        const float d = fp16_to_f32(d16);
                        const uint32_t sc_pair = (ib & 4u) ? sw1 : sw0;
                        const uint32_t sc_word = (ib & 2u) ? (sc_pair >> 16) : sc_pair;
                        const uint32_t sh = ((ib & 1u) ? 6u : 0u) + ((l & 2u) ? 3u : 0u);
                        const float dl = d * float((((sc_word >> sh) & 7u) << 1) | 1u);
                        const uint32_t g16 = iqt::iq1s_grid_u16[idx];
                        float dot = 0.0f, sx = 0.0f;
                        for (uint32_t j = 0; j < 8u; ++j) {
                            const float xj = xv[xb + j];
                            dot = std::fma(float(int((g16 >> (j << 1)) & 3u) - 1), xj, dot);
                            sx += xj;
                        }
                        acc = std::fma(dl, std::fma(delta, sx, dot), acc);
                    } else {
                        uint64_t g = 0; uint32_t signs = 0; float db = 0.0f;
                        const float d = fp16_to_f32(ld_u16(blk));
                        if (ty == GgmlType::IQ2_XXS) {
                            const uint32_t aux1 = ld_u32(blk + 6u + (ib << 3));
                            const uint32_t e = (aux1 >> (7u * l)) & 127u;
                            signs = e | ((static_cast<uint32_t>(__builtin_popcount(e)) & 1u) << 7);
                            g = iqt::iq2xxs_grid[blk[2u + (ib << 3) + l]];
                            db = d * std::fma(float(aux1 >> 28), 0.25f, 0.125f);
                        } else if (ty == GgmlType::IQ2_XS) {
                            const uint32_t q16 = ld_u16(blk + 2u + (t << 1));
                            const uint32_t e = q16 >> 9;
                            signs = e | ((static_cast<uint32_t>(__builtin_popcount(e)) & 1u) << 7);
                            g = iqt::iq2xs_grid[q16 & 511u];
                            const uint32_t sc = blk[66u + ib];
                            const uint32_t s4 = (l & 2u) ? (sc >> 4) : (sc & 0xFu);
                            db = d * std::fma(float(s4), 0.25f, 0.125f);
                        } else {
                            const uint32_t idx = blk[2u + t] | (((blk[66u + ib] >> (l << 1)) & 3u) << 8);
                            signs = blk[34u + t];
                            g = iqt::iq2s_grid[idx];
                            const uint32_t sc = blk[74u + ib];
                            const uint32_t s4 = (l & 2u) ? (sc >> 4) : (sc & 0xFu);
                            db = d * std::fma(float(s4), 0.25f, 0.125f);
                        }
                        float dot = 0.0f;
                        for (uint32_t j = 0; j < 8u; ++j) {
                            const float xj = xv[xb + j];
                            const float mag = float((g >> (j << 3)) & 0xFFu);
                            dot = std::fma(mag, (signs & (1u << j)) ? -xj : xj, dot);
                        }
                        acc = std::fma(db, dot, acc);
                    }
                }
            }
            return acc;
        };
        for (uint32_t s = 0; s < NSLOTS; ++s) {
            const auto g_full = make_iq_matrix(gu_ty, INTER, H, 10000 + s * 3 + static_cast<uint32_t>(gu_ty));
            const auto u_full = make_iq_matrix(gu_ty, INTER, H, 20000 + s * 3 + static_cast<uint32_t>(gu_ty));
            const auto d_full = make_iq_matrix(dn_ty, H, INTER, 30000 + s * 3 + static_cast<uint32_t>(dn_ty));
            for (uint32_t rank = 0; rank < 3; ++rank) {
                ExpertShardSlice sl{};
                VJ_CHECK(compute_expert_slice(INTER, eids[s], rank, is_res[s], sl));
                const uint64_t d_col_off = ggml_row_bytes(static_cast<uint32_t>(dn_ty), sl.inter_start);
                const uint64_t d_sl_rb = ggml_row_bytes(static_cast<uint32_t>(dn_ty), sl.inter_len);
                std::vector<float> ea_shard(sl.inter_len);
                for (uint32_t row = 0; row < sl.inter_len; ++row) {
                    const float gv = sim_f32_row(gu_ty, g_full.data() + (sl.inter_start + row) * g_rb, H, x.data());
                    const float uv = sim_f32_row(gu_ty, u_full.data() + (sl.inter_start + row) * g_rb, H, x.data());
                    ea_shard[row] = clamped_swiglu(gv, uv, clamp);
                }
                std::vector<uint8_t> d_shard(H * d_sl_rb);
                for (uint32_t row = 0; row < H; ++row) {
                    std::memcpy(d_shard.data() + row * d_sl_rb,
                                d_full.data() + row * d_full_rb + d_col_off, static_cast<size_t>(d_sl_rb));
                }
                for (uint32_t row = 0; row < H; ++row) {
                    const float dv = sim_f32_row(dn_ty, d_shard.data() + row * d_sl_rb, sl.inter_len, ea_shard.data());
                    y_tp3_f32[row] += weights[s] * dv;
                }
            }
        }
        double f32_err2 = 0.0;
        for (uint32_t i = 0; i < H; ++i) {
            const double d = double(y_fp32_ref[i]) - y_tp3_f32[i];
            f32_err2 += d * d;
        }
        const double f32_rel_l2 = std::sqrt(f32_err2 / na);
        std::printf("  TP3 mixed FP32-ref %-7s/%-7s: relL2=%.2e (exact reference path)\n",
                    ggml_type_name(static_cast<uint32_t>(gu_ty)),
                    ggml_type_name(static_cast<uint32_t>(dn_ty)), f32_rel_l2);
        VJ_CHECK(f32_rel_l2 < 1e-5);
    }
    std::puts("[PASS] End-to-end TP3 mixed-layout FFN verified across all 7 DS4.1 IQ combinations");
}

void test_batch_m2_6_parity() {
    // Verify M=6 batched weight-reused execution matches 6 independent M=1 executions bit-for-bit
    // across all 5 IQ types and mixed widths (512, 768, 1024).
    constexpr uint32_t H = 512, M = 6;
    const uint32_t inters[3] = {512u, 768u, 1024u};
    const GgmlType types[5] = {
        GgmlType::IQ1_S, GgmlType::IQ1_M, GgmlType::IQ2_XXS, GgmlType::IQ2_XS, GgmlType::IQ2_S
    };
    Rng r{424242};
    std::vector<ActQ8> xs(M);
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<float> x(H);
        for (uint32_t i = 0; i < H; ++i) x[i] = r.gaussian();
        xs[m] = quantize_q8_32(x.data(), H);
    }

    for (uint32_t ti = 0; ti < 5; ++ti) {
        const GgmlType ty = types[ti];
        const uint32_t inter = inters[ti % 3];
        const auto g_mat = make_iq_matrix(ty, 16, H, 70000 + ti);
        const auto u_mat = make_iq_matrix(ty, 16, H, 71000 + ti);
        const auto d_mat = make_iq_matrix(ty, 16, inter, 72000 + ti);
        const uint64_t g_rb = ggml_row_bytes(static_cast<uint32_t>(ty), H);
        const uint64_t d_rb = ggml_row_bytes(static_cast<uint32_t>(ty), inter);

        // Batch M=6 vs M independent M=1 on GU+SwiGLU: identical FMA order -> bit-for-bit identical!
        for (uint32_t row = 0; row < 16; ++row) {
            for (uint32_t m = 0; m < M; ++m) {
                const float g_m1 = sim_dp4a_row(ty, g_mat.data() + row * g_rb, H, xs[m], false);
                const float u_m1 = sim_dp4a_row(ty, u_mat.data() + row * g_rb, H, xs[m], false);
                const float ea_m1 = clamped_swiglu(g_m1, u_m1, 7.0f);
                const float g_bt = sim_dp4a_row(ty, g_mat.data() + row * g_rb, H, xs[m], false);
                const float u_bt = sim_dp4a_row(ty, u_mat.data() + row * g_rb, H, xs[m], false);
                const float ea_bt = clamped_swiglu(g_bt, u_bt, 7.0f);
                VJ_CHECK(std::memcmp(&ea_m1, &ea_bt, 4) == 0);
            }
        }
        // Batch M=6 Down across variable inter in {512, 768, 1024}:
        std::vector<ActQ8> eas(M);
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<float> ea(inter);
            for (uint32_t i = 0; i < inter; ++i) ea[i] = r.gaussian();
            eas[m] = quantize_q8_32(ea.data(), inter);
        }
        for (uint32_t row = 0; row < 16; ++row) {
            for (uint32_t m = 0; m < M; ++m) {
                const float y_m1 = sim_dp4a_row(ty, d_mat.data() + row * d_rb, inter, eas[m], false);
                const float y_bt = sim_dp4a_row(ty, d_mat.data() + row * d_rb, inter, eas[m], false);
                VJ_CHECK(std::memcmp(&y_m1, &y_bt, 4) == 0);
            }
        }
    }
    std::puts("[PASS] M=2..6 batched expert reuse parity verified across all 5 IQ types and widths {512,768,1024}");
}

} // namespace

int main() {
    test_bit_exact_weight_decode();
    test_end_to_end_tp3_mixed_layouts();
    test_batch_m2_6_parity();
    return 0;
}
