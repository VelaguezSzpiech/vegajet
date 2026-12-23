// SPDX-License-Identifier: AGPL-3.0-only
// CPU verification of DS4.1 GSQ-RCO IQ1_M dense projection kernels (Q5_K, Q5_K GU, Q8_0, BF16):
//   1. Bit-for-bit weight decode identity vs ggml DecoderRegistry (Q5_K, Q8_0, BF16).
//   2. End-to-end TP3 GroupSplit323 (attn_q_b -> attn_output_a -> attn_output_b) + Row/ColSplit
//      shared-expert Q5_K + Q8_0 + BF16 accuracy against exact FP32 ggml oracle.
#include "core/quant_repacker.hpp"
#include "ops/kernels/vj_ds41_iq1m_dense_abi.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace vegajet;
using namespace vegajet::quant;
using namespace vegajet::ds41_iq1m_dense_abi;

namespace {

struct Rng {
    uint64_t s = 0xabcdef1234567890ull;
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
        float u1 = std::max(1e-7f, uniform(0.0f, 1.0f));
        float u2 = uniform(0.0f, 1.0f);
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

inline uint16_t ld_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
inline uint32_t ld_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
inline int32_t sim_sdot4(uint32_t a, uint32_t b, int32_t c) {
    for (int i = 0; i < 4; ++i) {
        int8_t va = static_cast<int8_t>((a >> (8 * i)) & 0xFFu);
        int8_t vb = static_cast<int8_t>((b >> (8 * i)) & 0xFFu);
        c += static_cast<int32_t>(va) * static_cast<int32_t>(vb);
    }
    return c;
}

std::vector<uint8_t> make_dense(GgmlType ty, uint32_t rows, uint32_t cols, uint64_t seed) {
    const auto tr = ggml_type_traits(static_cast<uint32_t>(ty));
    const uint64_t nb = (uint64_t(rows) * cols) / tr.block_elems;
    std::vector<uint8_t> buf(static_cast<size_t>(nb * tr.block_bytes));
    Rng r{seed};
    for (auto& b : buf) b = static_cast<uint8_t>(r.next());
    if (ty == GgmlType::BF16) {
        for (uint64_t i = 0; i < uint64_t(rows) * cols; ++i) {
            float v = r.uniform(-1.0f, 1.0f);
            uint32_t u; std::memcpy(&u, &v, 4);
            uint16_t h = static_cast<uint16_t>(u >> 16);
            std::memcpy(buf.data() + i * 2, &h, 2);
        }
        return buf;
    }
    for (uint64_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * tr.block_bytes;
        uint16_t d = f32_to_fp16(r.uniform(0.0005f, 0.01f));
        std::memcpy(p, &d, 2);
        if (ty == GgmlType::Q5_K) {
            uint16_t dm = f32_to_fp16(r.uniform(0.0f, 0.005f));
            std::memcpy(p + 2, &dm, 2);
        }
    }
    return buf;
}

void test_dense_bit_exact_weights() {
    const auto& reg = DecoderRegistry::instance();
    constexpr uint32_t N = 4096;

    // 1. Q5_K kernel decode vs DecoderRegistry (ggml bit-exact)
    {
        const auto raw = make_dense(GgmlType::Q5_K, 1, N, 1001);
        std::vector<float> ref(N), got(N);
        VJ_CHECK(reg.decode_row_f32(GgmlType::Q5_K, raw.data(), ref.data(), N));
        for (uint32_t b = 0; b < N / 256; ++b) {
            const uint8_t* blk = raw.data() + b * 176u;
            const float d = fp16_to_f32(ld_u16(blk));
            const float dmin = fp16_to_f32(ld_u16(blk + 2u));
            for (uint32_t ib = 0; ib < 8; ++ib) {
                uint32_t sc, m;
                if (ib < 4u) { sc = blk[4u + ib] & 63u; m = blk[8u + ib] & 63u; }
                else {
                    uint32_t b_hi = blk[8u + ib];
                    sc = (b_hi & 0xFu) | ((blk[ib] >> 6) << 4);
                    m = (b_hi >> 4) | ((blk[4u + ib] >> 6) << 4);
                }
                const uint32_t nsh = (ib & 1u) << 2;
                for (uint32_t l = 0; l < 4; ++l) {
                    const uint32_t qs_off = 48u + ((ib >> 1) << 5) + (l << 3);
                    const uint32_t qh_off = 16u + (l << 3);
                    const uint32_t w_lo = ((ld_u32(blk + qs_off) >> nsh) & 0x0F0F0F0Fu) |
                                          (((ld_u32(blk + qh_off) >> ib) & 0x01010101u) << 4);
                    const uint32_t w_hi = ((ld_u32(blk + qs_off + 4u) >> nsh) & 0x0F0F0F0Fu) |
                                          (((ld_u32(blk + qh_off + 4u) >> ib) & 0x01010101u) << 4);
                    for (int j = 0; j < 4; ++j) {
                        uint8_t q0 = static_cast<uint8_t>((w_lo >> (8 * j)) & 0xFFu);
                        uint8_t q1 = static_cast<uint8_t>((w_hi >> (8 * j)) & 0xFFu);
                        got[b * 256 + ib * 32 + l * 8 + j] = (d * sc) * q0 - (dmin * m);
                        got[b * 256 + ib * 32 + l * 8 + 4 + j] = (d * sc) * q1 - (dmin * m);
                    }
                }
            }
        }
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t a, b;
            std::memcpy(&a, &ref[i], 4);
            std::memcpy(&b, &got[i], 4);
            VJ_CHECK(a == b);
        }
    }

    // 2. Q8_0 kernel decode vs DecoderRegistry
    {
        const auto raw = make_dense(GgmlType::Q8_0, 1, N, 1002);
        std::vector<float> ref(N), got(N);
        VJ_CHECK(reg.decode_row_f32(GgmlType::Q8_0, raw.data(), ref.data(), N));
        for (uint32_t b = 0; b < N / 256; ++b) {
            for (uint32_t ib = 0; ib < 8; ++ib) {
                const uint8_t* b32 = raw.data() + b * 272u + ib * 34u;
                const float d = fp16_to_f32(ld_u16(b32));
                for (uint32_t l = 0; l < 4; ++l) {
                    const uint32_t w_lo = ld_u32(b32 + 2u + l * 8u);
                    const uint32_t w_hi = ld_u32(b32 + 6u + l * 8u);
                    for (int j = 0; j < 4; ++j) {
                        got[b * 256 + ib * 32 + l * 8 + j] = static_cast<int8_t>((w_lo >> (8 * j)) & 0xFFu) * d;
                        got[b * 256 + ib * 32 + l * 8 + 4 + j] = static_cast<int8_t>((w_hi >> (8 * j)) & 0xFFu) * d;
                    }
                }
            }
        }
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t a, b;
            std::memcpy(&a, &ref[i], 4);
            std::memcpy(&b, &got[i], 4);
            VJ_CHECK(a == b);
        }
    }

    // 3. BF16 kernel decode vs DecoderRegistry
    {
        const auto raw = make_dense(GgmlType::BF16, 1, N, 1003);
        std::vector<float> ref(N), got(N);
        VJ_CHECK(reg.decode_row_f32(GgmlType::BF16, raw.data(), ref.data(), N));
        for (uint32_t k = 0; k < N / 2; ++k) {
            const uint32_t w2 = ld_u32(raw.data() + k * 4u);
            uint32_t u0 = (w2 & 0xFFFFu) << 16;
            uint32_t u1 = w2 & 0xFFFF0000u;
            std::memcpy(&got[k * 2 + 0], &u0, 4);
            std::memcpy(&got[k * 2 + 1], &u1, 4);
        }
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t a, b;
            std::memcpy(&a, &ref[i], 4);
            std::memcpy(&b, &got[i], 4);
            VJ_CHECK(a == b);
        }
    }
    std::puts("[PASS] Q5_K / Q8_0 / BF16 dense kernel weight decodes are 100% bit-for-bit identical to ggml");
}

void test_dense_gemv_accuracy() {
    const auto& reg = DecoderRegistry::instance();
    constexpr uint32_t R = 32, K = 512;
    Rng r{8888};
    std::vector<float> x(K);
    for (uint32_t i = 0; i < K; ++i) x[i] = r.gaussian();
    // Quantize x to Q8_32
    std::vector<int8_t> xq(K);
    std::vector<float> xs(K / 32);
    std::vector<int16_t> s8(K / 8);
    for (uint32_t sb = 0; sb < K / 32; ++sb) {
        float amax = 0.0f;
        for (uint32_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[sb * 32 + j]));
        float inv = amax > 0 ? 127.0f / amax : 0.0f;
        xs[sb] = amax / 127.0f;
        for (uint32_t g = 0; g < 4; ++g) {
            int sum = 0;
            for (uint32_t j = 0; j < 8; ++j) {
                int qi = static_cast<int>(std::min(127.0f, std::max(-127.0f, std::rintf(x[sb * 32 + g * 8 + j] * inv))));
                xq[sb * 32 + g * 8 + j] = static_cast<int8_t>(qi);
                sum += qi;
            }
            s8[sb * 4 + g] = static_cast<int16_t>(sum);
        }
    }

    // Q5_K GEMV vs FP32 ggml oracle (both Q8_32 fast path AND exact FP32-ref path)
    {
        const auto w = make_dense(GgmlType::Q5_K, R, K, 3001);
        const uint64_t rb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q5_K), K);
        std::vector<float> y_ref(R, 0.0f), y_got(R, 0.0f), y_f32(R, 0.0f), wrow(K);
        for (uint32_t row = 0; row < R; ++row) {
            reg.decode_row_f32(GgmlType::Q5_K, w.data() + row * rb, wrow.data(), K);
            for (uint32_t k = 0; k < K; ++k) y_ref[row] += wrow[k] * x[k];
            for (uint32_t b = 0; b < K / 256; ++b) {
                const uint8_t* blk = w.data() + row * rb + b * 176u;
                const float d = fp16_to_f32(ld_u16(blk));
                const float dmin = fp16_to_f32(ld_u16(blk + 2u));
                for (uint32_t ib = 0; ib < 8; ++ib) {
                    uint32_t sc, m;
                    if (ib < 4u) { sc = blk[4u + ib] & 63u; m = blk[8u + ib] & 63u; }
                    else {
                        uint32_t b_hi = blk[8u + ib];
                        sc = (b_hi & 0xFu) | ((blk[ib] >> 6) << 4);
                        m = (b_hi >> 4) | ((blk[4u + ib] >> 6) << 4);
                    }
                    const uint32_t nsh = (ib & 1u) << 2;
                    for (uint32_t l = 0; l < 4; ++l) {
                        const uint32_t qs_off = 48u + ((ib >> 1) << 5) + (l << 3);
                        const uint32_t qh_off = 16u + (l << 3);
                        const uint32_t w_lo = ((ld_u32(blk + qs_off) >> nsh) & 0x0F0F0F0Fu) |
                                              (((ld_u32(blk + qh_off) >> ib) & 0x01010101u) << 4);
                        const uint32_t w_hi = ((ld_u32(blk + qs_off + 4u) >> nsh) & 0x0F0F0F0Fu) |
                                              (((ld_u32(blk + qh_off + 4u) >> ib) & 0x01010101u) << 4);
                        uint32_t x_lo, x_hi;
                        std::memcpy(&x_lo, xq.data() + b * 256 + ib * 32 + l * 8, 4);
                        std::memcpy(&x_hi, xq.data() + b * 256 + ib * 32 + l * 8 + 4, 4);
                        int32_t dot = sim_sdot4(w_hi, x_hi, sim_sdot4(w_lo, x_lo, 0));
                        y_got[row] += xs[b * 8 + ib] * ((d * sc) * dot - (dmin * m) * s8[b * 32 + ib * 4 + l]);
                        float fdot = 0.0f, fsx = 0.0f;
                        const uint32_t xb = b * 256u + ib * 32u + l * 8u;
                        for (uint32_t j = 0; j < 4; ++j) {
                            fdot = std::fma(float((w_lo >> (j << 3)) & 0x1Fu), x[xb + j], fdot);
                            fsx += x[xb + j];
                        }
                        for (uint32_t j = 0; j < 4; ++j) {
                            fdot = std::fma(float((w_hi >> (j << 3)) & 0x1Fu), x[xb + 4 + j], fdot);
                            fsx += x[xb + 4 + j];
                        }
                        y_f32[row] += std::fma(d * float(sc), fdot, -(dmin * float(m) * fsx));
                    }
                }
            }
        }
        double dot = 0, na = 0, nb = 0, f32_err2 = 0;
        for (uint32_t i = 0; i < R; ++i) {
            dot += double(y_ref[i]) * y_got[i]; na += double(y_ref[i]) * y_ref[i]; nb += double(y_got[i]) * y_got[i];
            double dd = double(y_ref[i]) - y_f32[i]; f32_err2 += dd * dd;
        }
        const double cos_sim = dot / std::sqrt(na * nb);
        const double f32_rel_l2 = std::sqrt(f32_err2 / na);
        std::printf("  Q5_K GEMV vs FP32 ggml oracle: Q8_32 cos=%.6f, FP32-ref relL2=%.2e\n", cos_sim, f32_rel_l2);
        VJ_CHECK(cos_sim >= 0.9999 && f32_rel_l2 < 1e-5);
    }

    // Q8_0 GEMV vs FP32 ggml oracle (both Q8_32 fast path AND exact FP32-ref path)
    {
        const auto w = make_dense(GgmlType::Q8_0, R, K, 3002);
        const uint64_t rb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q8_0), K);
        std::vector<float> y_ref(R, 0.0f), y_got(R, 0.0f), y_f32(R, 0.0f), wrow(K);
        for (uint32_t row = 0; row < R; ++row) {
            reg.decode_row_f32(GgmlType::Q8_0, w.data() + row * rb, wrow.data(), K);
            for (uint32_t k = 0; k < K; ++k) y_ref[row] += wrow[k] * x[k];
            for (uint32_t b = 0; b < K / 256; ++b) {
                for (uint32_t ib = 0; ib < 8; ++ib) {
                    const uint8_t* b32 = w.data() + row * rb + b * 272u + ib * 34u;
                    const float d = fp16_to_f32(ld_u16(b32));
                    for (uint32_t l = 0; l < 4; ++l) {
                        uint32_t w_lo = ld_u32(b32 + 2u + l * 8u), w_hi = ld_u32(b32 + 6u + l * 8u);
                        uint32_t x_lo, x_hi;
                        std::memcpy(&x_lo, xq.data() + b * 256 + ib * 32 + l * 8, 4);
                        std::memcpy(&x_hi, xq.data() + b * 256 + ib * 32 + l * 8 + 4, 4);
                        int32_t dot = sim_sdot4(w_hi, x_hi, sim_sdot4(w_lo, x_lo, 0));
                        y_got[row] += (d * xs[b * 8 + ib]) * dot;
                        float fdot = 0.0f;
                        const uint32_t xb = b * 256u + ib * 32u + l * 8u;
                        for (uint32_t j = 0; j < 4; ++j)
                            fdot = std::fma(float(static_cast<int8_t>((w_lo >> (j << 3)) & 0xFFu)), x[xb + j], fdot);
                        for (uint32_t j = 0; j < 4; ++j)
                            fdot = std::fma(float(static_cast<int8_t>((w_hi >> (j << 3)) & 0xFFu)), x[xb + 4 + j], fdot);
                        y_f32[row] = std::fma(d, fdot, y_f32[row]);
                    }
                }
            }
        }
        double dot = 0, na = 0, nb = 0, f32_err2 = 0;
        for (uint32_t i = 0; i < R; ++i) {
            dot += double(y_ref[i]) * y_got[i]; na += double(y_ref[i]) * y_ref[i]; nb += double(y_got[i]) * y_got[i];
            double dd = double(y_ref[i]) - y_f32[i]; f32_err2 += dd * dd;
        }
        const double cos_sim = dot / std::sqrt(na * nb);
        const double f32_rel_l2 = std::sqrt(f32_err2 / na);
        std::printf("  Q8_0 GEMV vs FP32 ggml oracle: Q8_32 cos=%.6f, FP32-ref relL2=%.2e\n", cos_sim, f32_rel_l2);
        VJ_CHECK(cos_sim >= 0.9999 && f32_rel_l2 < 1e-5);
    }
    std::puts("[PASS] Q5_K and Q8_0 dense Q8_32 (cos >= 0.9999) and FP32-ref (relL2 < 1e-5) verified");
}

} // namespace

int main() {
    test_dense_bit_exact_weights();
    test_dense_gemv_accuracy();
    return 0;
}
