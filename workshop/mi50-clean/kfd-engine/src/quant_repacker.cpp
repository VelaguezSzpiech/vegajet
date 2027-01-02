#include "quant_repacker.hpp"
#include "ggml_iq_tables.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>

namespace vegajet {
namespace quant {

// ============================================================================
// Scalar Format Conversions & FWHT-64
// ============================================================================
float fp16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) bits = sign;
        else {
            exp = 127 - 14;
            while ((frac & 0x400u) == 0) { frac <<= 1; --exp; }
            frac &= 0x3FFu;
            bits = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

uint16_t f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    uint32_t r = mant + 0x00001000u;
    if (r & 0x00800000u) {
        r = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (r >> 13));
}

float bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

uint16_t f32_to_bf16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t lsb = (x >> 16) & 1u;
    x += 0x7FFFu + lsb;
    return static_cast<uint16_t>(x >> 16);
}

float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp  = (b >> 3) & 0xFu;
    uint32_t mant = b & 0x7u;
    if (exp == 0) {
        float v = std::ldexp(static_cast<float>(mant), -9);
        return sign ? -v : v;
    }
    if (exp == 15 && mant == 7) return 0.0f; // NaN -> 0
    float v = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
    return sign ? -v : v;
}

void fwht64_inplace(float* x) {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    constexpr float kInvSqrt64 = 0.125f;
    for (int i = 0; i < 64; ++i) x[i] *= kInvSqrt64;
}

// ============================================================================
// Built-in CPU Block/Row Unpackers (GGML / AWQ / GPTQ -> FP32)
// ============================================================================
namespace {

static void unpack_f32(const uint8_t* src, float* dst, uint32_t cols) {
    std::memcpy(dst, src, static_cast<size_t>(cols) * sizeof(float));
}

static void unpack_f16(const uint8_t* src, float* dst, uint32_t cols) {
    const auto* h = reinterpret_cast<const uint16_t*>(src);
    for (uint32_t i = 0; i < cols; ++i) dst[i] = fp16_to_f32(h[i]);
}

static void unpack_bf16(const uint8_t* src, float* dst, uint32_t cols) {
    const auto* b = reinterpret_cast<const uint16_t*>(src);
    for (uint32_t i = 0; i < cols; ++i) dst[i] = bf16_to_f32(b[i]);
}

static void unpack_fp8_e4m3(const uint8_t* src, float* dst, uint32_t cols) {
    for (uint32_t i = 0; i < cols; ++i) dst[i] = fp8_e4m3_to_f32(src[i]);
}

static void unpack_q8_0(const uint8_t* src, float* dst, uint32_t cols) {
    const auto* blks = reinterpret_cast<const mi50::quant::block_q8_0*>(src);
    const uint32_t nb = cols / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_f32(blks[b].d);
        for (int j = 0; j < 32; ++j) dst[b * 32u + j] = d * static_cast<float>(blks[b].qs[j]);
    }
}

static void unpack_q4_0(const uint8_t* src, float* dst, uint32_t cols) {
    const auto* blks = reinterpret_cast<const mi50::quant::block_q4_0*>(src);
    const uint32_t nb = cols / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_f32(blks[b].d);
        for (int j = 0; j < 16; ++j) {
            int q0 = static_cast<int>(blks[b].qs[j] & 0x0Fu) - 8;
            int q1 = static_cast<int>(blks[b].qs[j] >> 4) - 8;
            dst[b * 32u + j]      = d * static_cast<float>(q0);
            dst[b * 32u + j + 16] = d * static_cast<float>(q1);
        }
    }
}

#pragma pack(push, 1)
struct block_q4_1 { uint16_t d; uint16_t m; uint8_t qs[16]; };
struct block_q4_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct block_q5_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
#pragma pack(pop)

static void unpack_q4_1(const uint8_t* src, float* dst, uint32_t cols) {
    const auto* blks = reinterpret_cast<const block_q4_1*>(src);
    const uint32_t nb = cols / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_f32(blks[b].d);
        const float m = fp16_to_f32(blks[b].m);
        for (int j = 0; j < 16; ++j) {
            dst[b * 32u + j]      = d * static_cast<float>(blks[b].qs[j] & 0x0Fu) + m;
            dst[b * 32u + j + 16] = d * static_cast<float>(blks[b].qs[j] >> 4) + m;
        }
    }
}

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

static void unpack_q4_K(const uint8_t* src, float* dst, uint32_t cols) {
    const auto* blks = reinterpret_cast<const block_q4_K*>(src);
    const uint32_t nb = cols / 256u;
    for (uint32_t i = 0; i < nb; ++i) {
        const float d   = fp16_to_f32(blks[i].d);
        const float min = fp16_to_f32(blks[i].dmin);
        const uint8_t* q = blks[i].qs;
        float* y = dst + i * 256u;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, blks[i].scales, sc, m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, blks[i].scales, sc, m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) y[l]      = d1 * static_cast<float>(q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) y[l + 32] = d2 * static_cast<float>(q[l] >> 4)  - m2;
            y += 64; q += 32; is += 2;
        }
    }
}

static void unpack_q5_K(const uint8_t* src, float* dst, uint32_t cols) {
    const auto* blks = reinterpret_cast<const block_q5_K*>(src);
    const uint32_t nb = cols / 256u;
    for (uint32_t i = 0; i < nb; ++i) {
        const float d   = fp16_to_f32(blks[i].d);
        const float min = fp16_to_f32(blks[i].dmin);
        const uint8_t* ql = blks[i].qs;
        const uint8_t* qh = blks[i].qh;
        float* y = dst + i * 256u;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, blks[i].scales, sc, m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, blks[i].scales, sc, m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) y[l]      = d1 * static_cast<float>((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) y[l + 32] = d2 * static_cast<float>((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
            y += 64; ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

static void unpack_q6_K(const uint8_t* src, float* dst, uint32_t cols) {
    const auto* blks = reinterpret_cast<const mi50::quant::block_q6_K*>(src);
    const uint32_t nb = cols / 256u;
    for (uint32_t i = 0; i < nb; ++i) {
        const float d = fp16_to_f32(blks[i].d);
        const uint8_t* ql = blks[i].ql;
        const uint8_t* qh = blks[i].qh;
        const int8_t*  sc = blks[i].scales;
        float* y = dst + i * 256u;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = static_cast<int8_t>((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = static_cast<int8_t>((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

static void unpack_iq4_nl(const uint8_t* src, float* dst, uint32_t cols) {
    const auto* blks = reinterpret_cast<const mi50::quant::block_iq4_nl*>(src);
    const uint32_t nb = cols / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_f32(blks[b].d);
        for (int j = 0; j < 16; ++j) {
            dst[b * 32u + j]      = d * static_cast<float>(mi50::quant::kvalues_iq4nl[blks[b].qs[j] & 0x0Fu]);
            dst[b * 32u + j + 16] = d * static_cast<float>(mi50::quant::kvalues_iq4nl[blks[b].qs[j] >> 4]);
        }
    }
}

static void unpack_iq4_xs(const uint8_t* src, float* dst, uint32_t cols) {
    const auto* blks = reinterpret_cast<const mi50::quant::block_iq4_xs*>(src);
    const uint32_t nb = cols / 256u;
    for (uint32_t i = 0; i < nb; ++i) {
        const float d = fp16_to_f32(blks[i].d);
        const uint8_t* qs = blks[i].qs;
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((blks[i].scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) |
                     (((blks[i].scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            for (int j = 0; j < 16; ++j) {
                dst[i * 256u + ib * 32 + j]      = dl * static_cast<float>(mi50::quant::kvalues_iq4nl[qs[j] & 0x0Fu]);
                dst[i * 256u + ib * 32 + j + 16] = dl * static_cast<float>(mi50::quant::kvalues_iq4nl[qs[j] >> 4]);
            }
            qs += 16;
        }
    }
}

static void unpack_iq3_xxs(const uint8_t* src, float* dst, uint32_t cols) {
    const auto* blks = reinterpret_cast<const mi50::quant::block_iq3_xxs*>(src);
    const uint32_t nb = cols / 256u;
    for (uint32_t i = 0; i < nb; ++i) {
        const float d = fp16_to_f32(blks[i].d);
        const uint8_t* q3 = blks[i].qs;
        const uint8_t* signs_and_scales = blks[i].qs + 64;
        float* y = dst + i * 256u;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux32;
            std::memcpy(&aux32, signs_and_scales + 4 * ib32, sizeof(uint32_t));
            const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = mi50::quant::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                const uint32_t g1 = mi50::quant::iq3xxs_grid[q3[2 * l + 0]];
                const uint32_t g2 = mi50::quant::iq3xxs_grid[q3[2 * l + 1]];
                for (int j = 0; j < 4; ++j) {
                    float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                    float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                    y[8 * l + j + 0] = db * v1 * ((signs & (1u << (j + 0))) ? -1.0f : 1.0f);
                    y[8 * l + j + 4] = db * v2 * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
                }
            }
            q3 += 8;
            y  += 32;
        }
    }
}

static void unpack_iq2_s(const uint8_t* src, float* dst, uint32_t cols) {
    const auto* blks = reinterpret_cast<const mi50::quant::block_iq2_s*>(src);
    const uint32_t nb = cols / 256u;
    for (uint32_t i = 0; i < nb; ++i) {
        const float d = fp16_to_f32(blks[i].d);
        const uint8_t* qs = blks[i].qs;
        const uint8_t* qh = blks[i].qh;
        const uint8_t* signs = qs + 32;
        float* y = dst + i * 256u;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float db0 = d * (0.5f + static_cast<float>(blks[i].scales[ib32] & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(blks[i].scales[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const float dl = (l < 2) ? db0 : db1;
                uint32_t grid_idx = static_cast<uint32_t>(qs[l]) | (((static_cast<uint32_t>(qh[ib32]) >> (2 * l)) & 3u) << 8);
                uint64_t grid = mi50::quant::iq2s_grid[grid_idx];
                uint8_t sgn = signs[l];
                for (int j = 0; j < 8; ++j) {
                    float v = static_cast<float>((grid >> (8 * j)) & 0xFFu);
                    y[8 * l + j] = dl * v * ((sgn & (1u << j)) ? -1.0f : 1.0f);
                }
            }
            qs += 4; signs += 4; y += 32;
        }
    }
}

static void unpack_q2_0(const uint8_t* src, float* dst, uint32_t cols) {
    const auto* blks = reinterpret_cast<const mi50::quant::block_q2_0*>(src);
    const uint32_t nb = cols / 64u;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_f32(blks[b].d);
        for (uint32_t j = 0; j < 64u; ++j) {
            int q = static_cast<int>((blks[b].qs[j >> 2] >> ((j & 3u) * 2u)) & 3u) - 1;
            dst[b * 64u + j] = d * static_cast<float>(q);
        }
    }
}

// Generic symmetric/asymmetric 4-bit block (AWQ / GPTQ group-32 packed uint4 + FP16 scale + FP16 zero)
#pragma pack(push, 1)
struct block_int4_gz32 { uint16_t scale; uint16_t zero; uint8_t qs[16]; };
#pragma pack(pop)

static void unpack_awq_gptq_int4(const uint8_t* src, float* dst, uint32_t cols) {
    const auto* blks = reinterpret_cast<const block_int4_gz32*>(src);
    const uint32_t nb = cols / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const float sc = fp16_to_f32(blks[b].scale);
        const float zp = fp16_to_f32(blks[b].zero);
        for (int j = 0; j < 16; ++j) {
            dst[b * 32u + 2 * j + 0] = (static_cast<float>(blks[b].qs[j] & 0x0Fu) - zp) * sc;
            dst[b * 32u + 2 * j + 1] = (static_cast<float>(blks[b].qs[j] >> 4)    - zp) * sc;
        }
    }
}

} // namespace

// ============================================================================
// Pluggable Registry Implementation
// ============================================================================
QuantRepackerRegistry& QuantRepackerRegistry::instance() {
    static QuantRepackerRegistry reg;
    return reg;
}

QuantRepackerRegistry::QuantRepackerRegistry() {
    register_format(DiskQuantType::F32,       {1,   4,   &unpack_f32,          "F32"});
    register_format(DiskQuantType::F16,       {1,   2,   &unpack_f16,          "F16"});
    register_format(DiskQuantType::BF16,      {1,   2,   &unpack_bf16,         "BF16"});
    register_format(DiskQuantType::FP8_E4M3,  {1,   1,   &unpack_fp8_e4m3,     "FP8_E4M3"});
    register_format(DiskQuantType::Q8_0,      {32,  34,  &unpack_q8_0,         "Q8_0"});
    register_format(DiskQuantType::Q4_0,      {32,  18,  &unpack_q4_0,         "Q4_0"});
    register_format(DiskQuantType::Q4_1,      {32,  20,  &unpack_q4_1,         "Q4_1"});
    register_format(DiskQuantType::Q4_K,      {256, 144, &unpack_q4_K,         "Q4_K"});
    register_format(DiskQuantType::Q5_K,      {256, 176, &unpack_q5_K,         "Q5_K"});
    register_format(DiskQuantType::Q6_K,      {256, 210, &unpack_q6_K,         "Q6_K"});
    register_format(DiskQuantType::IQ4_NL,    {32,  18,  &unpack_iq4_nl,       "IQ4_NL"});
    register_format(DiskQuantType::IQ4_XS,    {256, 136, &unpack_iq4_xs,       "IQ4_XS"});
    register_format(DiskQuantType::IQ3_XXS,   {256, 98,  &unpack_iq3_xxs,      "IQ3_XXS"});
    register_format(DiskQuantType::IQ2_S,     {256, 82,  &unpack_iq2_s,        "IQ2_S"});
    register_format(DiskQuantType::Q2_0,      {64,  18,  &unpack_q2_0,         "Q2_0"});
    register_format(DiskQuantType::AWQ_INT4,  {32,  20,  &unpack_awq_gptq_int4,"AWQ_INT4"});
    register_format(DiskQuantType::GPTQ_INT4, {32,  20,  &unpack_awq_gptq_int4,"GPTQ_INT4"});
}

void QuantRepackerRegistry::register_format(DiskQuantType type, const FormatInfo& info) {
    formats_[static_cast<uint32_t>(type)] = info;
}

const QuantRepackerRegistry::FormatInfo* QuantRepackerRegistry::find(DiskQuantType type) const {
    auto it = formats_.find(static_cast<uint32_t>(type));
    return (it == formats_.end()) ? nullptr : &it->second;
}

size_t QuantRepackerRegistry::row_bytes(DiskQuantType type, uint32_t cols) const {
    const auto* fi = find(type);
    if (!fi || fi->block_elems == 0) return 0;
    return (static_cast<size_t>(cols) / fi->block_elems) * fi->block_bytes;
}

bool QuantRepackerRegistry::unpack_row_f32(DiskQuantType type, const uint8_t* src_row, float* dst_f32, uint32_t cols) const {
    const auto* fi = find(type);
    if (!fi || !fi->unpack_row) return false;
    fi->unpack_row(src_row, dst_f32, cols);
    return true;
}

// ============================================================================
// Canonical Native Packers (VJ_Q8_DP4A & VJ_Q4_DOT8)
// ============================================================================
PackedVjQ8 pack_f32_to_vj_q8(const float* src_f32, uint32_t rows, uint32_t cols) {
    assert(cols % 32u == 0u);
    PackedVjQ8 out;
    out.rows = rows;
    out.cols = cols;
    const uint32_t nb = cols / 32u;
    out.qs.resize(static_cast<size_t>(rows) * cols);
    out.ds.resize(static_cast<size_t>(rows) * nb);

    for (uint32_t r = 0; r < rows; ++r) {
        const float* x = src_f32 + static_cast<size_t>(r) * cols;
        int8_t*   rq   = out.qs.data() + static_cast<size_t>(r) * cols;
        uint16_t* rd   = out.ds.data() + static_cast<size_t>(r) * nb;
        for (uint32_t b = 0; b < nb; ++b) {
            const float* blk = x + b * 32u;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(blk[j]));
            const uint16_t dh = f32_to_fp16(amax / 127.0f);
            const float d     = fp16_to_f32(dh);
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            rd[b] = dh;
            for (int j = 0; j < 32; ++j) {
                int q = static_cast<int>(std::lrintf(blk[j] * inv_d));
                rq[b * 32u + j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
            }
        }
    }
    return out;
}

PackedVjQ4Dot8 pack_f32_to_vj_q4_dot8(const float* src_f32, uint32_t rows, uint32_t cols, bool apply_fwht64) {
    assert(cols % 32u == 0u);
    assert(!apply_fwht64 || (cols % 64u == 0u));
    PackedVjQ4Dot8 out;
    out.rows   = rows;
    out.cols   = cols;
    out.fwht64 = apply_fwht64;
    const uint32_t nb   = cols / 32u;
    const uint32_t nw   = cols / 8u; // 4 uint32_t (1 uint4 = 16 B) per 32-elem block!
    out.qs.resize(static_cast<size_t>(rows) * nw);
    out.ds.resize(static_cast<size_t>(rows) * nb);

    std::vector<float> tmp(cols);
    for (uint32_t r = 0; r < rows; ++r) {
        const float* x = src_f32 + static_cast<size_t>(r) * cols;
        if (apply_fwht64) {
            std::memcpy(tmp.data(), x, cols * sizeof(float));
            for (uint32_t c = 0; c < cols; c += 64u) fwht64_inplace(tmp.data() + c);
            x = tmp.data();
        }
        uint32_t* rq = out.qs.data() + static_cast<size_t>(r) * nw;
        uint16_t* rd = out.ds.data() + static_cast<size_t>(r) * nb;
        for (uint32_t b = 0; b < nb; ++b) {
            const float* blk = x + b * 32u;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(blk[j]));
            const uint16_t dh = f32_to_fp16(amax / 7.0f);
            const float d     = fp16_to_f32(dh);
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            rd[b] = dh;
            for (uint32_t w = 0; w < 4u; ++w) {
                uint32_t packed = 0u;
                for (uint32_t k = 0; k < 8u; ++k) {
                    int q = static_cast<int>(std::lrintf(blk[w * 8u + k] * inv_d));
                    q = std::max(-7, std::min(7, q));
                    packed |= (static_cast<uint32_t>(q) & 0xFu) << (k * 4u);
                }
                rq[b * 4u + w] = packed;
            }
        }
    }
    return out;
}

PackedVjQ8 repack_to_vj_q8(DiskQuantType src_type, const uint8_t* src_data, uint32_t rows, uint32_t cols) {
    assert(cols % 32u == 0u);
    auto& reg = QuantRepackerRegistry::instance();
    const size_t rb = reg.row_bytes(src_type, cols);
    assert(rb > 0);
    PackedVjQ8 out;
    out.rows = rows;
    out.cols = cols;
    const uint32_t nb = cols / 32u;
    out.qs.resize(static_cast<size_t>(rows) * cols);
    out.ds.resize(static_cast<size_t>(rows) * nb);

    #pragma omp parallel
    {
        std::vector<float> row_f32(cols);
        #pragma omp for schedule(static)
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t* srow = src_data + static_cast<size_t>(r) * rb;
            if (src_type == DiskQuantType::Q8_0) {
                // Fast lossless zero-requantize path for Q8_0 -> VJ_Q8_DP4A!
                const auto* blks = reinterpret_cast<const mi50::quant::block_q8_0*>(srow);
                int8_t*   rq = out.qs.data() + static_cast<size_t>(r) * cols;
                uint16_t* rd = out.ds.data() + static_cast<size_t>(r) * nb;
                for (uint32_t b = 0; b < nb; ++b) {
                    rd[b] = blks[b].d;
                    std::memcpy(rq + b * 32u, blks[b].qs, 32);
                }
            } else if (src_type == DiskQuantType::Q2_0) {
                // Fast 100% lossless zero-requantize path for Q2_0 -> VJ_Q8_DP4A ({-1,0,+1,+2} exact in INT8)!
                const auto* blks = reinterpret_cast<const mi50::quant::block_q2_0*>(srow);
                const uint32_t nb64 = cols / 64u;
                int8_t*   rq = out.qs.data() + static_cast<size_t>(r) * cols;
                uint16_t* rd = out.ds.data() + static_cast<size_t>(r) * nb;
                for (uint32_t b = 0; b < nb64; ++b) {
                    rd[b * 2u + 0u] = blks[b].d;
                    rd[b * 2u + 1u] = blks[b].d;
                    for (uint32_t j = 0; j < 64u; ++j) {
                        int q = static_cast<int>((blks[b].qs[j >> 2] >> ((j & 3u) * 2u)) & 3u) - 1;
                        rq[b * 64u + j] = static_cast<int8_t>(q);
                    }
                }
            } else {
                bool ok = reg.unpack_row_f32(src_type, srow, row_f32.data(), cols);
                assert(ok);
                int8_t*   rq = out.qs.data() + static_cast<size_t>(r) * cols;
                uint16_t* rd = out.ds.data() + static_cast<size_t>(r) * nb;
                for (uint32_t b = 0; b < nb; ++b) {
                    const float* blk = row_f32.data() + b * 32u;
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(blk[j]));
                    const uint16_t dh = f32_to_fp16(amax * (1.0f / 127.0f));
                    const float d     = fp16_to_f32(dh);
                    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    rd[b] = dh;
                    for (int j = 0; j < 32; ++j) {
                        int q = static_cast<int>(std::lrintf(blk[j] * inv_d));
                        rq[b * 32u + j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
                    }
                }
            }
        }
    }
    return out;
}

PackedVjQ4Dot8 repack_to_vj_q4_dot8(DiskQuantType src_type, const uint8_t* src_data, uint32_t rows, uint32_t cols,
                                    bool apply_fwht64) {
    assert(cols % 32u == 0u);
    assert(!apply_fwht64 || (cols % 64u == 0u));
    auto& reg = QuantRepackerRegistry::instance();
    const size_t rb = reg.row_bytes(src_type, cols);
    assert(rb > 0);
    PackedVjQ4Dot8 out;
    out.rows   = rows;
    out.cols   = cols;
    out.fwht64 = apply_fwht64;
    const uint32_t nb = cols / 32u;
    const uint32_t nw = cols / 8u;
    out.qs.resize(static_cast<size_t>(rows) * nw);
    out.ds.resize(static_cast<size_t>(rows) * nb);

    #pragma omp parallel
    {
        std::vector<float> row_f32(cols);
        #pragma omp for schedule(static)
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t* srow = src_data + static_cast<size_t>(r) * rb;
            uint32_t* rq = out.qs.data() + static_cast<size_t>(r) * nw;
            uint16_t* rd = out.ds.data() + static_cast<size_t>(r) * nb;
            if (src_type == DiskQuantType::Q2_0 && !apply_fwht64) {
                // Fast 100% lossless zero-requantize path for Q2_0 -> VJ_Q4_DOT8 ({-1,0,+1,+2} exact in signed INT4)!
                const auto* blks = reinterpret_cast<const mi50::quant::block_q2_0*>(srow);
                const uint32_t nb64 = cols / 64u;
                for (uint32_t b = 0; b < nb64; ++b) {
                    rd[b * 2u + 0u] = blks[b].d;
                    rd[b * 2u + 1u] = blks[b].d;
                    for (uint32_t w = 0; w < 8u; ++w) {
                        uint32_t packed = 0u;
                        for (uint32_t k = 0; k < 8u; ++k) {
                            uint32_t j = w * 8u + k;
                            int q = static_cast<int>((blks[b].qs[j >> 2] >> ((j & 3u) * 2u)) & 3u) - 1;
                            packed |= (static_cast<uint32_t>(q) & 0xFu) << (k * 4u);
                        }
                        rq[b * 8u + w] = packed;
                    }
                }
                continue;
            }
            bool ok = reg.unpack_row_f32(src_type, srow, row_f32.data(), cols);
            assert(ok);
            if (apply_fwht64) {
                for (uint32_t c = 0; c < cols; c += 64u) fwht64_inplace(row_f32.data() + c);
            }
            for (uint32_t b = 0; b < nb; ++b) {
                const float* blk = row_f32.data() + b * 32u;
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(blk[j]));
                const uint16_t dh = f32_to_fp16(amax * (1.0f / 7.0f));
                const float d     = fp16_to_f32(dh);
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                rd[b] = dh;
                for (uint32_t w = 0; w < 4u; ++w) {
                    uint32_t packed = 0u;
                    for (uint32_t k = 0; k < 8u; ++k) {
                        int q = static_cast<int>(std::lrintf(blk[w * 8u + k] * inv_d));
                        q = std::max(-7, std::min(7, q));
                        packed |= (static_cast<uint32_t>(q) & 0xFu) << (k * 4u);
                    }
                    rq[b * 4u + w] = packed;
                }
            }
        }
    }
    return out;
}

std::vector<uint8_t> swizzle_8row_vj_q4_320(const PackedVjQ4Dot8& p, uint32_t rows_per_expert, uint32_t experts) {
    assert(p.cols == 320u && (rows_per_expert % 8u) == 0u);
    assert(static_cast<uint64_t>(rows_per_expert) * experts == p.rows);
    const uint8_t* src_b = reinterpret_cast<const uint8_t*>(p.qs.data());
    const uint64_t n_grps = rows_per_expert / 8u;
    std::vector<uint8_t> out(static_cast<size_t>(p.qs.size()) * sizeof(uint32_t));
    #pragma omp parallel for schedule(static)
    for (uint64_t e = 0; e < experts; ++e) {
        for (uint64_t g = 0; g < n_grps; ++g) {
            uint64_t dst_grp = (e * n_grps + g) * 1280ULL;
            for (uint64_t r = 0; r < 8u; ++r) {
                uint64_t src_row = (e * rows_per_expert + g * 8u + r) * 160ULL;
                // Burst 0 (1024 B): blocks 0..7 (128 B/row -> 16 B/lane across 64 lanes = 1 uint4!)
                std::memcpy(out.data() + dst_grp + r * 128ULL, src_b + src_row, 128ULL);
                // Burst 1 (256 B): blocks 8..9 (32 B/row -> 4 B/lane across 64 lanes = 1 uint32!)
                std::memcpy(out.data() + dst_grp + 1024ULL + r * 32ULL, src_b + src_row + 128ULL, 32ULL);
            }
        }
    }
    return out;
}

std::vector<int8_t> swizzle_8row_vj_q8_320(const PackedVjQ8& p) {
    assert(p.cols == 320u && (p.rows % 8u) == 0u);
    const uint64_t n_grps = p.rows / 8u;
    std::vector<int8_t> out(p.qs.size());
    for (uint64_t g = 0; g < n_grps; ++g) {
        uint64_t dst_grp = g * 2560ULL;
        for (uint64_t r = 0; r < 8u; ++r) {
            uint64_t src_row = (g * 8u + r) * 320ULL;
            // Burst 0 (1024 B): blocks 0..3 (128 B/row -> 16 B/lane = 1 coalesced uint4!)
            std::memcpy(out.data() + dst_grp + r * 128ULL, p.qs.data() + src_row, 128ULL);
            // Burst 1 (1024 B): blocks 4..7 (128 B/row -> 16 B/lane = 1 coalesced uint4!)
            std::memcpy(out.data() + dst_grp + 1024ULL + r * 128ULL, p.qs.data() + src_row + 128ULL, 128ULL);
            // Burst 2 ( 512 B): blocks 8..9 ( 64 B/row ->  8 B/lane = 1 coalesced uint2!)
            std::memcpy(out.data() + dst_grp + 2048ULL + r * 64ULL, p.qs.data() + src_row + 256ULL, 64ULL);
        }
    }
    return out;
}

void dequantize_vj_q8(const PackedVjQ8& p, float* out_f32) {
    const uint32_t nb = p.cols / 32u;
    for (uint32_t r = 0; r < p.rows; ++r) {
        const int8_t*   rq = p.qs.data() + static_cast<size_t>(r) * p.cols;
        const uint16_t* rd = p.ds.data() + static_cast<size_t>(r) * nb;
        float* y = out_f32 + static_cast<size_t>(r) * p.cols;
        for (uint32_t b = 0; b < nb; ++b) {
            const float d = fp16_to_f32(rd[b]);
            for (int j = 0; j < 32; ++j) y[b * 32u + j] = d * static_cast<float>(rq[b * 32u + j]);
        }
    }
}

void dequantize_vj_q4_dot8(const PackedVjQ4Dot8& p, float* out_f32) {
    const uint32_t nb = p.cols / 32u;
    const uint32_t nw = p.cols / 8u;
    for (uint32_t r = 0; r < p.rows; ++r) {
        const uint32_t* rq = p.qs.data() + static_cast<size_t>(r) * nw;
        const uint16_t* rd = p.ds.data() + static_cast<size_t>(r) * nb;
        float* y = out_f32 + static_cast<size_t>(r) * p.cols;
        for (uint32_t b = 0; b < nb; ++b) {
            const float d = fp16_to_f32(rd[b]);
            for (uint32_t w = 0; w < 4u; ++w) {
                uint32_t word = rq[b * 4u + w];
                for (uint32_t k = 0; k < 8u; ++k) {
                    int32_t nib = static_cast<int32_t>((word >> (k * 4u)) & 0xFu);
                    if (nib >= 8) nib -= 16; // sign-extend 4-bit two's complement
                    y[b * 32u + w * 8u + k] = d * static_cast<float>(nib);
                }
            }
        }
        if (p.fwht64) {
            // H is symmetric orthogonal (H^-1 = H), so applying FWHT-64 again inverts rotation!
            for (uint32_t c = 0; c < p.cols; c += 64u) fwht64_inplace(y + c);
        }
    }
}

// ============================================================================
// VRAM-Aware Auto-Upgrader
// ============================================================================
uint64_t VramBudgetPlanner::estimate_bytes(NativeFormat fmt, DiskQuantType disk_type,
                                           uint64_t rows, uint64_t cols, uint64_t experts) {
    const uint64_t elems = rows * cols * experts;
    switch (fmt) {
        case NativeFormat::VJ_Q8_DP4A:
            return elems + (elems / 32ULL) * 2ULL; // 8.5 bpw
        case NativeFormat::VJ_Q4_DOT8:
            return (elems / 2ULL) + (elems / 32ULL) * 2ULL; // 4.25 bpw
        case NativeFormat::VJ_IQ_PACKED: {
            const auto& reg = QuantRepackerRegistry::instance();
            size_t rb = reg.row_bytes(disk_type, static_cast<uint32_t>(cols));
            if (rb == 0) return (elems / 2ULL);
            return static_cast<uint64_t>(rb) * rows * experts;
        }
    }
    return elems;
}

static bool is_high_precision_disk(DiskQuantType t) {
    return t == DiskQuantType::F32 || t == DiskQuantType::F16 || t == DiskQuantType::BF16 ||
           t == DiskQuantType::FP8_E4M3 || t == DiskQuantType::Q8_0 ||
           t == DiskQuantType::Q6_K || t == DiskQuantType::Q5_K;
}

static bool is_4bit_disk(DiskQuantType t) {
    return t == DiskQuantType::Q4_0 || t == DiskQuantType::Q4_1 || t == DiskQuantType::Q4_K ||
           t == DiskQuantType::IQ4_NL || t == DiskQuantType::IQ4_XS ||
           t == DiskQuantType::AWQ_INT4 || t == DiskQuantType::GPTQ_INT4;
}

std::vector<TensorPlanDecision> VramBudgetPlanner::plan(const std::vector<TensorPlanSpec>& specs,
                                                        uint64_t vram_budget_bytes,
                                                        uint64_t reserve_kv_scratch_bytes) {
    const uint64_t avail = (vram_budget_bytes > reserve_kv_scratch_bytes)
                         ? (vram_budget_bytes - reserve_kv_scratch_bytes) : 0ULL;

    // Pass 1: Baseline minimal-footprint native assignment
    std::vector<TensorPlanDecision> out(specs.size());
    uint64_t used = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        NativeFormat base_fmt = NativeFormat::VJ_IQ_PACKED;
        if (is_high_precision_disk(s.disk_type)) {
            base_fmt = (s.role == TensorRole::RoutedMoE) ? NativeFormat::VJ_Q4_DOT8 : NativeFormat::VJ_Q8_DP4A;
        } else if (is_4bit_disk(s.disk_type)) {
            base_fmt = NativeFormat::VJ_Q4_DOT8;
        } else {
            base_fmt = NativeFormat::VJ_IQ_PACKED;
        }
        uint64_t b = estimate_bytes(base_fmt, s.disk_type, s.rows, s.cols, s.experts);
        out[i] = TensorPlanDecision{s.name, base_fmt, (base_fmt == NativeFormat::VJ_Q4_DOT8 && (s.cols % 64u == 0u)), b};
        used += b;
    }

    // Pass 2: Opportunistically upgrade hot tensors in strict priority order while staying strictly <= avail
    auto try_upgrade = [&](TensorRole role_filter, NativeFormat target_fmt, bool fwht) {
        for (size_t i = 0; i < specs.size(); ++i) {
            const auto& s = specs[i];
            if (s.role != role_filter) continue;
            if (out[i].target_format == target_fmt) continue;
            // Never downgrade Q8 -> Q4
            if (out[i].target_format == NativeFormat::VJ_Q8_DP4A && target_fmt != NativeFormat::VJ_Q8_DP4A) continue;
            uint64_t new_b = estimate_bytes(target_fmt, s.disk_type, s.rows, s.cols, s.experts);
            uint64_t old_b = out[i].estimated_vram_bytes;
            if (new_b <= old_b || (used + (new_b - old_b) <= avail)) {
                used = used - old_b + new_b;
                out[i].target_format = target_fmt;
                out[i].use_fwht64 = fwht && (target_fmt == NativeFormat::VJ_Q4_DOT8) && (s.cols % 64u == 0u);
                out[i].estimated_vram_bytes = new_b;
            }
        }
    };

    // Priority: DenseProj/SharedExpert -> Q8_DP4A; MtpDraft/VocabHead -> Q4_DOT8/Q8_DP4A; RoutedMoE -> Q4_DOT8 only if fits!
    try_upgrade(TensorRole::DenseProj,    NativeFormat::VJ_Q8_DP4A, false);
    try_upgrade(TensorRole::SharedExpert, NativeFormat::VJ_Q8_DP4A, false);
    try_upgrade(TensorRole::VocabHead,    NativeFormat::VJ_Q8_DP4A, false);
    try_upgrade(TensorRole::MtpDraft,     NativeFormat::VJ_Q4_DOT8, true);
    try_upgrade(TensorRole::RoutedMoE,    NativeFormat::VJ_Q4_DOT8, true);

    return out;
}

// ============================================================================
// Priority 1: Hardware Roofline Calibration (sysfs + ~/.config/vegajet/hw_profile.json)
// ============================================================================
double HardwareRooflineProfile::min_i_star(double reuse_factor) const {
    if (gpus.empty()) return 4.25 / std::max(1.0, reuse_factor);
    double m = 1e9;
    for (const auto& g : gpus) m = std::min(m, g.i_star(reuse_factor));
    return m;
}

double HardwareRooflineProfile::agg_bw_gbs() const {
    double s = 0.0;
    for (const auto& g : gpus) s += g.bw_hbm_gbs;
    return (s > 0.0) ? s : 1450.0;
}

std::string HardwareRooflineProfile::default_cache_path() {
    const char* home = std::getenv("HOME");
    if (!home || !home[0]) return "/tmp/vegajet_hw_profile.json";
    return std::string(home) + "/.config/vegajet/hw_profile.json";
}

static double parse_active_dpm_mhz(const std::filesystem::path& p, double fallback_mhz) {
    std::ifstream f(p);
    if (!f.is_open()) return fallback_mhz;
    std::string line;
    double max_mhz = 0.0, active_mhz = 0.0;
    while (std::getline(f, line)) {
        auto pos = line.find(':');
        if (pos == std::string::npos) continue;
        double v = std::atof(line.c_str() + pos + 1);
        if (v > max_mhz) max_mhz = v;
        if (line.find('*') != std::string::npos) active_mhz = v;
    }
    if (active_mhz > 0.0) return active_mhz;
    return (max_mhz > 0.0) ? max_mhz : fallback_mhz;
}

HardwareRooflineProfile HardwareRooflineProfile::probe_from_sysfs() {
    namespace fs = std::filesystem;
    HardwareRooflineProfile prof;
    // Map PCI location_id -> n_cu from /sys/class/kfd/kfd/topology/nodes/*
    std::unordered_map<uint32_t, uint32_t> loc_to_cu;
    std::error_code ec;
    const fs::path kfd_nodes("/sys/class/kfd/kfd/topology/nodes");
    if (fs::exists(kfd_nodes, ec)) {
        for (const auto& ent : fs::directory_iterator(kfd_nodes, ec)) {
            std::ifstream pf(ent.path() / "properties");
            if (!pf.is_open()) continue;
            uint32_t simd = 0, loc = 0, gfx = 0;
            std::string k; uint64_t v = 0;
            while (pf >> k >> v) {
                if (k == "simd_count") simd = static_cast<uint32_t>(v);
                else if (k == "location_id") loc = static_cast<uint32_t>(v);
                else if (k == "gfx_target_version") gfx = static_cast<uint32_t>(v);
            }
            if (gfx == 90006u && simd > 0u) loc_to_cu[loc] = simd / 4u;
        }
    }
    const fs::path drm_dir("/sys/class/drm");
    if (fs::exists(drm_dir, ec)) {
        std::vector<std::string> bdfs;
        std::unordered_map<std::string, fs::path> bdf_dev;
        for (const auto& ent : fs::directory_iterator(drm_dir, ec)) {
            std::string name = ent.path().filename().string();
            if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos) continue;
            fs::path dev = ent.path() / "device";
            std::ifstream vf(dev / "vendor"), df(dev / "device");
            std::string ven, did;
            if (!(vf >> ven) || !(df >> did)) continue;
            if (ven != "0x1002") continue;
            if (did != "0x66a0" && did != "0x66a1" && did != "0x66a3") continue;
            std::string bdf = fs::canonical(dev, ec).filename().string();
            if (!bdf.empty() && !bdf_dev.count(bdf)) {
                bdfs.push_back(bdf);
                bdf_dev[bdf] = dev;
            }
        }
        std::sort(bdfs.begin(), bdfs.end());
        for (const auto& bdf : bdfs) {
            const fs::path& dev = bdf_dev[bdf];
            GpuRooflineInfo g;
            g.bdf = bdf;
            unsigned dom = 0, bus = 0, slot = 0, fn = 0;
            if (std::sscanf(bdf.c_str(), "%x:%x:%x.%x", &dom, &bus, &slot, &fn) == 4) {
                uint32_t loc = (bus << 8) | (slot << 3) | fn;
                if (loc_to_cu.count(loc)) g.n_cu = loc_to_cu[loc];
            }
            double sclk_mhz = parse_active_dpm_mhz(dev / "pp_dpm_sclk", 1750.0);
            double mclk_mhz = parse_active_dpm_mhz(dev / "pp_dpm_mclk", 1080.0);
            g.sclk_ghz = sclk_mhz / 1000.0;
            g.mclk_mhz = mclk_mhz;
            // Empirical Vega 20 4096-bit HBM2 sustained streaming efficiency (~67% of 2*mclk*512B/s)
            g.bw_hbm_gbs = mclk_mhz * 0.665;
            // Check hwmon power1_cap
            if (fs::exists(dev / "hwmon", ec)) {
                for (const auto& hm : fs::directory_iterator(dev / "hwmon", ec)) {
                    std::ifstream pf(hm.path() / "power1_cap");
                    uint64_t uw = 0;
                    if (pf >> uw && uw > 0) g.power_cap_w = static_cast<double>(uw) / 1e6;
                }
            }
            prof.gpus.push_back(g);
        }
    }
    if (prof.gpus.empty()) {
        // Fallback default for unit tests on non-MI50 hosts
        GpuRooflineInfo g;
        g.bdf = "<pci-00>";
        g.n_cu = 60; g.sclk_ghz = 1.75; g.mclk_mhz = 1080.0; g.bw_hbm_gbs = 720.0; g.power_cap_w = 200.0;
        prof.gpus.push_back(g);
    }
    return prof;
}

bool HardwareRooflineProfile::save_json(const std::string& path, const HardwareRooflineProfile& prof) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    std::ofstream ofs(path);
    if (!ofs.is_open()) return false;
    ofs << "{\n  \"gpus\": [\n";
    for (size_t i = 0; i < prof.gpus.size(); ++i) {
        const auto& g = prof.gpus[i];
        ofs << "    {\"bdf\": \"" << g.bdf
            << "\", \"n_cu\": " << g.n_cu
            << ", \"sclk_ghz\": " << g.sclk_ghz
            << ", \"mclk_mhz\": " << g.mclk_mhz
            << ", \"bw_hbm_gbs\": " << g.bw_hbm_gbs
            << ", \"power_cap_w\": " << g.power_cap_w
            << ", \"eta\": " << g.eta
            << ", \"i_star\": " << g.i_star()
            << "}" << (i + 1 < prof.gpus.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return ofs.good();
}

bool HardwareRooflineProfile::load_json(const std::string& path, HardwareRooflineProfile& out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    out.gpus.clear();
    std::string line;
    auto extract_num = [](const std::string& s, const char* key, double& val) -> bool {
        auto p = s.find(key);
        if (p == std::string::npos) return false;
        p = s.find(':', p);
        if (p == std::string::npos) return false;
        val = std::atof(s.c_str() + p + 1);
        return true;
    };
    while (std::getline(ifs, line)) {
        auto bp = line.find("\"bdf\"");
        if (bp == std::string::npos) continue;
        GpuRooflineInfo g;
        auto q1 = line.find('"', bp + 5);
        if (q1 != std::string::npos) {
            auto q2 = line.find('"', q1 + 1);
            if (q2 != std::string::npos) g.bdf = line.substr(q1 + 1, q2 - q1 - 1);
        }
        double tmp = 0.0;
        if (extract_num(line, "\"n_cu\"", tmp))        g.n_cu = static_cast<uint32_t>(tmp);
        if (extract_num(line, "\"sclk_ghz\"", tmp))    g.sclk_ghz = tmp;
        if (extract_num(line, "\"mclk_mhz\"", tmp))    g.mclk_mhz = tmp;
        if (extract_num(line, "\"bw_hbm_gbs\"", tmp))  g.bw_hbm_gbs = tmp;
        if (extract_num(line, "\"power_cap_w\"", tmp)) g.power_cap_w = tmp;
        if (extract_num(line, "\"eta\"", tmp))         g.eta = tmp;
        out.gpus.push_back(g);
    }
    return !out.gpus.empty();
}

HardwareRooflineProfile HardwareRooflineProfile::probe_or_load(const std::string& path) {
    HardwareRooflineProfile prof;
    if (load_json(path, prof)) return prof;
    prof = probe_from_sysfs();
    (void) save_json(path, prof);
    return prof;
}

// ============================================================================
// Priority 1: Roofline-Guided 0/1 VRAM Knapsack Up-Repacker
// ============================================================================
double VramBudgetPlanner::format_inst_per_byte(DiskQuantType disk_type) {
    switch (disk_type) {
        case DiskQuantType::F32:
        case DiskQuantType::F16:
        case DiskQuantType::BF16:      return 0.50;
        case DiskQuantType::FP8_E4M3:  return 1.10;
        case DiskQuantType::Q8_0:      return 0.78;
        case DiskQuantType::Q4_0:      return 2.60;
        case DiskQuantType::Q4_1:      return 2.85;
        case DiskQuantType::IQ4_NL:    return 2.80; // Bandwidth-bound at I* ~ 4.25 -> NEVER up-repack to VJ_Q8!
        case DiskQuantType::Q4_K:      return 3.10;
        case DiskQuantType::IQ4_XS:    return 3.20;
        case DiskQuantType::Q5_K:      return 4.60;
        case DiskQuantType::Q6_K:      return 5.90; // 210B misaligned superblock (ql+qh+16 scales+sum8)
        case DiskQuantType::Q3_K:      return 5.40;
        case DiskQuantType::IQ3_XS:    return 5.60;
        case DiskQuantType::IQ3_XXS:   return 5.80;
        case DiskQuantType::Q2_K:      return 6.20;
        case DiskQuantType::Q2_0:      return 14.50; // Measured Phase 2 silicon: 3.39x slower than VJ_Q4_DOT8 (no DP4A)
        case DiskQuantType::IQ2_XS:    return 7.10;
        case DiskQuantType::IQ2_S:     return 7.40;
        case DiskQuantType::AWQ_INT4:
        case DiskQuantType::GPTQ_INT4: return 2.90;
    }
    return 4.0;
}

double VramBudgetPlanner::native_inst_per_byte(NativeFormat fmt, DiskQuantType disk_type, bool w4a4) {
    switch (fmt) {
        case NativeFormat::VJ_Q8_DP4A:   return 0.78;
        case NativeFormat::VJ_Q4_DOT8:   return w4a4 ? 0.53 : 1.41;
        case NativeFormat::VJ_IQ_PACKED: return format_inst_per_byte(disk_type);
    }
    return 1.0;
}

double VramBudgetPlanner::estimate_read_ms(uint64_t bytes, double inst_per_byte,
                                           double bw_hbm_gbs, double i_star, double hit_rate) {
    if (bw_hbm_gbs <= 0.0 || i_star <= 0.0 || hit_rate <= 0.0) return 0.0;
    const double bw_ms = static_cast<double>(bytes) / (bw_hbm_gbs * 1e6); // bytes / (GB/s * 1e6 B/ms)
    const double valu_factor = std::max(1.0, inst_per_byte / i_star);
    return bw_ms * valu_factor * hit_rate;
}

std::vector<TensorPlanDecision> VramBudgetPlanner::plan_roofline_knapsack(
    const std::vector<TensorPlanSpec>& specs,
    uint64_t vram_budget_bytes,
    uint64_t reserve_kv_scratch_bytes,
    const HardwareRooflineProfile& hw,
    double batch_reuse_factor) {
    const uint64_t avail = (vram_budget_bytes > reserve_kv_scratch_bytes)
                         ? (vram_budget_bytes - reserve_kv_scratch_bytes) : 0ULL;
    const double i_star = hw.min_i_star(batch_reuse_factor);
    const double bw_gbs = hw.gpus.empty() ? 725.0 : hw.gpus[0].bw_hbm_gbs;

    // Pass 1: Minimal-footprint baseline per tensor
    std::vector<TensorPlanDecision> out(specs.size());
    uint64_t base_used = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        NativeFormat base_fmt = NativeFormat::VJ_IQ_PACKED;
        if (s.disk_type == DiskQuantType::Q8_0 || s.disk_type == DiskQuantType::F16 ||
            s.disk_type == DiskQuantType::BF16 || s.disk_type == DiskQuantType::F32 ||
            s.disk_type == DiskQuantType::FP8_E4M3) {
            base_fmt = NativeFormat::VJ_Q8_DP4A;
        } else if (s.disk_type == DiskQuantType::Q4_0) {
            base_fmt = NativeFormat::VJ_Q4_DOT8;
        }
        uint64_t b = estimate_bytes(base_fmt, s.disk_type, s.rows, s.cols, s.experts);
        out[i] = TensorPlanDecision{s.name, base_fmt, (base_fmt == NativeFormat::VJ_Q4_DOT8 && (s.cols % 64u == 0u)), b, 0.0, 0.0, false};
        base_used += b;
    }

    // Pass 2: Evaluate candidate upgrades per tensor; score by expected_ms_saved / extra_GiB_spent
    struct UpgradeCand {
        size_t       idx;
        NativeFormat target;
        bool         fwht;
        uint64_t     extra_bytes;
        double       ms_saved;
        double       roi_ms_per_gib;
    };
    std::vector<UpgradeCand> cands;
    cands.reserve(specs.size());

    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        if (out[i].target_format == NativeFormat::VJ_Q8_DP4A) continue;
        const double hr = (s.hit_rate > 0.0) ? s.hit_rate : ((s.role == TensorRole::RoutedMoE) ? (10.0 / 512.0) : 1.0);
        const uint64_t base_b = out[i].estimated_vram_bytes;
        const double base_ipb = native_inst_per_byte(out[i].target_format, s.disk_type, s.prefer_w4a4);
        const double base_ms  = estimate_read_ms(base_b, base_ipb, bw_gbs, i_star, hr);

        // Candidate formats: VJ_Q4_DOT8 and (for high-precision/non-MoE) VJ_Q8_DP4A
        std::array<NativeFormat, 2> tries = {NativeFormat::VJ_Q4_DOT8, NativeFormat::VJ_Q8_DP4A};
        UpgradeCand best{};
        bool found_pos = false;
        bool saw_neg   = false;
        for (NativeFormat tf : tries) {
            if (tf == out[i].target_format) continue;
            // Never downgrade Q6_K/Q5_K dense/vocab to 4-bit lossily; allow Q6_K->Q8_DP4A and sub-4/4-bit->Q4_DOT8 or Q8_DP4A
            if (is_high_precision_disk(s.disk_type) && tf == NativeFormat::VJ_Q4_DOT8 && s.role != TensorRole::RoutedMoE) continue;
            const uint64_t new_b = estimate_bytes(tf, s.disk_type, s.rows, s.cols, s.experts);
            const double new_ipb = native_inst_per_byte(tf, s.disk_type, s.prefer_w4a4);
            const double new_ms  = estimate_read_ms(new_b, new_ipb, bw_gbs, i_star, hr);
            const double saved   = base_ms - new_ms;
            const int64_t delta  = static_cast<int64_t>(new_b) - static_cast<int64_t>(base_b);
            if (saved <= 0.0) {
                saw_neg = true;
                continue; // EXPLICITLY REJECT negative-ROI upgrades (e.g. IQ4_NL vocab -> VJ_Q8_DP4A!)
            }
            const uint64_t extra_b = (delta > 0) ? static_cast<uint64_t>(delta) : 0ULL;
            const double extra_gib = std::max(1e-6, static_cast<double>(extra_b) / (1024.0 * 1024.0 * 1024.0));
            const double roi = saved / extra_gib;
            if (!found_pos || roi > best.roi_ms_per_gib) {
                best = UpgradeCand{i, tf, (tf == NativeFormat::VJ_Q4_DOT8 && s.disk_type != DiskQuantType::Q2_0 && (s.cols % 64u == 0u)),
                                   extra_b, saved, roi};
                found_pos = true;
            }
        }
        if (found_pos) {
            cands.push_back(best);
        } else if (saw_neg) {
            out[i].rejected_negative_roi = true;
        }
    }

    // Pass 3: Sort strictly by positive ROI density (ms_saved / extra_GiB_spent) descending and pack within watermark
    std::sort(cands.begin(), cands.end(), [](const UpgradeCand& a, const UpgradeCand& b) {
        if (std::fabs(a.roi_ms_per_gib - b.roi_ms_per_gib) > 1e-9) return a.roi_ms_per_gib > b.roi_ms_per_gib;
        return a.ms_saved > b.ms_saved;
    });

    uint64_t used = base_used;
    for (const auto& c : cands) {
        if (used + c.extra_bytes <= avail) {
            used += c.extra_bytes;
            out[c.idx].target_format         = c.target;
            out[c.idx].use_fwht64            = c.fwht;
            out[c.idx].estimated_vram_bytes += c.extra_bytes;
            out[c.idx].expected_ms_saved     = c.ms_saved;
            out[c.idx].roi_ms_per_gib        = c.roi_ms_per_gib;
        }
    }
    return out;
}

// ============================================================================
// Priority 1: Universal Vega 20 TCC L2 Anti-Camping Layout Policy
// (16 TCC channels x 256 B interleave = 4,096 B cycle)
// ============================================================================
TccRowLayout select_tcc_layout(uint32_t raw_row_bytes) {
    TccRowLayout lay{};
    lay.raw_row_bytes = raw_row_bytes;
    if (raw_row_bytes == 0u) return lay;

    const uint32_t raw_tiles = (raw_row_bytes + kVega20TccTileBytes - 1u) / kVega20TccTileBytes;
    const bool is_4k_mult = (raw_row_bytes >= 4096u) && ((raw_row_bytes & 4095u) == 0u);

    if (is_4k_mult) {
        // Wide power-of-two / 4 KiB-multiple rows (>= 16 256B tiles): 0-VRAM static XOR tile swizzle!
        lay.mode          = TccLayoutMode::XorTileSwizzle;
        lay.stride_bytes  = raw_row_bytes;
        lay.tiles_per_row = raw_tiles;
    } else if ((raw_row_bytes % kVega20TccTileBytes) == 0u && std::gcd(kVega20TccChannels, raw_tiles) == 1u) {
        // Already an odd multiple of 256 B -> natural 16/16 channel spread!
        lay.mode          = TccLayoutMode::NaturalOdd256;
        lay.stride_bytes  = raw_row_bytes;
        lay.tiles_per_row = raw_tiles;
    } else {
        // Narrower power-of-2 (e.g. 2048 B) or non-256B multiple -> pad to next odd multiple of 256 B!
        uint32_t padded_tiles = raw_tiles;
        if ((padded_tiles & 1u) == 0u) padded_tiles += 1u;
        lay.mode          = TccLayoutMode::PadOdd256;
        lay.stride_bytes  = padded_tiles * kVega20TccTileBytes;
        lay.tiles_per_row = padded_tiles;
    }
    return lay;
}

std::vector<uint8_t> pack_tcc_deswizzled(const uint8_t* src, uint32_t rows, const TccRowLayout& layout) {
    std::vector<uint8_t> out(static_cast<size_t>(rows) * layout.stride_bytes, 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint8_t* srow = src + static_cast<size_t>(r) * layout.raw_row_bytes;
        uint8_t*       drow = out.data() + static_cast<size_t>(r) * layout.stride_bytes;
        if (layout.mode == TccLayoutMode::XorTileSwizzle) {
            const uint32_t mask = r & 15u;
            for (uint32_t kt = 0; kt < layout.tiles_per_row; ++kt) {
                const uint32_t pt = kt ^ mask;
                std::memcpy(drow + static_cast<size_t>(pt) * kVega20TccTileBytes,
                            srow + static_cast<size_t>(kt) * kVega20TccTileBytes,
                            kVega20TccTileBytes);
            }
        } else {
            std::memcpy(drow, srow, layout.raw_row_bytes);
        }
    }
    return out;
}

std::vector<uint8_t> unpack_tcc_deswizzled(const uint8_t* dst_swz, uint32_t rows, const TccRowLayout& layout) {
    std::vector<uint8_t> out(static_cast<size_t>(rows) * layout.raw_row_bytes, 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint8_t* srow = dst_swz + static_cast<size_t>(r) * layout.stride_bytes;
        uint8_t*       drow = out.data() + static_cast<size_t>(r) * layout.raw_row_bytes;
        if (layout.mode == TccLayoutMode::XorTileSwizzle) {
            const uint32_t mask = r & 15u;
            for (uint32_t kt = 0; kt < layout.tiles_per_row; ++kt) {
                const uint32_t pt = kt ^ mask;
                std::memcpy(drow + static_cast<size_t>(kt) * kVega20TccTileBytes,
                            srow + static_cast<size_t>(pt) * kVega20TccTileBytes,
                            kVega20TccTileBytes);
            }
        } else {
            std::memcpy(drow, srow, layout.raw_row_bytes);
        }
    }
    return out;
}

uint32_t tcc_channel_spread_count(uint32_t rows, const TccRowLayout& layout, uint32_t logical_tile) {
    uint32_t seen_mask = 0u;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t phys_tile = (layout.mode == TccLayoutMode::XorTileSwizzle)
                                 ? (logical_tile ^ (r & 15u))
                                 : logical_tile;
        const uint64_t byte_addr = static_cast<uint64_t>(r) * layout.stride_bytes
                                 + static_cast<uint64_t>(phys_tile) * kVega20TccTileBytes;
        const uint32_t ch = static_cast<uint32_t>((byte_addr / kVega20TccTileBytes) & 15u);
        seen_mask |= (1u << ch);
    }
    return static_cast<uint32_t>(__builtin_popcount(seen_mask));
}

} // namespace quant
} // namespace vegajet
