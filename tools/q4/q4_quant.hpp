// SPDX-License-Identifier: AGPL-3.0-only
// Qwen4-35B-A3B quantization (Q8_G32 & symmetric Q4_G32 with +8 offset-binary nibble packing)
// and deterministic synthetic weight generator matching real shapes from bf16_tensors.json.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "ops/kernels/q4/q4_abi.hpp"

namespace vegajet::q4 {

inline uint16_t f32_to_f16(float f) {
    _Float16 h = static_cast<_Float16>(f);
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

inline float f16_to_f32(uint16_t bits) {
    _Float16 h;
    std::memcpy(&h, &bits, 2);
    return static_cast<float>(h);
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Quantized 2D matrix [rows, cols] in Q8_G32 or Q4_G32.
struct QMat {
    uint32_t rows = 0;
    uint32_t cols = 0;
    WFormat fmt = kWFmtQ8;
    std::vector<uint8_t> wq;   // [rows * cols] (Q8) or [rows * cols / 2] (Q4)
    std::vector<uint16_t> wd;  // [rows * (cols / 32)] fp16 scales

    size_t wq_bytes() const { return wq.size(); }
    size_t wd_bytes() const { return wd.size() * 2; }
    size_t total_bytes() const { return wq_bytes() + wd_bytes(); }
};

// Quantize a row-major float matrix [rows, cols] (cols % 32 == 0) to Q8_G32 or Q4_G32.
inline QMat quantize_matrix(const float* src, uint32_t rows, uint32_t cols, WFormat fmt) {
    QMat m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = fmt;
    const uint32_t ng = cols / 32u;
    m.wd.resize(size_t(rows) * ng);
    if (fmt == kWFmtQ8) {
        m.wq.resize(size_t(rows) * cols);
        for (uint32_t r = 0; r < rows; ++r) {
            const float* sr = src + size_t(r) * cols;
            int8_t* dr = reinterpret_cast<int8_t*>(m.wq.data()) + size_t(r) * cols;
            uint16_t* ds = m.wd.data() + size_t(r) * ng;
            for (uint32_t g = 0; g < ng; ++g) {
                float amax = 0.0f;
                for (uint32_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(sr[g * 32u + i]));
                const float scale = amax / 127.0f;
                const uint16_t s16 = f32_to_f16(scale);
                ds[g] = s16;
                const float s_eff = f16_to_f32(s16);
                const float inv = s_eff != 0.0f ? 1.0f / s_eff : 0.0f;
                for (uint32_t i = 0; i < 32u; ++i) {
                    int v = int(std::nearbyint(sr[g * 32u + i] * inv));
                    v = std::max(-127, std::min(127, v));
                    dr[g * 32u + i] = static_cast<int8_t>(v);
                }
            }
        }
    } else {
        // Symmetric Q4_G32 in [-8, +7], stored as u4 = q + 8 in [0, 15].
        // Within each 8-weight subblock (4 bytes): byte b = ((u[b+4] << 4) | u[b]) for b=0..3.
        m.wq.resize(size_t(rows) * (cols / 2u));
        for (uint32_t r = 0; r < rows; ++r) {
            const float* sr = src + size_t(r) * cols;
            uint8_t* dr = m.wq.data() + size_t(r) * (cols / 2u);
            uint16_t* ds = m.wd.data() + size_t(r) * ng;
            for (uint32_t g = 0; g < ng; ++g) {
                float amax = 0.0f;
                for (uint32_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(sr[g * 32u + i]));
                const float scale = amax / 7.0f;
                const uint16_t s16 = f32_to_f16(scale);
                ds[g] = s16;
                const float s_eff = f16_to_f32(s16);
                const float inv = s_eff != 0.0f ? 1.0f / s_eff : 0.0f;
                uint8_t u[32];
                for (uint32_t i = 0; i < 32u; ++i) {
                    int v = int(std::nearbyint(sr[g * 32u + i] * inv));
                    v = std::max(-8, std::min(7, v));
                    u[i] = static_cast<uint8_t>(v + 8);
                }
                uint8_t* dst = dr + g * 16u;
                for (uint32_t sb = 0; sb < 4u; ++sb) {
                    for (uint32_t b = 0; b < 4u; ++b) {
                        dst[sb * 4u + b] = static_cast<uint8_t>((u[sb * 8u + b + 4u] << 4) | u[sb * 8u + b]);
                    }
                }
            }
        }
    }
    return m;
}

// Quantize activation vector x[K] -> xq[K] int8, xd[K/32] float (fp16-rounded),
// xs[K/32] int32 packed as (int16)sum(0..15) | ((int32)(int16)sum(16..31) << 16).
inline void quantize_act(const float* x, uint32_t K, int8_t* xq, float* xd, int32_t* xs) {
    const uint32_t ng = K / 32u;
    for (uint32_t g = 0; g < ng; ++g) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(x[g * 32u + i]));
        const float dd = amax / 127.0f;
        const float id = dd != 0.0f ? 1.0f / dd : 0.0f;
        xd[g] = f16_to_f32(f32_to_f16(dd));
        int32_t s_lo = 0, s_hi = 0;
        for (uint32_t i = 0; i < 32u; ++i) {
            int v = int(std::roundf(x[g * 32u + i] * id));
            v = std::max(-127, std::min(127, v));
            xq[g * 32u + i] = static_cast<int8_t>(v);
            if (i < 16u) s_lo += v; else s_hi += v;
        }
        xs[g] = (s_lo & 0xFFFF) | (s_hi << 16);
    }
}

inline int32_t unpack_xs_sum32(int32_t p) { return int32_t(int16_t(p & 0xFFFF)) + (p >> 16); }

// Exact quantized dot product matching our gfx906 Q8_G32 and Q4_G32 kernel math.
inline float qmat_dot_row(const QMat& W, uint32_t r, const int8_t* xq, const float* xd, const int32_t* xs) {
    const uint32_t ng = W.cols / 32u;
    const uint16_t* ds = W.wd.data() + size_t(r) * ng;
    float acc = 0.0f;
    if (W.fmt == kWFmtQ8) {
        const int8_t* wr = reinterpret_cast<const int8_t*>(W.wq.data()) + size_t(r) * W.cols;
        for (uint32_t g = 0; g < ng; ++g) {
            int32_t s = 0;
            for (uint32_t i = 0; i < 32u; ++i) s += int32_t(wr[g * 32u + i]) * int32_t(xq[g * 32u + i]);
            acc += (f16_to_f32(ds[g]) * xd[g]) * float(s);
        }
    } else {
        const uint8_t* wr = W.wq.data() + size_t(r) * (W.cols / 2u);
        for (uint32_t g = 0; g < ng; ++g) {
            const uint8_t* p = wr + g * 16u;
            int32_t s = 0;
            for (uint32_t sb = 0; sb < 4u; ++sb) {
                for (uint32_t b = 0; b < 4u; ++b) {
                    const uint8_t byte = p[sb * 4u + b];
                    const int32_t w_lo = int32_t(byte & 0x0Fu);
                    const int32_t w_hi = int32_t(byte >> 4);
                    s += w_lo * int32_t(xq[g * 32u + sb * 8u + b]);
                    s += w_hi * int32_t(xq[g * 32u + sb * 8u + b + 4u]);
                }
            }
            s -= 8 * unpack_xs_sum32(xs[g]);
            acc += (f16_to_f32(ds[g]) * xd[g]) * float(s);
        }
    }
    return acc;
}

inline void qmat_mv(const QMat& W, const float* x, float* y) {
    std::vector<int8_t> xq(W.cols);
    std::vector<float> xd(W.cols / 32u);
    std::vector<int32_t> xs(W.cols / 32u);
    quantize_act(x, W.cols, xq.data(), xd.data(), xs.data());
    for (uint32_t r = 0; r < W.rows; ++r) y[r] = qmat_dot_row(W, r, xq.data(), xd.data(), xs.data());
}

// Fast deterministic PRNG (SplitMix64) for synthetic weights.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (float(next_u64() >> 40) * (1.0f / 16777216.0f));
    }
    float normal_approx(float std) {
        // Sum of 6 uniforms - 3 (variance = 0.5 -> scale by sqrt(2))
        float sum = 0.0f;
        for (int i = 0; i < 6; ++i) sum += uniform(0.0f, 1.0f);
        return (sum - 3.0f) * 1.41421356f * std;
    }
};

// Direct synthetic quantized matrix generator (avoids allocating multi-GB FP32 buffers for 40-layer synthetic models!).
inline QMat synth_qmat(uint32_t rows, uint32_t cols, WFormat fmt, uint64_t seed, float std = 0.02f) {
    QMat m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = fmt;
    const uint32_t ng = cols / 32u;
    m.wd.resize(size_t(rows) * ng);
    Rng rng(seed);
    if (fmt == kWFmtQ8) {
        m.wq.resize(size_t(rows) * cols);
        const uint16_t s16 = f32_to_f16(std * 2.5f / 127.0f);
        std::fill(m.wd.begin(), m.wd.end(), s16);
        // Fill 8 bytes at a time via fast PRNG, clamped to [-127, 127]
        uint64_t* dst64 = reinterpret_cast<uint64_t*>(m.wq.data());
        const size_t n64 = m.wq.size() / 8;
        for (size_t i = 0; i < n64; ++i) {
            uint64_t v = rng.next_u64();
            // Avoid -128 (0x80) so it's strictly symmetric [-127, 127]
            uint8_t b[8];
            std::memcpy(b, &v, 8);
            for (int j = 0; j < 8; ++j) if (b[j] == 0x80u) b[j] = 0x81u;
            std::memcpy(&dst64[i], b, 8);
        }
    } else {
        m.wq.resize(size_t(rows) * (cols / 2u));
        const uint16_t s16 = f32_to_f16(std * 2.5f / 7.0f);
        std::fill(m.wd.begin(), m.wd.end(), s16);
        uint64_t* dst64 = reinterpret_cast<uint64_t*>(m.wq.data());
        const size_t n64 = m.wq.size() / 8;
        for (size_t i = 0; i < n64; ++i) dst64[i] = rng.next_u64();
    }
    return m;
}

inline std::vector<float> synth_f32(size_t n, uint64_t seed, float lo, float hi) {
    std::vector<float> v(n);
    Rng rng(seed);
    for (size_t i = 0; i < n; ++i) v[i] = rng.uniform(lo, hi);
    return v;
}

inline std::vector<uint16_t> synth_bf16(size_t n, uint64_t seed, float std = 0.02f) {
    std::vector<uint16_t> v(n);
    Rng rng(seed);
    for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(rng.normal_approx(std));
    return v;
}

}  // namespace vegajet::q4
