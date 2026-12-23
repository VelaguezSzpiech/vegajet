// SPDX-License-Identifier: AGPL-3.0-only
// Genesis PW-OM1 3-bit dense rows (VJ_G3_S32): VEGAJET_GENESIS_GATE_3BIT / VEGAJET_GENESIS_3BIT_ALL.
//
// Per 32 weights: q in [-4, 3] (the PW-OM1 "u3" grid) times a signed FP16 scale d. Two planes, row-major:
//   codes plane  rows * (cols/32) * 12 B: block j (= row * cols/32 + block) at j * 12, three uint32 words a, b, c
//                holding c_i = q_i + 4 in [0, 7]. Group g = elements 4g..4g+3 (one int8 activation word),
//                byte k of a word = element 4g+k:
//                  g0..2: bits 0..2 of every byte of word g;  g3..5: bits 3..5 of every byte of word g-3;
//                  g6: bits 6..7 of a (c bits 0..1) + bit 6 of c (c bit 2);
//                  g7: bits 6..7 of b (c bits 0..1) + bit 7 of c (c bit 2).
//   scale plane  rows * (cols/32) * 2 B at rows * (cols/32) * 12: FP16 d of block j at j * 2.
// The decode is vj_hy4_mla_straight mat<3> (GemvQ4A8 + Q3Weights): every group is one or two masks and one
// v_dot4_i32_i8 against the int8 activation, the offset -4 * sum(x) of the block is staged once per WG.
//
// Encoder: the PW-OM1 grid search (opus-math quant_lib._grid_q): d = |amax| / 4 * f * sign, f in 12 steps over
// [0.75, 1.25], both signs (the -4 level may sit on either side), d rounded to FP16 BEFORE the codes are chosen,
// least squares over the block weighted by a per-column importance imp[c] (PW-OM1: E[x^2] of the calibration
// activations). The engine has no activations: it passes the input RMSNorm's gamma^2, which on real Hy4 attn_gate
// rows recovers almost all of the calibrated gain (test/g3_accuracy.log), or nullptr (rows already gamma-folded,
// or no norm in front: attn_output).
#pragma once
#include "core/quant_repacker.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace vegajet::g3 {

constexpr uint64_t kCodeBytes = 12;   // per 32 weights
constexpr uint64_t kScaleBytes = 2;   // FP16 d per 32 weights
constexpr int kScaleSteps = 12;
inline uint64_t code_plane_bytes(uint64_t rows, uint64_t cols) { return rows * (cols / 32) * kCodeBytes; }
inline uint64_t image_bytes(uint64_t rows, uint64_t cols) { return rows * (cols / 32) * (kCodeBytes + kScaleBytes); }

// q[32] in [-4, 3] -> the three code words.
inline void pack_block(const int8_t* q, uint32_t w[3]) {
    w[0] = w[1] = w[2] = 0;
    for (int k = 0; k < 4; ++k) {
        for (int g = 0; g < 3; ++g) {
            w[g] |= uint32_t(q[4 * g + k] + 4) << (8 * k);
            w[g] |= uint32_t(q[4 * (g + 3) + k] + 4) << (8 * k + 3);
        }
        const uint32_t c6 = uint32_t(q[24 + k] + 4), c7 = uint32_t(q[28 + k] + 4);
        w[0] |= (c6 & 3u) << (8 * k + 6);
        w[1] |= (c7 & 3u) << (8 * k + 6);
        w[2] |= ((c6 >> 2) & 1u) << (8 * k + 6);
        w[2] |= ((c7 >> 2) & 1u) << (8 * k + 7);
    }
}
// The three code words -> q[32] (the inverse of pack_block; the CPU reference of the kernel's masks).
inline void unpack_block(const uint32_t w[3], int8_t* q) {
    for (int k = 0; k < 4; ++k) {
        for (int g = 0; g < 3; ++g) {
            q[4 * g + k] = int8_t(int((w[g] >> (8 * k)) & 7u) - 4);
            q[4 * (g + 3) + k] = int8_t(int((w[g] >> (8 * k + 3)) & 7u) - 4);
        }
        q[24 + k] = int8_t(int(((w[0] >> (8 * k + 6)) & 3u) | (((w[2] >> (8 * k + 6)) & 1u) << 2)) - 4);
        q[28 + k] = int8_t(int(((w[1] >> (8 * k + 6)) & 3u) | (((w[2] >> (8 * k + 7)) & 1u) << 2)) - 4);
    }
}

// One block: best (FP16 d, q) of the grid search. imp (per element, optional) weights the squared error.
inline uint16_t quantize_block(const float* x, int8_t* q, const float* imp = nullptr, int steps = kScaleSteps) {
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
    std::memset(q, 0, 32);
    if (!(amax > 0.f) || !std::isfinite(amax)) return 0;
    double best = std::numeric_limits<double>::infinity();
    uint16_t best_h = 0;
    int8_t t[32];
    for (int s = 0; s < steps; ++s) {
        const float f = steps > 1 ? 0.75f + 0.5f * float(s) / float(steps - 1) : 1.f;
        for (float sgn : {1.f, -1.f}) {
            const uint16_t h = quant::f32_to_fp16(amax / 4.f * f * sgn);
            const float d = quant::fp16_to_f32(h);
            if (d == 0.f || !std::isfinite(d)) continue;
            double err = 0;
            for (int i = 0; i < 32; ++i) {
                const float v = std::nearbyint(x[i] / d);
                const int c = int(std::fmin(3.f, std::fmax(-4.f, v)));
                t[i] = int8_t(c);
                const double e = double(c) * d - x[i];
                err += (imp ? imp[i] : 1.0) * e * e;
            }
            if (err < best) {
                best = err;
                best_h = h;
                std::memcpy(q, t, 32);
            }
        }
    }
    return best_h;
}

// FP32 rows [rows][cols] -> the two-plane image (codes, then scales). imp: nullptr or cols finite weights >= 0.
// Returns the code plane size (= the scale plane offset). Throws on a geometry the format cannot hold or a
// non-finite input.
inline uint64_t encode(const float* f, uint64_t rows, uint64_t cols, std::vector<uint8_t>& out,
                       const float* imp = nullptr) {
    if (!f || !rows || !cols || cols % 32 || rows > UINT32_MAX || cols > UINT32_MAX)
        throw std::invalid_argument("VJ_G3_S32: columns must be a non-zero multiple of 32");
    const uint64_t nb = cols / 32, blocks = rows * nb, qbytes = code_plane_bytes(rows, cols);
    out.assign(image_bytes(rows, cols), 0);
    uint8_t* codes = out.data();
    uint8_t* scales = out.data() + qbytes;
    bool finite = true;
#pragma omp parallel for schedule(static) reduction(&& : finite)
    for (int64_t j = 0; j < int64_t(blocks); ++j) {
        const float* x = f + uint64_t(j) * 32;
        bool ok = true;
        for (int i = 0; i < 32; ++i) ok = ok && std::isfinite(x[i]);
        finite = finite && ok;
        int8_t q[32];
        const uint16_t h = ok ? quantize_block(x, q, imp ? imp + (uint64_t(j) % nb) * 32 : nullptr) : uint16_t(0);
        if (!ok) std::memset(q, 0, 32);
        uint32_t w[3];
        pack_block(q, w);
        std::memcpy(codes + uint64_t(j) * kCodeBytes, w, kCodeBytes);
        std::memcpy(scales + uint64_t(j) * kScaleBytes, &h, kScaleBytes);
    }
    if (!finite) throw std::invalid_argument("VJ_G3_S32: non-finite weight");
    return qbytes;
}

}  // namespace vegajet::g3
