// SPDX-License-Identifier: AGPL-3.0-only
// Random inputs shared by the GDP reference test, the CPU emulation test and the GPU parity tool.
#pragma once
#include <cstdint>
#include <cmath>
#include <cstring>
#include <random>
#include "core/m5n_gdp_reference.hpp"

namespace m5n_fixture {
using namespace vegajet::m5n;

struct Fixture {
    GdpWeights w;
    std::vector<float> proj, x;  // [tokens][nh*768], [tokens][dim]
    uint32_t proj_stride;
    Fixture(uint32_t nh, uint32_t dim, uint32_t tokens, uint32_t seed) : proj_stride(nh * kProjPerHead) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> n(0.0f, 1.0f);
        auto q8 = [&](std::vector<int8_t>& q, std::vector<uint16_t>& d, size_t rows, float scale) {
            q.resize(rows * dim);
            d.resize(rows * (dim / 32));
            for (auto& v : q) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
            // f16 scales near scale/127: fixed exponent, random mantissa
            const int e = std::ilogb(scale / 127.0f) + 15;
            for (auto& v : d) v = static_cast<uint16_t>((e << 10) | (rng() & 1023));
        };
        w.nh = nh;
        w.dim = dim;
        q8(w.w_decay, w.w_decay_d, nh, 0.03f);
        q8(w.w_beta, w.w_beta_d, size_t(nh) * 3, 0.04f);
        w.dt_bias.resize(nh);
        w.neg_exp_a.resize(nh);
        for (auto& v : w.dt_bias) v = n(rng);
        for (auto& v : w.neg_exp_a) v = -std::exp(n(rng) - 2.0f);
        w.conv_w.resize(size_t(nh) * kConvPerHead * kTaps);
        for (auto& v : w.conv_w) v = 0.4f * n(rng);
        w.o_norm.resize(size_t(nh) * kV);
        for (auto& v : w.o_norm) v = 1.0f + 0.2f * n(rng);
        proj.resize(size_t(tokens) * proj_stride);
        for (auto& v : proj) v = n(rng);
        x.resize(size_t(tokens) * dim);
        for (auto& v : x) v = n(rng);
    }
};
}  // namespace m5n_fixture
