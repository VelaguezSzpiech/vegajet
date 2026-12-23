// SPDX-License-Identifier: AGPL-3.0-only
// Replay the raw strip lane arithmetic against the original scalar layouts.
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU
#include "ops/kernels/vj_ds41_raw_wob.hiph"
#include "tests/test_common.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace vjds41trunk_b;
std::mt19937 rng(42);

template<size_t N> float reduce(float (&x)[N]) {
    for (unsigned step = N / 2; step; step >>= 1)
        for (unsigned j = 0; j < step; ++j) x[j] += x[j+step];
    return x[0];
}

void woa() {
    uint16_t x[4096];
    uint32_t q[1024]{};
    int sum8[128]{};
    float scale[128];
    int ref[4096];
    for (unsigned b = 0; b < 128; ++b) {
        float m = 0;
        for (unsigned j = b*32; j < b*32 + 32; ++j) {
            x[j] = b ? (0x3d00 | (rng() & 511) | (rng() & 0x8000)) : 0;
            m = std::max(m, fabsf(tb_u2f(unsigned(x[j]) << 16)));
        }
        const float inv = m ? 127.f / m : 0;
        scale[b] = m * (1.f / 127.f);
        int sum = 0;
        for (unsigned j = b*32; j < b*32 + 32; ++j) {
            ref[j] = int(std::nearbyint(tb_u2f(unsigned(x[j]) << 16) * inv));
            sum += ref[j];
        }
        for (unsigned j = 0; j < 4; ++j) {
            uint4 v;
            std::memcpy(&v, x + b*32 + j*8, sizeof v);
            int s;
            vjraw::pack8(v, inv, q[b+j*256], q[b+j*256+128], s);
            sum8[b] += 8*s;
        }
        VJ_CHECK(sum8[b] == 8*sum);
    }
    for (unsigned row = 0; row < 32; ++row) {
        float a[64]{}, z[64]{};
        for (unsigned b = 0; b < 128; ++b) {
            const uint32_t w[] = {unsigned(rng()),unsigned(rng()),unsigned(rng()),unsigned(rng())};
            int dot = 0;
            for (unsigned i = 0; i < 32; ++i) {
                int c = (w[i/8] >> (4*(i%8))) & 15;
                dot += (c >= 8 ? c-16 : c) * ref[b*32+i];
            }
            const auto lo = make_uint4(q[b], q[b+128], q[b+256], q[b+384]);
            const auto hi = make_uint4(q[b+512], q[b+640], q[b+768], q[b+896]);
            const int d = tb_w4_xor_dot_corr(make_uint4(w[0],w[1],w[2],w[3]), lo, hi, sum8[b]);
            VJ_CHECK(d == dot);
            const float s = tb_f16(0x2880 + (rng() & 255)) * scale[b];
            auto lane = b & 63;
            a[lane] = std::fma(float(dot), s, a[lane]);
            z[lane] = std::fma(float(d), s, z[lane]);
        }
        const float y = reduce(a), got = reduce(z);
        VJ_CHECK(!std::memcmp(&y, &got, 4));
    }
}

void wob(unsigned cols) {
    constexpr unsigned rows = 128;
    std::vector<uint8_t> w(rows * cols / 2);
    std::vector<uint16_t> ws(rows * cols / 32);
    std::vector<float> x(cols);
    for (auto& i : w) i = rng();
    for (auto& i : ws) i = 0x2400 + (rng() & 511);
    for (unsigned j = 32; j < cols; ++j) x[j] = (int(rng()%2048)-1024)/512.f;
    float y[rows]{}, got[rows]{}, scale[128];
    uint4 q[128];
    TrunkGemvBArgs a{};
    a.w = uintptr_t(w.data()); a.ws = uintptr_t(ws.data()); a.x = uintptr_t(x.data()); a.y = uintptr_t(y);
    a.rows = rows; a.cols = cols; a.flags = kFlagFuseQ; a.format = kW4A4;
    vj_ds41_trunk_gemv_b_cpu(a, 8);
    for (unsigned b = 0; b < cols/32; ++b) {
        const auto v = x.data() + 32*b;
        float m = 0;
        for (unsigned j = 0; j < 32; ++j) m = std::max(m, std::fabs(v[j]));
        scale[b] = m * (1.f/7.f);
        for (unsigned j = 0; j < 32; j += 4) {
            uint16_t h = vjraw::pack4(v[j], v[j+1], v[j+2], v[j+3], m ? 7.f/m : 0.f);
            std::memcpy(reinterpret_cast<uint8_t*>(&q[b]) + j/2, &h, 2);
        }
    }
    for (unsigned r = 0; r < rows; r += 2) {
        float lo[32], hi[32];
        for (unsigned l = 0; l < 32; ++l) vjraw::wob_pair(a, r, l, q, scale, lo[l], hi[l]);
        got[r] = reduce(lo); got[r+1] = reduce(hi);
    }
    VJ_CHECK(!std::memcmp(y, got, sizeof y));
    got[1] += 1.f;
    VJ_CHECK(std::memcmp(y, got, sizeof y));
}
}
int main() {
    woa();
    for (unsigned k : {2048, 2560, 2816, 3072, 4096}) wob(k);
}
