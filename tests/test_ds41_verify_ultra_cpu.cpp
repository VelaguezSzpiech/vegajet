// SPDX-License-Identifier: AGPL-3.0-only
// Standalone CPU oracle: v5_quant + v5 M4 stage vs inline W4A4 packing in
// the 1024-thread wo_b tile. Compare codes, scale bits, FP32 outputs and argmax.
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#include "ops/kernels/vj_ds41_verify_dense_v5.hip"
#include "tests/test_common.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>

namespace {
namespace d = vjdensev3;
namespace s = vjsol;
constexpr unsigned F = d::kW4A4, R = 128;
template<class T> uint64_t va(std::vector<T>& x) { return reinterpret_cast<uintptr_t>(x.data()); }

template<unsigned M> void replay(unsigned cols) {
    const unsigned nb = cols / 32, stride = cols + 16;
    std::mt19937 rand(cols + M);
    std::vector<float> x(M * stride), scales(M * nb * 2, -1.f);
    std::vector<uint32_t> w(R * nb * 4), codes(M * nb * 4);
    std::vector<uint16_t> ws(R * nb);
    for (auto& i : w) i = rand();
    for (auto& i : ws) i = 0x2000 + rand() % 1024;
    for (auto& i : x) i = float(int(rand() % 8193) - 4096) / 1024.f;
    std::fill_n(x.data(), 32, -0.f);
    x[32] = 7.f; x[33] = 2.5f; x[34] = -3.5f;
    // Standalone v5: one 32-thread group covers two sets of four octets.
    for (unsigned m = 0; m < M; ++m)
        for (unsigned bx = 0; bx < cols / 256; ++bx)
            for (unsigned j = 0; j < 8; ++j) {
                const unsigned b = bx * 8 + j, block = m * nb + b;
                const float* p = x.data() + m * stride + b * 32;
                float mx = 0;
                for (unsigned i = 0; i < 32; ++i) mx = std::max(mx, std::abs(p[i]));
                scales[block * 2] = mx * (1.f / 7.f);
                for (unsigned i = 0; i < 32; ++i)
                    codes[block * 4 + i / 8] |= d::quant_code<F>(p[i], mx ? 7.f / mx : 0.f) << (4 * (i % 8));
            }
    s::DualArgs a{};
    a.x = va(codes); a.xs = va(scales); a.M = M; a.cols = cols;
    a.x_tok_bytes = cols / 2; a.xs_tok_bytes = cols / 4;
    float ref[1024][4]{}, got[1024][M]{};
    const auto W = d::tb_make_srd(va(w)), S = d::tb_make_srd(va(ws));
    for (unsigned base = 0; base < nb; base += 32) {
        s::Tile<4, F> old{};
        s::Tile<M, F> tile{};
        for (unsigned t = 0; t < 192; ++t) s::stage(old, a, t, base);
        for (unsigned t = 0; t < 1024; ++t) {
            const unsigned m = (t / 64) / 4, b = t / 8 % 32, sub = t % 8;
            if (m >= M) continue;
            uint4 v[8];
            std::memcpy(v, x.data() + m * stride + (base + b) * 32, sizeof v);
            float mx[8];
            for (unsigned i = 0; i < 8; ++i) mx[i] = d::max_abs4(v[i]);
            for (unsigned h : {4u, 2u, 1u})
                for (unsigned i = 0; i < h; ++i) mx[i] = std::fmax(mx[i], mx[i + h]);
            d::store_codes<M, F>(tile.bank[0], m, b, sub, d::pack_codes<F>(v[sub], mx[0]), 0, mx[0]);
        }
        VJ_CHECK(!std::memcmp(old.bank[0].lo, tile.bank[0].lo, sizeof tile.bank[0].lo));
        VJ_CHECK(!std::memcmp(old.bank[0].sc, tile.bank[0].sc, sizeof tile.bank[0].sc));
        for (unsigned t = 0; t < 1024; ++t) {
            const unsigned block = (t / 8) * nb + base + t % 8;
            s::product(old, W, S, block, t % 8, ref[t], nb - base);
            s::product(tile, W, S, block, t % 8, got[t], nb - base);
        }
    }
    for (unsigned m = 0; m < M; ++m) {
        std::array<float, R> expected{}, actual{};
        for (unsigned r = 0; r < R; ++r) {
            for (unsigned h : {4u, 2u, 1u})
                for (unsigned i = r * 8; i < r * 8 + h; ++i) {
                    ref[i][m] += ref[i + h][m]; got[i][m] += got[i + h][m];
                }
            expected[r] = ref[r * 8][m]; actual[r] = got[r * 8][m];
        }
        VJ_CHECK(!std::memcmp(expected.data(), actual.data(), sizeof expected));
        auto top = [](const auto& y) { return std::max_element(y.begin(), y.end()) - y.begin(); };
        VJ_CHECK(top(expected) == top(actual));
        actual[(top(expected) + 1) % R] = INFINITY;
        VJ_CHECK(top(expected) != top(actual));
    }
}
} // namespace
int main() {
    for (unsigned cols : {2048u, 3072u}) { replay<1>(cols); replay<2>(cols); replay<3>(cols); }
    std::puts("ultra W4A4 inline quant: M=1/2/3 K=2048/3072 codes, scale bits, FP32 rows, synthetic argmax exact; corruption rejected");
}
