// SPDX-License-Identifier: AGPL-3.0-only
// clang++ -I. -O2 -std=c++20 -ffp-contract=off tests/test_ds41_verify_dense_pair_cpu.cpp
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#include "ops/kernels/vj_ds41_verify_dense_pair.hip"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
namespace p = vjpair;
namespace d = vjdensev3;
using d::DualArgs;
using std::vector;
static std::mt19937 rng(906);
static unsigned cases, scores, tokens, controls;
static void check(bool ok) {
    if (!ok) std::abort();
}
template <class T> static uint64_t va(vector<T>& x) {
    return uintptr_t(x.data());
}

// Model the two WG barriers with a complete producer sweep before any reads.
template <unsigned M, unsigned F> static void replay(DualArgs a) {
    unsigned blocks = a.cols / 32;
    vector<unsigned> writes(a.rows_a + a.rows_b);
    for (unsigned wg = 0; wg < vjsol::stream_grid(a); ++wg) {
        float acc[192][M]{};
        for (unsigned base = 0; base < blocks; base += p::Tile<M>::span) {
            p::Tile<M> tile;
            for (unsigned t = 0; t < 192; ++t)
                p::stage<M, F>(tile, a, t, base);
            for (unsigned t = 0; t < 192; ++t) {
                auto [b, start] = p::route(wg * 3 + t / 64, a.rows_a, a.rows_b);
                auto w = p::tb_make_srd(b ? a.w_b : a.w_a), ws = p::tb_make_srd(b ? a.ws_b : a.ws_a);
                unsigned r = start + t / 8 % 8, n = b ? a.rows_b : a.rows_a;
                unsigned k = (r < n ? r : 0) * blocks + base + t % 8;
                auto first = p::fetch<F>(w, ws, k);
                p::stream<M, F>(tile, first, w, ws, k, t % 8, blocks - base, acc[t]);
            }
        }
        for (unsigned t = 0; t < 192; t += 8) {
            auto [b, start] = p::route(wg * 3 + t / 64, a.rows_a, a.rows_b);
            unsigned row = start + t / 8 % 8;
            if (row >= (b ? a.rows_b : a.rows_a)) continue;
            ++writes[(b ? a.rows_a : 0) + row];
            for (unsigned m = 0; m < a.M; ++m) {
                for (unsigned i = 4; i; i /= 2)
                    for (unsigned j = 0; j < i; ++j)
                        acc[t + j][m] += acc[t + j + i][m];
                p::tb_store_f32(b ? a.y_b : a.y_a, row + m * ((b ? a.y_b_tok_bytes : a.y_a_tok_bytes) / 4), acc[t][m]);
            }
        }
    }
    for (auto c : writes)
        check(c == 1);
}

template <unsigned F> static void test(unsigned M, unsigned nb, unsigned na, unsigned nr) {
    constexpr bool q8 = F == d::kQ8;
    unsigned K = nb * 32, rb = nb * (q8 ? 32 : 16), rows = na + nr, sa = na + 7, sb = nr + 5;
    vector<uint8_t> w(rows * rb);
    vector<uint16_t> ws(rows * nb);
    vector<int8_t> x(M * (K + 16));
    vector<float> xs(M * (nb + 3)), ref(12 * (sa + sb), -98765.f), got = ref;
    for (auto& i : w)
        i = rng();
    for (auto& i : ws)
        i = rng() % 5 ? 0x2000 + rng() % 8000 : 0;
    for (auto& i : x)
        i = rng();
    for (auto& i : xs)
        i = (rng() % 779) / 771.f;
    if (nb == 8) std::fill(x.begin(), x.end(), 0);
    DualArgs a{va(w),
               va(ws),
               nr ? va(w) + na * rb : 0,
               nr ? va(ws) + na * nb * 2 : 0,
               va(x),
               va(xs),
               va(got),
               nr ? va(got) + 12 * sa * 4 : 0,
               na,
               nr,
               K,
               F,
               0,
               M,
               K + 16,
               4 * (nb + 3),
               4 * sa,
               4 * sb};
    if (M <= 4)
        replay<4, F>(a);
    else if (M <= 6)
        replay<6, F>(a);
    else if (q8)
        for (unsigned y : {0, 1})
            replay<6, F>(p::panel(a, y));
    else
        replay<12, F>(a);
    // Independent scalar signed-byte/nibble decode, FP16 conversion and ordered octet reduction.
    for (unsigned m = 0; m < M; ++m) {
        auto index = [&](unsigned r) { return r < na ? m * sa + r : 12 * sa + m * sb + r - na; };
        unsigned best = 0, actual = 0;
        for (unsigned r = 0; r < rows; ++r) {
            float z[8]{};
            for (unsigned b = 0; b < nb; ++b) {
                int dot = 0;
                for (unsigned i = 0; i < 32; ++i) {
                    unsigned k = r * K + b * 32 + i;
                    int wi = q8 ? int(int8_t(w[k])) : int((w[k / 2] >> (4 * (i % 2))) & 15);
                    if (!q8 && wi >= 8) wi -= 16;
                    dot += wi * x[m * (K + 16) + b * 32 + i];
                }
                float scale = float(std::bit_cast<_Float16>(ws[r * nb + b])) * xs[m * (nb + 3) + b];
                z[b % 8] = std::fma(float(dot), scale, z[b % 8]);
            }
            for (unsigned i = 4; i; i /= 2)
                for (unsigned j = 0; j < i; ++j)
                    z[j] += z[j + i];
            ref[index(r)] = z[0];
            if (ref[index(r)] > ref[index(best)]) best = r;
            if (got[index(r)] > got[index(actual)]) actual = r;
            ++scores;
        }
        check(best == actual);
        ++tokens;
    }
    check(!memcmp(got.data(), ref.data(), got.size() * 4));
    ++cases;
    got[0] = std::bit_cast<float>(std::bit_cast<unsigned>(got[0]) ^ 1u);
    check(memcmp(got.data(), ref.data(), got.size() * 4));
    ++controls;
}
int main() {
    for (unsigned m = 2; m <= 12; ++m)
        for (unsigned nb = 8; nb <= 256; nb += 8) {
            unsigned na = nb == 160 ? 1280 : 1 + rng() % 49, nr = nb == 160 ? 512 : nb % 24 ? rng() % 50 : 0;
            test<d::kQ8>(m, nb, na, nr);
            test<d::kW4A8>(m, nb, na, nr);
        }
    printf("PASS: %u cases, %u scores, %u synthetic argmax IDs, %u corruptions detected\n", cases, scores, tokens,
           controls);
}
