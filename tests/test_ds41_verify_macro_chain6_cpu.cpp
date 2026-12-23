// SPDX-License-Identifier: AGPL-3.0-only
// Bit-exact CPU replay: vj_verify_macro_chain M<=6 fast path (vjmacro6, the
// exact device functions) versus the M12 path's per-lane K loop (per-step
// StageStorage<12, 8> tile + vjdensev3::consume<12, kW4A4>), both followed by
// the same xor-4/2/1 swizzle tree. Compares every reduced (token, row) value
// for m < M with memcmp; includes a negative control.
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#define VJ_DENSE_HELPERS_ONLY
#include "ops/kernels/vj_ds41_verify_dense_v3.hip"
#undef VJ_DENSE_HELPERS_ONLY
#include "ops/kernels/vj_ds41_verify_macro_chain6.hpp"
#include "tests/test_common.hpp"
#include <array>
#include <cstdio>
#include <utility>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace d = vjdensev3;
namespace tb = vjds41trunk_b;
std::mt19937 rng(0xc6a1);
template <class T> uint64_t va(std::vector<T>& x) { return reinterpret_cast<uintptr_t>(x.data()); }
uint32_t word() {
    switch (rng() % 10) {
    case 0: return 0x88888888u; // all -8 nibbles
    case 1: return 0x77777777u;
    case 2: return 0u;
    default: return uint32_t(rng());
    }
}
uint16_t f16() {
    switch (rng() % 12) {
    case 0: return 0;
    case 1: return 0x8000;
    case 2: return uint16_t(1 + rng() % 0x3ff);
    case 3: return uint16_t(0x7800 + rng() % 0x3ff);
    case 4: return uint16_t(0x8000 | (0x2000 + rng() % 0x3000));
    default: return uint16_t(0x1800 + rng() % 0x2000);
    }
}
float xscale() {
    switch (rng() % 10) {
    case 0: return 0.f;
    case 1: return 2e-38f;
    case 2: return 6e4f;
    default: return float(rng() % 70000 + 1) * 1e-6f;
    }
}
void tree(std::vector<float>& y) { // ds_swizzle xor 4, 2, 1 (simultaneous lane reads)
    for (unsigned x : {4u, 2u, 1u}) {
        std::vector<float> n(y);
        for (size_t t = 0; t < y.size(); ++t) n[t] = y[t] + y[t ^ x];
        y = n;
    }
}

unsigned run(unsigned M, unsigned rows, unsigned cols, bool negative) {
    const unsigned nb = cols / 32, x_stride = cols / 2 + 32, scale_stride = nb * 8 + 16;
    std::vector<uint32_t> w(size_t(rows) * cols / 8), x(size_t(12) * x_stride / 4);
    std::vector<uint16_t> ws(size_t(rows) * nb);
    std::vector<float> xs(size_t(12) * scale_stride / 4);
    for (auto& i : w) i = word();
    for (auto& i : ws) i = f16();
    for (auto& i : x) i = word();
    for (auto& i : xs) i = xscale();
    const auto W = tb::tb_make_srd(va(w)), WS = tb::tb_make_srd(va(ws)), X = tb::tb_make_srd(va(x)),
               XS = tb::tb_make_srd(va(xs));
    VJ_CHECK(vjmacro6::fast_ok(M, cols));
    std::vector<float> ref(size_t(M) * rows), got(ref);
    for (unsigned wg = 0; wg < rows / 32; ++wg) {
        // M12 path: per-step tile for 12 tokens, consume<12>.
        std::vector<std::array<float, 12>> acc12(256);
        for (auto& a : acc12) a.fill(0.f);
        for (unsigned base = 0; base < nb; base += 8) {
            d::StageStorage<12, 8> tile{};
            for (unsigned tid = 0; tid < 96; ++tid) {
                const unsigned m = tid / 8, lane = tid % 8, src = m < M ? m : 0;
                tile.lo[m][lane] = tb::tb_ld128_cached(X, src * x_stride + (base + lane) * 16);
                tile.sc[m][lane] = tb::tb_u2f(tb::tb_ld32_cached(XS, src * scale_stride + (base + lane) * 8));
            }
            for (unsigned tid = 0; tid < 256; ++tid) {
                const unsigned row = wg * 32 + tid / 8, lane = tid % 8, b = row * nb + base + lane;
                float a[12];
                std::memcpy(a, acc12[tid].data(), sizeof a);
                d::consume<12, d::kW4A4>(tb::tb_fetch<d::kW4A4>(W, WS, b * 16, b * 2, 0), tile, lane, a);
                std::memcpy(acc12[tid].data(), a, sizeof a);
            }
        }
        // Fast path: the exact vjmacro6 device functions per thread.
        static vjmacro6::Image image;
        image = {};
        for (unsigned tid = 0; tid < 256; ++tid)
            vjmacro6::stage(image, X, XS, x_stride, scale_stride, M, nb, tid / 64, tid % 64);
        std::vector<std::array<float, 6>> acc6(256);
        for (unsigned tid = 0; tid < 256; ++tid) {
            const unsigned row = wg * 32 + tid / 8, lane = tid % 8;
            float a[6]{};
            vjmacro6::cpu_fault = (negative && tid == 77) ? 1 : 0; // control: first two K blocks swapped
            vjmacro6::compute_rows(W, WS, image, row, nb, lane, a);
            vjmacro6::cpu_fault = 0;
            std::memcpy(acc6[tid].data(), a, sizeof a);
        }
        for (unsigned m = 0; m < M; ++m) {
            std::vector<float> y12(256), y6(256);
            for (unsigned t = 0; t < 256; ++t) { y12[t] = acc12[t][m]; y6[t] = acc6[t][m]; }
            tree(y12);
            tree(y6);
            for (unsigned r = 0; r < 32; ++r) {
                ref[size_t(m) * rows + wg * 32 + r] = y12[r * 8];
                got[size_t(m) * rows + wg * 32 + r] = y6[r * 8];
            }
        }
    }
    unsigned mism = 0;
    for (size_t i = 0; i < ref.size(); ++i) mism += std::memcmp(&ref[i], &got[i], 4) != 0;
    std::printf("macro_chain6 M=%u rows=%u cols=%u%s: %u/%zu mismatching outputs\n", M, rows, cols,
                negative ? " [negative control]" : "", mism, ref.size());
    return mism;
}
} // namespace

int main() {
    unsigned bad = 0;
    for (unsigned M : {6u, 5u, 4u, 3u, 2u, 1u}) bad += run(M, M == 6 ? 12288 : 2048, 1280, false);
    bad += run(6, 512, 1024, false);
    bad += run(6, 512, 256, false);
    const unsigned neg = run(6, 512, 1280, true);
    VJ_CHECK(neg > 0); // the comparison must see a one-lane order change
    VJ_CHECK(!vjmacro6::fast_ok(7, 1280) && !vjmacro6::fast_ok(6, 1536) && !vjmacro6::fast_ok(6, 1056));
    std::printf("macro_chain6 CPU parity: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
