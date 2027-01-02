// SPDX-License-Identifier: AGPL-3.0-only
// Exercise the actual HIP entry points through VegaJet's wave64 CPU simulator.
#define Q4_EMU
#include "ops/kernels/q4/vj_q4_kquant.hip"
#include "ops/kernels/q4/vj_q4_tg_index.hip"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
uint64_t addr(const void* p) { return reinterpret_cast<uint64_t>(p); }
constexpr uint32_t qrows = 512u, krows = 128u, cols = 2048u, outputs = qrows + krows;
constexpr float sentinel = 6337.125f;
uint32_t rng(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
int check(uint32_t seed, bool impulse) {
    std::vector<uint16_t> q(qrows * cols), k(krows * cols);
    std::vector<float> x(cols);
    for (auto* mat : {&q, &k}) for (auto& w : *mat) {
        // Unlike small integer fixtures, these values are not all exactly summable.
        uint32_t r = rng(seed);
        w = uint16_t(((r & 1u) << 15) | ((114u + ((r >> 8) % 20u)) << 7) | ((r >> 19) & 127u));
    }
    for (auto& e : x) { uint32_t r = rng(seed); e = float(int32_t(r & 0x7fffffffu) - 0x40000000) * 0x1p-30f; }
    if (impulse) { std::fill(x.begin(), x.end(), 0.f); x.back() = 1.f; }
    std::vector<float> ref(outputs+2, sentinel), got(ref);
    auto old = [&](const std::vector<uint16_t>& m, uint32_t n, float* dst) {
        GemvKKA a{addr(m.data()), 0, 0, addr(x.data()), 0, 0, addr(dst), n, cols, 1, cols, outputs, 0, 1, 0};
        emu::launch(n / 4u, 1, 1, 256, [&] { vj_q4_gemv_bf16(a); });
    };
    old(q, qrows, ref.data()+1); old(k, krows, ref.data()+1+qrows);
    IndexProjectKA a{addr(q.data()), addr(k.data()), addr(x.data()), addr(got.data()+1), 1, 0, 1, 0};
    emu::launch(161, 1, 1, 256, [&] { vj_q4_tg_index_m1(a); }); // one extra group must not store
    if (got.front() != sentinel || got.back() != sentinel || std::memcmp(ref.data(), got.data(), got.size()*sizeof(float))) {
        std::fputs("fused/split bitwise mismatch or canary overwrite\n", stderr); return 1;
    }
    for (uint32_t row=0; row<outputs; ++row) {
        auto w = row < qrows ? q.data()+row*cols : k.data()+(row-qrows)*cols;
        double oracle = 0, mag = 0;
        for (size_t j=0; j<cols; ++j) { double p = double(bf16_bits_to_f32(w[j]))*x[j]; oracle += p; mag += std::abs(p); }
        if (!std::isfinite(got[row+1]) || (impulse ? got[row+1] != oracle : std::abs(oracle-got[row+1]) > mag*4e-6)) {
            std::fprintf(stderr, "oracle mismatch at %u: %.9g vs %.12g\n", row, got[row+1], oracle); return 1;
        }
    }
    const IndexProjectKA ok = a;
    std::fill(got.begin(), got.end(), sentinel);
    for (uint32_t variant=0; variant<3; ++variant) {
        a=ok; if (variant==0) a.m=2; if (variant==1) a.first=1; if (variant==2) a.count=0;
        emu::launch(2, 1, 1, 256, [&] { vj_q4_tg_index_m1(a); });
    }
    if (!std::all_of(got.begin(), got.end(), [](float v) { return v == sentinel; })) return 1;
    return 0;
}
} // namespace
int main() {
    if (check(123u, false) || check(35191u, false) || check(3344u, true)) return 1;
    std::puts("PASS: 1920 outputs bitwise equal to the split HIP kernels and checked against independent FP64/or impulse; invalid/extra groups preserve canaries");
    return 0;
}
