// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity (no device, no gpuq) of the native-FP8 grouped wo_a kernel (olora_wo_a_fp8_kernel) against the bf16-image kernel
// (olora_wo_a_kernel): both are the SAME .hip, compiled for the host with VJ_CPU_EMU. The FP8 weight is random E4M3 codes with
// a UE8M0 32x32 grid; the bf16 image is its exact dequantisation (fp8bf16::dequant_rows). relL2 must be <= 1e-6 (it is 0: the
// decode is exact and the accumulation order is identical).
#include "tests/ds41_olora_emu_shim.h"
#define VJ_CPU_EMU 1
#include "ops/kernels/vj_mla_olora_sliding_delta.hip"

#include "core/fp8_block_bf16.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>

using namespace vegajet;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static bool run_case(uint32_t groups, uint32_t R, uint32_t dg, uint32_t m, uint32_t flags, uint32_t seed, double* rel_out, double* rel37_out) {
    std::mt19937 rng(seed);
    const uint64_t rows = uint64_t(groups) * R;
    const uint64_t sc_rows = (rows + 31) / 32, sc_cols = (dg + 31) / 32;
    std::vector<uint8_t> img(rows * dg + sc_rows * sc_cols);
    for (uint64_t i = 0; i < rows * dg; ++i) {
        uint8_t c = uint8_t(rng());
        if ((c & 0x7f) == 0x7f) c &= 0x7e;  // E4M3FN NaN is never stored
        img[i] = c;
    }
    for (uint64_t i = 0; i < sc_rows * sc_cols; ++i) img[rows * dg + i] = uint8_t(118 + rng() % 12);  // 2^-9 .. 2^2
    std::vector<uint16_t> bf(rows * dg);
    std::string why;
    if (!fp8bf16::dequant_rows(img.data(), img.data() + rows * dg, rows, dg, 32, 32, 0, rows, bf.data(), &why)) {
        std::printf("dequant_rows: %s\n", why.c_str());
        return false;
    }
    const uint32_t o_stride = groups * dg;
    std::vector<uint16_t> o(size_t(m) * o_stride);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : o) v = fp8bf16::f32_to_bf16_rne(nd(rng) * (1.0f + float(rng() % 8)));
    const uint32_t out_stride = groups * R;
    std::vector<float> a(size_t(m) * out_stride, -1.0f), b(size_t(m) * out_stride, -2.0f);
    const int r1 = vj_olora_wo_a_launch(o.data(), bf.data(), a.data(), m, groups, R, dg, o_stride, out_stride, flags, nullptr);
    const int r2 = vj_olora_wo_a_fp8_launch(o.data(), img.data(), b.data(), m, groups, R, dg, o_stride, out_stride, flags, nullptr);
    if (r1 || r2) { std::printf("launch rc %d %d\n", r1, r2); return false; }
    const auto rel_vs = [&](const std::vector<float>& lhs) {
        double num = 0, den = 0;
        const size_t n_out = size_t(m) * out_stride;  // bf16 output occupies only the first n_out * 2 bytes of the buffer
        for (size_t i = 0; i < n_out; ++i) {
            double x, y;
            if (flags & vjdelta::kFlagOutF32) { x = a[i]; y = lhs[i]; }
            else {
                x = fp8bf16::bf16_to_f32(reinterpret_cast<const uint16_t*>(a.data())[i]);
                y = fp8bf16::bf16_to_f32(reinterpret_cast<const uint16_t*>(lhs.data())[i]);
            }
            const double d = x - y; num += d * d; den += x * x;
        }
        return std::make_pair(den > 0 ? std::sqrt(num / den) : 1.0, den);
    };
    const auto p39 = rel_vs(b);
    *rel_out = p39.first;
    std::printf("groups %u R %u dg %u m %u flags %u: relL2(fp8 39V vs bf16 image) = %.3g (|out|^2 %.3g)\n", groups, R, dg, m, flags, p39.first, p39.second);
    *rel37_out = 0.0;
    if (m == 1) {
        std::vector<float> c(size_t(m) * out_stride, -3.0f);
        const int r3 = vj_olora_wo_a_fp8_37v_launch(o.data(), img.data(), c.data(), m, groups, R, dg, o_stride, out_stride, flags, nullptr);
        if (r3) { std::printf("37v launch rc %d\n", r3); return false; }
        const auto p37 = rel_vs(c);
        *rel37_out = p37.first;
        std::printf("groups %u R %u dg %u m %u flags %u: relL2(fp8 37V vs bf16 image) = %.3g (|out|^2 %.3g)\n", groups, R, dg, m, flags, p37.first, p37.second);
    }
    return p39.second > 0 && std::isfinite(p39.first);
}

int main() {
    const uint32_t F = vjdelta::kFlagQuantAct | vjdelta::kFlagOutF32;
    struct C { uint32_t g, R, dg, m, flags; } cases[] = {
        {2, 40, 1024, 1, F},  {2, 40, 1088, 1, F},  {3, 37, 2048, 2, F}, {2, 33, 1056, 3, F},
        {2, 20, 1024, 5, F},  {1, 64, 1536, 8, F},  {2, 40, 1088, 1, vjdelta::kFlagOutF32},
        {2, 40, 1088, 4, vjdelta::kFlagQuantAct},   // bf16 output
    };
    uint32_t seed = 1;
    double worst = 0, worst37 = 0;
    for (const C& c : cases) {
        double rel = 1, rel37 = 0;
        CHECK(run_case(c.g, c.R, c.dg, c.m, c.flags, seed++, &rel, &rel37));
        worst = std::max(worst, rel);
        worst37 = std::max(worst37, rel37);
        CHECK(rel <= 1e-6);
        CHECK(rel37 <= 1e-6);
    }
    std::printf("worst relL2 = %.3g (39V), %.3g (37V m=1)\n", worst, worst37);
    std::printf(fails ? "test_ds41_woa_fp8_parity FAIL\n" : "test_ds41_woa_fp8_parity PASS\n");
    return fails ? 1 : 0;
}
