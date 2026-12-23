// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity (no device, no gpuq) of VJ_DS41_WOA_W4=1: the native FP8+E8M0 wo_a image is transcoded exactly to
// FP32 and packed into the production two-plane VJ_Q4_DOT8 image (quant::pack_f32_to_vj_q4_dot8), then the
// olora_wo_a_w4_kernel is run for the host with VJ_CPU_EMU and compared against olora_wo_a_fp8_kernel on the same
// activation. The weight transcode is lossy (4 bit), so the gate is output cosine >= 0.995 (and finite relL2).
#include "tests/ds41_olora_emu_shim.h"
#define VJ_CPU_EMU 1
#include "ops/kernels/vj_mla_olora_sliding_delta.hip"
#include "ops/kernels/vj_dspark_woa.hip"

#include "core/fp8_block_bf16.hpp"
#include "core/quant_repacker.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace vegajet;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static bool run_case(uint32_t groups, uint32_t R, uint32_t dg, uint32_t m, uint32_t flags, uint32_t seed,
                     double* worst_cos) {
    std::mt19937 rng(seed);
    const uint64_t rows = uint64_t(groups) * R;
    const uint64_t sc_rows = (rows + 31) / 32, sc_cols = (dg + 31) / 32;
    std::vector<uint8_t> img(rows * dg + sc_rows * sc_cols);
    // Block-scaled FP8 (E4M3 + UE8M0) weights quantised with one power-of-two scale per 32x32 block
    // (the production checkpoint format). Bounded uniform values give the typical W4 transcode error ~7%,
    // leaving enough margin above the 0.995 output-cosine gate across the small CPU test geometries.
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> wf(rows * dg);
    for (uint64_t br = 0; br < sc_rows; ++br) {
        const uint64_t rb = br * 32, r1 = std::min<uint64_t>(rows, rb + 32);
        for (uint64_t bc = 0; bc < sc_cols; ++bc) {
            const uint64_t cb = bc * 32, c1 = std::min<uint64_t>(dg, cb + 32);
            std::vector<float> blk;
            blk.reserve((r1 - rb) * (c1 - cb));
            for (uint64_t r = rb; r < r1; ++r)
                for (uint64_t c = cb; c < c1; ++c) blk.push_back(ud(rng));
            float amax = 1e-30f;
            for (float v : blk) amax = std::max(amax, std::fabs(v));
            const float sc0 = amax * (1.0f / 448.0f);
            const uint32_t sb = __builtin_bit_cast(uint32_t, sc0);
            const int ce = int((sb >> 23) & 0xffu) - 127 + ((sb & 0x7fffffu) != 0 ? 1 : 0);
            const float s = vjdelta::pow2i(ce);
            img[rows * dg + br * sc_cols + bc] = uint8_t(ce + 127);
            size_t k = 0;
            for (uint64_t r = rb; r < r1; ++r)
                for (uint64_t c = cb; c < c1; ++c, ++k) {
                    float t = blk[k] / s;
                    t = t > 448.0f ? 448.0f : (t < -448.0f ? -448.0f : t);
                    const float rv = vjdelta::e4m3_rne(t);
                    img[r * dg + c] = vjdelta::e4m3_code(rv);
                    wf[r * dg + c] = rv * s;
                }
        }
    }
    // Exact FP8 decode -> FP32 -> production VJ_Q4_DOT8 packer (same path VmEngine uses at upload).
    const quant::PackedVjQ4Dot8 p4 = quant::pack_f32_to_vj_q4_dot8(wf.data(), static_cast<uint32_t>(rows),
                                                                   static_cast<uint32_t>(dg), false);
    const uint64_t qs_bytes = uint64_t(p4.qs.size()) * 4u;
    std::vector<uint8_t> w4(qs_bytes + uint64_t(p4.ds.size()) * 2u);
    if (!w4.empty()) {
        std::memcpy(w4.data(), p4.qs.data(), qs_bytes);
        std::memcpy(w4.data() + qs_bytes, p4.ds.data(), uint64_t(p4.ds.size()) * 2u);
    }
    const uint32_t o_stride = groups * dg;
    std::vector<uint16_t> o(size_t(m) * o_stride);
    for (auto& v : o) v = fp8bf16::f32_to_bf16_rne(nd(rng));
    const uint32_t out_stride = groups * R;
    std::vector<float> ref(size_t(m) * out_stride, -1.0f), got(size_t(m) * out_stride, -2.0f);
    const int r1 = vj_olora_wo_a_fp8_launch(o.data(), img.data(), ref.data(), m, groups, R, dg, o_stride, out_stride, flags, nullptr);
    const int r2 = vj_olora_wo_a_w4_launch(o.data(), w4.data(), got.data(), m, groups, R, dg, o_stride, out_stride, flags, nullptr);
    if (r1 || r2) {
        std::printf("launch rc %d %d\n", r1, r2);
        return false;
    }
    const size_t n_out = size_t(m) * out_stride;
    double dot = 0.0, na = 0.0, nb = 0.0, num = 0.0, den = 0.0;
    for (size_t i = 0; i < n_out; ++i) {
        double a, b;
        if (flags & vjdelta::kFlagOutF32) { a = ref[i]; b = got[i]; }
        else {
            a = fp8bf16::bf16_to_f32(reinterpret_cast<const uint16_t*>(ref.data())[i]);
            b = fp8bf16::bf16_to_f32(reinterpret_cast<const uint16_t*>(got.data())[i]);
        }
        dot += a * b; na += a * a; nb += b * b;
        const double d = a - b; num += d * d; den += a * a;
    }
    const double cos = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 1.0;
    const double rel = den > 0.0 ? std::sqrt(num / den) : 0.0;
    std::printf("groups %u R %u dg %u m %u flags %u: cos %.6f relL2 %.4f (%zu outputs)\n",
                groups, R, dg, m, flags, cos, rel, n_out);
    *worst_cos = std::min(*worst_cos, cos);
    return std::isfinite(cos) && std::isfinite(rel) && den > 0.0;
}

// Independent of the lossy FP8 comparison: require every output bit to match
// separate decode launches. Padding models a TP strip in a wider token slot.
static void check_verify(uint32_t m, uint32_t dg, uint32_t flags) {
    constexpr uint32_t R = 7, stride = 16;
    const uint32_t is = dg + 32, width = flags & vjdelta::kFlagOutF32 ? 4 : 2;
    std::mt19937 rng(1700 + m);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> weights(R * dg);
    for (float& w : weights) w = dist(rng);
    const auto p = quant::pack_f32_to_vj_q4_dot8(weights.data(), R, dg, false);
    std::vector<uint8_t> image(p.qs.size() * 4 + p.ds.size() * 2);
    std::memcpy(image.data(), p.qs.data(), p.qs.size() * 4);
    std::memcpy(image.data() + p.qs.size() * 4, p.ds.data(), p.ds.size() * 2);
    std::vector<uint16_t> x(m * is);
    std::vector<float> raw(m * is);
    for (auto& v : raw) v = dist(rng);
    std::fill_n(raw.begin(), 32, 0.f);
    for (size_t j = 0; j < raw.size(); ++j) x[j] = fp8bf16::f32_to_bf16_rne(raw[j]);
    std::vector<uint8_t> got(m * stride * width, 0xa5), ref = got;
    CHECK(!vj_olora_wo_a_w4_launch(x.data(), image.data(), got.data(), m, 1, R, dg, is, stride, flags, nullptr));
    for (uint32_t t = 0; t < m; ++t)
        CHECK(!vj_olora_wo_a_w4_launch(x.data() + t * is, image.data(), ref.data() + t * stride * width,
                                       1, 1, R, dg, is, stride, flags, nullptr));
    CHECK(got == ref);
    if (m <= 5 && width == 4) {
        std::fill(got.begin(), got.end(), 0xa5);
        VjDsparkWoa a{};
        a.queries = m;
        a.dg = dg;
        a.rows = R;
        a.weights = uintptr_t(image.data());
        for (unsigned j = 0; j < m; ++j) {
            a.x[j] = uintptr_t(raw.data() + j * is);
            a.y[j] = uintptr_t(got.data() + j * stride * width);
        }
        vj_emu_launch(dim3((R + 3) / 4), dim3(256), true, [&] { vjdelta::vj_dspark_woa_w4(a); });
        CHECK(got == ref);
    }
    got[(m - 1) * stride * width] ^= 1;
    CHECK(got != ref);
    std::printf("W4 decode parity M=%u dg=%u width=%u\n", m, dg, width);
}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const uint32_t F = vjdelta::kFlagQuantAct | vjdelta::kFlagOutF32;
    for (uint32_t m = 1; m <= 6; ++m)
        check_verify(m, m == 6 ? 4128 : m == 4 ? 4096 : 288, m == 5 ? vjdelta::kFlagQuantAct : F);
    check_verify(5, 4128, F);
    struct C { uint32_t g, R, dg, m, flags; } cases[] = {
        {2, 64, 1024, 1, F},
        {2, 64, 1088, 1, F},
        {3, 64, 2048, 2, F},
        {2, 64, 1056, 3, F},
        {1, 32, 4096, 1, F},  // production dg (two 2048-column chunks)
        {2, 64, 1088, 1, vjdelta::kFlagOutF32},
        {2, 64, 1088, 4, vjdelta::kFlagQuantAct},  // bf16 output
    };
    uint32_t seed = 31;
    double worst_cos = 1.0;
    for (const C& c : cases) {
        CHECK(run_case(c.g, c.R, c.dg, c.m, c.flags, seed++, &worst_cos));
    }
    std::printf("worst cosine = %.6f (gate >= 0.995)\n", worst_cos);
    CHECK(worst_cos >= 0.995);
    std::printf(fails ? "test_ds41_woa_w4_parity FAIL\n" : "test_ds41_woa_w4_parity PASS\n");
    return fails ? 1 : 0;
}
