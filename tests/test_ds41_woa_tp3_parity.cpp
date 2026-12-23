// SPDX-License-Identifier: AGPL-3.0-only
// CPU numerical parity (no device, no gpuq) of VJ_DS41_WOA_TP3: sum over ranks of  wo_b[:, strip_r] @ wo_a_r(x)  ==  wo_b @ wo_a(x).
// wo_a_r is the REAL native-FP8 kernel (olora_wo_a_fp8_kernel, compiled for the host with VJ_CPU_EMU) run on this rank's strip image
// at R_r = 352 / 352 / 320 (rank 0 / 1 / 2 of R = 1024), built exactly as VmEngine builds it (E4M3 codes of every group's strip, then the
// UE8M0 32x32 grid rows of every strip). wo_b is cut on the same strips as K columns. It also proves the Q8 32-element activation blocks of
// the strip-local o_a are bit-identical to the matching blocks of the global o_a (the wo_b K unit stays aligned with zero padding).
#include "tests/ds41_olora_emu_shim.h"
#define VJ_CPU_EMU 1
#include "ops/kernels/vj_mla_olora_sliding_delta.hip"

#include "core/ds41_woa_tp3.hpp"
#include "core/fp8_block_bf16.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace vegajet;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

// symmetric 32-block int8 quantisation of v[0..n): the block scale and codes (what QuantizeF32 produces per block)
static void q8_blocks(const float* v, size_t n, std::vector<float>* scale, std::vector<int8_t>* code) {
    scale->assign(n / 32, 0.f); code->assign(n, 0);
    for (size_t b = 0; b < n / 32; ++b) {
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[b * 32 + i]));
        const float s = amax / 127.f;
        (*scale)[b] = s;
        for (int i = 0; i < 32; ++i) (*code)[b * 32 + i] = s > 0 ? int8_t(std::lrintf(v[b * 32 + i] / s)) : 0;
    }
}

static bool run(uint32_t groups, uint32_t R, uint32_t dg, uint32_t n_out, uint32_t m, uint32_t tp, uint32_t seed, double* rel_out) {
    std::mt19937 rng(seed);
    const uint64_t rows = uint64_t(groups) * R, sc_rows = rows / 32, sc_cols = (dg + 31) / 32;
    // global native FP8 wo_a image: codes ++ grid
    std::vector<uint8_t> codes(rows * dg), grid(sc_rows * sc_cols);
    for (auto& c : codes) { c = uint8_t(rng()); if ((c & 0x7f) == 0x7f) c &= 0x7e; }
    for (auto& g : grid) g = uint8_t(118 + rng() % 12);
    std::vector<uint8_t> img(codes);
    img.insert(img.end(), grid.begin(), grid.end());
    // activation o [m][groups * dg] bf16
    const uint32_t o_stride = groups * dg;
    std::vector<uint16_t> o(size_t(m) * o_stride);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : o) v = fp8bf16::f32_to_bf16_rne(nd(rng));
    // wo_b [n_out][groups * R] fp32
    const uint64_t K = rows;
    std::vector<float> wb(size_t(n_out) * K);
    for (auto& v : wb) v = nd(rng) * 0.05f;
    const uint32_t F = vjdelta::kFlagOutF32;

    // reference: whole wo_a, whole wo_b
    std::vector<float> oa(size_t(m) * K, 0.f);
    if (vj_olora_wo_a_fp8_launch(o.data(), img.data(), oa.data(), m, groups, R, dg, o_stride, groups * R, F, nullptr)) return false;
    std::vector<double> ref(size_t(m) * n_out, 0.0), sum(size_t(m) * n_out, 0.0);
    for (uint32_t t = 0; t < m; ++t)
        for (uint32_t n = 0; n < n_out; ++n) {
            double a = 0;
            for (uint64_t k = 0; k < K; ++k) a += double(wb[size_t(n) * K + k]) * oa[size_t(t) * K + k];
            ref[size_t(t) * n_out + n] = a;
        }

    uint64_t covered = 0;
    for (uint32_t rk = 0; rk < tp; ++rk) {
        const auto st = woa_tp3::strips(groups, R, tp, rk);
        CHECK(!st.empty());
        const uint32_t Rr = uint32_t(woa_tp3::r_slice(R, tp, rk).size());
        CHECK(Rr % 32 == 0 && Rr > 0);
        // this rank's image, built as VmEngine does
        std::vector<uint8_t> rc, rg;
        for (const auto& s : st) {
            CHECK(s.begin % 32 == 0 && s.end % 32 == 0);
            rc.insert(rc.end(), codes.begin() + ptrdiff_t(s.begin * dg), codes.begin() + ptrdiff_t(s.end * dg));
            rg.insert(rg.end(), grid.begin() + ptrdiff_t(s.begin / 32 * sc_cols), grid.begin() + ptrdiff_t(s.end / 32 * sc_cols));
        }
        std::vector<uint8_t> rimg(rc);
        rimg.insert(rimg.end(), rg.begin(), rg.end());
        CHECK(rimg.size() == uint64_t(groups) * Rr * dg + uint64_t(groups) * Rr / 32 * sc_cols);
        std::vector<float> oar(size_t(m) * groups * Rr, 0.f);
        if (vj_olora_wo_a_fp8_launch(o.data(), rimg.data(), oar.data(), m, groups, Rr, dg, o_stride, groups * Rr, F, nullptr)) return false;
        // wo_b K strips (same strips as columns), concatenated in tensor order
        std::vector<float> wbr(size_t(n_out) * groups * Rr);
        for (uint32_t n = 0; n < n_out; ++n) {
            size_t j = 0;
            for (const auto& s : st)
                for (uint64_t k = s.begin; k < s.end; ++k) wbr[size_t(n) * groups * Rr + j++] = wb[size_t(n) * K + k];
        }
        for (uint32_t t = 0; t < m; ++t)
            for (uint32_t n = 0; n < n_out; ++n) {
                double a = 0;
                for (uint64_t k = 0; k < uint64_t(groups) * Rr; ++k) a += double(wbr[size_t(n) * groups * Rr + k]) * oar[size_t(t) * groups * Rr + k];
                sum[size_t(t) * n_out + n] += a;  // the ArTile AllReduce
            }
        // Q8 activation blocks: the strip-local o_a blocks equal the global ones, bit for bit
        std::vector<float> sl, sg; std::vector<int8_t> cl, cg;
        q8_blocks(oar.data(), uint64_t(groups) * Rr, &sl, &cl);
        q8_blocks(oa.data(), K, &sg, &cg);
        size_t j = 0;
        for (const auto& s : st)
            for (uint64_t k = s.begin; k < s.end; k += 32, ++j) {
                CHECK(sl[j] == sg[k / 32]);
                CHECK(std::memcmp(&cl[j * 32], &cg[k], 32) == 0);
            }
        covered += uint64_t(groups) * Rr;
        std::printf("  rank %u: R_r %u, wo_a rows %u, wo_b K cols %u, image %zu B\n", rk, Rr, groups * Rr, groups * Rr, rimg.size());
    }
    CHECK(covered == K);  // the strips partition wo_a / wo_b exactly: no padding, no overlap
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) { const double d = ref[i] - sum[i]; num += d * d; den += ref[i] * ref[i]; }
    const double rel = den > 0 ? std::sqrt(num / den) : 1.0;
    *rel_out = rel;
    std::printf("groups %u R %u dg %u n_out %u m %u tp %u: relL2(sum_r wo_b_r wo_a_r(x) vs wo_b wo_a(x)) = %.3g\n", groups, R, dg, n_out, m, tp, rel);
    return den > 0 && std::isfinite(rel);
}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    // the production strip geometry
    for (uint32_t rk = 0; rk < 3; ++rk) {
        const auto s = woa_tp3::r_slice(1024, 3, rk);
        std::printf("R=1024 tp=3 rank %u: [%llu, %llu) = %llu\n", rk, (unsigned long long)s.begin, (unsigned long long)s.end, (unsigned long long)s.size());
    }
    CHECK(woa_tp3::r_slice(1024, 3, 0).begin == 0 && woa_tp3::r_slice(1024, 3, 0).end == 352);
    CHECK(woa_tp3::r_slice(1024, 3, 1).begin == 352 && woa_tp3::r_slice(1024, 3, 1).end == 704);
    CHECK(woa_tp3::r_slice(1024, 3, 2).begin == 704 && woa_tp3::r_slice(1024, 3, 2).end == 1024);
    CHECK(woa_tp3::eligible(8, 1024, 3) && !woa_tp3::eligible(8, 1000, 3) && !woa_tp3::eligible(8, 64, 3) && !woa_tp3::eligible(8, 1024, 1));
    struct C { uint32_t groups, R, dg, n_out, m, tp; } cases[] = {
        {8, 1024, 256, 64, 1, 3},    // production groups x R (dg, n_out cut down: the strips do not depend on them), decode
        {8, 1024, 256, 32, 3, 3},    // a 3-token tile
        {2, 96, 1024, 24, 1, 3},     // 3 units: 1 / 1 / 1
        {4, 160, 2048, 16, 2, 2},    // 5 units over 2 ranks: 3 / 2
    };
    double worst = 0;
    uint32_t seed = 11;
    for (const C& c : cases) {
        double rel = 1;
        CHECK(run(c.groups, c.R, c.dg, c.n_out, c.m, c.tp, seed++, &rel));
        worst = std::max(worst, rel);
        CHECK(rel < 1e-5);
    }
    std::printf("worst relL2 = %.3g\n", worst);
    std::printf(fails ? "test_ds41_woa_tp3_parity FAIL\n" : "test_ds41_woa_tp3_parity PASS\n");
    return fails ? 1 : 0;
}
