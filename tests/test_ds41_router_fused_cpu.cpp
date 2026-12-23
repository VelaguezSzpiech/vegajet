// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity gate for ops/kernels/vj_ds41_router_fused.hip (VJ_DS41_ROUTER_FUSED=1).
//
// Replays the fused kernel's exact GEMV/reduction order and wave64 DPP Top-6 selection for
// both weight images (lossless BF16 and FP32) at DS41 dim = 5120.  Checks:
//   * fr / lg against an independent fp64 reference (relL2 < 1e-5);
//   * expert ids and weights bit-for-bit against the existing vj_router_math.h host wave
//     (vj_router_wave_host<R,K>) for 24/136/384 experts and top_k 3/6, including exact ties.
#include "ops/kernels/vj_ds41_router_fused.hip"
#include "tests/test_common.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace vegajet::ds41rf;

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(next() & 0xFFFFFFu) / static_cast<float>(0xFFFFFFu);
    }
};

double rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / (den > 0.0 ? den : 1.0));
}

template <int R, int K>
void check_selection(const std::vector<float>& lg, const std::vector<float>& bias, uint32_t rows, uint32_t top_k,
                     const std::vector<int32_t>& got_ids, const std::vector<float>& got_w, float gate_temp,
                     float route_scale) {
    constexpr int KR = 6;
    int32_t ref_ids[KR] = {};
    float ref_w[KR] = {};
    const int ke = vj_router_wave_host<R, K>(lg.data(), bias.data(), static_cast<int>(rows), static_cast<int>(top_k),
                                             gate_temp, route_scale, 0.0f, 1, 0, ref_ids, ref_w);
    VJ_CHECK(ke == static_cast<int>(top_k));
    for (uint32_t j = 0; j < top_k; ++j) {
        VJ_CHECK(got_ids[j] == ref_ids[j]);
        VJ_CHECK(std::memcmp(&got_w[j], &ref_w[j], sizeof(float)) == 0);
    }
}

void run_case(uint32_t rows, uint32_t top_k, bool bf16, bool ties) {
    constexpr uint32_t kDim = 5120u;
    Rng rx(0x5151u + rows * 17u + (bf16 ? 1u : 0u) + (ties ? 5u : 0u));
    Rng rg(0x9292u + rows * 13u);
    Rng rw(0x1234u + rows * 7u + (bf16 ? 3u : 0u));
    Rng rb(0x7777u + rows * 11u);
    std::vector<float> x(kDim), gamma(kDim);
    for (uint32_t i = 0; i < kDim; ++i) {
        x[i] = rx.uniform(-2.0f, 2.0f);
        gamma[i] = rg.uniform(0.5f, 1.5f);
    }
    std::vector<float> wdec(static_cast<size_t>(rows) * kDim);
    std::vector<uint8_t> wimg(static_cast<size_t>(rows) * kDim * (bf16 ? 2u : 4u));
    uint16_t* w16 = reinterpret_cast<uint16_t*>(wimg.data());
    float* w32 = reinterpret_cast<float*>(wimg.data());
    for (size_t i = 0; i < wdec.size(); ++i) {
        // ties mode: quantised weights + identical logits later create exact selection-key ties.
        const size_t c = i % kDim;
        const float v = ties ? (static_cast<int>(c % 7u) - 3) * 0.25f : rw.uniform(-1.0f, 1.0f);
        if (bf16) {
            uint32_t u;
            std::memcpy(&u, &v, 4);
            const uint16_t h = static_cast<uint16_t>(u >> 16);
            w16[i] = h;
            wdec[i] = rf_bf16_to_f32(h);
        } else {
            w32[i] = v;
            wdec[i] = v;
        }
    }
    std::vector<float> bias(rows);
    for (uint32_t i = 0; i < rows; ++i) bias[i] = ties ? 0.5f : rb.uniform(-0.2f, 0.2f);

    std::vector<float> fr(kDim), lg(rows);
    std::vector<int32_t> ids(top_k);
    std::vector<float> wt(top_k);
    const float gate_temp = 1.0f, route_scale = 1.5f;
    VJ_CHECK(vj_ds41_router_fused_cpu_run(x.data(), gamma.data(), wimg.data(), bf16 ? 1 : 0, bias.data(), kDim, rows,
                                          top_k, top_k, gate_temp, route_scale, 0.0f, 1, 0, fr.data(), lg.data(),
                                          ids.data(), wt.data()) == static_cast<int>(top_k));

    // Independent fp64 reference of fr and lg (same scalar math, fp64 accumulation).
    double ss = 0.0;
    for (uint32_t i = 0; i < kDim; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(kDim) + 1e-20);
    std::vector<double> fr_ref(kDim), lg_ref(rows);
    for (uint32_t i = 0; i < kDim; ++i) fr_ref[i] = static_cast<double>(x[i]) * inv * static_cast<double>(gamma[i]);
    for (uint32_t r = 0; r < rows; ++r) {
        double s = 0.0;
        const size_t base = static_cast<size_t>(r) * kDim;
        for (uint32_t c = 0; c < kDim; ++c) s += static_cast<double>(wdec[base + c]) * fr_ref[c];
        lg_ref[r] = s;
    }
    const double fr_l2 = rel_l2(fr, fr_ref);
    const double lg_l2 = rel_l2(lg, lg_ref);
    std::printf("router_fused rows=%u k=%u %s%s: fr relL2=%.3e lg relL2=%.3e\n", rows, top_k,
                bf16 ? "bf16" : "f32", ties ? " ties" : "", fr_l2, lg_l2);
    VJ_CHECK(fr_l2 < 1e-5);
    VJ_CHECK(lg_l2 < 1e-5);

    // Bit-exact expert ids and weights against the existing standalone router math.
    const uint32_t r = (rows + 63u) / 64u;
    if (top_k == 6u) {
        if (r == 1) check_selection<1, 6>(lg, bias, rows, top_k, ids, wt, gate_temp, route_scale);
        else if (r == 2) check_selection<2, 6>(lg, bias, rows, top_k, ids, wt, gate_temp, route_scale);
        else if (r == 3) check_selection<3, 6>(lg, bias, rows, top_k, ids, wt, gate_temp, route_scale);
        else if (r == 4) check_selection<4, 6>(lg, bias, rows, top_k, ids, wt, gate_temp, route_scale);
        else if (r == 5) check_selection<5, 6>(lg, bias, rows, top_k, ids, wt, gate_temp, route_scale);
        else if (r == 6) check_selection<6, 6>(lg, bias, rows, top_k, ids, wt, gate_temp, route_scale);
    } else if (top_k == 3u) {
        if (r == 1) check_selection<1, 3>(lg, bias, rows, top_k, ids, wt, gate_temp, route_scale);
        else if (r == 2) check_selection<2, 3>(lg, bias, rows, top_k, ids, wt, gate_temp, route_scale);
        else if (r == 3) check_selection<3, 3>(lg, bias, rows, top_k, ids, wt, gate_temp, route_scale);
        else if (r == 4) check_selection<4, 3>(lg, bias, rows, top_k, ids, wt, gate_temp, route_scale);
        else if (r == 5) check_selection<5, 3>(lg, bias, rows, top_k, ids, wt, gate_temp, route_scale);
        else if (r == 6) check_selection<6, 3>(lg, bias, rows, top_k, ids, wt, gate_temp, route_scale);
    }
}

}  // namespace

int main() {
    VJ_CHECK(rf_bf16_to_f32(0x3f80u) == 1.0f);
    VJ_CHECK(rf_bf16_to_f32(0xc000u) == -2.0f);
    for (uint32_t rows : {24u, 136u, 384u}) {
        run_case(rows, 6u, true, false);
        run_case(rows, 6u, false, false);
    }
    run_case(128u, 3u, true, false);
    run_case(136u, 3u, false, false);
    run_case(136u, 6u, true, true);   // exact selection-key ties: lower expert id must win
    run_case(384u, 6u, false, true);
    // Invalid shapes fail closed like the dispatch packer.
    {
        float dummy = 0.0f;
        int32_t dids[6];
        VJ_CHECK(vj_ds41_router_fused_cpu_run(&dummy, &dummy, nullptr, 1, &dummy, 5136, 1, 1, 1, 1.0f, 1.0f, 0.0f,
                                              1, 0, &dummy, &dummy, dids, &dummy) == -1);
        VJ_CHECK(vj_ds41_router_fused_cpu_run(&dummy, &dummy, nullptr, 1, &dummy, 5120, 0, 1, 1, 1.0f, 1.0f, 0.0f,
                                              1, 0, &dummy, &dummy, dids, &dummy) == -1);
    }
    std::puts("test_ds41_router_fused_cpu: PASS");
    return 0;
}
