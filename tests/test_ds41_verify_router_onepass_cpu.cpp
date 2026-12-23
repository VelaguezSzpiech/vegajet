// SPDX-License-Identifier: AGPL-3.0-only
// CPU bit-exact parity for VJ_DS41_VERIFY_ROUTER_ONEPASS=1 (one-launch M=2..6 BF16 logits + Top-6).
#include "ops/kernels/vj_ds41_verify_router_onepass.hip"
#include "ops/kernels/vj_ds41_verify_router_logits_v2.hip"
#include "ops/kernels/vj_ds41_router_gemv.hip"
#define VJ_DS41_ROUTER_CPU_EMU 1
#include "ops/kernels/vj_ds41_router_dpp.hip"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace op = vjds41verifyonepass;
namespace v2 = vjds41routerv2;

namespace {
constexpr uint32_t kDim = 5120;
constexpr uint32_t kStride = 384;
constexpr float kTemp = 0.875f;
constexpr float kScale = 1.5f;

template <typename T>
uint64_t va(const T* p) { return reinterpret_cast<uint64_t>(p); }

void run_case(uint32_t M, uint32_t rows, uint32_t seed, bool tie_pattern) {
    VJ_CHECK(M == 4u || M == 6u);
    std::mt19937 rng(seed ^ (rows << 8) ^ M);
    const auto gen = [&] { return float(int(rng() % 16383u) - 8191) / 8192.0f; };

    std::vector<float> x(size_t(M) * kDim);
    for (float& v : x) v = gen();
    if (tie_pattern) std::fill_n(x.end() - kDim, kDim, 0.0f);

    std::vector<uint16_t> w16(size_t(rows) * kDim);
    for (size_t i = 0; i < w16.size(); ++i) {
        const float f = gen();
        uint32_t bits;
        std::memcpy(&bits, &f, 4);
        w16[i] = static_cast<uint16_t>(bits >> 16);
    }
    std::vector<float> bias(rows);
    if (tie_pattern) std::fill(bias.begin(), bias.end(), 0.0f);
    else for (float& b : bias) b = gen();

    const float canary = INFINITY;
    std::vector<float> lg_ref(size_t(M) * kStride, canary);
    std::vector<int32_t> ids_ref(size_t(M) * 6, -1);
    std::vector<float> wt_ref(size_t(M) * 6, 0.0f);

    if (rows == v2::kRows) {
        // Exact production V2 pair reference.
        const v2::LogitsArgs la{va(x.data()), va(w16.data()), va(lg_ref.data()), M, 1u, 0u, kStride};
        const v2::Top6Args ta{la.logits, va(bias.data()), va(ids_ref.data()), va(wt_ref.data()), 0,
                              M, 6u, kStride, kTemp, kScale, 0u};
        VJ_CHECK(vj_ds41_verify_router_logits_v2_cpu_run(la));
        VJ_CHECK(vj_ds41_verify_router_top6_v2_cpu_run(ta));
    } else {
        // Scalar logits replay has the identical per-row 64-lane BF16 order as v2; the
        // general 384-expert Wave64 DPP replay uses the identical selection network.
        for (uint32_t m = 0; m < M; ++m) {
            const vjds41spec::RouterLogitsArgs a{va(x.data() + size_t(m) * kDim), va(w16.data()),
                                                 va(lg_ref.data()), 0, kDim, rows, 1u, 0u};
            VJ_CHECK(vj_ds41_router_logits_cpu_run(a, 240u, lg_ref.data() + size_t(m) * kStride));
        }
        VJ_CHECK(vj_ds41_router_dpp_cpu_run(static_cast<int>(rows), 6, lg_ref.data(), bias.data(),
                                            static_cast<int>(M), 6, kTemp, kScale,
                                            ids_ref.data(), wt_ref.data()) == 0);
    }

    std::vector<float> lg_got(size_t(M) * kStride, canary);
    std::vector<int32_t> ids_got(size_t(M) * 6, -99);
    std::vector<float> wt_got(size_t(M) * 6, -99.0f);
    std::vector<int32_t> keff(M, -1);
    uint32_t count = 0u;
    const op::Args a{va(x.data()), va(w16.data()), va(lg_got.data()), va(bias.data()),
                     va(ids_got.data()), va(wt_got.data()), va(keff.data()), va(&count),
                     M, rows, kDim, kStride, 6u, 0u, kTemp, kScale};
    VJ_CHECK(op::grid_wgs(rows) == rows);
    VJ_CHECK(vj_ds41_verify_router_onepass_cpu_run(a));
    VJ_CHECK(count == 0u);  // self-resetting arrival word

    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t r = 0; r < kStride; ++r) {
            const size_t i = size_t(m) * kStride + r;
            if (r < rows) {
                if (std::memcmp(&lg_got[i], &lg_ref[i], sizeof(float)) != 0) {
                    std::fprintf(stderr, "logits mismatch M=%u rows=%u m=%u r=%u got=%a ref=%a\n",
                                 M, rows, m, r, lg_got[i], lg_ref[i]);
                    VJ_CHECK(false);
                }
            } else {
                VJ_CHECK(lg_got[i] == canary);
            }
        }
        VJ_CHECK(keff[m] == 6);
        VJ_CHECK(std::memcmp(ids_got.data() + size_t(m) * 6, ids_ref.data() + size_t(m) * 6, 6 * sizeof(int32_t)) == 0);
        float max_abs = 0.0f;
        for (uint32_t j = 0; j < 6; ++j) {
            const float d = std::fabs(wt_got[size_t(m) * 6 + j] - wt_ref[size_t(m) * 6 + j]);
            max_abs = std::max(max_abs, d);
        }
        VJ_CHECK(max_abs <= 1e-6f);
    }
    // Negative control: a non-zero arrival word must be rejected, not silently reset.
    count = 1u;
    VJ_CHECK(!vj_ds41_verify_router_onepass_cpu_run(a));
    count = 0u;
    std::printf("onepass M=%u rows=%u seed=%u tie=%u: exact logits/ids, max|dw|<=1e-6, k_eff/self-reset ok\n",
                M, rows, seed, unsigned(tie_pattern));
}
} // namespace

int main() {
    for (uint32_t M : {4u, 6u}) {
        for (uint32_t rows : {136u, 384u}) {
            run_case(M, rows, 0x30C1u, false);
            run_case(M, rows, 0x30C2u, false);
            run_case(M, rows, 0x30C3u, true);
        }
    }
    std::puts("test_ds41_verify_router_onepass_cpu: PASS");
    return 0;
}
