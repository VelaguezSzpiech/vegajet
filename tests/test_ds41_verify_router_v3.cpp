// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/vj_ds41_verify_router_logits_v2.hip"
#define VJ_DS41_ROUTER_CPU_EMU 1
#include "ops/kernels/vj_ds41_router_dpp.hip"
#undef VJ_DS41_ROUTER_CPU_EMU
#include "ops/kernels/vj_ds41_verify_router_v3.hip"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using namespace vjds41routerv3;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

struct Routes {
    std::array<int32_t, kMaxM * kTopK> ids;
    std::array<float, kMaxM * kTopK> weights;
    std::array<int32_t, kMaxM> keff;
    Routes() { ids.fill(-9); weights.fill(-9.0f); keff.fill(-9); }
    bool matches(const Routes& other) const {
        return ids == other.ids && keff == other.keff &&
               std::memcmp(weights.data(), other.weights.data(), sizeof weights) == 0;
    }
};

void top_cases(const float* lg2, const float* lg3, const float* bias, uint32_t m, float temp,
               bool ties = false) {
    constexpr float scale = 1.5f;
    Routes base;
    CHECK(vj_ds41_verify_router_top6_v2_cpu_run({reinterpret_cast<uint64_t>(lg2), reinterpret_cast<uint64_t>(bias),
        reinterpret_cast<uint64_t>(base.ids.data()), reinterpret_cast<uint64_t>(base.weights.data()),
        reinterpret_cast<uint64_t>(base.keff.data()), m, kTopK, kLogitsStride, temp, scale, 0}));
    const int32_t tie_ids[kTopK] = {0, 3, 63, 64, 127, 128};
    for (uint32_t t = 0; ties && t < m; ++t)
        CHECK(std::equal(tie_ids, tie_ids + kTopK, base.ids.data() + t * kTopK));

    for (const int cap : {1, 4, 6}) {
        for (const float p : {0.0f, 0.01f, 0.52f, 0.91f, 1.0f}) {
            for (const int min_k : {1, 3}) {
                for (const int renorm : {0, 1}) {
                    Routes ref = base, got;
                    if (cap != 6 || p > 0) {
                        // V2 declines these policies in the planner. Use its ordered
                        // winners with the scalar R3/K6 route policy as the oracle.
                        for (uint32_t t = 0; t < m; ++t) {
                            const auto* ids = base.ids.data() + t * kTopK;
                            float raw[kTopK]{};
                            for (int j = 0; j < cap; ++j)
                                raw[j] = vj_sqrtsoftplus(lg2[t * kLogitsStride + ids[j]] / temp);
                            ref.keff[t] = vj_router_weights<kTopK>(ids, raw, cap, scale, p, min_k, renorm,
                                ref.ids.data() + t * kTopK, ref.weights.data() + t * kTopK);
                        }
                    }
                    CHECK(vj_ds41_verify_router_top6_v3_cpu_run({reinterpret_cast<uint64_t>(lg3),
                        reinterpret_cast<uint64_t>(bias), reinterpret_cast<uint64_t>(got.ids.data()),
                        reinterpret_cast<uint64_t>(got.weights.data()), reinterpret_cast<uint64_t>(got.keff.data()),
                        m, static_cast<uint32_t>(cap), temp, scale, p, min_k, renorm, 0}));
                    CHECK(got.matches(ref));
                    if (ties && p == 0.01f && min_k == 3 && cap == 4) {
                        CHECK(got.keff[0] == 3 && got.ids[3] == -1 && got.weights[3] == 0);
                        if (renorm) CHECK(std::abs(got.weights[0] - 0.5f) <= 1e-6f);
                    }
                    // Negative control: reject a changed winner even with identical weights.
                    got.ids[0] ^= 1;
                    CHECK(!got.matches(ref));
                }
            }
        }
    }
}
} // namespace

int main() {
    std::vector<float> x(kMaxM * kDim), wf(kRows * kDim);
    std::vector<uint16_t> wb(kRows * kDim);
    std::array<float, kRows> bias;
    std::array<float, kMaxM * kLogitsStride> lg2, lg3;
    uint32_t state = 0x7e35c;
    const auto sample = [&]() {
        state = 1664525u * state + 1013904223u;
        return static_cast<float>(static_cast<int>(state >> 16) - 32768) / 65536.0f;
    };
    for (auto& f : x) f = sample();
    for (size_t i = 0; i < wf.size(); ++i) {
        wf[i] = sample();
        wb[i] = static_cast<uint16_t>(__builtin_bit_cast(uint32_t, wf[i]) >> 16);
    }
    for (auto& f : bias) f = sample();
    // A real V3 one-row kernel body, against both full-width V3 reductions.
    for (const uint32_t bf : {0u, 1u}) {
        const uint64_t w = bf ? reinterpret_cast<uint64_t>(wb.data()) : reinterpret_cast<uint64_t>(wf.data());
        LogitsArgs a{reinterpret_cast<uint64_t>(x.data()), w, reinterpret_cast<uint64_t>(lg2.data()),
                     1, bf, bf ? 0u : 1u, kLogitsStride};
        lg2.fill(12345.f);
        CHECK(vj_ds41_verify_router_logits_v3_cpu_run(a));
        CHECK(lg2[kLogitsStride] == 12345.f);
        a.logits = reinterpret_cast<uint64_t>(lg3.data());
        for (auto m : {2u, 6u}) {
            a.M = m;
            CHECK(vj_ds41_verify_router_logits_v3_cpu_run(a));
            CHECK(std::memcmp(lg2.data(), lg3.data(), kRows * sizeof(float)) == 0);
            lg3[0] += 1.f;
            CHECK(std::memcmp(lg2.data(), lg3.data(), kRows * sizeof(float)) != 0);
        }
    }
    for (uint32_t m = 2; m <= kMaxM; ++m) {
        for (const uint32_t bf : {0u, 1u}) {
            lg2.fill(12345.0f); // untouched padding and inactive tokens are checked too
            lg3 = lg2;
            const uint64_t w = bf ? reinterpret_cast<uint64_t>(wb.data()) : reinterpret_cast<uint64_t>(wf.data());
            LogitsArgs a{reinterpret_cast<uint64_t>(x.data()), w, reinterpret_cast<uint64_t>(lg2.data()),
                         m, bf, bf ? 0u : 1u, kLogitsStride};
            CHECK(vj_ds41_verify_router_logits_v2_cpu_run(a));
            a.logits = reinterpret_cast<uint64_t>(lg3.data());
            CHECK(vj_ds41_verify_router_logits_v3_cpu_run(a));
            CHECK(std::memcmp(lg2.data(), lg3.data(), sizeof lg2) == 0);
            top_cases(lg2.data(), lg3.data(), bias.data(), m, bf ? 1.0f : 0.63f);
        }
    }

    // Ties span every band, including lanes 0 and 63 and the partial third band.
    std::array<float, kRows> tie_bias{};
    for (const int i : {0, 3, 63, 64, 127, 128, 135}) tie_bias[i] = 2.0f;
    for (uint32_t t = 0; t < kMaxM; ++t)
        std::fill_n(lg2.data() + t * kLogitsStride, kRows, t % 2 ? 21.0f : -19.0f);
    for (uint32_t m = 2; m <= kMaxM; ++m)
        top_cases(lg2.data(), lg2.data(), tie_bias.data(), m, 1.0f, true);

    CHECK(!supports_logits(6, kRows, kDim, kLogitsStride, 0, 0)); // serial FP32 must fall back
    CHECK(!supports_logits(6, kRows, kDim, kRows, 1, 0)); // not the padded layout
    CHECK(ordinal(0.0f) == ordinal(-0.0f));
    std::puts("V3 matches V2 bit-for-bit: BF16 and fast FP32 logits, IDs/weights/k_eff and padding; cap/top-p policy also exact");
}
