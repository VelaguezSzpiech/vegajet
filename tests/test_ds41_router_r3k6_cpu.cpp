// SPDX-License-Identifier: AGPL-3.0-only
// Offline parity: execute the device's exact lane schedule on host arrays, then
// compare expert IDs, weight bits and k_eff to an independent scalar full sort.
#include "tests/ds41_router_r3k6_host.hpp"
#include "ops/kernels/vj_ds41_router_gemv.hip"
#include "ops/kernels/vj_ds41_verify_router_logits_v2.hip"
#define VJ_DS41_ROUTER_CPU_EMU 1
#include "ops/kernels/vj_ds41_router_dpp.hip"
#include "tests/test_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace vj_r3k6;

struct Scores {
    float logits[kThreads], bias[kThreads];
    int n;
    float temp, scale;
};

struct Result {
    int id[kTopK];
    float w[kTopK];
    int ke;
};

Result wave(const Scores& s, int cap, float p, int min_k, bool renorm) {
    int ids[kTopK];
    float scores[kTopK];
    host::select(s.logits, s.bias, s.n, cap, s.temp, ids, scores);
    const float denom = vj_router_weight_denom<kTopK>(scores, cap);
    float weights[kTopK];
    for (int j = 0; j < kTopK; ++j) weights[j] = j < cap ? vj_router_weight(scores[j], denom, s.scale) : 0.0f;
    Result r{};
    if (p > 0) {
        r.ke = vj_router_finish_weights<kTopK>(ids, weights, cap, s.scale, p, min_k, renorm, r.id, r.w);
    } else {
        r.ke = cap;
        std::copy_n(ids, kTopK, r.id);
        std::copy_n(weights, kTopK, r.w);
    }
    return r;
}

Result full_sort(const Scores& s, int cap, float p, int min_k, bool renorm) {
    struct Candidate { float sel, raw; int id; };
    Candidate experts[kThreads];
    for (int i = 0; i < s.n; ++i) {
        const float z = s.logits[i] / s.temp;
        const float raw = std::sqrt(z > 20.0f ? z : std::log1p(std::exp(z)));
        experts[i] = {raw + s.bias[i], raw, i};
    }
    std::sort(experts, experts + s.n, [](const Candidate& a, const Candidate& b) {
        return a.sel == b.sel ? a.id < b.id : a.sel > b.sel;
    });
    float sum = 0.0f;
    for (int j = 0; j < cap; ++j) sum += experts[j].raw;
    struct Slot { int id; float w; };
    Slot top[kTopK];
    for (int j = 0; j < cap; ++j) top[j] = {experts[j].id, (experts[j].raw / (sum + 1e-20f)) * s.scale};
    int keep = cap;
    if (p > 0) {
        std::sort(top, top + cap, [](const Slot& a, const Slot& b) { return a.w == b.w ? a.id < b.id : a.w > b.w; });
        float total = 0.0f;
        for (int j = 0; j < cap; ++j) total += top[j].w;
        const float target = p * total;
        float kept = 0.0f;
        for (int j = 0; j < cap; ++j) {
            kept += top[j].w;
            if (kept >= target && j + 1 >= min_k) { keep = j + 1; break; }
        }
        if (renorm && keep < cap) {
            const float factor = s.scale / (kept + 1e-20f);
            for (int j = 0; j < keep; ++j) top[j].w *= factor;
        }
    }
    Result r{};
    r.ke = keep;
    for (int j = 0; j < kTopK; ++j) {
        r.id[j] = j < keep ? top[j].id : -1;
        r.w[j] = j < keep ? top[j].w : 0.0f;
    }
    return r;
}

bool parity(const Scores& s, int cap, float p, int min_k, bool renorm) {
    const auto got = wave(s, cap, p, min_k, renorm);
    const auto want = full_sort(s, cap, p, min_k, renorm);
    if (got.ke == want.ke && std::memcmp(got.id, want.id, sizeof(got.id)) == 0 &&
        std::memcmp(got.w, want.w, sizeof(got.w)) == 0) return true;
    std::fprintf(stderr, "R3K6 parity: n=%d cap=%d p=%a min=%d renorm=%d got ke=%d want=%d\n",
                 s.n, cap, p, min_k, renorm, got.ke, want.ke);
    for (int i = 0; i < kTopK; ++i)
        std::fprintf(stderr, "  rank %d: id=%d w=%a; expected id=%d w=%a\n", i, got.id[i], got.w[i], want.id[i], want.w[i]);
    return false;
}
// CPU replay of the exact device GEMV orders at the two grid sizes, followed
// by the fused scorer schedule versus an independent scalar full sort.
bool logits_fusion_parity(std::mt19937& rng) {
    for (uint32_t rows : {129u, 136u, 192u}) {
        for (uint32_t dim : {224u, 256u, 5120u}) {
            for (int mode = 0; mode < 3; ++mode) {
                const bool bf16 = mode == 0, fast = mode == 1;
                std::vector<float> x(dim), w(size_t(rows) * dim);
                std::vector<uint16_t> h(w.size());
                const auto gen = [&] { return (int(rng() % 16383u) - 8191) * 0.0001220703125f; };
                for (float& v : x) v = gen();
                for (size_t i = 0; i < w.size(); ++i) {
                    w[i] = gen();
                    uint32_t bits;
                    std::memcpy(&bits, &w[i], 4);
                    h[i] = static_cast<uint16_t>(bits >> 16);
                }
                Scores split{}, fused{};
                split.n = fused.n = static_cast<int>(rows);
                split.temp = fused.temp = 1.0f;
                split.scale = fused.scale = 1.5f;
                for (uint32_t i = 0; i < rows; ++i) split.bias[i] = fused.bias[i] = gen();
                vjds41spec::RouterLogitsArgs a{};
                a.x = reinterpret_cast<uint64_t>(x.data());
                a.w = bf16 ? reinterpret_cast<uint64_t>(h.data()) : reinterpret_cast<uint64_t>(w.data());
                a.y = reinterpret_cast<uint64_t>(split.logits);
                a.rows = rows; a.dim = dim; a.w_fmt = bf16; a.flags = fast;
                const auto wgs = vjds41spec::router_logits_r3k6_wgs(rows, dim, bf16, fast);
                if (!vj_ds41_router_logits_cpu_run(a, 240u, split.logits) ||
                    !vj_ds41_router_logits_cpu_run(a, wgs, fused.logits) ||
                    std::memcmp(split.logits, fused.logits, rows * sizeof(float))) return false;
                for (int cap : {4, 5, 6}) {
                    for (float p : {0.0f, 0.82f}) {
                        const auto want = full_sort(split, cap, p, 4, true);
                        const auto got = wave(fused, cap, p, 4, true);
                        if (got.ke != want.ke || std::memcmp(got.id, want.id, sizeof got.id) ||
                            std::memcmp(got.w, want.w, sizeof got.w)) return false;
                    }
                }
                // Force a different expert to win via one corrupt handoff logit;
                // the end-to-end ID comparison must detect this change.
                const auto want = full_sort(split, 6, 0.0f, 4, true);
                const auto corrupt = (want.id[0] + 1) % split.n;
                fused.logits[corrupt] = 1e10f;
                if (wave(fused, 6, 0.0f, 4, true).id[0] == want.id[0]) return false;
            }
        }
    }
    return true;
}
void verify_router_v2_parity(std::mt19937& rng) {
    namespace v2 = vjds41routerv2;
    const auto va = [](const auto* p) { return reinterpret_cast<uint64_t>(p); };
    std::vector<float> x(v2::kMaxM * v2::kDim), w(v2::kRows * v2::kDim);
    std::vector<uint16_t> h(w.size());
    const auto gen = [&] { return float(int(rng() % 16383u) - 8191) / 8192.0f; };
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = gen();
        uint32_t bits;
        std::memcpy(&bits, &w[i], 4);
        h[i] = bits >> 16;
    }
    for (float& v : x) v = gen();
    // Last token of M=6 gives equal logits; with zero bias it checks tie order.
    std::fill_n(x.end() - v2::kDim, v2::kDim, 0.0f);
    for (uint32_t M = 2; M <= v2::kMaxM; ++M) {
        for (uint32_t mode = 0; mode < 3; ++mode) {
            std::vector<float> lg(v2::kMaxM * v2::kLogitsStride, INFINITY);
            std::array<float, v2::kRows> bias;
            for (float& b : bias) b = M == 6 ? 0.0f : gen();
            std::array<float, v2::kMaxM * kTopK> weights{};
            std::array<int32_t, v2::kMaxM * kTopK> ids{};
            std::array<int32_t, v2::kMaxM> ke{};
            const v2::LogitsArgs a{va(x.data()), mode == 0 ? va(h.data()) : va(w.data()), va(lg.data()),
                                    M, mode == 0, mode == 1, v2::kLogitsStride};
            v2::Top6Args t{a.logits, va(bias.data()), va(ids.data()), va(weights.data()), va(ke.data()),
                           M, kTopK, v2::kLogitsStride, 0.875f, 1.5f, 0};
            VJ_CHECK(vj_ds41_verify_router_logits_v2_cpu_run(a));
            VJ_CHECK(vj_ds41_verify_router_top6_v2_cpu_run(t));
            for (uint32_t m = 0; m < M; ++m) {
                Scores s{};
                s.n = v2::kRows; s.temp = t.gate_temp; s.scale = t.route_scale;
                std::copy(bias.begin(), bias.end(), s.bias);
                const vjds41spec::RouterLogitsArgs scalar{va(x.data() + m * v2::kDim), a.w, va(s.logits),
                                                         0, v2::kDim, v2::kRows, a.w_fmt, a.fast};
                VJ_CHECK(vj_ds41_router_logits_cpu_run(scalar, 240u, s.logits));
                for (uint32_t r = 0; r < v2::kRows; ++r) {
                    const float got = lg[m * v2::kLogitsStride + r];
                    if (std::memcmp(s.logits + r, &got, sizeof got))
                        std::fprintf(stderr, "M=%u mode=%u token=%u row=%u logits got=%a want=%a\n", M, mode, m, r, got, s.logits[r]);
                    VJ_CHECK(!std::memcmp(s.logits + r, &got, sizeof got));
                }
                const auto ref = wave(s, kTopK, 0, 0, false);
                VJ_CHECK(ke[m] == ref.ke);
                VJ_CHECK(std::memcmp(ref.id, ids.data() + m * kTopK, sizeof ref.id) == 0);
                VJ_CHECK(std::memcmp(ref.w, weights.data() + m * kTopK, sizeof ref.w) == 0);
                VJ_CHECK(std::all_of(lg.begin() + m * v2::kLogitsStride + v2::kRows,
                                     lg.begin() + (m+1) * v2::kLogitsStride, [](float f) { return f == INFINITY; }));
            }
            for (uint32_t m = M; m < v2::kMaxM; ++m)
                VJ_CHECK(!ke[m] && lg[m * v2::kLogitsStride] == INFINITY);
            // Negative control: change a non-winner's logit, and leave the optional k_eff unbound.
            const int32_t winner = ids[kTopK];
            lg[v2::kLogitsStride + (winner + 1) % v2::kRows] = 1e10f;
            t.k_eff = 0;
            VJ_CHECK(vj_ds41_verify_router_top6_v2_cpu_run(t));
            VJ_CHECK(ids[kTopK] != winner);
        }
    }
}
}  // namespace

int main() {
    if (key(-0.0f, 4) != key(0.0f, 4) || key(0.0f, 3) <= key(-0.0f, 4) || key(-INFINITY, 191) == 0) return 1;
    std::mt19937 rng(0x4136);
    int cases = 0;
    for (int n = 129; n <= kThreads; ++n) {
        for (int pattern = 0; pattern < 16; ++pattern) {
            Scores s{};
            s.n = n;
            s.temp = pattern % 2 ? 0.875f : 1.0f;
            s.scale = pattern == 5 ? 0.0f : 1.5f;
            for (int i = 0; i < n; ++i) {
                // All equal, all best in the same eight lanes (including the
                // last partial wave), cross-wave ties, -inf vs padding, and
                // random scoring with bias unrelated to the unbiased weights.
                s.logits[i] = pattern < 3 ? 0.0f : (static_cast<int>(rng() % 1601) - 800) * 0.125f;
                s.bias[i] = pattern == 0 ? 0.0f :
                            pattern == 1 ? (i >= n - 6 ? 40.0f : -40.0f) :
                            pattern == 2 ? (i % 31 == 0 ? 4.0f : 0.0f) :
                            pattern == 3 ? -INFINITY : (static_cast<int>(rng() % 101) - 50) * 0.125f;
            }
            for (int cap = 1; cap <= kTopK; ++cap) {
                for (float p : {0.0f, 0.5f, std::nextafter(0.5f, 1.0f), 0.92f, 1.0f}) {
                    const int min_k = 1 + (pattern % kTopK);
                    for (bool renorm : {false, true}) {
                        if (!parity(s, cap, p, min_k, renorm)) return 1;
                        ++cases;
                    }
                }
            }
        }
    }
    if (!logits_fusion_parity(rng)) {
        std::fputs("R3K6 fused logits CPU parity failed\n", stderr);
        return 1;
    }
    verify_router_v2_parity(rng);
    std::puts("Verify router V2: exact padded logits, Top-6 IDs, FP32 weights and k_eff for every M=2..6 and BF16/FP32 mode");
    std::printf("R3K6 Wave64 CPU parity: %d selector cases + 162 fused cases, exact logits, ids, weight bits and k_eff\n", cases);
}
