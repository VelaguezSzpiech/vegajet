// SPDX-License-Identifier: AGPL-3.0-only
// Rung 2a CPU oracle: Raw M=1 dynamic-k (VJ_DS41_RAW_DYNK_MIN / _THRESH / _RENORM).
//
//  1. identity: kmin=6 / thresh=1 (and every identity spelling) keeps all six
//     slots with scale 1.0f, so the K7 combine (slot products, combine7 order)
//     is bit-identical to the stock route on 200k random rows;
//  2. kmin=2, thresh in {0.75, 0.80, 0.85}: kept set is a rank prefix, k_eff >=
//     kmin, the kept mass reaches the target, the set is minimal, dropped
//     slots contribute exactly +0, renormalised mass is preserved, no NaN/Inf;
//  3. non-standard rows (invalid / duplicate / out-of-range ids, 0 / negative /
//     NaN / Inf weights) and invalid policies fall back to identity;
//  4. host env parsing is strict (no silent fallback);
//  5. skip accounting: routed HBM bytes scale with k_eff / 6 (report only).
#include "core/ds41_raw_dynk.hpp"
#include "ops/kernels/vj_ds41_fitq_dynk.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

namespace {
int failures = 0;
#define CHECK(c, ...)                                                                                    \
    do {                                                                                                 \
        if (!(c)) {                                                                                      \
            if (++failures < 20) {                                                                       \
                std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c);                        \
                std::fprintf(stderr, __VA_ARGS__);                                                       \
                std::fprintf(stderr, "\n");                                                              \
            }                                                                                            \
        }                                                                                                \
    } while (0)

using fitq_dynk::Decision;
using fitq_dynk::Policy;
using fitq_dynk::U;
constexpr U kExperts = 224;
constexpr U kRows = 128; // one down H128 workgroup tile

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// Stock K7 combine for one output row (vj_ds41_k7_moe.hip: slot products, then
// k7_combine7 left to right with the shared expert as slot 6).
float stock_combine(const int32_t* id, const float* w, const float* y, float shared) {
    float p[6];
    for (int j = 0; j < 6; ++j) p[j] = (id[j] >= 0 && w[j] != 0.f) ? y[j] * w[j] : 0.f;
    float s = p[0];
    s += p[1]; s += p[2]; s += p[3]; s += p[4]; s += p[5]; s += shared;
    return s;
}

// Dynk route for the same row as the device does it: down WG of a dropped slot
// writes +0, kept slots write y * scale; the combine is unchanged (stock).
float dynk_combine(const Decision& d, const int32_t* id, const float* w, const float* y, float shared) {
    float img[6];
    for (U j = 0; j < 6; ++j) img[j] = fitq_dynk::kept(d, j) ? y[j] * d.scale : 0.f;
    return stock_combine(id, w, img, shared);
}

struct Row {
    int32_t id[6];
    float w[6];
};

// Router-like row: distinct ids, rank-ordered (descending) normalised weights
// times route_scale. sigma controls how peaked the softmax is.
Row router_row(std::mt19937& g, float sigma, float route_scale) {
    Row r{};
    std::uniform_int_distribution<int> pick(0, int(kExperts) - 1);
    for (int j = 0; j < 6; ++j) {
        for (;;) {
            const int e = pick(g);
            bool dup = false;
            for (int i = 0; i < j; ++i) dup |= r.id[i] == e;
            if (!dup) { r.id[j] = e; break; }
        }
    }
    std::normal_distribution<float> n(0.f, sigma);
    float raw[6], sum = 0.f;
    for (int j = 0; j < 6; ++j) { raw[j] = std::exp(n(g)); sum += raw[j]; }
    for (int j = 0; j < 6; ++j)
        for (int i = j + 1; i < 6; ++i)
            if (raw[i] > raw[j]) std::swap(raw[i], raw[j]);
    for (int j = 0; j < 6; ++j) r.w[j] = raw[j] / sum * route_scale;
    return r;
}

Policy pol(U kmin, float thresh, U renorm = 1) { return Policy{kmin, thresh, renorm, fitq_dynk::abi_v1}; }

void test_identity() {
    std::mt19937 g(41);
    std::uniform_real_distribution<float> yv(-4.f, 4.f);
    const Policy ids[] = {pol(6, 1.f), pol(6, 0.8f), pol(2, 1.f), pol(2, std::nanf("")), pol(5, 1.5f),
                          Policy{2, 0.8f, 1, 0} /* stock ABI 0 */, Policy{0, 0.8f, 1, fitq_dynk::abi_v1},
                          Policy{7, 0.8f, 1, fitq_dynk::abi_v1}, Policy{2, 0.8f, 2, fitq_dynk::abi_v1}};
    size_t rows = 0;
    for (const Policy& p : ids) {
        CHECK(fitq_dynk::policy_identity(p), "kmin=%u thresh=%g abi=%x", p.kmin, double(p.thresh), p.abi);
        for (int t = 0; t < 200000 / int(sizeof ids / sizeof ids[0]) + 1; ++t, ++rows) {
            const Row r = router_row(g, 0.5f + 0.25f * float(t % 8), 2.5f);
            const Decision d = fitq_dynk::decide(r.id, r.w, kExperts, p);
            CHECK(d.keep == fitq_dynk::all && bits(d.scale) == bits(1.f) && d.k_eff == 6, "identity decision");
            float y[6];
            for (float& v : y) v = yv(g);
            const float sh = yv(g);
            const float a = stock_combine(r.id, r.w, y, sh), b = dynk_combine(d, r.id, r.w, y, sh);
            CHECK(bits(a) == bits(b), "identity combine %08x != %08x", bits(a), bits(b));
        }
    }
    std::printf("{\"case\":\"identity\",\"rows\":%zu,\"bit_exact\":%s}\n", rows, failures ? "false" : "true");
}

void test_kmin2(float thresh, float sigma, double* ek_out) {
    std::mt19937 g(2026u + unsigned(thresh * 1000.f) + unsigned(sigma * 10.f));
    std::uniform_real_distribution<float> yv(-4.f, 4.f);
    const Policy p = pol(2, thresh);
    const int n = 100000;
    size_t hist[7] = {};
    double ek = 0.0, max_mass_err = 0.0;
    size_t nonfinite = 0;
    for (int t = 0; t < n; ++t) {
        const Row r = router_row(g, sigma, 2.5f);
        const Decision d = fitq_dynk::decide(r.id, r.w, kExperts, p);
        ++hist[d.k_eff];
        ek += d.k_eff;
        // k_eff, rank prefix (router emits rank order: slot order == rank order)
        CHECK(d.k_eff >= 2 && d.k_eff <= 6, "k_eff=%u", d.k_eff);
        CHECK(d.keep == (1u << d.k_eff) - 1u, "not a rank prefix keep=%#x k=%u", d.keep, d.k_eff);
        unsigned pop = 0;
        for (U j = 0; j < 6; ++j) pop += (d.keep >> j) & 1u;
        CHECK(pop == d.k_eff, "popcount");
        // Target reached and minimal (same float sums as the oracle: slot order).
        float total = 0.f;
        for (float w : r.w) total += w;
        const float target = thresh * total;
        float before_last = 0.f, kept = 0.f;
        for (U j = 0; j < d.k_eff; ++j) {
            if (j + 1 == d.k_eff) before_last = kept;
            kept += r.w[j];
        }
        CHECK(d.k_eff == 6 || kept >= target, "kept mass %g < target %g", double(kept), double(target));
        CHECK(d.k_eff == 2 || before_last < target, "not minimal k=%u", d.k_eff);
        // Renorm: kept * scale == total (fp32 rounding only).
        const double mass = double(kept) * double(d.scale);
        max_mass_err = std::max(max_mass_err, std::fabs(mass - double(total)) / double(total));
        CHECK(d.k_eff < 6 || bits(d.scale) == bits(1.f), "scale must be exactly 1 when nothing is dropped");
        // Exact skip: the dynk combine equals a reference that only visits kept slots.
        float y[6];
        for (U j = 0; j < 6; ++j) y[j] = fitq_dynk::kept(d, j) ? yv(g) : std::numeric_limits<float>::quiet_NaN();
        // Dropped slots' expert outputs are never computed: poison them with NaN.
        const float sh = yv(g);
        const float got = dynk_combine(d, r.id, r.w, y, sh);
        float ref_p[6];
        for (U j = 0; j < 6; ++j) ref_p[j] = fitq_dynk::kept(d, j) ? (y[j] * d.scale) * r.w[j] : 0.f;
        float ref = ref_p[0];
        for (int j = 1; j < 6; ++j) ref += ref_p[j];
        ref += sh;
        if (!std::isfinite(got)) ++nonfinite;
        CHECK(bits(got) == bits(ref), "skip combine %08x != %08x", bits(got), bits(ref));
        // Per-tile device semantics: dropped down WG writes +0 for every row.
        for (U j = 0; j < 6; ++j)
            if (!fitq_dynk::kept(d, j)) {
                const float z = 0.f * r.w[j];
                CHECK(bits(z) == 0u, "dropped contribution is not +0");
            }
    }
    CHECK(nonfinite == 0, "NaN/Inf leaked from a dropped slot (%zu)", nonfinite);
    CHECK(max_mass_err < 1e-6, "renorm mass err %g", max_mass_err);
    ek /= n;
    *ek_out = ek;
    std::printf("{\"case\":\"kmin2\",\"thresh\":%.2f,\"sigma\":%.2f,\"rows\":%d,\"E_k\":%.4f,"
                "\"k_hist\":[%zu,%zu,%zu,%zu,%zu],\"routed_byte_fraction\":%.4f,\"nan\":%zu,"
                "\"renorm_mass_rel_err_max\":%.3g}\n",
                thresh, sigma, n, ek, hist[2], hist[3], hist[4], hist[5], hist[6], ek / 6.0, nonfinite,
                max_mass_err);
}

void test_nonstandard() {
    const Policy p = pol(2, 0.5f);
    Row base{{3, 17, 40, 99, 150, 223}, {1.2f, 0.6f, 0.3f, 0.2f, 0.1f, 0.1f}};
    CHECK(fitq_dynk::decide(base.id, base.w, kExperts, p).k_eff < 6, "baseline must prune");
    const auto expect_identity = [&](Row r, const char* what) {
        const Decision d = fitq_dynk::decide(r.id, r.w, kExperts, p);
        CHECK(d.keep == fitq_dynk::all && bits(d.scale) == bits(1.f), "%s", what);
    };
    Row r = base; r.id[4] = -1; expect_identity(r, "id -1 (TOPP-inactive)");
    r = base; r.id[5] = int32_t(kExperts); expect_identity(r, "id out of range");
    r = base; r.id[5] = r.id[0]; expect_identity(r, "duplicate id");
    r = base; r.w[5] = 0.f; expect_identity(r, "zero weight");
    r = base; r.w[5] = -0.f; expect_identity(r, "-0 weight");
    r = base; r.w[2] = -0.3f; expect_identity(r, "negative weight");
    r = base; r.w[1] = std::nanf(""); expect_identity(r, "NaN weight");
    r = base; r.w[0] = std::numeric_limits<float>::infinity(); expect_identity(r, "Inf weight");
    r = base; r.w[3] = std::numeric_limits<float>::denorm_min(); // positive and finite: standard
    CHECK(fitq_dynk::decide(r.id, r.w, kExperts, p).k_eff < 6, "denormal weight is still a standard row");
    // Ties: equal weights rank by slot, kept set stays a prefix.
    Row tie{{1, 2, 3, 4, 5, 6}, {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f}};
    const Decision dt = fitq_dynk::decide(tie.id, tie.w, kExperts, pol(2, 0.5f));
    CHECK(dt.keep == 0x7u && dt.k_eff == 3, "tie keep=%#x", dt.keep);
    // Unsorted input (not what the router emits, but the oracle must still rank).
    Row un{{1, 2, 3, 4, 5, 6}, {0.1f, 0.1f, 0.2f, 1.2f, 0.3f, 0.6f}};
    const Decision du = fitq_dynk::decide(un.id, un.w, kExperts, pol(2, 0.70f));
    CHECK(du.keep == ((1u << 3) | (1u << 5)), "unsorted keep=%#x", du.keep);
    // renorm=0 keeps the raw weights.
    CHECK(bits(fitq_dynk::decide(base.id, base.w, kExperts, pol(2, 0.5f, 0)).scale) == bits(1.f), "renorm=0");
    // thresh=0: exactly kmin experts.
    for (U k = 1; k <= 5; ++k) CHECK(fitq_dynk::decide(base.id, base.w, kExperts, pol(k, 0.f)).k_eff == k, "thresh=0");
    std::printf("{\"case\":\"nonstandard\",\"pass\":%s}\n", failures ? "false" : "true");
}

void test_parse() {
    using ds41dynk::parse;
    CHECK(!parse(nullptr, nullptr, nullptr).enabled && parse(nullptr, nullptr, nullptr).error.empty(), "unset");
    CHECK(!parse(nullptr, "0.8", nullptr).error.empty(), "THRESH without MIN");
    CHECK(!parse(nullptr, nullptr, "1").error.empty(), "RENORM without MIN");
    const auto c = parse("2", nullptr, nullptr);
    CHECK(c.enabled && c.policy.kmin == 2 && c.policy.thresh == 0.80f && c.policy.renorm == 1 &&
          c.policy.abi == fitq_dynk::abi_v1, "defaults");
    const auto c6 = parse("6", "1.0", "1");
    CHECK(c6.enabled && fitq_dynk::policy_identity(c6.policy), "parity arm");
    const auto c85 = parse("2", "0.85", "0");
    CHECK(c85.enabled && c85.policy.thresh == 0.85f && c85.policy.renorm == 0, "explicit");
    for (const char* bad : {"", "0", "7", "2.5", "x", "-1", "2 "})
        CHECK(!parse(bad, nullptr, nullptr).error.empty() && !parse(bad, nullptr, nullptr).enabled, "MIN '%s'", bad);
    for (const char* bad : {"", "1.1", "-0.1", "nan", "inf", "0.8x"})
        CHECK(!parse("2", bad, nullptr).error.empty(), "THRESH '%s'", bad);
    for (const char* bad : {"", "2", "yes", "01"})
        CHECK(!parse("2", nullptr, bad).error.empty(), "RENORM '%s'", bad);
    CHECK(ds41dynk::describe(c6).find("identity") != std::string::npos, "describe");
    std::printf("{\"case\":\"parse\",\"pass\":%s}\n", failures ? "false" : "true");
}
} // namespace

int main() {
    test_identity();
    test_nonstandard();
    test_parse();
    double ek[3][3] = {};
    const float th[3] = {0.75f, 0.80f, 0.85f}, sg[3] = {0.75f, 1.0f, 1.5f};
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) test_kmin2(th[a], sg[b], &ek[a][b]);
    // Monotone: higher threshold never keeps fewer experts on the same distribution.
    for (int b = 0; b < 3; ++b) CHECK(ek[0][b] <= ek[1][b] && ek[1][b] <= ek[2][b], "E[k] not monotone in thresh");
    if (failures) {
        std::fprintf(stderr, "test_ds41_raw_dynk_cpu: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_ds41_raw_dynk_cpu: PASS\n");
    return 0;
}
