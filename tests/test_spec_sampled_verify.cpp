// SPDX-License-Identifier: AGPL-3.0-only
#include "core/spec_sampled_verify.hpp"
#include <cassert>
#include <cstdio>
#include <random>

using namespace vegajet::spec_sampled;
using Vec = std::vector<double>;
constexpr int N = 100000;

static double tv(const Vec& a, const Vec& b) {
    assert(a.size() == b.size());
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += std::abs(a[i] - b[i]);
    return d / 2;
}

static void report(const char* name, Vec got, Vec ref, const Vec& truth, const Stats& s) {
    for (auto& x : got) x /= N;
    for (auto& x : ref) x /= N;
    std::printf("%-12s TV_direct=%.6f TV_exact=%.6f mean_accept=%.6f empirical_1_minus_tv=%.6f greedy_agreement=%.6f residual_draws=%llu checked=%llu\n",
        name, tv(got, ref), tv(got, truth), s.mean_accept(), s.empirical_1_minus_tv(),
        s.greedy_agreement(), (unsigned long long)s.residual_draws, (unsigned long long)s.checked);
    assert(tv(got, ref) < .005 && tv(got, truth) < .005);
    assert(s.accepted + s.residual_draws == s.checked);
    assert(std::abs(s.mean_accept() - s.empirical_1_minus_tv()) < .005);
}

static void single(const char* name, const Law& p, const Law& q, Vec truth, double overlap, bool agree) {
    Verifier v(1214);
    std::mt19937_64 rng(41);
    std::discrete_distribution<int> direct(truth.begin(), truth.end());
    Vec got(truth.size()), ref(truth.size());
    Stats s;
    for (int i = 0; i < N; ++i) {
        const auto x = v.draw(q);
        const auto d = v.verify(p, q, x, {}, &s);
        assert(!d.stop && (d.accepted == (x == d.token)));
        ++got[d.token];
        ++ref[direct(rng)];
    }
    assert(s.checked == N && s.greedy_agreement() == double(agree));
    assert(std::abs(s.empirical_1_minus_tv() - overlap) < 1e-12);
    report(name, got, ref, truth, s);
}

// Compare the entire joint distribution, not just five token marginals.
static void chain() {
    constexpr int K = 5;
    const Law p[] = {Law({.992,.008}), Law({.02,.98})};
    const Law q[] = {Law({.8,.2}), Law({.6,.4})};
    Verifier v(1214);
    std::mt19937_64 rng(41);
    std::bernoulli_distribution direct[] = {std::bernoulli_distribution(.008), std::bernoulli_distribution(.98)};
    Vec got(1<<K), ref(1<<K), truth(1<<K, 1);
    Stats s;
    for (int seq = 0; seq < (1<<K); ++seq) {
        int prev = 0;
        for (int j = 0; j < K; ++j) {
            int bit = (seq >> j) & 1;
            const double one = prev ? .98 : .008;
            truth[seq] *= bit ? one : 1 - one;
            prev = bit;
        }
    }
    for (int i = 0; i < N; ++i) {
        int seq = 0, pos = 0, prev = 0;
        while (pos < K) {
            int draft[K], ctx = prev;
            for (int j = pos; j < K; ++j) draft[j] = ctx = v.draw(q[ctx]);
            while (pos < K) {
                auto d = v.verify(p[prev], q[prev], draft[pos], {}, &s);
                prev = d.token;
                seq |= prev << pos++;
                if (!d.accepted) break; // invalidate every remaining draft row
            }
        }
        ++got[seq];
        seq = prev = 0;
        for (int j = 0; j < K; ++j) {
            prev = direct[prev](rng);
            seq |= prev << j;
        }
        ++ref[seq];
    }
    assert(s.checked == N*K && s.residual_draws > 0);
    report("K=5 joint", got, ref, truth, s);
}

template<class F> void invalid(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    assert(false);
}

static void edges() {
    Verifier v(7), replay(7);
    const Law a({1,0,0}), b({0,1,0}), c({0,0,1}), tied({1,1,1}, .5);
    assert(tied[0] == .5 && tied[1] == .5 && tied[2] == 0);
    for (int i = 0; i < 100; ++i) assert(v.draw(tied) == replay.draw(tied));
    const int32_t stop = 2;
    Stops stops{1, &stop, 1};
    Stats s;
    assert(v.verify(b,b,1,stops,&s).stop && s.accepted == 1 && !s.residual_draws);
    assert(v.verify(c,c,2,stops).stop);
    assert(!v.verify(a,b,1,stops).stop); // rejected EOS is not terminal
    assert(v.verify(c,a,0,stops).stop && v.verify(b,a,0,stops).stop);
    assert(v.bonus(b,stops).stop && !v.bonus(a,stops).stop);
    const double eps = 0x1p-50;
    auto d = v.verify(Law({1-eps,0,eps}), Law({1-eps,eps,0}), 1, stops, &s);
    assert(!d.accepted && d.token == 2 && d.stop && s.residual_draws == 1);
    invalid([&]{ v.verify(a,b,0); });
    invalid([&]{ v.verify(a,Law({1}),0); });
    invalid([&]{ v.verify(a,a,-1); });
    invalid([]{ Law({0,0}); });
    invalid([]{ Law({1,-1}); });
    invalid([]{ Law({1,NAN}); });
    invalid([]{ Law({1,INFINITY}); });
    invalid([]{ Law({1},0); });
    assert(tv({.4,.38,.22}, {.38,.4,.22}) > .005); // corrupted (always-accept) oracle
}

int main() {
    edges();
    single("sharp", Law({999,1}), Law({1,1}), {.999,.001}, .501, true);
    single("flat", Law({1,1,1}), Law({0,1,2}), Vec(3,1./3), 2./3, false);
    single("near-tie", Law({40,38,18,4}), Law({38,40,16,6}), {.40,.38,.18,.04}, .96, false);
    single("swap only", Law({40,38,22}), Law({38,40,22}), {.40,.38,.22}, .98, false);
    single("top-p tails", Law({60,36,3,1},.95), Law({60,1,3,36},.95), {.625,.375,0,0}, .625, true);
    single("disjoint", Law({0,1}), Law({1,0}), {0,1}, 0, false);
    chain();
    std::puts("PASS");
}
