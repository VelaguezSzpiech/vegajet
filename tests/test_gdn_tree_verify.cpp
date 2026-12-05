// SPDX-License-Identifier: AGPL-3.0-only
// core/gdn_tree_verify: the chronological gated-delta verify pass against the one-pass TreeWY form.
//
// Per head shape (dk = dv in {64, 128}) and batch width n in {1, 2, 5, 8, 13}, with two output scales:
//   * every output and every prefix state S_2..S_n agrees with the chronological pass within 1e-5;
//   * prefix a = 0 is S0 byte for byte and a = 1 (state and output) is bit-identical (memcmp) to the
//     chronological pass;
//   * the WY algebra is checked against A rebuilt from the inputs, independently of the library solve:
//     (I + A) U = beta (V - diag(G) K S0^T) and (I + A) W = beta K;
//   * rollback isolation: rewriting every token >= a leaves states[0..a] and out[0..a-1] bitwise unchanged,
//     a commit at prefix a equals the chronological pass over the accepted tokens only, and continuing
//     chronologically from the committed state reproduces the full chronological pass.
#include "core/gdn_tree_verify.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace vegajet::spec;

namespace {

void normalize(float* x, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) s += double(x[i]) * double(x[i]);
    const float inv = float(1.0 / std::sqrt(s));
    for (uint32_t i = 0; i < n; ++i) x[i] *= inv;
}

// Deterministic tokens [from, n): l2-normalized q/k rows, v ~ N(0, 1), g in [-0.5, 0], beta in (0.05, 0.95).
void fill_tokens(GdnBatch& b, uint32_t from, uint64_t seed) {
    for (uint32_t t = from; t < b.n; ++t) {
        std::mt19937_64 gen(seed + 0x9E3779B97F4A7C15ull * uint64_t(t + 1));
        std::normal_distribution<float> norm(0.0f, 1.0f);
        std::uniform_real_distribution<float> unif(0.0f, 1.0f);
        float* q = b.q.data() + size_t(t) * b.dk;
        float* k = b.k.data() + size_t(t) * b.dk;
        float* v = b.v.data() + size_t(t) * b.dv;
        for (uint32_t i = 0; i < b.dk; ++i) {
            q[i] = norm(gen);
            k[i] = norm(gen);
        }
        for (uint32_t i = 0; i < b.dv; ++i) v[i] = norm(gen);
        normalize(q, b.dk);
        normalize(k, b.dk);
        b.g[t] = -0.5f * unif(gen);
        b.beta[t] = 0.05f + 0.9f * unif(gen);
    }
}

GdnBatch make_batch(uint32_t dk, uint32_t dv, uint32_t n, float scale, uint64_t seed) {
    GdnBatch b;
    b.dk = dk;
    b.dv = dv;
    b.n = n;
    b.scale = scale;
    std::mt19937_64 gen(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    b.s0.resize(size_t(dk) * dv);
    for (float& x : b.s0) x = 0.25f * norm(gen);
    b.q.assign(size_t(n) * dk, 0.0f);
    b.k.assign(size_t(n) * dk, 0.0f);
    b.v.assign(size_t(n) * dv, 0.0f);
    b.g.assign(n, 0.0f);
    b.beta.assign(n, 0.0f);
    fill_tokens(b, 0, seed);
    return b;
}

double max_abs(const float* a, const float* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    return m;
}

// Independent rebuild of G and A from the raw inputs, then the residual of the two WY systems.
void check_algebra(const GdnBatch& b, const GdnVerify& tw) {
    const uint32_t n = b.n, dk = b.dk, dv = b.dv;
    std::vector<double> G(n, 1.0);
    double acc = 0.0;
    for (uint32_t t = 0; t < n; ++t) {
        acc += double(b.g[t]);
        G[t] = std::exp(acc);
    }
    double worst_u = 0.0, worst_w = 0.0;
    std::vector<double> a_ij(n, 0.0), rhs(dv, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        const float* ki = b.k.data() + size_t(i) * dk;
        const float* vi = b.v.data() + size_t(i) * dv;
        const double bi = double(b.beta[i]);
        for (uint32_t j = 0; j < i; ++j) {
            const float* kj = b.k.data() + size_t(j) * dk;
            double kk = 0.0;
            for (uint32_t r = 0; r < dk; ++r) kk += double(ki[r]) * double(kj[r]);
            a_ij[j] = bi * (G[i] / G[j]) * kk;
        }
        // (I + A) U = beta (V - diag(G) K S0^T)
        for (uint32_t c = 0; c < dv; ++c) {
            double pk = 0.0;
            for (uint32_t r = 0; r < dk; ++r) pk += double(b.s0[size_t(r) * dv + c]) * double(ki[r]);
            rhs[c] = bi * (double(vi[c]) - G[i] * pk);
            double lhs = double(tw.u[size_t(i) * dv + c]);
            for (uint32_t j = 0; j < i; ++j) lhs += a_ij[j] * double(tw.u[size_t(j) * dv + c]);
            worst_u = std::max(worst_u, std::fabs(lhs - rhs[c]));
        }
        // (I + A) W = beta K
        for (uint32_t r = 0; r < dk; ++r) {
            double lhs = double(tw.w[size_t(i) * dk + r]);
            for (uint32_t j = 0; j < i; ++j) lhs += a_ij[j] * double(tw.w[size_t(j) * dk + r]);
            worst_w = std::max(worst_w, std::fabs(lhs - bi * double(ki[r])));
        }
    }
    VJ_CHECK(worst_u <= 1e-5);
    VJ_CHECK(worst_w <= 1e-5);
}

// Copy of the batch with every token >= a replaced: rejected drafts must not perturb an accepted prefix.
GdnBatch poison_from(const GdnBatch& b, uint32_t a, uint64_t seed) {
    GdnBatch p = b;
    if (a < p.n) fill_tokens(p, a, seed);
    return p;
}

GdnBatch slice(const GdnBatch& b, uint32_t from, uint32_t to, const std::vector<float>& s0) {
    GdnBatch s;
    s.dk = b.dk;
    s.dv = b.dv;
    s.n = to - from;
    s.scale = b.scale;
    s.s0 = s0;
    s.q.assign(b.q.begin() + size_t(from) * b.dk, b.q.begin() + size_t(to) * b.dk);
    s.k.assign(b.k.begin() + size_t(from) * b.dk, b.k.begin() + size_t(to) * b.dk);
    s.v.assign(b.v.begin() + size_t(from) * b.dv, b.v.begin() + size_t(to) * b.dv);
    s.g.assign(b.g.begin() + from, b.g.begin() + to);
    s.beta.assign(b.beta.begin() + from, b.beta.begin() + to);
    return s;
}

void run_case(uint32_t dk, uint32_t dv, uint32_t n, float scale, uint64_t seed) {
    const GdnBatch b = make_batch(dk, dv, n, scale, seed);
    const size_t stride = size_t(dk) * dv;
    GdnVerify ch, tw;
    std::string err;
    VJ_CHECK(gdn_chrono(b, &ch, &err));
    VJ_CHECK(err.empty());
    VJ_CHECK(gdn_tree_wy(b, &tw, &err));
    VJ_CHECK(err.empty());
    VJ_CHECK(ch.states.size() == size_t(n + 1) * stride);
    VJ_CHECK(tw.states.size() == size_t(n + 1) * stride);
    VJ_CHECK(ch.out.size() == size_t(n) * dv && tw.out.size() == size_t(n) * dv);
    VJ_CHECK(ch.u.empty() && ch.w.empty());                       // chronological pass publishes no WY form
    VJ_CHECK(tw.u.size() == size_t(n) * dv && tw.w.size() == size_t(n) * dk);

    // a = 0: S0 untouched, byte for byte.
    VJ_CHECK(std::memcmp(ch.state(0), b.s0.data(), stride * sizeof(float)) == 0);
    VJ_CHECK(std::memcmp(tw.state(0), b.s0.data(), stride * sizeof(float)) == 0);
    VJ_CHECK(tw.state(n + 1) == nullptr);

    // a = 1: bit-identical to the chronological pass (the first token takes that path verbatim).
    if (n >= 1) {
        VJ_CHECK(std::memcmp(tw.state(1), ch.state(1), stride * sizeof(float)) == 0);
        VJ_CHECK(std::memcmp(tw.output(0), ch.output(0), size_t(dv) * sizeof(float)) == 0);
    }

    // a >= 2 and the outputs after the first token: WY vs chronological rounding only.
    double state_err = 0.0, out_err = 0.0;
    for (uint32_t a = 2; a <= n; ++a) {
        VJ_CHECK(tw.state(a) != nullptr && ch.state(a) != nullptr);
        state_err = std::max(state_err, max_abs(tw.state(a), ch.state(a), stride));
    }
    for (uint32_t t = 1; t < n; ++t) out_err = std::max(out_err, max_abs(tw.output(t), ch.output(t), size_t(dv)));
    VJ_CHECK(state_err <= 1e-5);
    VJ_CHECK(out_err <= 1e-5);

    check_algebra(b, tw);

    // Rollback isolation: no accepted prefix may see a rejected token, bitwise.
    for (uint32_t a = 0; a <= n; ++a) {
        const GdnBatch p = poison_from(b, a, seed ^ (0x5DEECE66Dull + uint64_t(a)));
        GdnVerify tp;
        VJ_CHECK(gdn_tree_wy(p, &tp, &err));
        VJ_CHECK(std::memcmp(tp.states.data(), tw.states.data(), size_t(a + 1) * stride * sizeof(float)) == 0);
        if (a > 0) VJ_CHECK(std::memcmp(tp.out.data(), tw.out.data(), size_t(a) * dv * sizeof(float)) == 0);
    }

    // Commit at prefix a: equals the chronological pass over the accepted tokens only, and continuing from
    // the committed state reproduces the full chronological pass.
    double commit_err = 0.0, continue_err = 0.0;
    for (uint32_t a = 0; a <= n; ++a) {
        std::vector<float> committed;
        VJ_CHECK(gdn_commit_prefix(tw, a, &committed));
        VJ_CHECK(committed.size() == stride);
        GdnVerify ca;
        VJ_CHECK(gdn_chrono(slice(b, 0, a, b.s0), &ca, &err));
        const float* ref = ca.state(a);
        VJ_CHECK(ref != nullptr);
        if (a <= 1) {
            VJ_CHECK(std::memcmp(committed.data(), ref, stride * sizeof(float)) == 0);
        } else {
            commit_err = std::max(commit_err, max_abs(committed.data(), ref, stride));
        }
        if (a < n) {
            GdnVerify cc;
            VJ_CHECK(gdn_chrono(slice(b, a, n, committed), &cc, &err));
            continue_err = std::max(continue_err, max_abs(cc.state(n - a), ch.state(n), stride));
        }
    }
    VJ_CHECK(commit_err <= 1e-5);
    VJ_CHECK(continue_err <= 1e-5);

    std::printf("[gdn_treewy] dk=%3u dv=%3u n=%2u scale=%.4f: a>=2 state %.2e, out %.2e | commit %.2e, "
                "continue %.2e | a<=1 bit-exact, rollback clean\n",
                dk, dv, n, double(scale), state_err, out_err, commit_err, continue_err);
}

void reject_paths() {
    GdnVerify r;
    std::string err;
    const GdnBatch wide = make_batch(8, 8, kGdnTreeWyMaxTokens + 1, 1.0f, 11);
    VJ_CHECK(!gdn_tree_wy(wide, &r, &err));
    VJ_CHECK(!err.empty());
    err.clear();
    VJ_CHECK(gdn_chrono(wide, &r, &err));  // the reference itself is not capped, only the tree batch is

    GdnBatch bad = make_batch(8, 8, 3, 1.0f, 12);
    bad.dk = 0;
    VJ_CHECK(!gdn_tree_wy(bad, &r, &err));
    bad = make_batch(8, 8, 3, 1.0f, 12);
    bad.s0.pop_back();
    VJ_CHECK(!gdn_tree_wy(bad, &r, &err));
    VJ_CHECK(!gdn_chrono(bad, &r, &err));

    GdnVerify ok;
    VJ_CHECK(gdn_tree_wy(make_batch(8, 8, 4, 1.0f, 13), &ok, &err));
    std::vector<float> dst(3, 7.0f);
    VJ_CHECK(!gdn_commit_prefix(ok, 5, &dst));
    VJ_CHECK(dst.size() == 3 && dst[0] == 7.0f);
    VJ_CHECK(!gdn_commit_prefix(ok, 0, nullptr));
    std::printf("[gdn_treewy] reject paths (width > %u, dk = 0, short S0, commit a > n) OK\n",
                kGdnTreeWyMaxTokens);
}

// Single-write verify: outputs and every committed prefix bit-identical to the chronological pass, one state
// write per verify, replay only on a partial accept, for M = 5..16 drafts (n = M + 1 tokens).
void single_write() {
    uint32_t cases = 0;
    for (uint32_t dim : {64u, 128u})
        for (uint32_t m = 5; m <= 16; ++m) {
            const uint32_t n = m + 1;
            const GdnBatch b = make_batch(dim, dim, n, float(1.0 / std::sqrt(double(dim))), 0x5E1Full + dim * 64u + m);
            GdnVerify ref;
            GdnSingleWrite sw;
            VJ_CHECK(gdn_chrono(b, &ref));
            VJ_CHECK(gdn_single_write_verify(b, &sw));
            VJ_CHECK(sw.state_writes == 1);
            VJ_CHECK(std::memcmp(sw.out.data(), ref.out.data(), ref.out.size() * 4) == 0);
            for (uint32_t a = 0; a <= n; ++a) {
                std::vector<float> st;
                uint32_t rp = 99;
                VJ_CHECK(gdn_single_write_commit(b, sw, a, &st, &rp));
                VJ_CHECK(rp == (a == n ? 0u : a));
                VJ_CHECK(std::memcmp(st.data(), ref.state(a), ref.stride() * 4) == 0);
            }
            ++cases;
        }
    GdnSingleWrite sw;
    VJ_CHECK(!gdn_single_write_verify(make_batch(8, 8, kGdnSingleWriteMaxTokens + 1, 1.0f, 3), &sw));
    std::printf("[gdn_single_write] %u cases (M = 5..16, dk = dv in {64, 128}): outputs and every prefix a = 0..M+1 "
                "bit-exact vs chronological FP32, 1 state write per verify, replay a steps on reject\n", cases);
}

}  // namespace

int main() {
    const uint32_t widths[] = {1, 2, 5, 8, 13};
    for (uint32_t dim : {64u, 128u}) {
        for (uint32_t n : widths) {
            const float gdn_scale = float(1.0 / std::sqrt(double(dim)));
            run_case(dim, dim, n, gdn_scale, 0x51F0ull + dim * 32u + n);
            run_case(dim, dim, n, 1.0f, 0x7A11ull + dim * 32u + n);
        }
    }
    reject_paths();
    single_write();
    std::printf("PASS test_gdn_tree_verify: chronological vs TreeWY, bit-exact a<=1, WY algebra, "
                "rollback isolation, commit/continue\n");
    return 0;
}
