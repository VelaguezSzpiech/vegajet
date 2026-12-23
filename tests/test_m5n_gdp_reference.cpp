// SPDX-License-Identifier: AGPL-3.0-only
// GDP reference checks: (1) the Householder-step recurrence equals the closed product form
// S' = (g S) P0 P1 P2 + beta0 v0 k0^T P1 P2 + beta1 v1 k1^T P2 + beta2 v2 k2^T, P_j = I - beta_j k_j k_j^T,
// (2) chunking and one-token stepping give identical bits, (3) rollback to an accepted position
// followed by different tokens equals a run that never saw the rejected ones.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "tests/m5n_gdp_fixture.hpp"

using namespace m5n_fixture;

#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

static void closed_form() {
    std::mt19937 rng(7);
    std::normal_distribution<double> n(0.0, 1.0);
    const int V = 64, K = 128;
    std::vector<double> S(V * K), v(3 * V), k(3 * K);
    for (auto& a : S) a = n(rng);
    for (auto& a : v) a = n(rng);
    for (int j = 0; j < 3; ++j) {
        double ss = 0;
        for (int c = 0; c < K; ++c) { k[j * K + c] = n(rng); ss += k[j * K + c] * k[j * K + c]; }
        for (int c = 0; c < K; ++c) k[j * K + c] /= std::sqrt(ss);
    }
    const double g = 0.83, beta[3] = {0.3, 0.9, 0.6};
    std::vector<double> A = S;
    for (auto& a : A) a *= g;
    for (int j = 0; j < 3; ++j)
        for (int r = 0; r < V; ++r) {
            double p = 0;
            for (int c = 0; c < K; ++c) p += A[r * K + c] * k[j * K + c];
            for (int c = 0; c < K; ++c) A[r * K + c] += beta[j] * (v[j * V + r] - p) * k[j * K + c];
        }
    auto house = [&](std::vector<double>& M, int j) {  // M <- M (I - beta k k^T)
        for (int r = 0; r < V; ++r) {
            double p = 0;
            for (int c = 0; c < K; ++c) p += M[r * K + c] * k[j * K + c];
            for (int c = 0; c < K; ++c) M[r * K + c] -= beta[j] * p * k[j * K + c];
        }
    };
    std::vector<double> B = S;
    for (auto& a : B) a *= g;
    for (int j = 0; j < 3; ++j) house(B, j);
    for (int i = 0; i < 3; ++i) {
        std::vector<double> T(V * K);
        for (int r = 0; r < V; ++r)
            for (int c = 0; c < K; ++c) T[r * K + c] = beta[i] * v[i * V + r] * k[i * K + c];
        for (int j = i + 1; j < 3; ++j) house(T, j);
        for (int e = 0; e < V * K; ++e) B[e] += T[e];
    }
    for (int e = 0; e < V * K; ++e) CHECK(std::fabs(A[e] - B[e]) < 1e-10);
}

int main() {
    closed_form();
    const uint32_t nh = 2, dim = 256, T = 13;
    Fixture f(nh, dim, T, 1);
    std::vector<float> all(size_t(T) * nh * kV), one = all, spec = all;
    GdpState a(nh), b(nh);
    gdp_reference(f.w, a, f.proj.data(), f.proj_stride, f.x.data(), 0, T, all.data());
    for (uint32_t t = 0; t < T; ++t)
        gdp_reference(f.w, b, &f.proj[size_t(t) * f.proj_stride], f.proj_stride, &f.x[size_t(t) * dim], t, 1,
                      &one[size_t(t) * nh * kV]);
    CHECK(all == one);
    for (float v : all) CHECK(std::isfinite(v));
    // speculative: at position 5 feed 4 wrong tokens, accept `acc`, continue with the right ones
    for (uint32_t acc = 0; acc <= 4; ++acc) {
        GdpState s(nh);
        gdp_reference(f.w, s, f.proj.data(), f.proj_stride, f.x.data(), 0, 5, spec.data());
        std::vector<float> proj(f.proj.begin() + 5 * f.proj_stride, f.proj.begin() + 9 * f.proj_stride);
        std::vector<float> x(f.x.begin() + 5 * dim, f.x.begin() + 9 * dim);
        for (uint32_t i = acc * f.proj_stride; i < proj.size(); ++i) proj[i] = -proj[i];
        std::vector<float> junk(4 * nh * kV);
        gdp_reference(f.w, s, proj.data(), f.proj_stride, x.data(), 5, 4, junk.data());
        const uint32_t next = 5 + acc;
        gdp_reference(f.w, s, &f.proj[size_t(next) * f.proj_stride], f.proj_stride, &f.x[size_t(next) * dim], next,
                      T - next, &spec[size_t(next) * nh * kV]);
        for (size_t i = size_t(next) * nh * kV; i < spec.size(); ++i) CHECK(spec[i] == all[i]);
    }
    std::printf("m5n_gdp_reference: PASS\n");
    return 0;
}
