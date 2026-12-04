// SPDX-License-Identifier: AGPL-3.0-only
// Unit tests for the Qwen4Exp reference ops against independent naive formulations (no model file needed).
#include "models/qwen4exp/qwen4exp_ref.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace vegajet::qwen4exp::refops;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "check failed: %s:%d %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)

namespace {
bool near(float a, float b, float tol) { return std::fabs(a - b) <= tol * (1.0f + std::fabs(b)); }

// ggml_mrope_cache_init (is_imrope) + rotate_pairs NEOX for one head, written out independently
void imrope_naive(float* x, int ne0, int n_dims, const int sec[4], int64_t pt, int64_t ph, int64_t pw, int64_t pe,
                  float base) {
    std::vector<float> cache(static_cast<size_t>(ne0));
    const float theta_scale = std::pow(base, -2.0f / static_cast<float>(n_dims));
    float tt = static_cast<float>(pt), th = static_cast<float>(ph), tw = static_cast<float>(pw), te = static_cast<float>(pe);
    const int sect_dims = sec[0] + sec[1] + sec[2] + sec[3];
    for (int i0 = 0; i0 < ne0; i0 += 2) {
        const int sector = (i0 / 2) % sect_dims;
        float theta;
        if (sector % 3 == 1 && sector < 3 * sec[1]) theta = th;
        else if (sector % 3 == 2 && sector < 3 * sec[2]) theta = tw;
        else if (sector % 3 == 0 && sector < 3 * sec[0]) theta = tt;
        else theta = te;
        cache[i0] = std::cos(theta);
        cache[i0 + 1] = std::sin(theta);
        tt *= theta_scale; th *= theta_scale; tw *= theta_scale; te *= theta_scale;
    }
    const int half = n_dims / 2;
    for (int i0 = 0; i0 < n_dims; i0 += 2) {
        const int ic = i0 / 2;
        const float c = cache[i0], s = cache[i0 + 1];
        const float x0 = x[ic], x1 = x[ic + half];
        x[ic] = x0 * c - x1 * s;
        x[ic + half] = x0 * s + x1 * c;
    }
}
} // namespace

int main() {
    // f16 / bf16 conversions
    CHECK(f16_to_f32(0x3c00) == 1.0f);
    CHECK(f16_to_f32(0xc000) == -2.0f);
    CHECK(f16_to_f32(0x0001) == std::ldexp(1.0f, -24));
    CHECK(bf16_to_f32(0x3f80) == 1.0f);
    for (float v : {0.0f, 1.0f, -3.5f, 65504.0f, 1e-5f, 0.333333f, -1234.5678f}) {
        const float r = f16_to_f32(f32_to_f16(v));
        CHECK(near(r, v, 1e-3f) || std::fabs(v) < 6e-5f);
    }
    CHECK(f32_to_f16(1.0f + 1.0f / 2048.0f) == 0x3c00);  // tie -> even
    CHECK(f32_to_f16(1.0f + 3.0f / 2048.0f) == 0x3c02);  // tie -> even (up)

    // rms_norm / l2_norm
    {
        std::vector<float> x = {1, 2, 3, 4, 5}, y(5), w = {1, 0.5f, 2, 1, -1};
        rms_norm(x.data(), y.data(), 5, 1e-6f, w.data());
        const float r = 1.0f / std::sqrt(55.0f / 5 + 1e-6f);
        for (int i = 0; i < 5; ++i) CHECK(near(y[i], x[i] * r * w[i], 1e-6f));
        std::vector<float> z = {3, 4};
        l2_norm(z.data(), 2, 1e-6f);
        CHECK(near(z[0], 0.6f, 1e-5f) && near(z[1], 0.8f, 1e-5f));
    }

    // IMRoPE with equal t/h/w positions (text tokens) == NEOX over n_rot dims; the tail dims stay untouched
    {
        const int sec[4] = {11, 11, 10, 0};
        const int hd = 256, n_rot = 64;
        for (int64_t pos : {0LL, 1LL, 7LL, 4097LL, 1000003LL}) {
            std::vector<float> a(hd), b(hd);
            for (int i = 0; i < hd; ++i) a[i] = b[i] = std::sin(0.37f * i + 0.1f) * (1 + i % 5);
            rope_neox(a.data(), n_rot, pos, 1e7f);
            imrope_naive(b.data(), hd, n_rot, sec, pos, pos, pos, 0, 1e7f);
            for (int i = 0; i < hd; ++i) CHECK(near(a[i], b[i], 1e-5f));
            for (int i = n_rot; i < hd; ++i) CHECK(a[i] == std::sin(0.37f * i + 0.1f) * (1 + i % 5));
        }
    }

    // gated delta net step vs the matrix form: S' = e^g S + k (beta (v - S^T k))^T, out = S'^T q / sqrt(d)
    {
        const int d = 6;
        std::vector<float> st(d * d), S(d * d), q(d), k(d), v(d), out(d);
        for (int i = 0; i < d * d; ++i) S[i] = std::cos(0.3f * i);
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j) st[j * d + i] = S[i * d + j];  // transposed storage
        for (int i = 0; i < d; ++i) { q[i] = 0.1f * i - 0.2f; k[i] = std::sin(1.0f + i); v[i] = 0.5f - 0.07f * i; }
        const float g = -0.3f, beta = 0.7f;
        gdn_step(st.data(), q.data(), k.data(), v.data(), g, beta, out.data(), d);
        std::vector<float> Sp(d * d);
        for (int i = 0; i < d * d; ++i) Sp[i] = std::exp(g) * S[i];
        std::vector<float> u(d);
        for (int j = 0; j < d; ++j) {
            float s = 0;
            for (int i = 0; i < d; ++i) s += Sp[i * d + j] * k[i];
            u[j] = beta * (v[j] - s);
        }
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j) Sp[i * d + j] += k[i] * u[j];
        for (int j = 0; j < d; ++j) {
            float s = 0;
            for (int i = 0; i < d; ++i) s += Sp[i * d + j] * q[i];
            CHECK(near(out[j], s / std::sqrt(static_cast<float>(d)), 1e-5f));
            for (int i = 0; i < d; ++i) CHECK(near(st[j * d + i], Sp[i * d + j], 1e-5f));
        }
    }

    // PLE context: missing predecessors and EOS cut the window
    {
        const int64_t eos = 99;
        int64_t c[3];
        const int32_t t1[] = {5, 6, 7, 8};
        ple_context(t1, 0, 3, eos, c);
        CHECK(c[0] == 5 && c[1] == eos && c[2] == eos);
        ple_context(t1, 3, 3, eos, c);
        CHECK(c[0] == 8 && c[1] == 7 && c[2] == 6);
        const int32_t t2[] = {5, 99, 7, 8};
        ple_context(t2, 3, 3, eos, c);  // predecessor 2 back is EOS -> EOS
        CHECK(c[0] == 8 && c[1] == 7 && c[2] == eos);
        ple_context(t2, 2, 3, eos, c);  // EOS directly before: everything before reads EOS
        CHECK(c[0] == 7 && c[1] == eos && c[2] == eos);
        ple_context(t2, 1, 3, eos, c);  // the token's own EOS does not cut its context
        CHECK(c[0] == 99 && c[1] == 5 && c[2] == eos);
    }

    // PLE rows: uint64 wrap-around products XOR-ed, then mod vocab + offset per head
    {
        const uint64_t mult[3] = {23703552000001ULL, 20109100000003ULL, 8052910000007ULL};
        const uint32_t off[4] = {0, 1000, 2000, 3000}, voc[4] = {997, 991, 983, 977};
        const int64_t ctx[3] = {248044, 151643, 1234567};
        int32_t rows[4];
        ple_rows(ctx, 3, 2, mult, off, voc, rows);
        const uint64_t m2 = 248044ULL * mult[0] ^ 151643ULL * mult[1];
        const uint64_t m3 = m2 ^ 1234567ULL * mult[2];
        CHECK(rows[0] == static_cast<int32_t>(m2 % 997 + 0));
        CHECK(rows[1] == static_cast<int32_t>(m2 % 991 + 1000));
        CHECK(rows[2] == static_cast<int32_t>(m3 % 983 + 2000));
        CHECK(rows[3] == static_cast<int32_t>(m3 % 977 + 3000));
    }

    // activations
    CHECK(near(silu(1.0f), 1.0f / (1.0f + std::exp(-1.0f)), 1e-7f));
    CHECK(near(softplus(30.0f), 30.0f, 1e-7f) && near(softplus(0.0f), std::log(2.0f), 1e-7f));

    std::puts("test_qwen4exp_ref_ops: PASS");
    return 0;
}
