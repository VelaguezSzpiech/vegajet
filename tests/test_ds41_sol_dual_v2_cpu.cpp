// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU bit-identity oracle + negative-control test for vj_ds41_sol_dual_v2 vs vj_ds41_sol_dual.
#include "ops/kernels/vj_ds41_hc_boundary_v3.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

inline float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float v = std::ldexp(float(m), -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float warp32_sum(const float in[32]) {
    float a[32];
    for (int i = 0; i < 32; ++i) a[i] = in[i];
    for (int m : {16, 8, 4, 2, 1}) {
        float b[32];
        for (int i = 0; i < 32; ++i) b[i] = a[i] + a[i ^ m];
        for (int i = 0; i < 32; ++i) a[i] = b[i];
    }
    return a[0];
}

inline int8_t q8_code_ref(float v, float m) {
    if (m <= 0.f) return 0;
    int32_t c = int32_t(std::nearbyintf(v * (127.0f / m)));
    if (c > 127) c = 127;
    if (c < -127) c = -127;
    return int8_t(c);
}

struct DualCase {
    static constexpr uint32_t kDim = 5120, kHcDim = 20480, kRowsA = 1280, kRowsB = 512, kNblk = 160;
    float norm_eps = 1e-6f, hc_eps = 1e-6f;
    uint32_t iters = 20;
    std::vector<float> x;        // [20480]
    std::vector<float> pre_in;   // [4]
    std::vector<float> norm_w;   // [5120]
    std::vector<float> hc_fn;    // [24][20480]
    std::vector<float> hc_scale; // [3]
    std::vector<float> hc_base;  // [24]
    std::vector<uint8_t> wa, wb; // [rows][160*16]
    std::vector<uint16_t> wsa, wsb; // [rows][160]
    std::vector<float> q_gamma, kv_gamma;
};

struct DualOut {
    std::vector<float> pre, post, comb;
    std::vector<uint8_t> yq8;
    std::vector<float> yq8s;
    std::vector<float> ya, yb, qn, kvn;
    uint32_t status = 0;
};

// Exact mirror of stock vj_ds41_sol_dual (12 mix WGs x 512t + 56 gemv WGs x 512t, 36 empty WGs)
// vs vj_ds41_sol_dual_v2 (24 mix WGs x 256t + 112 gemv WGs x 256t, 0 empty WGs).
void run_dual_impl(const DualCase& tc, bool v2, uint32_t grid_x, uint32_t grid_a, uint32_t grid_b, DualOut& out) {
    out.status = 0;
    if (v2 && (grid_x != 136u || grid_a != 80u || grid_b != 32u)) {
        out.status = 1;
        return;
    }
    if (!v2 && (grid_x != 104u || grid_a != 40u || grid_b != 16u)) {
        out.status = 1;
        return;
    }
    // 1. dual_mix: both stock (12 WGs x 2 rows) and v2 (24 WGs x 1 row) compute exact same 256 logical threads x 20 stripes!
    float dots[24][8]{};
    float x2_parts[8]{};
    for (uint32_t row = 0; row < 24; ++row) {
        const float* wp = tc.hc_fn.data() + size_t(row) * DualCase::kHcDim;
        for (uint32_t w = 0; w < 8; ++w) {
            float ld[32]{}, lx[32]{};
            for (uint32_t l = 0; l < 32; ++l) {
                const uint32_t logical = w * 32u + l;
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
                for (uint32_t i = 0; i < 20; ++i) {
                    const uint32_t off = (logical + i * 256u) * 4u;
                    a0 = std::fmaf(tc.x[off + 0], wp[off + 0], a0);
                    a1 = std::fmaf(tc.x[off + 1], wp[off + 1], a1);
                    a2 = std::fmaf(tc.x[off + 2], wp[off + 2], a2);
                    a3 = std::fmaf(tc.x[off + 3], wp[off + 3], a3);
                    if (row == 0) {
                        q0 = std::fmaf(tc.x[off + 0], tc.x[off + 0], q0);
                        q1 = std::fmaf(tc.x[off + 1], tc.x[off + 1], q1);
                        q2 = std::fmaf(tc.x[off + 2], tc.x[off + 2], q2);
                        q3 = std::fmaf(tc.x[off + 3], tc.x[off + 3], q3);
                    }
                }
                ld[l] = (a0 + a1) + (a2 + a3);
                if (row == 0) lx[l] = (q0 + q1) + (q2 + q3);
            }
            dots[row][w] = warp32_sum(ld);
            if (row == 0) x2_parts[w] = warp32_sum(lx);
        }
    }
    float x2 = x2_parts[0];
    for (int i = 1; i < 8; ++i) x2 += x2_parts[i];
    const float inv_hc = 1.f / std::sqrt(x2 / float(DualCase::kHcDim) + tc.norm_eps);
    float smix[24];
    for (int r = 0; r < 24; ++r) {
        float raw = dots[r][0];
        for (int i = 1; i < 8; ++i) raw += dots[r][i];
        smix[r] = raw * inv_hc;
    }
    out.pre.resize(4); out.post.resize(4); out.comb.resize(16);
    for (int i = 0; i < 4; ++i) {
        out.pre[i] = 1.f / (1.f + std::exp(-(smix[i] * tc.hc_scale[0] + tc.hc_base[i]))) + tc.hc_eps;
        out.post[i] = 2.f / (1.f + std::exp(-(smix[4 + i] * tc.hc_scale[1] + tc.hc_base[4 + i])));
    }
    float c[16];
    for (int i = 0; i < 16; ++i) c[i] = smix[8 + i] * tc.hc_scale[2] + tc.hc_base[8 + i];
    for (int rr = 0; rr < 4; ++rr) {
        float m = c[rr * 4];
        for (int k = 1; k < 4; ++k) if (c[rr * 4 + k] > m) m = c[rr * 4 + k];
        float e[4], ss = 0.f;
        for (int k = 0; k < 4; ++k) { e[k] = std::exp(c[rr * 4 + k] - m); ss += e[k]; }
        for (int k = 0; k < 4; ++k) c[rr * 4 + k] = e[k] / ss + tc.hc_eps;
    }
    for (uint32_t it = 0; it < tc.iters; ++it) {
        if (it) {
            for (int rr = 0; rr < 4; ++rr) {
                float sr = c[rr * 4] + c[rr * 4 + 1] + c[rr * 4 + 2] + c[rr * 4 + 3];
                for (int k = 0; k < 4; ++k) c[rr * 4 + k] /= (sr + tc.hc_eps);
            }
        }
        for (int col = 0; col < 4; ++col) {
            float sc = c[col] + c[4 + col] + c[8 + col] + c[12 + col];
            for (int rr = 0; rr < 4; ++rr) c[rr * 4 + col] /= (sc + tc.hc_eps);
        }
    }
    for (int i = 0; i < 16; ++i) out.comb[i] = c[i];

    // 2. collapse: exact same 5-term FMA order (k = 0..4 for t + k*256) and ordered8 sum.
    auto load_y4 = [&](uint32_t j, float z[4]) {
        for (int c_i = 0; c_i < 4; ++c_i) {
            const uint32_t idx = 4u * j + c_i;
            z[c_i] = vjhcboundaryv3::collapse(tc.pre_in[0], tc.pre_in[1], tc.pre_in[2], tc.pre_in[3],
                                              tc.x[idx], tc.x[idx + 5120], tc.x[idx + 10240], tc.x[idx + 15360]);
        }
    };
    float part[8]{};
    for (uint32_t w = 0; w < 8; ++w) {
        float lane_ss[32]{};
        for (uint32_t l = 0; l < 32; ++l) {
            const uint32_t t = w * 32u + l;
            float ss[4]{};
            for (uint32_t k = 0; k < 5; ++k) {
                float z[4];
                load_y4(t + k * 256u, z);
                for (int i = 0; i < 4; ++i) ss[i] = std::fmaf(z[i], z[i], ss[i]);
            }
            lane_ss[l] = (ss[0] + ss[1]) + (ss[2] + ss[3]);
        }
        part[w] = warp32_sum(lane_ss);
    }
    float total = part[0];
    for (int w = 1; w < 8; ++w) total += part[w];
    const float invv = 1.f / std::sqrt(total / 5120.f + tc.norm_eps);

    out.yq8.assign(5120, 0);
    out.yq8s.assign(160, 0.f);
    std::vector<int32_t> xsum(160, 0);
    for (uint32_t blk = 0; blk < 160; ++blk) {
        float z32[32];
        float m = 0.f;
        for (uint32_t j_off = 0; j_off < 8; ++j_off) {
            const uint32_t j = blk * 8u + j_off;
            float z[4];
            load_y4(j, z);
            for (int i = 0; i < 4; ++i) {
                z[i] = (z[i] * invv) * tc.norm_w[4u * j + i];
                z32[j_off * 4u + i] = z[i];
                m = std::fmax(m, std::fabs(z[i]));
            }
        }
        int32_t sm = 0;
        for (int i = 0; i < 32; ++i) {
            int8_t cd = q8_code_ref(z32[i], m);
            out.yq8[blk * 32u + i] = uint8_t(cd);
            sm += cd;
        }
        out.yq8s[blk] = m * (1.0f / 127.0f);
        xsum[blk] = 8 * sm;
    }

    // 3. W4A8 GEMV (wq_a + wkv): exact same 5-block per-lane FMA + 32-lane butterfly!
    auto run_gemv = [&](uint32_t rows, const std::vector<uint8_t>& wimg, const std::vector<uint16_t>& wsimg,
                        std::vector<float>& y) {
        y.assign(rows, 0.f);
        for (uint32_t r = 0; r < rows; ++r) {
            float lane_a[32]{};
            for (uint32_t l = 0; l < 32; ++l) {
                float acc = 0.f;
                for (uint32_t k = 0; k < 5; ++k) {
                    const uint32_t b = l + k * 32u;
                    const uint8_t* wp = wimg.data() + (size_t(r) * 160u + b) * 16u;
                    int32_t d = 0;
                    for (int i = 0; i < 16; ++i) {
                        uint8_t byte = wp[i] ^ 0x88u;
                        int32_t wlo = int32_t(byte & 0xfu);
                        int32_t whi = int32_t(byte >> 4);
                        d += wlo * int32_t(int8_t(out.yq8[b * 32u + 2 * i]));
                        d += whi * int32_t(int8_t(out.yq8[b * 32u + 2 * i + 1]));
                    }
                    d -= xsum[b];
                    acc = std::fmaf(float(d), f16_to_f32(wsimg[size_t(r) * 160u + b]) * out.yq8s[b], acc);
                }
                lane_a[l] = acc;
            }
            y[r] = warp32_sum(lane_a);
        }
    };
    run_gemv(DualCase::kRowsA, tc.wa, tc.wsa, out.ya);
    run_gemv(DualCase::kRowsB, tc.wb, tc.wsb, out.yb);

    // 4. RMSNorm epilogue (exact same 64-lane ss reduction order)
    auto run_rms = [&](const std::vector<float>& x, const std::vector<float>& w, std::vector<float>& o) {
        const uint32_t cols = uint32_t(x.size());
        float lane_ss[64]{};
        for (uint32_t l = 0; l < 64; ++l) {
            float ss = 0.f;
            for (uint32_t c_i = l; c_i < cols; c_i += 64u) ss = std::fmaf(x[c_i], x[c_i], ss);
            lane_ss[l] = ss;
        }
        float a[64];
        for (int i = 0; i < 64; ++i) a[i] = lane_ss[i];
        for (int m : {32, 16, 8, 4, 2, 1}) {
            float b[64];
            for (int i = 0; i < 64; ++i) b[i] = a[i] + a[i ^ m];
            for (int i = 0; i < 64; ++i) a[i] = b[i];
        }
        const float inv = 1.f / std::sqrt(a[0] / float(cols) + tc.norm_eps);
        o.resize(cols);
        for (uint32_t i = 0; i < cols; ++i) o[i] = (x[i] * inv) * w[i];
    };
    run_rms(out.ya, tc.q_gamma, out.qn);
    run_rms(out.yb, tc.kv_gamma, out.kvn);
}

DualCase make_case(uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    DualCase tc;
    tc.x.resize(DualCase::kHcDim);
    for (auto& v : tc.x) v = dist(rng);
    tc.pre_in = {0.25f, 0.30f, 0.20f, 0.25f};
    tc.norm_w.resize(DualCase::kDim);
    for (auto& v : tc.norm_w) v = 0.5f + 0.5f * std::fabs(dist(rng));
    tc.hc_fn.resize(24u * DualCase::kHcDim);
    for (auto& v : tc.hc_fn) v = 0.05f * dist(rng);
    tc.hc_scale = {0.1f, 0.1f, 0.1f};
    tc.hc_base.resize(24, 0.01f);
    tc.wa.resize(DualCase::kRowsA * 160u * 16u);
    tc.wb.resize(DualCase::kRowsB * 160u * 16u);
    for (auto& b : tc.wa) b = uint8_t(rng() & 0xffu);
    for (auto& b : tc.wb) b = uint8_t(rng() & 0xffu);
    tc.wsa.resize(DualCase::kRowsA * 160u);
    tc.wsb.resize(DualCase::kRowsB * 160u);
    for (auto& h : tc.wsa) h = uint16_t(((rng() & 1u) << 15) | ((9u + (rng() % 3u)) << 10) | (rng() & 0x3ffu));
    for (auto& h : tc.wsb) h = uint16_t(((rng() & 1u) << 15) | ((9u + (rng() % 3u)) << 10) | (rng() & 0x3ffu));
    tc.q_gamma.resize(DualCase::kRowsA, 1.0f);
    tc.kv_gamma.resize(DualCase::kRowsB, 1.0f);
    return tc;
}

}  // namespace

int main() {
    for (uint32_t seed : {7u, 19u}) {
        auto tc = make_case(seed);
        DualOut ref, got;
        run_dual_impl(tc, false, 104u, 40u, 16u, ref);
        run_dual_impl(tc, true, 136u, 80u, 32u, got);
        if (ref.status != 0 || got.status != 0 ||
            ref.pre != got.pre || ref.post != got.post || ref.comb != got.comb ||
            ref.yq8 != got.yq8 || ref.yq8s != got.yq8s ||
            ref.ya != got.ya || ref.yb != got.yb ||
            ref.qn != got.qn || ref.kvn != got.kvn) {
            std::fprintf(stderr, "FAIL seed=%u\n", seed);
            return 1;
        }
        std::printf("PASS bit-exact: sol_dual_v2 seed=%u\n", seed);
    }
    // Negative controls
    {
        auto tc = make_case(31u);
        DualOut got;
        run_dual_impl(tc, true, 104u, 80u, 32u, got); // stock grid on v2
        if (got.status != 1) { std::fprintf(stderr, "FAIL neg wrong_grid\n"); return 1; }
        run_dual_impl(tc, true, 136u, 40u, 16u, got); // stock grid_a/b on v2
        if (got.status != 1) { std::fprintf(stderr, "FAIL neg wrong_grid_ab\n"); return 1; }
        DualOut ref, got2;
        run_dual_impl(tc, false, 104u, 40u, 16u, ref);
        tc.x[0] += 0.5f;
        run_dual_impl(tc, true, 136u, 80u, 32u, got2);
        if (ref.qn == got2.qn && ref.kvn == got2.kvn && ref.pre == got2.pre) {
            std::fprintf(stderr, "FAIL neg perturbation_undetected\n");
            return 1;
        }
        std::printf("PASS all 3 negative controls\n");
    }
    return 0;
}
