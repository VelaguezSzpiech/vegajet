// SPDX-License-Identifier: AGPL-3.0-only
// Double-buffered W4A8 prefill GEMM (ops/kernels/vj_prefill_w4a8.hip): a faithful CPU replay of the 64x128 tile --
// two LDS buffers, the staged global loads, the 4x4 micro-tile, the i-half INT32 accumulators, tails -- against
// (a) the documented sequential per-block order, bit for bit, and (b) a double-precision reference, with
// max_rel_err < 1e-3. Odd and even K-tile counts exercise both buffer parities.
#include "core/prefill_planner.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

using vegajet::prefill::f16_to_f32;
using vegajet::prefill::f32_to_f16_rne;

namespace {

int32_t rn_even(float x) { return static_cast<int32_t>(std::nearbyint(x)); }

struct Q4Mat {
    uint32_t rows = 0, cols = 0, stride = 0;
    std::vector<uint8_t> qs;   // rows x stride bytes, 16 B per block (low nibble = elem i, high = elem 16+i)
    std::vector<uint32_t> dm;  // rows x nb, {fp16 wd, fp16 wm}
};
struct Act {
    uint32_t M = 0, cols = 0;
    std::vector<int8_t> q;
    std::vector<float> d, s;   // per (token, block)
};

int32_t block_dp(const Q4Mat& w, const Act& x, uint32_t row, uint32_t m, uint32_t b) {
    int32_t dp = 0;
    const uint8_t* wb = &w.qs[static_cast<size_t>(row) * w.stride + b * 16u];
    const int8_t* xb = &x.q[static_cast<size_t>(m) * x.cols + b * 32u];
    for (int i = 0; i < 16; ++i) dp += (wb[i] & 0xF) * xb[i] + (wb[i] >> 4) * xb[16 + i];
    return dp;
}
float wd_of(const Q4Mat& w, uint32_t row, uint32_t b) { return f16_to_f32(static_cast<uint16_t>(w.dm[row * (w.cols / 32) + b] & 0xFFFF)); }
float wm_of(const Q4Mat& w, uint32_t row, uint32_t b) { return f16_to_f32(static_cast<uint16_t>(w.dm[row * (w.cols / 32) + b] >> 16)); }

// The order the kernel documents: blocks b = 0, 1, 2, ... into one accumulator.
float seq_order(const Q4Mat& w, const Act& x, uint32_t row, uint32_t m) {
    const uint32_t nb = w.cols / 32;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b)
        acc = std::fma(wd_of(w, row, b) * x.d[m * nb + b], static_cast<float>(block_dp(w, x, row, m, b)),
                       std::fma(wm_of(w, row, b), x.s[m * nb + b], acc));
    return acc;
}
double dbl_ref(const Q4Mat& w, const Act& x, uint32_t row, uint32_t m) {
    const uint32_t nb = w.cols / 32;
    double acc = 0.0;
    for (uint32_t b = 0; b < nb; ++b)
        acc += static_cast<double>(wd_of(w, row, b)) * x.d[m * nb + b] * block_dp(w, x, row, m, b) +
               static_cast<double>(wm_of(w, row, b)) * x.s[m * nb + b];
    return acc;
}

int32_t sdot_byte(uint32_t v, int k) { return static_cast<int8_t>((v >> (8 * k)) & 0xFF); }
int32_t sdot4(uint32_t a, uint32_t b, int32_t c) {
    for (int k = 0; k < 4; ++k) c += sdot_byte(a, k) * sdot_byte(b, k);
    return c;
}

// Faithful replay of the double-buffered kernel: buffer 0 is preloaded, tile kt is consumed from buffer kt&1 while
// tile kt+1 is staged and written to the other buffer. 512 threads, 64x128 tile, i-half accumulators.
void emulate_db(const Q4Mat& w, const Act& x, std::vector<float>& y) {
    constexpr uint32_t NT = 512, BN = 128, RSW = 17;
    const uint32_t nb = w.cols / 32, nkt = w.cols / 64;
    y.assign(static_cast<size_t>(x.M) * w.rows, std::nanf(""));
    std::vector<uint32_t> smw[2], smx[2];
    std::vector<float> wdm[2], xds[2];
    for (int b = 0; b < 2; ++b) {
        smw[b].assign(64 * RSW, 0);
        smx[b].assign(BN * RSW, 0);
        wdm[b].assign(64 * 2 * 2, 0.0f);
        xds[b].assign(BN * 2 * 2, 0.0f);
    }
    auto store_stage = [&](uint32_t kt, uint32_t buf, uint32_t m0, uint32_t row0) {
        for (uint32_t tid = 0; tid < NT; ++tid) {
            {
                const uint32_t t = tid >> 2, q = tid & 3;
                const uint32_t m = std::min(m0 + t, x.M - 1);
                const int8_t* src = &x.q[static_cast<size_t>(m) * x.cols + kt * 64 + q * 16];
                for (int k = 0; k < 4; ++k) {
                    uint32_t v;
                    std::memcpy(&v, src + 4 * k, 4);
                    smx[buf][t * RSW + q * 4 + k] = v;
                }
            }
            if (tid < 128) {
                const uint32_t r = tid >> 1, b = tid & 1;
                const uint32_t row = std::min(row0 + r, w.rows - 1);
                uint32_t wq[4];
                std::memcpy(wq, &w.qs[static_cast<size_t>(row) * w.stride + (kt * 2 + b) * 16], 16);
                for (int k = 0; k < 4; ++k) {
                    smw[buf][r * RSW + b * 8 + k] = wq[k] & 0x0F0F0F0Fu;
                    smw[buf][r * RSW + b * 8 + 4 + k] = (wq[k] >> 4) & 0x0F0F0F0Fu;
                }
                wdm[buf][(r * 2 + b) * 2 + 0] = wd_of(w, row, kt * 2 + b);
                wdm[buf][(r * 2 + b) * 2 + 1] = wm_of(w, row, kt * 2 + b);
            } else if (tid < 128 + 2 * BN) {
                const uint32_t u = tid - 128, t = u >> 1, b = u & 1;
                const uint32_t m = std::min(m0 + t, x.M - 1);
                xds[buf][u * 2 + 0] = x.d[m * nb + kt * 2 + b];
                xds[buf][u * 2 + 1] = x.s[m * nb + kt * 2 + b];
            }
        }
    };
    for (uint32_t bx = 0; bx * 64 < w.rows; ++bx) {
        for (uint32_t by = 0; by * BN < x.M; ++by) {
            const uint32_t row0 = bx * 64, m0 = by * BN;
            std::vector<float> acc(static_cast<size_t>(NT) * 16, 0.0f);
            store_stage(0, 0, m0, row0);
            for (uint32_t kt = 0; kt < nkt; ++kt) {
                const uint32_t cur = kt & 1;
                for (uint32_t tid = 0; tid < NT; ++tid) {
                    const uint32_t tx = tid & 15, ty = tid >> 4;
                    for (uint32_t b = 0; b < 2; ++b) {
                        for (uint32_t half = 0; half < 2; ++half) {
                            int32_t dp[2][4] = {};
                            for (uint32_t kk = 0; kk < 8; ++kk) {
                                uint32_t xv[4];
                                for (uint32_t j = 0; j < 4; ++j) xv[j] = smx[cur][(ty + 32 * j) * RSW + b * 8 + kk];
                                for (uint32_t ii = 0; ii < 2; ++ii) {
                                    const uint32_t i = half * 2 + ii;
                                    const uint32_t wv = smw[cur][(tx + 16 * i) * RSW + b * 8 + kk];
                                    for (uint32_t j = 0; j < 4; ++j) dp[ii][j] = sdot4(wv, xv[j], dp[ii][j]);
                                }
                            }
                            for (uint32_t j = 0; j < 4; ++j) {
                                const float xd = xds[cur][((ty + 32 * j) * 2 + b) * 2];
                                const float xs = xds[cur][((ty + 32 * j) * 2 + b) * 2 + 1];
                                for (uint32_t ii = 0; ii < 2; ++ii) {
                                    const uint32_t i = half * 2 + ii;
                                    const float wd = wdm[cur][((tx + 16 * i) * 2 + b) * 2];
                                    const float wm = wdm[cur][((tx + 16 * i) * 2 + b) * 2 + 1];
                                    float& a = acc[tid * 16 + i * 4 + j];
                                    a = std::fma(wd * xd, static_cast<float>(dp[ii][j]), std::fma(wm, xs, a));
                                }
                            }
                        }
                    }
                }
                if (kt + 1 < nkt) store_stage(kt + 1, cur ^ 1, m0, row0);
            }
            for (uint32_t tid = 0; tid < NT; ++tid) {
                const uint32_t tx = tid & 15, ty = tid >> 4;
                for (uint32_t j = 0; j < 4; ++j) {
                    const uint32_t m = m0 + ty + 32 * j;
                    if (m >= x.M) continue;
                    for (uint32_t i = 0; i < 4; ++i) {
                        const uint32_t row = row0 + tx + 16 * i;
                        if (row < w.rows) y[static_cast<size_t>(m) * w.rows + row] = acc[tid * 16 + i * 4 + j];
                    }
                }
            }
        }
    }
}

void make_q4(Q4Mat& w, uint32_t rows, uint32_t cols, std::mt19937& rng) {
    w.rows = rows; w.cols = cols; w.stride = cols / 2 + 16;
    w.qs.resize(static_cast<size_t>(rows) * w.stride);
    for (auto& b : w.qs) b = static_cast<uint8_t>(rng());
    std::uniform_real_distribution<float> ud(0.001f, 0.02f), um(-0.15f, 0.0f);
    w.dm.resize(static_cast<size_t>(rows) * (cols / 32));
    for (auto& v : w.dm) v = f32_to_f16_rne(ud(rng)) | (static_cast<uint32_t>(f32_to_f16_rne(um(rng))) << 16);
}

void make_act(Act& x, uint32_t M, uint32_t cols, std::mt19937& rng) {
    x.M = M; x.cols = cols;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> v(cols);
    x.q.resize(static_cast<size_t>(M) * cols);
    x.d.resize(static_cast<size_t>(M) * cols / 32);
    x.s.resize(static_cast<size_t>(M) * cols / 32);
    for (uint32_t m = 0; m < M; ++m) {
        for (auto& e : v) e = nd(rng) * ((rng() % 50 == 0) ? 8.0f : 1.0f);
        for (uint32_t b = 0; b < cols / 32; ++b) {
            float amax = 0.0f, sum = 0.0f;
            for (int i = 0; i < 32; ++i) { amax = std::fmax(amax, std::fabs(v[b * 32 + i])); sum += v[b * 32 + i]; }
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            for (int i = 0; i < 32; ++i) x.q[static_cast<size_t>(m) * cols + b * 32 + i] =
                static_cast<int8_t>(std::max(-127, std::min(127, rn_even(v[b * 32 + i] * inv))));
            x.d[m * (cols / 32) + b] = amax / 127.0f;
            x.s[m * (cols / 32) + b] = sum;
        }
    }
}

} // namespace

int main() {
    std::mt19937 rng(31);
    // 320 = 5 K-tiles (odd -> both buffer parities), 512 = 8 (even); tails in rows (130 % 64) and tokens (70 % 128).
    struct Shape { uint32_t rows, cols, M; };
    for (const Shape sh : {Shape{130, 320, 70}, Shape{96, 512, 140}}) {
        Q4Mat w; Act x;
        make_q4(w, sh.rows, sh.cols, rng);
        make_act(x, sh.M, sh.cols, rng);
        std::vector<float> y;
        emulate_db(w, x, y);
        double max_rel_mag = 0.0, max_rel_elem = 0.0;
        const uint32_t nb = sh.cols / 32;
        for (uint32_t m = 0; m < sh.M; ++m) {
            for (uint32_t r = 0; r < sh.rows; ++r) {
                const float t = y[static_cast<size_t>(m) * sh.rows + r];
                const float s = seq_order(w, x, r, m);
                VJ_CHECK(std::memcmp(&t, &s, 4) == 0);   // pipeline == documented sequential order, bit for bit
                const double d = dbl_ref(w, x, r, m);
                double mag = 0.0;
                for (uint32_t b = 0; b < nb; ++b)
                    mag += std::fabs(static_cast<double>(wd_of(w, r, b)) * x.d[m * nb + b] * block_dp(w, x, r, m, b)) +
                           std::fabs(static_cast<double>(wm_of(w, r, b)) * x.s[m * nb + b]);
                max_rel_mag = std::max(max_rel_mag, std::fabs(t - d) / std::max(mag, 1e-30));
                max_rel_elem = std::max(max_rel_elem, std::fabs(t - d) / std::max(std::fabs(d), 1e-6));
            }
        }
        std::printf("[w4a8 %ux%u M=%u nkt=%u] pipeline==sequential bitwise; vs double: max_rel_err %.2e (scale-normalised %.2e)\n",
                    sh.rows, sh.cols, sh.M, sh.cols / 64, max_rel_elem, max_rel_mag);
        VJ_CHECK(max_rel_mag < 1e-3);   // runbook criterion: max_rel_err < 1e-3
    }
    std::printf("test_prefill_w4a8: double-buffered pipeline parity (odd/even K-tiles, tails) OK\nPASS\n");
    return 0;
}
