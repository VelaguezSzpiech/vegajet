// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity gate for ops/kernels/vj_ds41_router_gemv.hip.
//
// Runs the exact 256-thread / 64-lane-wave reduction order of the device kernel (shared
// host/device scalar helpers) for both weight images (lossless BF16 and FP32) and compares
// fr[dim] and lg[n_experts] against an independent fp64 reference over the decoded weights.
// Requires relL2 < 1e-5 for n_experts = 24, 136, 384 at DS41 dim = 5120.
#include "ops/kernels/vj_ds41_router_gemv.hip"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace vegajet::ds41rg;

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(next() & 0xFFFFFFu) / static_cast<float>(0xFFFFFFu);
    }
};

double rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / (den > 0.0 ? den : 1.0));
}

void wave_reduce64(const float in[256], float out[4]) {
    for (uint32_t w = 0; w < 4u; ++w) {
        float a[64];
        for (uint32_t l = 0; l < 64u; ++l) a[l] = in[w * 64u + l];
        for (uint32_t off = 32u; off != 0u; off >>= 1) {
            float b[64];
            for (uint32_t l = 0; l < 64u; ++l) b[l] = a[l] + a[l ^ off];
            for (uint32_t l = 0; l < 64u; ++l) a[l] = b[l];
        }
        out[w] = a[0];
    }
}

// Mirrors vegajet::ds41rg::dev::body: 256 threads per workgroup, coalesced 4-column
// RMS / normalisation groups, bf16 8-column (128-bit) or f32 4-column (128-bit) row
// groups, and the kernel's wave reduction / 4-wave sum order.
void sim_kernel(const std::vector<float>& x, const std::vector<float>& gamma, const std::vector<uint8_t>& wimg,
                uint32_t dim, uint32_t rows, bool bf16, std::vector<float>& fr, std::vector<float>& lg) {
    float acc[256] = {};
    const uint32_t groups4 = dim >> 2;
    for (uint32_t p = 0; p < 5u; ++p) {
        for (uint32_t tid = 0; tid < 256u; ++tid) {
            const uint32_t g = tid + p * 256u;
            if (g < groups4) {
                for (uint32_t k = 0; k < 4u; ++k) {
                    const uint32_t c = g * 4u + k;
                    acc[tid] = rg_dot_fma(x[c], x[c], acc[tid]);
                }
            }
        }
    }
    float wave_sum[4];
    wave_reduce64(acc, wave_sum);
    const float total = (wave_sum[0] + wave_sum[1]) + (wave_sum[2] + wave_sum[3]);
    const float inv = rg_rms_inv(total, dim, 1e-20f);
    fr.resize(dim);
    for (uint32_t c = 0; c < dim; ++c) fr[c] = rg_norm_elem(x[c], inv, gamma[c]);

    lg.resize(rows);
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(wimg.data());
    const float* w32 = reinterpret_cast<const float*>(wimg.data());
    for (uint32_t r = 0; r < rows; ++r) {
        float a[256] = {};
        const uint64_t base = static_cast<uint64_t>(r) * dim;
        if (bf16) {
            const uint32_t groups8 = dim >> 3;
            for (uint32_t p = 0; p < 3u; ++p) {
                for (uint32_t tid = 0; tid < 256u; ++tid) {
                    const uint32_t g = tid + p * 256u;
                    if (g >= groups8) continue;
                    float s = a[tid];
                    for (uint32_t k = 0; k < 8u; ++k) {
                        const uint32_t c = g * 8u + k;
                        s = rg_dot_fma(rg_bf16_to_f32(w16[base + c]), fr[c], s);
                    }
                    a[tid] = s;
                }
            }
        } else {
            for (uint32_t p = 0; p < 5u; ++p) {
                for (uint32_t tid = 0; tid < 256u; ++tid) {
                    const uint32_t g = tid + p * 256u;
                    if (g >= groups4) continue;
                    float s = a[tid];
                    for (uint32_t k = 0; k < 4u; ++k) {
                        const uint32_t c = g * 4u + k;
                        s = rg_dot_fma(w32[base + c], fr[c], s);
                    }
                    a[tid] = s;
                }
            }
        }
        float wsum[4];
        wave_reduce64(a, wsum);
        lg[r] = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3]);
    }
}

void run_case(uint32_t rows, bool bf16) {
    constexpr uint32_t kDim = 5120u;
    Rng rx(0x5151u + rows * 17u + (bf16 ? 1u : 0u));
    Rng rg(0x9292u + rows * 13u);
    Rng rw(0x1234u + rows * 7u + (bf16 ? 3u : 0u));
    std::vector<float> x(kDim), gamma(kDim);
    for (uint32_t i = 0; i < kDim; ++i) {
        x[i] = rx.uniform(-2.0f, 2.0f);
        gamma[i] = rg.uniform(0.5f, 1.5f);
    }
    // Weight image: f32 source copy, or the lossless BF16 image the engine builds
    // (take the top 16 bits of each finite f32, exactly as VmEngine packs bf16_exact).
    std::vector<float> wdec(static_cast<size_t>(rows) * kDim);
    std::vector<uint8_t> wimg(static_cast<size_t>(rows) * kDim * (bf16 ? 2u : 4u));
    uint16_t* w16 = reinterpret_cast<uint16_t*>(wimg.data());
    float* w32 = reinterpret_cast<float*>(wimg.data());
    for (size_t i = 0; i < wdec.size(); ++i) {
        const float v = rw.uniform(-1.0f, 1.0f);
        if (bf16) {
            uint32_t u;
            std::memcpy(&u, &v, 4);
            const uint16_t h = static_cast<uint16_t>(u >> 16);
            w16[i] = h;
            wdec[i] = rg_bf16_to_f32(h);
        } else {
            w32[i] = v;
            wdec[i] = v;
        }
    }

    std::vector<float> fr, lg;
    sim_kernel(x, gamma, wimg, kDim, rows, bf16, fr, lg);

    // Independent fp64 reference: exact RMS norm and exact row dot over decoded weights.
    double ss = 0.0;
    for (uint32_t i = 0; i < kDim; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(kDim) + 1e-20);
    std::vector<double> fr_ref(kDim), lg_ref(rows);
    for (uint32_t i = 0; i < kDim; ++i)
        fr_ref[i] = static_cast<double>(x[i]) * inv * static_cast<double>(gamma[i]);
    for (uint32_t r = 0; r < rows; ++r) {
        double s = 0.0;
        const size_t base = static_cast<size_t>(r) * kDim;
        for (uint32_t c = 0; c < kDim; ++c) s += static_cast<double>(wdec[base + c]) * fr_ref[c];
        lg_ref[r] = s;
    }
    const double fr_l2 = rel_l2(fr, fr_ref);
    const double lg_l2 = rel_l2(lg, lg_ref);
    std::printf("router_gemv n_experts=%u %s: fr relL2=%.3e lg relL2=%.3e\n", rows, bf16 ? "bf16" : "f32",
                fr_l2, lg_l2);
    VJ_CHECK(fr_l2 < 1e-5);
    VJ_CHECK(lg_l2 < 1e-5);
}

}  // namespace

int main() {
    VJ_CHECK(vegajet::ds41rg::rg_bf16_to_f32(0x3f80u) == 1.0f);
    VJ_CHECK(vegajet::ds41rg::rg_bf16_to_f32(0xc000u) == -2.0f);
    for (uint32_t rows : {24u, 136u, 384u}) {
        run_case(rows, true);
        run_case(rows, false);
    }
    std::puts("test_ds41_router_gemv: PASS");
    return 0;
}
