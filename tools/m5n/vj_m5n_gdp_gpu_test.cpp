// SPDX-License-Identifier: AGPL-3.0-only
// GPU parity and timing of the Mistral 5 Nano GDP kernels against core/m5n_gdp_reference.hpp (random data).
// Run only under gpuq. Usage: vj_m5n_gdp_gpu_test <vj_m5n_gdp.hsaco> <vj_gemv_q8_fused.hsaco> [nh=8]
// Build: hipcc -O2 -std=c++17 -I. tools/m5n/vj_m5n_gdp_gpu_test.cpp -o vj_m5n_gdp_gpu_test
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ops/gemv_q8_fused.hpp"
#include "ops/kernels/vj_m5n_gdp_abi.hpp"
#include "tests/m5n_gdp_fixture.hpp"

using namespace m5n_fixture;
using vegajet::m5n::GdpKA;
using vegajet::ops::GemvQ8FusedKA;

#define HIP(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::printf("HIP error %s at line %d\n", hipGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

template <class T>
static uint64_t upload(const std::vector<T>& v) {
    void* p = nullptr;
    HIP(hipMalloc(&p, v.size() * sizeof(T)));
    HIP(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return reinterpret_cast<uint64_t>(p);
}
static uint64_t alloc(size_t bytes, int fill = 0) {
    void* p = nullptr;
    HIP(hipMalloc(&p, bytes));
    HIP(hipMemset(p, fill, bytes));
    return reinterpret_cast<uint64_t>(p);
}
template <class T>
static std::vector<T> download(uint64_t p, size_t n) {
    std::vector<T> v(n);
    HIP(hipMemcpy(v.data(), reinterpret_cast<void*>(p), n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
}

static hipFunction_t g_step, g_prep, g_recur, g_finish, g_gemv, g_step4, g_hnorm;

template <class A>
static void launch(hipFunction_t f, A a, uint32_t gx, uint32_t gy = 1, uint32_t lds = 0) {
    void* params[] = {&a};
    HIP(hipModuleLaunchKernel(f, gx, gy, 1, 256, 1, 1, lds, nullptr, params, nullptr));
}

static double max_rel(const std::vector<float>& got, const float* want) {
    double worst = 0, scale = 1e-30;
    for (size_t i = 0; i < got.size(); ++i) scale = std::max(scale, double(std::fabs(want[i])));
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) return INFINITY;
        worst = std::max(worst, double(std::fabs(got[i] - want[i])));
    }
    return worst / scale;
}

// Microseconds per repetition of body(): events around `reps` back-to-back repetitions, median of 7 batches.
template <class F>
static double time_us(uint32_t reps, F body) {
    hipEvent_t a, b;
    HIP(hipEventCreate(&a));
    HIP(hipEventCreate(&b));
    std::vector<double> t;
    for (int batch = 0; batch < 8; ++batch) {
        HIP(hipEventRecord(a, nullptr));
        for (uint32_t i = 0; i < reps; ++i) body(i);
        HIP(hipEventRecord(b, nullptr));
        HIP(hipEventSynchronize(b));
        float ms = 0;
        HIP(hipEventElapsedTime(&ms, a, b));
        if (batch) t.push_back(1000.0 * ms / reps);  // batch 0 warms clocks and caches
    }
    std::sort(t.begin(), t.end());
    HIP(hipEventDestroy(a));
    HIP(hipEventDestroy(b));
    return t[t.size() / 2];
}

int main(int argc, char** argv) {
    if (argc < 3) return std::printf("usage: %s gdp.hsaco gemv.hsaco [nh]\n", argv[0]), 2;
    const uint32_t nh = argc > 3 ? std::atoi(argv[3]) : 8, dim = 3072, T = 40, C = 512;
    hipModule_t m1, m2;
    HIP(hipModuleLoad(&m1, argv[1]));
    HIP(hipModuleLoad(&m2, argv[2]));
    HIP(hipModuleGetFunction(&g_step, m1, "vj_m5n_gdp_step"));
    HIP(hipModuleGetFunction(&g_prep, m1, "vj_m5n_gdp_prep"));
    HIP(hipModuleGetFunction(&g_recur, m1, "vj_m5n_gdp_recur"));
    HIP(hipModuleGetFunction(&g_finish, m1, "vj_m5n_gdp_finish"));
    HIP(hipModuleGetFunction(&g_gemv, m2, "vj_gemv_q8_fused"));

    HIP(hipModuleGetFunction(&g_step4, m1, "vj_m5n_gdp_step4"));
    HIP(hipModuleGetFunction(&g_hnorm, m2, "vj_gemv_q8_fused_hnorm"));

    Fixture f(nh, dim, C, 11);
    std::vector<float> want(size_t(T) * nh * kV);
    GdpState ref(nh);
    gdp_reference(f.w, ref, f.proj.data(), f.proj_stride, f.x.data(), 0, T, want.data());

    GdpKA a{};
    a.w_decay = upload(f.w.w_decay);
    a.w_decay_d = upload(f.w.w_decay_d);
    a.w_beta = upload(f.w.w_beta);
    a.w_beta_d = upload(f.w.w_beta_d);
    a.dt_bias = upload(f.w.dt_bias);
    a.neg_exp_a = upload(f.w.neg_exp_a);
    a.conv_w = upload(f.w.conv_w);
    a.o_norm = upload(f.w.o_norm);
    a.conv_ring = alloc(ref.conv_ring.size() * 4, 0xFF);  // NaN: a fresh sequence must not read it
    a.s_ring = alloc(ref.s_ring.size() * 4, 0xFF);
    a.rec = alloc(size_t(C) * nh * vegajet::m5n::kGdpRecElems * 4);
    a.nh = nh;
    a.dim = dim;
    a.proj_stride = f.proj_stride;
    a.x_stride = dim;
    a.out_stride = nh * kV;
    const uint64_t proj = upload(f.proj), x = upload(f.x), out = alloc(size_t(C) * nh * kV * 4);
    auto at = [&](uint32_t pos, uint32_t m) {
        a.pos = pos;
        a.m = m;
        a.proj = proj + uint64_t(pos % C) * f.proj_stride * 4;
        a.x = x + uint64_t(pos % C) * dim * 4;
        a.out = out + uint64_t(pos % C) * nh * kV * 4;
    };
    auto chunk = [&](uint32_t pos, uint32_t c) {
        at(pos, c);
        launch(g_prep, a, nh, c);
        launch(g_recur, a, nh, 1, 0);
        launch(g_finish, a, nh, c);
    };
    auto check = [&](const char* name) {
        const auto got = download<float>(out, want.size());
        const double e = max_rel(got, want.data());
        std::printf("%-22s max rel err %.3g %s\n", name, e, e < 1e-4 ? "PASS" : "FAIL");
        if (!(e < 1e-4) && !std::getenv("VJ_GDP_TIME_ONLY")) std::exit(1);
        return got;
    };

    for (uint32_t p = 0; p < T; ++p) { at(p, 1); launch(g_step, a, nh); }
    const auto one = check("step M=1");
    for (uint32_t p = 0; p < T; p += 4) { at(p, 4); launch(g_step, a, nh); }
    const auto four = check("step M=4");
    std::printf("M=4 vs M=1 bit-identical: %s\n",
                std::memcmp(one.data(), four.data(), one.size() * 4) == 0 ? "yes" : "NO");
    chunk(0, T);
    const auto ch = check("chunk");
    std::printf("chunk vs M=1 bit-identical: %s\n",
                std::memcmp(one.data(), ch.data(), one.size() * 4) == 0 ? "yes" : "no");
    const auto st = download<float>(a.s_ring + uint64_t(T % kRing) * nh * kStateElems * 4, size_t(nh) * kStateElems);
    std::printf("final state            max rel err %.3g\n",
                max_rel(st, &ref.s_ring[size_t(T % kRing) * nh * kStateElems]));
    // speculative rollback: 2 of 4 drafts accepted
    chunk(0, 20);
    std::vector<float> bad(f.proj.begin() + 20 * f.proj_stride, f.proj.begin() + 24 * f.proj_stride);
    for (size_t i = 2 * f.proj_stride; i < bad.size(); ++i) bad[i] = -bad[i];
    at(20, 4);
    a.proj = upload(bad);
    launch(g_step, a, nh);
    for (uint32_t p = 22; p < T; p += 2) { at(p, 2); launch(g_step, a, nh); }
    check("rollback");
    chunk(0, 20);
    at(20, 4);
    a.proj = upload(bad);
    launch(g_prep, a, nh, 4);
    launch(g_recur, a, nh);
    launch(g_finish, a, nh, 4);
    for (uint32_t p = 22; p < T; p += 3) chunk(p, 3);
    check("chunked verify rollback");

    // 4-way split step: the RMSNorm it omits is applied here (parity) or by the hnorm GEMV (timing).
    for (uint32_t mm : {1u, 4u}) {
        HIP(hipMemset(reinterpret_cast<void*>(a.s_ring), 0xFF, ref.s_ring.size() * 4));
        for (uint32_t p = 0; p < T; p += mm) { at(p, mm); launch(g_step4, a, nh, 4); }
        auto got = download<float>(out, want.size());
        for (size_t h = 0; h < size_t(T) * nh; ++h) {
            float* row = &got[h * kV];
            float ss = 0.0f;
            for (uint32_t j = 0; j < kV; ++j) ss += row[j] * row[j];
            const float inv = 1.0f / std::sqrt(ss / kV + 1e-5f);
            for (uint32_t j = 0; j < kV; ++j) row[j] *= inv * f.w.o_norm[(h % nh) * kV + j];
        }
        const double e = max_rel(got, want.data());
        std::printf("split step M=%u        max rel err %.3g %s\n", mm, e, e < 1e-4 ? "PASS" : "FAIL");
        if (!(e < 1e-4) && !std::getenv("VJ_GDP_TIME_ONLY")) std::exit(1);
    }

    // ---- timing (one card) ----
    at(T, 1);
    uint32_t pos = T;
    auto step = [&](uint32_t mm) {
        at(pos, mm);
        launch(g_step, a, nh);
        pos = (pos + mm) % 256u + 8u;
    };
    for (uint32_t mm : {1u, 2u, 4u})
        std::printf("TIME step M=%u: %.2f us\n", mm, time_us(400, [&](uint32_t) { step(mm); }));
    for (uint32_t c : {1u, 4u})
        std::printf("TIME chunked M=%u: %.2f us\n", c, time_us(400, [&](uint32_t) { chunk(1024, c); }));
    for (uint32_t c : {128u, 512u}) {
        const double us = time_us(5, [&](uint32_t) { chunk(1024, c); });
        std::printf("TIME chunk C=%u: %.1f us (%.2f us/token)\n", c, us, us / c);
    }

    // Whole GDP mixer of one layer on one card: projections GEMV (Q8 random weights), core, wo GEMV.
    auto q8w = [&](uint32_t rows) {
        std::vector<int8_t> q(size_t(rows) * 3072);
        std::vector<uint16_t> d(size_t(rows) * 96);
        for (size_t i = 0; i < q.size(); ++i) q[i] = static_cast<int8_t>(int((i * 2654435761u >> 9) % 255) - 127);
        for (size_t i = 0; i < d.size(); ++i) d[i] = static_cast<uint16_t>(0x1C00 | ((i * 2654435761u >> 7) & 1023));
        return std::make_pair(upload(q), upload(d));
    };
    const uint32_t rows[4] = {nh * 128u, nh * 384u, nh * 192u, nh * 64u}, off[4] = {0, nh * 128u, nh * 512u, nh * 704u};
    const uint64_t proj_out = alloc(size_t(4) * nh * kProjPerHead * 4);
    const uint64_t wo_out = alloc(size_t(4) * dim * 4);
    for (uint32_t mm : {1u, 4u}) {
        GemvQ8FusedKA g{};
        g.cols = dim;
        g.x = x;
        g.x_stride = dim;
        g.m = mm;
        g.rg = std::getenv("VJ_GDP_RG") ? std::atoi(std::getenv("VJ_GDP_RG")) : 4;
        g.nseg = 4;
        g.scale = 1.0f;
        uint32_t wgs = 0;
        for (int s = 0; s < 4; ++s) {
            const auto w = q8w(rows[s]);
            g.wq[s] = w.first;
            g.wd[s] = w.second;
            g.y[s] = proj_out + uint64_t(off[s]) * 4;
            g.y_stride[s] = nh * kProjPerHead;
            g.rows[s] = rows[s];
            wgs += (rows[s] + 4u * g.rg - 1u) / (4u * g.rg);
            g.wg_end[s] = wgs;
        }
        GemvQ8FusedKA o{};
        const auto wo = q8w(dim);
        o.cols = nh * kV;
        o.x = out;
        o.x_stride = nh * kV;
        o.m = mm;
        o.rg = 4;
        o.nseg = 1;
        o.scale = 1.0f;
        o.wq[0] = wo.first;
        o.wd[0] = wo.second;
        o.y[0] = wo_out;
        o.y_stride[0] = dim;
        o.rows[0] = dim;
        const uint32_t orpg = vegajet::ops::gemv_q8_fused_rows_per_group(o.cols);
        o.wg_end[0] = (dim + orpg * o.rg - 1u) / (orpg * o.rg);
        // wo reads K = nh*64 columns, a multiple of 32 as the GEMV requires
        const uint32_t glds = vegajet::ops::gemv_q8_fused_lds_bytes(mm, dim);
        const uint32_t olds = vegajet::ops::gemv_q8_fused_lds_bytes(mm, o.cols);
        const double proj_us = time_us(100, [&](uint32_t) { launch(g_gemv, g, wgs, 1, glds); });
        const double wo_us = time_us(100, [&](uint32_t) { launch(g_gemv, o, o.wg_end[0], 1, olds); });
        // hnorm wo GEMV: bit/tolerance check against (host RMSNorm, then the plain GEMV), and the split chain
        {
            at(T, mm);
            a.proj = proj_out;
            a.x = x;
            a.out = out;
            launch(g_gemv, g, wgs, 1, glds);
            launch(g_step4, a, nh, 4);
            void* hp[] = {&o, &a.o_norm};
            auto wo_hn = [&] {
                HIP(hipModuleLaunchKernel(g_hnorm, o.wg_end[0], 1, 1, 256, 1, 1, olds, nullptr, hp, nullptr));
            };
            wo_hn();
            const auto y_hn = download<float>(wo_out, size_t(mm) * dim);
            auto pre = download<float>(out, size_t(mm) * nh * kV);
            for (size_t h = 0; h < size_t(mm) * nh; ++h) {
                float* row = &pre[h * kV];
                float ss = 0.0f;
                for (uint32_t j = 0; j < kV; ++j) ss += row[j] * row[j];
                const float inv = 1.0f / std::sqrt(ss / kV + 1e-5f);
                for (uint32_t j = 0; j < kV; ++j) row[j] = row[j] * inv * f.w.o_norm[(h % nh) * kV + j];
            }
            HIP(hipMemcpy(reinterpret_cast<void*>(out), pre.data(), pre.size() * 4, hipMemcpyHostToDevice));
            launch(g_gemv, o, o.wg_end[0], 1, olds);
            const auto y_ref = download<float>(wo_out, size_t(mm) * dim);
            const double e = max_rel(y_hn, y_ref.data());
            std::printf("hnorm GEMV M=%u vs host norm + GEMV: max rel err %.3g, bit-identical %s\n", mm, e,
                        std::memcmp(y_hn.data(), y_ref.data(), y_ref.size() * 4) == 0 ? "yes" : "no");
            const double split_us = time_us(100, [&](uint32_t) {
                launch(g_gemv, g, wgs, 1, glds);
                at(T, mm);
                a.proj = proj_out;
                a.x = x;
                a.out = out;
                launch(g_step4, a, nh, 4);
                wo_hn();
            });
            const double s4 = time_us(400, [&](uint32_t) { at(T, mm); a.proj = proj_out; a.x = x; a.out = out; launch(g_step4, a, nh, 4); });
            const double s1 = time_us(400, [&](uint32_t) { at(T, mm); a.proj = proj_out; a.x = x; a.out = out; launch(g_step, a, nh); });
            std::printf("TIME M=%u split: step4 %.2f us (step %.2f), proj+step4+wo_hnorm %.2f us per layer\n", mm, s4, s1,
                        split_us);
        }
        const double all_us = time_us(100, [&](uint32_t) {
            launch(g_gemv, g, wgs, 1, glds);
            at(T, mm);
            a.proj = proj_out;
            a.x = x;
            a.out = out;
            launch(g_step, a, nh);
            launch(g_gemv, o, o.wg_end[0], 1, olds);
        });
        if (const char* ref_path = std::getenv("VJ_GDP_GEMV_REF")) {  // bit parity against another build
            hipModule_t mr;
            hipFunction_t fr;
            HIP(hipModuleLoad(&mr, ref_path));
            HIP(hipModuleGetFunction(&fr, mr, "vj_gemv_q8_fused"));
            const size_t n = size_t(mm) * nh * kProjPerHead;
            launch(g_gemv, g, wgs, 1, glds);
            const auto got = download<float>(proj_out, n);
            launch(fr, g, wgs, 1, glds);
            const auto ref_out = download<float>(proj_out, n);
            std::printf("GEMV M=%u bit-identical to reference build: %s\n", mm,
                        std::memcmp(got.data(), ref_out.data(), n * 4) == 0 ? "yes" : "NO");
        }
        const double bytes = 1e-9 * (size_t(nh) * 768 + 0.0) * (3072 + 192);
        std::printf("TIME M=%u proj GEMV %.2f us (%.0f GB/s), wo GEMV %.2f us, proj+core+wo %.2f us per layer\n", mm,
                    proj_us, 1e6 * bytes / proj_us, wo_us, all_us);
    }
    std::printf("DONE\n");
    return 0;
}
