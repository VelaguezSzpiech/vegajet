// SPDX-License-Identifier: AGPL-3.0-only
// Timing and bit parity of Q8 GEMV code objects with the vj_gemv_q8_fused ABI (ops/gemv_q8_fused.hpp).
// Run only under gpuq. Usage: vj_m5n_gemv_bench ROWS:RG[,ROWS:RG...] M[,M...] ref.hsaco [cand.hsaco ...]
// Every code object is compared bit for bit against the first one. Cols = 3072, random weights.
// Build: hipcc -O2 -std=c++17 -I. tools/m5n/vj_m5n_gemv_bench.cpp -o vj_m5n_gemv_bench
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ops/gemv_q8_fused.hpp"
using vegajet::ops::GemvQ8FusedKA;

#define HIP(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::printf("HIP error %s at line %d\n", hipGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

static std::vector<std::pair<uint32_t, uint32_t>> parse(const char* s) {
    std::vector<std::pair<uint32_t, uint32_t>> v;
    while (s && *s) {
        char* e;
        const uint32_t a = std::strtoul(s, &e, 10);
        uint32_t b = 0;
        if (*e == ':') b = std::strtoul(e + 1, &e, 10);
        v.emplace_back(a, b);
        s = *e ? e + 1 : e;
    }
    return v;
}

int main(int argc, char** argv) {
    if (argc < 4) return std::printf("usage: %s ROWS:RG,.. M,.. ref.hsaco [cand.hsaco ..]\n", argv[0]), 2;
    const uint32_t K = 3072, kMaxRows = 24576;
    void *wq, *wd, *x, *y;
    HIP(hipMalloc(&wq, size_t(kMaxRows) * K));
    HIP(hipMalloc(&wd, size_t(kMaxRows) * (K / 32) * 2));
    HIP(hipMalloc(&x, 4 * K * 4));
    HIP(hipMalloc(&y, size_t(4) * kMaxRows * 4));
    {
        std::vector<int8_t> q(size_t(kMaxRows) * K);
        for (size_t i = 0; i < q.size(); ++i) q[i] = static_cast<int8_t>(int((i * 2654435761u >> 9) % 255) - 127);
        std::vector<uint16_t> d(size_t(kMaxRows) * (K / 32));
        for (size_t i = 0; i < d.size(); ++i) d[i] = static_cast<uint16_t>(0x1C00 | ((i * 2654435761u >> 7) & 1023));
        std::vector<float> xs(4 * K);
        for (size_t i = 0; i < xs.size(); ++i) xs[i] = float(int((i * 40503u) % 2001) - 1000) * 1e-3f;
        HIP(hipMemcpy(wq, q.data(), q.size(), hipMemcpyHostToDevice));
        HIP(hipMemcpy(wd, d.data(), d.size() * 2, hipMemcpyHostToDevice));
        HIP(hipMemcpy(x, xs.data(), xs.size() * 4, hipMemcpyHostToDevice));
    }
    const auto shapes = parse(argv[1]);
    const auto ms = parse(argv[2]);
    std::vector<std::vector<float>> ref;
    for (int c = 3; c < argc; ++c) {
        hipModule_t mod;
        hipFunction_t f;
        HIP(hipModuleLoad(&mod, argv[c]));
        HIP(hipModuleGetFunction(&f, mod, "vj_gemv_q8_fused"));
        size_t idx = 0;
        for (const auto& m : ms)
            for (const auto& s : shapes) {
                const uint32_t M = m.first, rows = s.first, rg = s.second;
                GemvQ8FusedKA k{};
                k.x = reinterpret_cast<uint64_t>(x);
                k.wq[0] = reinterpret_cast<uint64_t>(wq);
                k.wd[0] = reinterpret_cast<uint64_t>(wd);
                k.y[0] = reinterpret_cast<uint64_t>(y);
                k.rows[0] = rows;
                k.y_stride[0] = rows;
                k.cols = K;
                k.x_stride = K;
                k.m = M;
                k.nseg = 1;
                k.rg = rg;
                k.scale = 1.0f;
                const uint32_t rpg = vegajet::ops::gemv_q8_fused_rows_per_group(K), wgs = (rows + rpg * rg - 1) / (rpg * rg);
                k.wg_end[0] = wgs;
                void* params[] = {&k};
                auto run = [&] {
                    HIP(hipModuleLaunchKernel(f, wgs, 1, 1, 256, 1, 1,
                                              vegajet::ops::gemv_q8_fused_lds_bytes(M, K), nullptr, params, nullptr));
                };
                HIP(hipMemset(y, 0, size_t(M) * rows * 4));
                run();
                std::vector<float> out(size_t(M) * rows);
                HIP(hipMemcpy(out.data(), y, out.size() * 4, hipMemcpyDeviceToHost));
                const char* parity = "ref";
                if (c == 3) ref.push_back(out);
                else parity = std::memcmp(out.data(), ref[idx].data(), out.size() * 4) == 0 ? "bit-exact" : "DIFFERS";
                ++idx;
                hipEvent_t a, b;
                HIP(hipEventCreate(&a));
                HIP(hipEventCreate(&b));
                std::vector<double> t;
                for (int batch = 0; batch < 6; ++batch) {
                    HIP(hipEventRecord(a, nullptr));
                    for (int i = 0; i < 100; ++i) run();
                    HIP(hipEventRecord(b, nullptr));
                    HIP(hipEventSynchronize(b));
                    float e = 0;
                    HIP(hipEventElapsedTime(&e, a, b));
                    if (batch) t.push_back(10.0 * e);
                }
                std::sort(t.begin(), t.end());
                HIP(hipEventDestroy(a));
                HIP(hipEventDestroy(b));
                const double us = t[t.size() / 2], bytes = double(rows) * (K + K / 16);
                std::printf("%-28s M=%u rows=%5u rg=%2u wgs=%4u  %7.2f us  %6.0f GB/s  %s\n", argv[c], M, rows, rg, wgs,
                            us, bytes / us / 1e3, parity);
            }
    }
    return 0;
}
