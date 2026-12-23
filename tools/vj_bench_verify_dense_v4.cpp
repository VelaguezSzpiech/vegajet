// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only: run under the rig queue with one visible card.
#include "ops/kernels/vj_ds41_verify_dense_v4.hpp"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
namespace v3 = vjdensev3;
namespace v4 = vjdensev4;
#define HIP(call)                                                                                                      \
    do {                                                                                                               \
        auto err = (call);                                                                                             \
        if (err != hipSuccess) {                                                                                       \
            std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(err));                                           \
            std::exit(2);                                                                                              \
        }                                                                                                              \
    } while (0)

struct Buffer {
    void* ptr{};
    explicit Buffer(size_t bytes) { HIP(hipMalloc(&ptr, bytes)); }
    ~Buffer() { HIP(hipFree(ptr)); }
    uint64_t va() const { return reinterpret_cast<uintptr_t>(ptr); }
};
struct Shape {
    const char* name;
    uint32_t rows, cols, fmt, second;
    bool fuse;
};
int main(int argc, char** argv) {
    HIP(hipSetDevice(0));
    const std::string dir = argc > 1 ? argv[1] : VJ_HSACO_DIR;
    hipModule_t modules[2];
    HIP(hipModuleLoad(&modules[0], (dir + "/" + v3::kObject).c_str()));
    HIP(hipModuleLoad(&modules[1], (dir + "/" + v4::kObject).c_str()));
    hipEvent_t start, stop;
    HIP(hipEventCreate(&start));
    HIP(hipEventCreate(&stop));
    constexpr size_t capacity = 25600 * 6144;
    Buffer w(capacity), ws(capacity / 16), x(6 * 8192 * 4), xs(6 * 256 * 8), y(6 * 25600 * 4);
    // Vary both codes and finite scales to expose plane/stride errors.
    std::vector<uint32_t> codes(capacity / 4);
    uint32_t seed = 41;
    for (auto& c : codes) {
        seed = seed * 1664525u + 1013904223u;
        c = seed;
    }
    HIP(hipMemcpy(w.ptr, codes.data(), capacity, hipMemcpyHostToDevice));
    std::vector<uint16_t> scales(capacity / 32);
    for (size_t i = 0; i < scales.size(); ++i)
        scales[i] = uint16_t(0x2400 + (codes[i] >> 21));
    HIP(hipMemcpy(ws.ptr, scales.data(), scales.size() * 2, hipMemcpyHostToDevice));
    std::vector<float> act_scales(6 * 256 * 2);
    for (size_t i = 0; i < act_scales.size(); ++i)
        act_scales[i] = float(1 + (codes[i] >> 24)) / 32768;
    HIP(hipMemcpy(xs.ptr, act_scales.data(), act_scales.size() * 4, hipMemcpyHostToDevice));
    std::vector<float> raw(6 * 8192);
    for (size_t i = 0; i < raw.size(); ++i)
        raw[i] = float(int(codes[i] >> 24) - 128) / 128;
    constexpr Shape shapes[] = {
        {"wo_b", 5120, 2816, v3::kW4A4, 0, true},      {"wo_b", 5120, 2560, v3::kW4A4, 0, true},
        {"wq_b", 2112, 1280, v3::kW4A4, 0, false},     {"wq_b", 11264, 1280, v3::kW4A4, 0, false},
        {"wq_b", 10240, 1280, v3::kW4A4, 0, false},    {"wo_b", 5120, 2816, v3::kW4A4, 0, false},
        {"qkv", 1280, 5120, v3::kW4A8, 576, false},    {"qkv", 1280, 5120, v3::kQ8, 576, false},
        {"engram_kv", 25600, 6144, v3::kQ8, 0, false}, {"engram_kv", 25600, 6144, v3::kW4A8, 0, false}};
    for (uint32_t m : {6u, 4u})
        for (auto s : shapes) {
            const auto n = s.rows, k = s.cols, f = s.fmt, total = n + s.second;
            HIP(hipMemcpy(x.ptr, s.fuse ? static_cast<void*>(raw.data()) : static_cast<void*>(codes.data()),
                          raw.size() * 4, hipMemcpyHostToDevice));
            v3::Args a{w.va(),
                       ws.va(),
                       x.va(),
                       s.fuse ? 0 : xs.va(),
                       y.va(),
                       n,
                       k,
                       f,
                       s.fuse ? v3::kFuseQ : 0u,
                       m,
                       s.fuse           ? k * 4
                       : f == v3::kW4A4 ? k / 2
                                        : k,
                       s.fuse ? 0u : k / (f == v3::kW4A4 ? 4 : 8),
                       total * 4};
            v3::DualArgs d{a.w,
                           a.ws,
                           a.w + n * (f == v3::kQ8 ? k : k / 2),
                           a.ws + n * k / 16,
                           a.x,
                           a.xs,
                           a.y,
                           a.y + n * 4,
                           n,
                           s.second,
                           k,
                           f,
                           a.flags,
                           m,
                           a.x_tok_bytes,
                           a.xs_tok_bytes,
                           total * 4,
                           total * 4};
            if (!(s.second ? v3::dual_compatible(d) : v3::compatible(a))) return 3;
            std::vector<float> ref(m * total), got(ref);
            float us[2];
            for (int ver : {0, 1}) {
                const auto sym = s.second ? (ver ? v4::dual_symbol(m) : v3::dual_symbol(m))
                                          : (ver ? v4::symbol(m, f) : v3::symbol(m, f));
                hipFunction_t fn;
                HIP(hipModuleGetFunction(&fn, modules[ver], sym));
                const auto nt = ver ? v4::threads(total) : v3::kThreads;
                const auto grid = s.second ? (ver ? v4::dual_grid(n, s.second) : v3::dual_grid(n, s.second))
                                           : (ver ? v4::grid(n) : v3::grid(n));
                size_t bytes = s.second ? sizeof d : sizeof a;
                void* args = s.second ? static_cast<void*>(&d) : static_cast<void*>(&a);
                void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes,
                                 HIP_LAUNCH_PARAM_END};
                auto launch = [&] { HIP(hipModuleLaunchKernel(fn, grid, 1, 1, nt, 1, 1, 0, nullptr, nullptr, extra)); };
                HIP(hipMemset(y.ptr, 0xff, got.size() * 4));
                launch();
                HIP(hipEventRecord(start));
                constexpr int reps = 32;
                for (int i = 0; i < reps; ++i)
                    launch();
                HIP(hipEventRecord(stop));
                HIP(hipEventSynchronize(stop));
                HIP(hipEventElapsedTime(&us[ver], start, stop));
                us[ver] *= 1000.f / reps;
                HIP(hipMemcpy((ver ? got : ref).data(), y.ptr, got.size() * 4, hipMemcpyDeviceToHost));
            }
            for (size_t i = 0; i < got.size(); ++i)
                if (!std::isfinite(got[i]) || std::memcmp(&ref[i], &got[i], 4)) {
                    std::fprintf(stderr, "%s M%u fmt%u at %zu: %a != %a\n", s.name, m, f, i, ref[i], got[i]);
                    return 1;
                }
            std::printf("%s %u+%ux%u M%u fmt%u fuse%d exact v3 %.2f us v4 %.2f us %.3fx\n", s.name, n, s.second, k, m,
                        f, s.fuse, us[0], us[1], us[0] / us[1]);
        }
    HIP(hipEventDestroy(start));
    HIP(hipEventDestroy(stop));
    for (auto mod : modules)
        HIP(hipModuleUnload(mod));
}
