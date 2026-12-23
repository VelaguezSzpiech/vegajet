// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <hip/hip_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace vjrawbench {
inline constexpr unsigned kLayers = 40, kWarmup = 4, kRepeats = 128;
inline void check(hipError_t error) {
    if (error == hipSuccess) return;
    std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(error));
    std::exit(1);
}
struct Buffer {
    void* ptr{};
    explicit Buffer(size_t bytes) { check(hipMalloc(&ptr, bytes)); }
    ~Buffer() { check(hipFree(ptr)); }
    Buffer(const Buffer&) = delete;
    operator uint64_t() const { return reinterpret_cast<uint64_t>(ptr); }
    void upload(const void* image, size_t n) { check(hipMemcpy(ptr, image, n, hipMemcpyHostToDevice)); }
    std::vector<uint8_t> download(size_t n) const {
        std::vector<uint8_t> image(n);
        check(hipMemcpy(image.data(), ptr, n, hipMemcpyDeviceToHost));
        return image;
    }
};
struct Kernel {
    hipModule_t module{};
    hipFunction_t fn{};
    unsigned blocks, threads;
    Kernel(const std::string& path, const char* symbol, unsigned b, unsigned t) : blocks(b), threads(t) {
        check(hipModuleLoad(&module, path.c_str()));
        check(hipModuleGetFunction(&fn, module, symbol));
    }
    ~Kernel() { check(hipModuleUnload(module)); }
    Kernel(const Kernel&) = delete;
    template <class Args> void operator()(Args& a, size_t bytes = sizeof(Args)) const {
        void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &a, HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes, HIP_LAUNCH_PARAM_END};
        check(hipModuleLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, nullptr, nullptr, extra));
    }
};
template <class Sweep> double measure(Sweep sweep) {
    hipEvent_t start{}, stop{};
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    for (unsigned i = 0; i < kWarmup; ++i) sweep(i);
    check(hipEventRecord(start, nullptr));
    for (unsigned i = 0; i < kRepeats; ++i) sweep(kWarmup + i);
    check(hipEventRecord(stop, nullptr));
    check(hipEventSynchronize(stop));
    float elapsed{};
    check(hipEventElapsedTime(&elapsed, start, stop));
    check(hipEventDestroy(stop));
    check(hipEventDestroy(start));
    return double(elapsed) / kRepeats;
}
inline void print(const char* variant, double ms) {
    std::printf("%s: %.3f us/layer, %.4f ms/40 layers\n", variant, ms * 1000 / kLayers, ms);
}
}
