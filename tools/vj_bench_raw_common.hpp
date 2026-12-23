// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <hip/hip_runtime_api.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace vjrawbench {
constexpr unsigned layers = 40;
inline void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
struct Buffer {
    void* ptr{};
    size_t bytes;
    explicit Buffer(size_t n) : bytes(n) { check(hipMalloc(&ptr, n)); }
    ~Buffer() { (void)hipFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    operator uint64_t() const { return reinterpret_cast<uintptr_t>(ptr); }
    template <class T> void upload(const std::vector<T>& v, size_t off = 0) {
        if (off > bytes || v.size() > (bytes - off) / sizeof(T)) throw std::runtime_error("upload exceeds buffer");
        check(hipMemcpy(static_cast<char*>(ptr) + off, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    void fill(int b) { check(hipMemset(ptr, b, bytes)); }
    std::vector<uint8_t> read() const {
        std::vector<uint8_t> v(bytes);
        check(hipMemcpy(v.data(), ptr, bytes, hipMemcpyDeviceToHost));
        return v;
    }
};
struct Kernel {
    hipModule_t mod{};
    hipFunction_t fn{};
    Kernel(const std::string& dir, const char* object, const char* name) {
        check(hipModuleLoad(&mod, (dir + "/" + object).c_str()));
        const auto err = hipModuleGetFunction(&fn, mod, name);
        if (err != hipSuccess) {
            (void)hipModuleUnload(mod);
            check(err);
        }
    }
    ~Kernel() { (void)hipModuleUnload(mod); }
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;
    template <class Args> void launch(const Args& a, unsigned grid, unsigned wg) const {
        Args args = a;
        size_t bytes = sizeof(args);
        void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes, HIP_LAUNCH_PARAM_END};
        check(hipModuleLaunchKernel(fn, grid, 1, 1, wg, 1, 1, 0, nullptr, nullptr, extra));
    }
};
struct Event {
    hipEvent_t e{};
    Event() { check(hipEventCreate(&e)); }
    ~Event() { (void)hipEventDestroy(e); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};
// Time full 40-layer sweeps with no per-dispatch sync. Cap each arm's timing window;
// loading, parity readbacks and the last in-flight sweep are outside that budget.
template <class Launch> double time(Launch launch, double sec) {
    using Clock = std::chrono::steady_clock;
    Event start, stop;
    double ms = 0;
    unsigned n = 0;
    const auto t = Clock::now();
    do {
        check(hipEventRecord(start.e));
        for (unsigned l = 0; l < layers; ++l) launch(l);
        check(hipEventRecord(stop.e));
        check(hipEventSynchronize(stop.e));
        float m;
        check(hipEventElapsedTime(&m, start.e, stop.e));
        ms += m;
        ++n;
    } while (n < 4096 && std::chrono::duration<double>(Clock::now() - t).count() < sec);
    return ms / n;
}
inline void exact(const Buffer& a, const Buffer& b, const char* what) {
    if (a.read() != b.read()) throw std::runtime_error(std::string("byte parity failed: ") + what);
}
inline void status_ok(const Buffer& b) {
    for (auto v : b.read()) if (v) throw std::runtime_error("nonzero kernel status");
}
inline void result(const char* label, double base, double v2) {
    std::printf("%s: 40 layers %.3f -> %.3f ms (%.2f -> %.2f us/layer), exact output parity\n",
                label, base, v2, base * 1000 / layers, v2 * 1000 / layers);
}
} // namespace vjrawbench
