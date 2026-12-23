// SPDX-License-Identifier: AGPL-3.0-only
// CPU: vj_verify_zero_host_vectors. Card-0 (coordinator only, via rig_queue):
// vj_bench_verify_zero_host <hsaco-directory>. No weights or external data needed.
#include "core/ds41_verify_zero_host.hpp"
#include "core/quant_repacker.hpp"
#include "core/vj_engram_iouring.hpp"
#include "ops/kernels/vj_ds41_verify_seed.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef VJ_ZERO_HOST_HIP
#include <hip/hip_runtime_api.h>
#endif

namespace {
namespace zh = vegajet::vmengine::zerohost;
namespace seed = vjds41seed;
using Bytes = std::vector<uint8_t>;
using Image = std::vector<float>;
constexpr uint32_t cols = 5120, streams = 4, heads = 24, dim = 256, rb = 264;
constexpr uint32_t capacity = 6;

void require(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "%s\n", message); std::exit(1); }
}
void compare(const char* label, const Image& expected, const Image& got) {
    require(expected.size() == got.size(), "size mismatch");
    const auto* a = reinterpret_cast<const uint8_t*>(expected.data());
    const auto* b = reinterpret_cast<const uint8_t*>(got.data());
    for (size_t i = 0; i < expected.size() * sizeof(float); ++i) {
        if (a[i] == b[i]) continue;
        std::fprintf(stderr, "%s: byte %zu expected %02x got %02x\n", label, i, unsigned(a[i]), unsigned(b[i]));
        std::exit(1);
    }
}

#ifdef VJ_ZERO_HOST_HIP
void check(hipError_t st) { require(st == hipSuccess, hipGetErrorString(st)); }
struct Buffer {
    void* ptr{};
    explicit Buffer(size_t bytes) { check(hipMalloc(&ptr, bytes)); }
    ~Buffer() { check(hipFree(ptr)); }
    uint64_t va() const { return reinterpret_cast<uint64_t>(ptr); }
    void put(const void* data, size_t bytes, size_t off = 0) {
        check(hipMemcpy(static_cast<uint8_t*>(ptr) + off, data, bytes, hipMemcpyHostToDevice));
    }
    Image get(size_t words) const {
        Image out(words);
        check(hipMemcpy(out.data(), ptr, words * sizeof(float), hipMemcpyDeviceToHost));
        return out;
    }
};
template <class A>
void launch(hipFunction_t kernel, A& args, unsigned x, unsigned y) {
    size_t bytes = sizeof(A);
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes, HIP_LAUNCH_PARAM_END};
    check(hipModuleLaunchKernel(kernel, x, y, 1, seed::kThreads, 1, 1, 0, nullptr, nullptr, extra));
    check(hipDeviceSynchronize());
}
void compare_gpu(const char* label, const Image& expected, const Buffer& got, Buffer& legacy) {
    legacy.put(expected.data(), expected.size() * sizeof(float));
    compare(label, legacy.get(expected.size()), got.get(expected.size()));
}
#endif
} // namespace

int main(int argc, char** argv) {
    constexpr size_t q8rb = seed::q8_row_bytes(cols), en_layer = capacity * heads * rb;
#ifdef VJ_ZERO_HOST_HIP
    require(argc == 2, "usage: vj_bench_verify_zero_host HSACO_DIR (single visible card, via rig_queue)");
    int cards = 0;
    check(hipGetDeviceCount(&cards));
    require(cards == 1, "exactly one GPU must be visible");
    check(hipSetDevice(0));
    hipModule_t module{};
    hipFunction_t q8_fn{}, en_fn{};
    check(hipModuleLoad(&module, (std::string(argv[1]) + "/vj_ds41_verify_seed.hsaco").c_str()));
    check(hipModuleGetFunction(&q8_fn, module, seed::kQ8Symbol));
    check(hipModuleGetFunction(&en_fn, module, seed::kEngramRawSymbol));
    Buffer q8(capacity * q8rb), x(capacity * cols * 4), res(capacity * cols * 4),
           hc(capacity * cols * streams * 4), premix(capacity * streams * 4),
           en_raw(2 * en_layer), en(capacity * heads * dim * 4), legacy(capacity * cols * streams * 4);
#else
    (void)argc; (void)argv; (void)en_layer;
#endif
    const auto& decoder = vegajet::quant::DecoderRegistry::instance();
    // Reuse device addresses, change M in both directions, and write distinct rows every pass.
    unsigned phase = 0;
    for (uint32_t M : {6u, 2u, 5u, 3u, 4u, 6u}) {
        ++phase;
        Bytes raw(M * q8rb);
        Image want(M * cols), want_hc(M * cols * streams), want_res(M * cols), want_pm(M * streams);
        for (uint32_t m = 0; m < M; ++m) {
            auto* row = raw.data() + m * q8rb;
            const uint16_t scale[] = {0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c01, 0xb400, 0x7bff};
            for (uint32_t b = 0; b < cols / 32; ++b) {
                const uint16_t h = scale[(b + m + phase) % 8];
                row[b * 34] = uint8_t(h);
                row[b * 34 + 1] = uint8_t(h >> 8);
                for (uint32_t j = 0; j < 32; ++j)
                    row[b * 34 + 2 + j] = uint8_t(b * 31 + m * 43 + phase * 59 + j * 7);
            }
            auto* decoded = want.data() + m * cols;
            require(decoder.decode_row_f32(vegajet::quant::DiskQuantType::Q8_0, row, decoded, cols), "legacy Q8 decode");
            for (uint32_t h = 0; h < streams; ++h)
                std::memcpy(want_hc.data() + (m * streams + h) * cols, decoded, cols * sizeof(float));
            want_pm[m * streams] = 1.f;
        }
        Image cpu(M * cols);
        for (uint32_t m = 0; m < M; ++m)
            zh::decode_q8_row_kernel_ref(raw.data() + m * q8rb, cols, cpu.data() + m * cols);
        compare("CPU Q8", want, cpu);
#ifdef VJ_ZERO_HOST_HIP
        q8.put(raw.data(), raw.size());
        check(hipMemset(res.ptr, 0xff, want_res.size() * sizeof(float)));
        check(hipMemset(premix.ptr, 0xff, want_pm.size() * sizeof(float)));
        seed::Q8Args q{q8.va(), x.va(), res.va(), hc.va(), premix.va(), cols, streams};
        launch(q8_fn, q, (cols + seed::kThreads - 1) / seed::kThreads, M);
        compare_gpu("GPU Q8 x", want, x, legacy);
        compare_gpu("GPU Q8 res", want_res, res, legacy);
        compare_gpu("GPU Q8 HC", want_hc, hc, legacy);
        compare_gpu("GPU Q8 premix", want_pm, premix, legacy);
#endif
        for (uint32_t layer_slot = 0; layer_slot < 2; ++layer_slot) {
            const size_t rows = M * heads;
            raw.resize(rows * rb);
            want.resize(rows * dim);
            cpu.resize(want.size());
            for (size_t r = 0; r < rows; ++r) {
                auto* row = raw.data() + r * rb;
                uint16_t bf[dim];
                const size_t bias = phase * 17 + layer_slot * 43;
                for (uint32_t d = 0; d < dim; ++d) row[d] = uint8_t(d + 37 * r + bias);
                for (uint32_t b = 0; b < 8; ++b) row[dim + b] = uint8_t(8 * r + b + bias);
                require(vj::decode_row_bf16(row, rb, bf, dim), "legacy Engram decode");
                for (uint32_t d = 0; d < dim; ++d) {
                    const uint32_t word = uint32_t(bf[d]) << 16;
                    std::memcpy(want.data() + r * dim + d, &word, sizeof word);
                }
                zh::decode_engram_row_kernel_ref(row, rb, dim, cpu.data() + r * dim);
            }
            const char* label = layer_slot ? "Engram layer 14" : "Engram layer 1";
            compare(label, want, cpu);
#ifdef VJ_ZERO_HOST_HIP
            const size_t off = layer_slot * en_layer;
            en_raw.put(raw.data(), raw.size(), off);
            seed::EngramRawArgs a{en_raw.va() + off, en.va(), M, heads, dim, rb};
            launch(en_fn, a, heads, M);
            compare_gpu(label, want, en, legacy);
#endif
        }
    }
#ifdef VJ_ZERO_HOST_HIP
    check(hipModuleUnload(module));
    std::puts("CPU + Card-0 zero-host byte parity: OK");
#else
    std::puts("CPU zero-host byte parity: OK");
#endif
}
