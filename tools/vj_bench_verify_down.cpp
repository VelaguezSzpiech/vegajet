// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only, under the rig queue: vj_bench_verify_down <hsaco-directory>
#include "ops/kernels/vj_coprune.hpp"
#include "ops/kernels/vj_ds41_verify_down_v4.hpp"
#include <hip/hip_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace vjverify::downv3;
namespace d4 = vjverify::downv4;
constexpr unsigned E = 24, Q3 = 14*kBlocks, W4 = 18*kBlocks;
void check(hipError_t err) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(err));
        std::exit(1);
    }
}
struct Buffer {
    void* ptr{};
    explicit Buffer(size_t bytes) { check(hipMalloc(&ptr, bytes)); }
    ~Buffer() { check(hipFree(ptr)); }
    Buffer(const Buffer&) = delete;
    operator uint64_t() const { return reinterpret_cast<uint64_t>(ptr); }
    void put(const void* src, size_t n) { check(hipMemcpy(ptr, src, n, hipMemcpyHostToDevice)); }
    void get(void* dst, size_t n) { check(hipMemcpy(dst, ptr, n, hipMemcpyDeviceToHost)); }
};
struct Kernel {
    hipModule_t mod{};
    hipFunction_t fn{};
    Kernel(const std::string& path, const char* symbol) {
        check(hipModuleLoad(&mod, path.c_str()));
        check(hipModuleGetFunction(&fn, mod, symbol));
    }
    ~Kernel() { check(hipModuleUnload(mod)); }
    void launch(Args& a) const {
        size_t bytes = sizeof a;
        void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &a, HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes, HIP_LAUNCH_PARAM_END};
        check(hipModuleLaunchKernel(fn, kGrid, 1, 1, kThreads, 1, 1, 0, nullptr, nullptr, extra));
    }
};
struct Timer {
    hipEvent_t start{}, stop{};
    Timer() { check(hipEventCreate(&start)); check(hipEventCreate(&stop)); }
    ~Timer() { check(hipEventDestroy(start)); check(hipEventDestroy(stop)); }
    float batch(const Kernel& k, Args& a, unsigned n) const {
        check(hipEventRecord(start));
        for (unsigned i = 0; i < n; ++i) k.launch(a);
        check(hipEventRecord(stop));
        check(hipEventSynchronize(stop));
        float ms;
        check(hipEventElapsedTime(&ms, start, stop));
        return ms;
    }
};
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <hsaco-directory> (Card 0, rig queue only)\n", argv[0]);
        return 2;
    }
    check(hipSetDevice(0));
    const std::string dir = std::string(argv[1]) + '/';
    constexpr unsigned plane = E*kDim*Q3, shared = kDim*W4, blocks = 6*kSlots*kBlocks;
    Buffer img(plane + shared), x(32*blocks), sc(4*blocks), sm(4*blocks), idx(6*kRouted*4),
           weights(6*kRouted*4), partial(partial_bytes(6)), status(4), commit(6*4);
    std::mt19937 rng(392);
    std::vector<uint32_t> image((plane + shared)/4);
    for (auto& v : image) v = rng();
    for (unsigned r = 0; r < E*kDim; ++r)
        for (unsigned b = 0; b < kBlocks/2; ++b) image[(r*Q3 + 12*kBlocks)/4 + b] = 0x42002400;
    for (unsigned r = 0; r < kDim; ++r)
        for (unsigned b = 0; b < kBlocks/2; ++b) image[(plane + r*W4 + 16*kBlocks)/4 + b] = 0x24002400;
    img.put(image.data(), image.size()*4);
    std::vector<int8_t> code(32*blocks);
    std::vector<float> scales(blocks, 1.0f/128);
    std::vector<int32_t> sums(blocks);
    for (unsigned b = 0; b < blocks; ++b) for (unsigned i = 0; i < 32; ++i) {
        const int c = int(rng()%255)-127;
        code[32*b+i] = int8_t(c);
        sums[b] += c;
    }
    x.put(code.data(), code.size()); sc.put(scales.data(), blocks*4); sm.put(sums.data(), blocks*4);
    const float commits[] = {1.f, .2f, .8f, .4f, .1f, 0.f};
    commit.put(commits, sizeof commits);
    const Timer timer;
    for (unsigned M : {4u, 6u}) {
        const unsigned m6 = M == 6;
        Kernel k3(dir + kObjects[m6], m6 ? kM6Symbol : kM4Symbol);
        Kernel k4(dir + d4::kObjects[m6], m6 ? d4::kM6Symbol : d4::kM4Symbol);
        Args a{img, kDim*Q3, img + plane, x, sc, sm, idx, weights, status, partial, M, E, 0, 2, 8, 0.1f, commit};
        const auto parity = [&](unsigned expected_status) {
            std::vector<uint32_t> ref(M*kDim), got(ref);
            auto run = [&](const Kernel& k, auto& dst) {
                check(hipMemset(partial.ptr, 0xff, partial_bytes(M)));
                check(hipMemset(status.ptr, 0, 4));
                k.launch(a);
                uint32_t s;
                status.get(&s, 4);
                partial.get(dst.data(), partial_bytes(M));
                return s == expected_status;
            };
            if (!run(k3, ref) || !run(k4, got) || ref != got) return false;
            bool nonzero = false;
            for (const auto bits : got) {
                if (expected_status ? bits != 0xffffffffu : (bits & 0x7f800000u) == 0x7f800000u) return false;
                nonzero |= (bits & 0x7fffffffu) != 0;
            }
            return expected_status || nonzero;
        };
        const auto require_parity = [&](unsigned U, unsigned expected_status) {
            if (parity(expected_status)) return;
            std::fprintf(stderr, "M=%u U=%u flags=%u: output/status parity failed\n", M, U, a.coprune_flags);
            std::exit(1);
        };
        // Untimed edge cases: repeated slots with distinct activations, two
        // consecutive all-owner experts (M6 same-bank fallback), and shared only.
        int32_t edge_ids[36];
        float edge_w[36];
        for (unsigned i = 0; i < M*kRouted; ++i) {
            edge_ids[i] = i%2;
            edge_w[i] = 0.6f / float(1 + i%kRouted);
        }
        idx.put(edge_ids, M*kRouted*4); weights.put(edge_w, M*kRouted*4);
        require_parity(2, 0);
        for (unsigned i = 0; i < M*kRouted; ++i) edge_ids[i] = -1;
        idx.put(edge_ids, M*kRouted*4);
        require_parity(0, 0);
        for (unsigned U : {12u, 20u, 24u}) {
            int32_t ids[36];
            float w[36];
            for (unsigned i = 0; i < M*kRouted; ++i) {
                ids[i] = i%U;
                w[i] = 0.6f / float(1 + i%kRouted);
            }
            idx.put(ids, M*kRouted*4); weights.put(w, M*kRouted*4);
            for (unsigned mode : {0u, vjcoprune::kFlagEnabled, vjcoprune::kFlagAcceptMoe}) {
                a.coprune_flags = mode;
                require_parity(U, 0);
            }
            a.coprune_flags = 0;
            ids[0] = E;
            idx.put(ids, M*kRouted*4);
            require_parity(U, 2);
            ids[0] = 0;
            idx.put(ids, M*kRouted*4);
            // Alternate arms in short batches. Across 12 arms target ~2 s of
            // event-measured dispatch time, excluding setup, parity and teardown.
            float t3 = 0, t4 = 0;
            unsigned n3 = 0, n4 = 0;
            constexpr unsigned N = 64;
            constexpr float budget_ms = 2000.f / 12;
            while (t3 < budget_ms || t4 < budget_ms) {
                if (t3 < budget_ms) { t3 += timer.batch(k3, a, N); n3 += N; }
                if (t4 < budget_ms) { t4 += timer.batch(k4, a, N); n4 += N; }
            }
            require_parity(U, 0);
            const float us3 = 1000*t3/n3, us4 = 1000*t4/n4;
            std::printf("M=%u U=%u v3=%.2f us v4=%.2f us speedup=%.3fx parity=exact (%u/%u calls)\n",
                        M, U, us3, us4, us3/us4, n3, n4);
        }
    }
}
