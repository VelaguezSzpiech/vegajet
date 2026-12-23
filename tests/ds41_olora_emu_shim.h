// SPDX-License-Identifier: AGPL-3.0-only
// CPU emulation of the HIP launch model, just enough for vj_mla_olora_sliding_delta.hip (test-only, C++17).
// Blocks run one after another; the threads of a block are real std::threads so __syncthreads / wave64 __shfl_xor
// behave as on the device (all 256 threads of a block must reach them together, as they do there).
#pragma once
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
struct dim3 { unsigned x, y, z; dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {} };
struct uint2 { unsigned x, y; };
struct uint4 { unsigned x, y, z, w; };
#define __global__
#define __device__
#define __host__
#define __shared__ static
#define __launch_bounds__(x)
#define __restrict__ __restrict
inline thread_local dim3 threadIdx, blockIdx;
inline dim3 blockDim, gridDim;
class VjEmuBarrier {
  public:
    explicit VjEmuBarrier(unsigned n) : n_(n) {}
    void wait() {
        std::unique_lock<std::mutex> lk(m_);
        const unsigned gen = gen_;
        if (++count_ == n_) { count_ = 0; ++gen_; cv_.notify_all(); }
        else cv_.wait(lk, [&] { return gen != gen_; });
    }
  private:
    std::mutex m_;
    std::condition_variable cv_;
    unsigned n_, count_ = 0, gen_ = 0;
};
inline VjEmuBarrier* vj_emu_bar = nullptr;
inline std::vector<std::unique_ptr<VjEmuBarrier>> vj_emu_wave, vj_emu_half;
inline float vj_emu_shfl[1024];
inline void __syncthreads() { vj_emu_bar->wait(); }
inline float __shfl_xor(float v, int mask, int width = 64) {
    const unsigned t = threadIdx.x;
    // Partial output groups can skip a whole wave's shuffle. Only lanes in
    // this wave participate; a block-wide barrier would deadlock at a row tail.
    // A masked A4 tail can execute in just one half of a wave.
    auto& wave = width == 32 ? *vj_emu_half[t/32u] : *vj_emu_wave[t/64u];
    vj_emu_shfl[t] = v;
    wave.wait();
    const float r = vj_emu_shfl[(t & ~63u) | ((t & 63u) ^ (unsigned)mask)];
    wave.wait();
    return r;
}
inline void vj_emu_launch(dim3 grid, dim3 block, bool sync, const std::function<void()>& fn) {
    gridDim = grid; blockDim = block;
    const unsigned nthr = block.x * block.y * block.z, nblk = grid.x * grid.y * grid.z;
    auto set_block = [&](unsigned b) { blockIdx = dim3(b % grid.x, (b / grid.x) % grid.y, b / (grid.x * grid.y)); };
    if (!sync) {
        for (unsigned b = 0; b < nblk; ++b) {
            set_block(b);
            for (unsigned t = 0; t < nthr; ++t) { threadIdx = dim3(t, 0, 0); fn(); }
        }
        return;
    }
    VjEmuBarrier bar(nthr);
    vj_emu_bar = &bar;
    for (unsigned i = 0; i < nthr; i += 32u)
        vj_emu_half.emplace_back(std::make_unique<VjEmuBarrier>(nthr - i < 32u ? nthr - i : 32u));
    for (unsigned i = 0; i < nthr; i += 64u)
        vj_emu_wave.emplace_back(std::make_unique<VjEmuBarrier>(nthr - i < 64u ? nthr - i : 64u));
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nthr; ++t)
        th.emplace_back([&, t]() {
            threadIdx = dim3(t, 0, 0);
            for (unsigned b = 0; b < nblk; ++b) {
                set_block(b);
                fn();
                bar.wait();  // block boundary: shared memory is reused by the next block
            }
        });
    for (auto& x : th) x.join();
    vj_emu_wave.clear();
    vj_emu_half.clear();
    vj_emu_bar = nullptr;
}
