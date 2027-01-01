// SPDX-License-Identifier: AGPL-3.0-only
// Minimal CPU SIMT emulator so the m5n device sources run unchanged on the host (ucontext fibers, one
// workgroup at a time, wave64 shuffles and workgroup barriers). For correctness tests only.
#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __shared__ static
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__

struct emu_dim3 { uint32_t x, y, z; };
struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(4) uint4 { uint32_t x, y, z, w; };

namespace emu {
inline emu_dim3 g_tid, g_bid;
// Optional X tile selection used by the Q4 regression runner. All Y/Z rows
// still execute; -1 is the unchanged full-grid default.
inline int g_only = -1;
struct Fiber { ucontext_t ctx; bool done; };
inline ucontext_t g_main;
inline std::vector<Fiber> g_fib;
inline std::vector<char> g_stacks;
inline uint32_t g_cur, g_block, g_wg_count, g_live;  // g_live: threads that have not returned
inline uint64_t g_wg_gen;
struct Wave { uint32_t count; uint64_t gen; uint64_t buf[2][64]; };
inline Wave g_wave[16];
constexpr size_t kStack = 128 * 1024;

inline uint32_t wave_size(uint32_t w) { return g_block - w * 64 >= 64 ? 64 : g_block - w * 64; }
inline void yield() { swapcontext(&g_fib[g_cur].ctx, &g_main); }
inline void wg_barrier() {
    const uint64_t gen = g_wg_gen;
    if (++g_wg_count == g_live) { g_wg_count = 0; ++g_wg_gen; return; }
    while (g_wg_gen == gen) yield();
}
inline const uint64_t* wave_exchange(uint64_t v) {
    const uint32_t w = g_cur / 64, l = g_cur % 64;
    Wave& wv = g_wave[w];
    const uint64_t gen = wv.gen;
    wv.buf[gen & 1][l] = v;
    if (++wv.count == wave_size(w)) { wv.count = 0; ++wv.gen; }
    else while (wv.gen == gen) yield();
    return wv.buf[gen & 1];
}
template <class F>
struct Launch {
    static inline F* fn;
    static void entry() {
        (*fn)();
        g_fib[g_cur].done = true;
        if (--g_live && g_wg_count == g_live) { g_wg_count = 0; ++g_wg_gen; }  // the others waited for this thread only
        swapcontext(&g_fib[g_cur].ctx, &g_main);
    }
};
template <class F>
void launch(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t block, F f) {
    g_block = block;
    g_fib.resize(block);
    g_stacks.resize(block * kStack);
    Launch<F>::fn = &f;
    for (uint32_t z = 0; z < gz; ++z)
    for (uint32_t y = 0; y < gy; ++y)
    for (uint32_t x = 0; x < gx; ++x) {
        if (g_only >= 0 && x != uint32_t(g_only)) continue;
        g_bid = {x, y, z};
        g_wg_count = 0;
        g_live = block;
        for (auto& w : g_wave) w.count = 0;
        for (uint32_t i = 0; i < block; ++i) {
            Fiber& fb = g_fib[i];
            fb.done = false;
            getcontext(&fb.ctx);
            fb.ctx.uc_stack.ss_sp = g_stacks.data() + i * kStack;
            fb.ctx.uc_stack.ss_size = kStack;
            fb.ctx.uc_link = &g_main;
            makecontext(&fb.ctx, &Launch<F>::entry, 0);
        }
        uint32_t live = block, spins = 0;
        while (live) {
            live = 0;
            for (uint32_t i = 0; i < block; ++i) {
                if (g_fib[i].done) continue;
                g_cur = i;
                g_tid = {i, 0, 0};
                swapcontext(&g_main, &g_fib[i].ctx);
                if (!g_fib[i].done) ++live;
            }
            if (++spins > 10000000u) { fprintf(stderr, "emu: deadlock\n"); abort(); }
        }
    }
}
}  // namespace emu

#define threadIdx (::emu::g_tid)
#define blockIdx (::emu::g_bid)
#define M5N_LANE (::emu::g_cur & 63u)
static inline void __syncthreads() { ::emu::wg_barrier(); }
static inline uint32_t atomicAdd(uint32_t* p, uint32_t v) { const uint32_t o = *p; *p = o + v; return o; }
template <class T>
static inline T __shfl_xor(T v, uint32_t mask, int = 64) {
    static_assert(sizeof(T) <= 8, "shfl");
    uint64_t u = 0;
    memcpy(&u, &v, sizeof(T));
    const uint32_t src = (::emu::g_cur & 63u) ^ mask;
    const uint64_t* b = ::emu::wave_exchange(u);
    T r;
    memcpy(&r, &b[src], sizeof(T));
    return r;
}
