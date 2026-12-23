// SPDX-License-Identifier: AGPL-3.0-only
// W76 offline cooperative work-item emulator for gfx906 HIP kernel bodies (no HIP runtime, no device).
// Every work-item is a ucontext coroutine; __syncthreads suspends to the block scheduler, cross-lane ops
// (ds_swizzle xor, __shfl_xor) suspend to the wave scheduler and exchange through a double-buffered slot.
// Wave64 semantics: a cross-lane op is resolved only when every live lane of the wave reached it; reading a
// lane that already exited aborts (the kernels under test only exit whole 32-lane groups before cross-lane ops).
#pragma once
#include <ucontext.h>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }
struct VjtDim3 { uint32_t x = 1, y = 1, z = 1; };
inline VjtDim3 threadIdx, blockIdx, gridDim, blockDim;

namespace vjt_emu {
constexpr int kMaxLanes = 1024;
inline ucontext_t g_lane[kMaxLanes], g_main;
inline std::vector<char> g_stack;
inline int g_phase[kMaxLanes];      // 0 = done, 1 = barrier, 2 = cross-lane, 3 = running
inline uint64_t g_cnt[kMaxLanes];   // cross-lane ops issued per lane
inline uint32_t g_xbuf[kMaxLanes][2];
inline int g_cur = 0, g_n = 0;
inline std::function<void()> g_fn;
inline uint64_t g_idx_fast = 0, g_idx_slow = 0;  // per-thread-head path counters of the indexer kernel
inline void suspend(int ev) { g_phase[g_cur] = ev; swapcontext(&g_lane[g_cur], &g_main); }
inline void entry() { g_fn(); g_phase[g_cur] = 0; }
inline void resume(int l) {
    g_cur = l;
    threadIdx.x = static_cast<uint32_t>(l);
    threadIdx.y = threadIdx.z = 0;
    g_phase[l] = 3;
    swapcontext(&g_main, &g_lane[l]);
}
// Runs one workgroup of n work-items to completion.
inline void run_block(int n, const std::function<void()>& f) {
    assert(n > 0 && n <= kMaxLanes && n % 64 == 0);
    constexpr size_t kStack = 1 << 16;
    if (g_stack.size() < size_t(n) * kStack) g_stack.resize(size_t(n) * kStack);
    g_fn = f;
    g_n = n;
    blockDim.x = uint32_t(n);
    for (int l = 0; l < n; ++l) {
        getcontext(&g_lane[l]);
        g_lane[l].uc_stack.ss_sp = g_stack.data() + size_t(l) * kStack;
        g_lane[l].uc_stack.ss_size = kStack;
        g_lane[l].uc_link = &g_main;
        makecontext(&g_lane[l], entry, 0);
        g_cnt[l] = 0;
        g_phase[l] = 1;  // "at barrier" = runnable at the start of a block phase
    }
    for (;;) {
        bool any = false;
        for (int w = 0; w < n; w += 64) {
            // run the wave until every live lane is at a barrier or done
            for (;;) {
                for (int l = w; l < w + 64; ++l)
                    if (g_phase[l] != 0) resume(l);
                bool cross = false, bar = false;
                for (int l = w; l < w + 64; ++l) {
                    if (g_phase[l] == 2) cross = true;
                    if (g_phase[l] == 1) bar = true;
                }
                if (cross && bar) { std::fprintf(stderr, "emu: wave %d diverged across barrier/cross-lane\n", w / 64); std::abort(); }
                if (!cross) break;
            }
        }
        int done = 0, at_bar = 0;
        for (int l = 0; l < n; ++l) { done += g_phase[l] == 0; at_bar += g_phase[l] == 1; }
        any = at_bar != 0;
        if (!any) break;
        if (done != 0 && at_bar != 0) {
            // HIP forbids a barrier that some work-items skip by exiting; treat as a hard error.
            std::fprintf(stderr, "emu: %d work-items exited while %d wait at __syncthreads\n", done, at_bar);
            std::abort();
        }
    }
}
// Exchange: lane publishes v and reads lane src after every live lane of its wave published.
inline uint32_t exchange(uint32_t v, int src) {
    const int me = g_cur;
    const uint64_t c = ++g_cnt[me];
    g_xbuf[me][c & 1] = v;
    suspend(2);
    if (src < 0 || src >= g_n) { std::fprintf(stderr, "emu: cross-lane read of lane %d out of block\n", src); std::abort(); }
    // The source lane may already have resumed in this round and published its next op into the other slot.
    if (g_cnt[src] != c && !(g_cnt[src] == c + 1 && g_phase[src] != 0)) {
        std::fprintf(stderr, "emu: cross-lane desync %d(op %llu) <- %d(op %llu, phase %d)\n", me, (unsigned long long)c, src,
                     (unsigned long long)g_cnt[src], g_phase[src]);
        std::abort();
    }
    return g_xbuf[src][c & 1];
}
inline float swizzle_xor(float v, int k) {
    uint32_t u; std::memcpy(&u, &v, 4);
    const int me = g_cur, src = (me & ~31) | ((me & 31) ^ k);
    u = exchange(u, src);
    float r; std::memcpy(&r, &u, 4); return r;
}
inline float shfl_xor(float v, int k, int width) {
    uint32_t u; std::memcpy(&u, &v, 4);
    const int me = g_cur, src = (me & ~(width - 1)) | ((me & (width - 1)) ^ k);
    u = exchange(u, src);
    float r; std::memcpy(&r, &u, 4); return r;
}
inline int32_t dot8(uint32_t a, uint32_t b, int32_t c) {
    for (int i = 0; i < 32; i += 4) {
        const int32_t x = int32_t(a << (28 - i)) >> 28, y = int32_t(b << (28 - i)) >> 28;
        c += x * y;
    }
    return c;
}
inline int32_t dot4(uint32_t a, uint32_t b, int32_t c) {
    for (int i = 0; i < 32; i += 8) c += int32_t(int8_t(a >> i)) * int32_t(int8_t(b >> i));
    return c;
}
inline float f16(uint16_t h) { _Float16 x; std::memcpy(&x, &h, 2); return float(x); }
// Raw MUBUF shim: byte addressing from a base pointer, voffset + soffset.
using srd_t = const uint8_t*;
inline srd_t srd(const void* p) { return static_cast<const uint8_t*>(p); }
inline uint4 ld128(srd_t r, uint32_t v, uint32_t s) { uint4 x; std::memcpy(&x, r + v + s, 16); return x; }
inline uint32_t ld32(srd_t r, uint32_t v, uint32_t s) { uint32_t x; std::memcpy(&x, r + v + s, 4); return x; }
inline uint32_t ld16(srd_t r, uint32_t v, uint32_t s) { uint16_t x; std::memcpy(&x, r + v + s, 2); return x; }
}  // namespace vjt_emu

inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float __int_as_float(int32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline int32_t __float_as_int(float f) { int32_t u; std::memcpy(&u, &f, 4); return u; }
#define __syncthreads() ::vjt_emu::suspend(1)
#define __shfl_xor(v, k, w) ::vjt_emu::shfl_xor((v), (k), (w))

// Launch a 3-D grid of blocks with `threads` work-items each; `body` is called per work-item.
inline void vjt_launch(VjtDim3 grid, int threads, const std::function<void()>& body) {
    gridDim = grid;
    for (uint32_t z = 0; z < grid.z; ++z)
        for (uint32_t y = 0; y < grid.y; ++y)
            for (uint32_t x = 0; x < grid.x; ++x) {
                blockIdx.x = x; blockIdx.y = y; blockIdx.z = z;
                ::vjt_emu::run_block(threads, body);
            }
}
