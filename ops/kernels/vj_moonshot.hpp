// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>

namespace moon {
using U = uint32_t;
using Word = unsigned long long;
constexpr U ranks = 3, threads = 256, groups = 360, ticks_us = 25;
constexpr U k = 3072, rows = 16;
constexpr Word aborted = 1ull << 63;
constexpr U invalid = 1, timeout = 2, torn = 4;
constexpr U small = 14 * 1024 / 4, large = 172 * 1024 / 4; // half pairs per source
constexpr U slot = 2 * 1024 * 1024 / 8;
struct Stream {
    uint64_t weights, output, times;
    U batches, tile_bytes, t3, reserved;
};
struct Epoch {
    uint64_t state, times, committed, verdict;
    U epochs, omit_at; // UINT32_MAX: no injection
};
struct Status { U error, tears, first_epoch, first_index; };
struct LL {
    uint64_t rx0, rx1, rx2, status, output, times;
    U me, epoch, mode, reserved;
};
enum Mode : U { normal, seed, inject_nonfinite, inject_tear };
static_assert(sizeof(Stream)==40 && sizeof(Epoch)==40 && sizeof(LL)==64 && sizeof(Word)==8);
#ifdef __HIPCC__
#define MOON_HD __host__ __device__ __forceinline__
#else
#define MOON_HD inline
#endif
MOON_HD Word goal(U epoch) { return (Word(epoch) + 1) * groups; }
MOON_HD bool released(Word state, Word target) { return !(state & aborted) && state >= target; }
MOON_HD Word wire(U pair, U epoch) { return (Word(epoch) << 32) | pair; }
MOON_HD bool finite_pair(U p) { return (p & 0x7c00u) != 0x7c00u && (p & 0x7c000000u) != 0x7c000000u; }
MOON_HD U payload(U src, U index, U epoch) {
    // Both halves vary between parity-slot reuses, including UINT32_MAX -> 1.
    U x = epoch + (index ^ (index << 7)) + (src << 8);
    U lo = 0x3800u | (x & 1023u) | ((x << 5) & 0x8000u);
    U hi = 0x4000u | ((~x ^ (index >> 4)) & 1023u) | ((x << 4) & 0x8000u);
    return lo | (hi << 16);
}
MOON_HD bool valid_snapshot(U src, U i, U e, Word v) {
    U tag = U(v >> 32), pair = U(v);
    return (tag == e || tag == e-2) && pair == payload(src, i, tag) && finite_pair(pair);
}
MOON_HD U slot_index(U rank, U epoch, U i) { return (rank * 2 + (epoch & 1)) * slot + i; }
MOON_HD bool reached(U seen, U wanted) { return int32_t(seen - wanted) >= 0; }
MOON_HD float sum3(float a, float b, float c) { return (a + b) + c; }
#undef MOON_HD
#ifdef __HIPCC__
template<class T> using Global = T __attribute__((address_space(1)))*;
template<class T> __device__ __forceinline__ Global<T> ptr(uint64_t a) { return reinterpret_cast<Global<T>>(a); }
__device__ __forceinline__ void drain() { __builtin_amdgcn_s_waitcnt(0); }
__device__ __forceinline__ void sync() { drain(); __syncthreads(); }
__device__ __forceinline__ Word now() { return __builtin_amdgcn_s_memrealtime(); }
#endif
} // namespace moon
