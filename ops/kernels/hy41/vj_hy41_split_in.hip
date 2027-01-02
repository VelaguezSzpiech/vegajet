// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash, lane split: this card's tiles of q_a | kv_a | index_k and its share of attn_gate in one launch (arguments: core/hy41_split_abi.hpp).
// The stack tiles are few and must be finished long before the gate, or their way over PCIe shows. All groups run at once and share the
// memory bandwidth by the requests they have on their way, so a stack wave keeps four records in flight and a gate wave two, and the stack
// waves go first in their SIMD. Every sum has the order of vj_hy41_q8s_in4: four waves of twelve records, added 0..3: the same bits.
// No group waits for anything but its own waves. Compile with -ffp-contract=off.
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "core/hy41_split_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_cells.hiph"

using namespace vegajet::hy41;
namespace {
constexpr uint32_t kWaves = 4u, kRecs = 48u / kWaves, kDeep = 4u;
// q8s::rows64 for twelve records with four in flight.
__device__ __forceinline__ float rows64_deep(uint64_t w, uint64_t x) {
    static_assert(kRecs == 3u * kDeep);
    q8s::C<float> xp = q8s::cp(x);
    q8s::X32 xs = q8s::load_x32(xp);
    __builtin_amdgcn_sched_barrier(0);
    q8s::Rec r[kDeep];
#pragma unroll
    for (uint32_t i = 0u; i < kDeep; ++i) r[i] = q8s::load_rec(w + i * kQ8sRec);
    __builtin_amdgcn_sched_barrier(0);
    float v = 0.f;
#pragma nounroll
    for (uint32_t n = 0u; n < 2u; ++n) {
#pragma unroll
        for (uint32_t i = 0u; i < kDeep; ++i)
            v = q8s::record(r[i], xs, xp + 64u * i, true, v, [&](uint32_t p) { q8s::refill(r[i], w + (kDeep + i) * kQ8sRec, p); });
        w += kDeep * kQ8sRec;
        xp += 64u * kDeep;
    }
#pragma unroll
    for (uint32_t i = 0u; i < kDeep; ++i) v = q8s::record(r[i], xs, xp + 64u * i, i + 1u < kDeep, v, [](uint32_t) {});
    return v;
}
__device__ __forceinline__ void go_first() {
#ifndef HY41_EMU
    asm volatile("s_setprio 3");
#endif
}
}  // namespace

#ifdef VJ_SPLIT_LOG
#ifdef HY41_EMU
#define SPLIT_NOW() 1ull
#else
#define SPLIT_NOW() __builtin_amdgcn_s_memrealtime()
#endif
#define SPLIT_LOG(i) (simd::gp<uint64_t>(k_log)[i] = SPLIT_NOW())
#endif
#define ATTR extern "C" __global__ __launch_bounds__(kWaves * 64u, 1) __attribute__((amdgpu_num_vgpr(84))) void
#ifdef VJ_SPLIT_LOG
ATTR vj_hy41_split_in_log(const SplitInLogKA k) {
    const SplitInKA& a = k.a;
    const uint64_t k_log = k.log;
#else
ATTR vj_hy41_split_in(const SplitInKA a) {
#endif
    __shared__ float part[kWaves * 64u];
    const uint32_t g = q8s::uniform(blockIdx.x), lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6);
    if (g >= a.tiles + a.gate_tiles) return;
    const uint64_t x = a.x + uint64_t(wave * kRecs * 64u) * 4u;
    const auto sum = [&](uint32_t row) {
        float s = part[row];
#pragma unroll
        for (uint32_t j = 1u; j < kWaves; ++j) s += part[j * 64u + row];
        return s;
    };
    const bool stack = g < a.tiles;
    const uint32_t tile = a.first + g;                       // of the stack
    const uint32_t seg = !stack ? 3u : tile < kSplitQa ? 0u : tile < kSplitQa + kSplitKv ? 1u : 2u;
    const uint32_t t = !stack ? g - a.tiles : tile - (seg == 0u ? 0u : seg == 1u ? kSplitQa : kSplitQa + kSplitKv);
    const uint64_t w = a.w[seg] + (uint64_t(t) * 48u + wave * kRecs) * kQ8sRec;
    float v;
    if (stack) {
        go_first();
#ifdef VJ_SPLIT_LOG
        if (threadIdx.x == 0u) SPLIT_LOG(g);
#endif
        v = rows64_deep(w, x);
    } else v = q8s::rows64(w, x, kRecs);
    part[wave * 64u + lane] = v;
    __syncthreads();                                         // the only one
    if (wave != 0u) return;
    if (stack && lane < kSplitTileCells) {                // to the peers first
        const uint32_t r = lane * 3u;
        const bool last = lane == kSplitTileCells - 1u;
        const U4 c = make_cell(sum(r), last ? 0.0f : sum(r + 1u - uint32_t(last)), last ? 0.0f : sum(r + 2u - 2u * uint32_t(last)), a.tag);
        const uint64_t at = (uint64_t(g) * kSplitTileCells + lane) * sizeof(Cell);
        put_cell(a.tx[0] + at, c);
        put_cell(a.tx[1] + at, c);
#ifdef VJ_SPLIT_LOG
        if (lane == 0u) SPLIT_LOG(kSplitLogSent + g);
#endif
    }
    simd::gp<float>(a.y[seg])[t * 64u + lane] = sum(lane);
}
