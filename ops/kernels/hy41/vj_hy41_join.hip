// SPDX-License-Identifier: AGPL-3.0-only
// Expert gate/up and expert down of one row in one launch: the two kernels as they are, joined by counters. Rules, order of groups and failure path: vj_hy41_join_abi.hpp.
// VJ_HY_GFMT, VJ_HY_UFMT: gate and up; VJ_HY_FMT: down. Compile with -ffp-contract=off.
#include "ops/kernels/hy41/vj_hy41_join_abi.hpp"
namespace join_args {
struct Gu : vegajet::hy41::GuLutArgs { uint64_t ready; };
struct Down : vegajet::hy41::DownX64Args { uint64_t ready, status; };
}
#define VJ_GU_ROLE join_gu
#define VJ_GU_ARGS join_args::Gu
#define VJ_GU_ENDED(slot, tile) do { fence_l2_release(); if (lane == 0u) atomic_add_rel(gp<uint32_t>(k.ready) + (slot) * 4u + ((tile) >> 1), 1u); } while (0)
#ifndef VJ_JOIN_LIMIT
#define VJ_JOIN_LIMIT 5000000ull                               // 0.2 s at 25 MHz
#define VJ_JOIN_NEED 2u                                        // tiles; only the simulator's failure test sets another number and limit
#endif
#define VJ_X64_ROLE join_down
#define VJ_X64_ARGS join_args::Down
#define VJ_X64_READY_AT(place, quarter) wait_ready(k.ready + ((place) * 4u + (quarter)) * 4ull, k.status)
#define VJ_X64_LANE() lane_again()
#include "ops/kernels/hy41/vj_hy41_gu_s64.hip"
namespace {
using namespace vegajet::hy41;
using namespace vegajet::hy41::simd;
__device__ __forceinline__ uint32_t one_word(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ __forceinline__ uint32_t lane_again() { uint32_t m = ~0u; asm volatile("" : "+s"(m)); return __builtin_amdgcn_mbcnt_hi(m, __builtin_amdgcn_mbcnt_lo(m, 0u)); }
// Both waves of a group call this with their own counter. Every decision is one scalar word; the function always returns to the barrier behind it.
__device__ __forceinline__ void wait_ready(uint64_t counter, uint64_t status) {
    const uint64_t start = __builtin_amdgcn_s_memrealtime();
    for (;;) {
        const uint32_t n = one_word(*gp<const volatile uint32_t>(counter)), failed = one_word(*gp<const volatile uint32_t>(status));
        if (n >= VJ_JOIN_NEED || failed != 0u) return;
        if (__builtin_amdgcn_s_memrealtime() - start > VJ_JOIN_LIMIT) break;
        __builtin_amdgcn_s_sleep(1);
    }
    if (lane_again() == 0u) *gp<volatile uint32_t>(status) = 1u;
}
}
#define VJ_X64_ENDED() do { \
        stored(); uint32_t all = 0u; \
        if (lane == 0u && count(gp<uint32_t>(k.ready) + 64u) == kDownX64Tiles - 1u) all = 1u; \
        if (uni(all) != 0u) { gp<uint32_t>(k.ready)[lane] = 0u; if (lane == 0u) gp<uint32_t>(k.ready)[64] = 0u; } } while (0)
#include "ops/kernels/hy41/vj_hy41_down_x64.hip"
union alignas(16) Both { join_gu::Shared g; join_down::Shared d; };
extern "C" __global__ __launch_bounds__(vegajet::hy41::kJoinThreads, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_VGPR))) void VJ_HY_NAME(const vegajet::hy41::JoinKA k) {
    __shared__ Both m;
    const uint32_t g = blockIdx.x;
    if (one_word((k.abi ^ kJoinAbi) | (g >= kJoinGroups ? 1u : 0u)) != 0u) return;
    if (g < kJoinGuGroups) {
        join_args::Gu a;
        a.w = k.gate, a.ids = k.ids, a.u = k.u, a.part = k.gate_part, a.a = k.a, a.sync = k.gate_sync, a.stride = k.gate_stride, a.clamp = k.clamp, a.experts_per_wg = 6u, a.epoch = 1u, a.abi = kGuLutAbi;
        a.ready = k.ready;
        const uint32_t slot = one_word(g / 48u);
        join_gu::run_gu_s64(a, one_word((g - slot * 48u) * 16u + slot), threadIdx.x, m.g);
        __builtin_amdgcn_endpgm();                         // two ways to the end instead of one shared exit: every branch in front of a barrier stays a scalar one
    }
    {
        join_args::Down a;
        a.w = k.down, a.ids = k.ids, a.wt = k.wt, a.a = k.a, a.part = k.down_part, a.sync = k.down_sync, a.out = k.out, a.stride = k.down_stride, a.abi = kDownX64Abi;
        a.ready = k.ready, a.status = k.status;
        const uint32_t h = g - kJoinGuGroups, place = one_word(h / 48u);
        join_down::run_down_x64(a, one_word((h - place * 48u) * 16u + place), threadIdx.x, m.d);
    }
}
