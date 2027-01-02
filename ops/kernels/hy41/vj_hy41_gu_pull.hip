// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash routed experts, gate and up with SwiGLU, one row: groups that stay and pull their rows (vj_hy41_down_sets_abi.hpp).
// Decoding, products and the order of every addition are those of vj_hy41_exp_row1.hip: same output bits.
// A round is two rows of one expert. Wave 0 asks for the round after next while the group works, so nobody waits for the counter. The three waves
// take turns in adding the blocks of a round, storing its two activations and reporting them to the set of the expert, a round later.
// No group waits for another one.
#define VJ_HY_EXP_ROLE hy41_gu_pull_dec
#undef VJ_HY_DOWN
#define VJ_HY_DOWN 0
#include "ops/kernels/hy41/vj_hy41_exp_row1.hip"
#include "ops/kernels/hy41/vj_hy41_down_sets_abi.hpp"

namespace hy41_gu_pull {
using namespace vegajet::hy41;
using namespace vegajet::hy41::simd;
using namespace hy41_gu_pull_dec;
constexpr uint32_t kLanes = kGuBlocks * 16u, kWaves = kLanes / 64u, kRowUb = kGuBlocks * exp_block_bytes(VJ_HY_FMT), kEnd = 0xffffffffu;
struct alignas(16) Mem {
    uint32_t tab[kTabWords];
    float part[kPullCap][kPullRows][kGuBlocks];
    uint32_t round[kPullCap + 4u];     // which two rows, plus one; 0: not known yet
    uint32_t cnt[kPullCap];            // waves done with a round
    uint32_t late, ended;
};
__device__ __forceinline__ uint32_t same(uint32_t v) {   // a value that is equal in all lanes, into a scalar register
#ifdef HY41_EMU
    return v;
#else
    return __builtin_amdgcn_readfirstlane(v);
#endif
}
#ifndef HY41_EMU
#define LDSP(T, p) ((__attribute__((address_space(3))) T*)(p))
#endif
// lane 0 of the wave adds one to a word of local memory; the old value is in lane 0 when it is needed (first())
__device__ __forceinline__ uint32_t count(uint32_t* p, uint32_t lane) {
    uint32_t v = 0u;
#ifdef HY41_EMU
    if (lane == 0u) v = atomicAdd(p, 1u);
#else
    if (lane == 0u) v = __atomic_fetch_add(LDSP(uint32_t, p), 1u, __ATOMIC_RELAXED);
#endif
    return v;
}
__device__ __forceinline__ void tick(uint32_t* p, uint32_t lane) {
#ifdef HY41_EMU
    if (lane == 0u) atomicAdd(p, 1u);
#else
    if (lane == 0u) __atomic_fetch_add(LDSP(uint32_t, p), 1u, __ATOMIC_RELAXED);
#endif
}
__device__ __forceinline__ uint32_t first(uint32_t v) {
#ifdef HY41_EMU
    return uint32_t(::emu::wave_exchange(v)[0]);
#else
    return __builtin_amdgcn_readfirstlane(v);
#endif
}
// The number of the lane, computed again instead of being held in a register through the products.
__device__ __forceinline__ uint32_t lane_again(uint32_t lane) {
#ifndef HY41_EMU
    asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\tv_mbcnt_hi_u32_b32 %0, -1, %0" : "=v"(lane));
#endif
    return lane;
}
__device__ __forceinline__ void rest() {
#ifdef HY41_EMU
    ::emu::yield();
#else
    __builtin_amdgcn_s_sleep(1);
#endif
}
__device__ __forceinline__ uint32_t of_lane(uint32_t v, uint32_t lane) {
#ifdef HY41_EMU
    return uint32_t(::emu::wave_exchange(v)[lane]);
#else
    return __builtin_amdgcn_readlane(v, lane);
#endif
}
__device__ __forceinline__ uint32_t peek(const uint32_t* p) {
#ifdef HY41_EMU
    return *p;
#else
    return __atomic_load_n(LDSP(const uint32_t, p), __ATOMIC_RELAXED);
#endif
}
// early: what peek saw some time ago; asks again only when the round was not known then
__device__ __forceinline__ uint32_t round_of(const Mem& m, uint32_t n, uint32_t early) {
    uint32_t c = same(early);
    for (uint32_t i = 0; c == 0u && i < kPullPolls; ++i) {
        rest();
        c = same(peek(m.round + n));
    }
    return c == 0u || c == kEnd ? kEnd : c - 1u;          // a wait that ran out: the count of the rows shows that some are missing
}
__device__ __forceinline__ void pin(Lane& o) {
#ifndef HY41_EMU
    asm("" : "+v"(o.a));
#if VJ_HY_FMT == 23 || VJ_HY_FMT == 21
    asm("" : "+v"(o.h));
#endif
#if VJ_HY_FMT != 23
    asm("" : "+v"(o.d));
#if VJ_HY_FMT != 16
    asm("" : "+v"(o.b));
#endif
#endif
#endif
}
__device__ __forceinline__ void run(const PullArgs& k, uint32_t group, uint32_t tid, Mem& m) {
    if (k.abi != kPullAbi || !pull_groups_ok(k.groups) || group >= k.groups) return;
    const uint32_t blk = tid >> 4, l = tid & 15u, lane = tid & 63u, wave = same(tid >> 6);
    const auto tw = gp<const uint32_t>(reinterpret_cast<uint64_t>(kTab.w));
    for (uint32_t i = tid; i < kTabWords / 4u; i += kLanes) {
        uint4 tv;
        __builtin_memcpy(&tv, tw + 4u * i, 16);
        __builtin_memcpy(m.tab + 4u * i, &tv, 16);
    }
    const auto ids = gp<const uint32_t>(k.ids);
    uint32_t box = ids[l] * k.stride;                      // lane e of every wave knows where expert e is; lane 16 of wave 0 holds the number it asked for
    if (tid < kPullCap + 4u) m.round[tid] = tid < kPullFixed ? group + tid * k.groups + 1u : 0u;
    if (tid < kPullCap) m.cnt[tid] = 0u;
    if (tid == 0u) m.late = 0u, m.ended = 0u;
    const auto w = gp<const uint8_t>(k.w);
    Lane o(kGuBlocks, blk, l, 0u);
    const auto at = [&](uint32_t off) {
        auto q = w + off;
#ifndef HY41_EMU
        asm("" : "+s"(q));
#endif
        pin(o);
        return q;
    };
    const auto off = [&](uint32_t c) { return of_lane(box, c / kPullPer) + (c % kPullPer) * kPullRows * kRowUb; };
    uint32_t c = group;
    Row r0 = o.fetch(at(ids[c / kPullPer] * k.stride + (c % kPullPer) * kPullRows * kRowUb)), r1;
    float x[16];
    __builtin_memcpy(x, gp<const float>(k.u) + ((blk < 6u ? blk : blk - 6u) << 8) + l * 16u, 64);
    __builtin_amdgcn_sched_barrier(0);
    float peak = 0.f;
#pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) peak = fmaxf(peak, __builtin_fabsf(x[i]));
    const float boost = peak < .5f ? 65536.f : 1.f, restore = peak < .5f ? 1.f / 65536.f : 1.f;
    uint32_t xh[8], xr[8];
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        split2(x[2u * i] * boost, x[2u * i + 1u] * boost, xh[i], xr[i]);
        __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();                                      // table, bases and counters are complete
    const Lds tab = lds_ptr(m.tab);
    const auto cnt = gp<uint32_t>(k.count);
    uint32_t n = 0u, last = 0u, before = 0u, owe = 0u;   // last, before: rounds n - 1 and n - 2. owe: round whose activations are on their way to the second-level cache, plus one
    float prev = 0.f;
    const auto store = [&](uint32_t i, uint32_t chunk) {
        uint32_t there = same(peek(m.cnt + i));
        for (uint32_t t = 0; t < kPullPolls && there != kWaves; ++t) rest(), there = same(peek(m.cnt + i));   // until all three waves are done with round i
        const uint32_t row = lane_again(lane);
        if (row >= kPullRows) return;
        float q[4], g, v;                                  // in the order of vj_hy41_exp_row1.hip; four at a time, registers are short
        __builtin_memcpy(q, m.part[i][row], 16);
        g = (((0.f + q[0]) + q[1]) + q[2]) + q[3];
        __builtin_memcpy(q, m.part[i][row] + 4, 16);
        g = (g + q[0]) + q[1];
        v = (0.f + q[2]) + q[3];
        __builtin_memcpy(q, m.part[i][row] + 8, 16);
        v = (((v + q[0]) + q[1]) + q[2]) + q[3];
        g = fminf(g, k.clamp);
        v = fminf(fmaxf(v, -k.clamp), k.clamp);
        gp<float>(k.a)[chunk * kPullRows + row] = g / (1.f + expf1(-g)) * v;
    };
    // Only once the stores of the round have completed: after a full wait, or after data came back that was asked for later than the stores
    // (loads and stores of a wave complete in the order of their issue on this card, "Vega" ISA manual, VM_CNT).
    const auto report = [&](uint32_t chunk) {
        if (!k.ready) return;
        const auto rd = gp<uint32_t>(k.ready) + chunk / kPullNeed * 16u;
#ifdef HY41_EMU
        if (lane_again(lane) == 0u) atomicAdd(rd, 1u);
#else
        __atomic_signal_fence(__ATOMIC_SEQ_CST);
        if (lane_again(lane) == 0u) __atomic_fetch_add(rd, 1u, __ATOMIC_RELAXED);
        __atomic_signal_fence(__ATOMIC_SEQ_CST);
#endif
    };
    const auto settle = [&] {
#ifndef HY41_EMU
        __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
    };
#pragma nounroll
    for (;;) {
        // ---- first row; the second one is on its way, and so is the number of the round after next
        if (wave == 0u && n + kPullFixed < kPullCap) {
#ifdef HY41_EMU
            if (lane == kExpSlots) box = atomicAdd(cnt, 1u);
#else
            if (lane == kExpSlots) box = __atomic_fetch_add(cnt, 1u, __ATOMIC_RELAXED);
#endif
        }
        __builtin_amdgcn_sched_barrier(0);
        const uint32_t now = off(c);
        r1 = o.fetch(at(now + kRowUb));
        __builtin_amdgcn_sched_barrier(0);
        float v = o.eval(r0, xh, xr, tab) * restore;
        __builtin_amdgcn_sched_barrier(0);
        const uint32_t early = peek(m.round + n + 1u);     // here, where the registers of r0 are free again
        const float s1 = sum16(prev);
        prev = v;
        if (n) {
            if (l == 15u) m.part[n - 1u][1][blk] = s1;
            tick(m.cnt + n - 1u, lane);
        }
        __builtin_amdgcn_sched_barrier(0);
        // ---- second row
        const uint32_t next = n + 1u < kPullCap ? round_of(m, n + 1u, early) : kEnd;
        r0 = o.fetch(at(next != kEnd ? off(next) : now));  // never skipped: only then does the wait below spare these loads
        __builtin_amdgcn_sched_barrier(0);
        v = o.eval(r1, xh, xr, tab) * restore;
        const float s0 = sum16(prev);
        prev = v;
#ifndef HY41_EMU
        asm volatile("" :: "v"(prev));                     // r1 is back, and was asked for after the number in box and the stores of the round in owe
#endif
        if (tid == kExpSlots && n + kPullFixed < kPullCap) {
            const uint32_t t = box + kPullFixed * k.groups;
#ifdef HY41_EMU
            m.round[n + kPullFixed] = t < kPullAll ? t + 1u : kEnd;
#else
            __atomic_store_n(LDSP(uint32_t, m.round + n + kPullFixed), t < kPullAll ? t + 1u : kEnd, __ATOMIC_RELAXED);
#endif
        }
        if (owe) report(owe - 1u), owe = 0u;
        if (l == 15u) m.part[n][0][blk] = s0;
        if (n > 1u && (n - 2u) % kWaves == wave) store(n - 2u, before), owe = before + 1u;
        before = last, last = c;
        ++n;
        if (next == kEnd) break;
        c = next;
    }
    const float s1 = sum16(prev);
    const uint32_t me = lane_again(lane);
    if ((me & 15u) == 15u) m.part[n - 1u][1][wave * 4u + (me >> 4)] = s1;
    if (owe) settle(), report(owe - 1u);
    tick(m.cnt + n - 1u, me);
    if (n > 1u && (n - 2u) % kWaves == wave) store(n - 2u, before), settle(), report(before);
    if ((n - 1u) % kWaves == wave) store(n - 1u, last), settle(), report(last);
    // ---- the last group puts the counters back and checks that every round was done
    if (first(count(&m.ended, me)) != kWaves - 1u || me) return;
    const auto done = cnt + 16;
#ifdef HY41_EMU
    const uint32_t old = atomicAdd(done, n << 16 | 1u) + (n << 16 | 1u);
    if ((old & 0xffffu) != k.groups) return;
    cnt[0] = 0u, done[0] = 0u;
    if (old >> 16 != kPullAll) done[1] = 1u;
#else
    const uint32_t old = __atomic_fetch_add(done, n << 16 | 1u, __ATOMIC_RELAXED) + (n << 16 | 1u);
    if ((old & 0xffffu) != k.groups) return;
    __atomic_store_n(cnt, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(done, 0u, __ATOMIC_RELAXED);
    if (old >> 16 != kPullAll) __atomic_store_n(done + 1, 1u, __ATOMIC_RELAXED);
#endif
}
}  // namespace hy41_gu_pull

extern "C" __global__ __launch_bounds__(hy41_gu_pull::kLanes, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_VGPR)))
void VJ_HY_NAME(vegajet::hy41::PullArgs k) {
    __shared__ hy41_gu_pull::Mem scratch;
    hy41_gu_pull::run(k, blockIdx.x, threadIdx.x, scratch);
}
