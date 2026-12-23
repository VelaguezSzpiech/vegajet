// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// Same-dispatch phase chaining for DS41 batched verify (VJ_DS41_VERIFY_LAUNCH_COLLAPSE=1).
//
// A fused launch runs up to four dependent phases (P0 -> P1 -> P2 -> P3) that used to be
// separate barriered AQL packets on the same card. Roles are assigned by an atomic ticket,
// NOT by blockIdx: the first P0 tickets go to phase 0, the next P1 to phase 1, and so on.
// A work-group only waits for phases with smaller tickets, and every smaller ticket was
// taken by a work-group that is already resident and never waits on a larger ticket, so
// the chain is deadlock-free for any hardware dispatch order and any co-residency (other
// queues, CU masks, LDS limits). No resident-capacity assumption is needed.
//
// Sync block (16 B, rank-local, zero at setup, self-resetting):
//   w0 ticket   w1 phase-0 arrivals   w2 phase-1 arrivals   w3 exit count
// The last work-group to exit (it observes w3 == total-1) zeroes w0..w3. Every other
// work-group has passed all of its waits by then, and the packet's end-of-kernel release
// publishes the reset to the next barriered packet that reuses the block.
//
// Memory model: producers publish with an AGENT-scope release fence before their arrival
// atomic; consumers observe the count with AGENT-scope atomic loads (GLC, L1 bypass) and
// then issue an AGENT acquire fence (buffer_wbinvl1_vol) before touching produced data.
// This is the same AGENT scope the barriered packet boundary used; nothing is SYSTEM.
#include <stdint.h>

namespace vjphase {
inline constexpr uint32_t kSyncBytes = 16u;
inline constexpr uint32_t kTicket = 0u, kArrive0 = 1u, kArrive1 = 2u, kExit = 3u;

#if defined(__HIPCC__) && !defined(VJ_TB_CPU_ONLY)
using U32G = uint32_t __attribute__((address_space(1)))*;
__device__ __forceinline__ U32G word(uint64_t sync, uint32_t i) { return reinterpret_cast<U32G>(sync) + i; }

// Uniform ticket for the whole work-group. `slot` is a caller-owned LDS word.
__device__ __forceinline__ uint32_t ticket(uint64_t sync, uint32_t* slot) {
    if (threadIdx.x == 0u)
        *slot = __hip_atomic_fetch_add(word(sync, kTicket), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    return __builtin_amdgcn_readfirstlane(*slot);
}

// Called by every thread of a producer work-group after its last global store.
__device__ __forceinline__ void arrive(uint64_t sync, uint32_t counter) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0u)
        __hip_atomic_fetch_add(word(sync, counter), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// Called by every thread of a consumer work-group before its first dependent load.
__device__ __forceinline__ void wait(uint64_t sync, uint32_t counter, uint32_t target) {
    if (threadIdx.x == 0u) {
        const U32G p = word(sync, counter);
        for (uint32_t spin = 0u;
             __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target; ++spin)
            if (spin >= 16u) __builtin_amdgcn_s_sleep(2);
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

// Called by every thread of every role work-group (also after an early body return).
__device__ __forceinline__ void leave(uint64_t sync, uint32_t total) {
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t old =
            __hip_atomic_fetch_add(word(sync, kExit), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (old == total - 1u) {
            __hip_atomic_store(word(sync, kExit), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(word(sync, kTicket), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(word(sync, kArrive0), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(word(sync, kArrive1), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}
#endif
} // namespace vjphase
