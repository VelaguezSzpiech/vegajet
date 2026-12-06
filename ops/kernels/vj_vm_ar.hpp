// SPDX-License-Identifier: AGPL-3.0-only
// Tile-pipelined push-only AllReduce over peer BAR mappings (PEER_BAR_P2P), shared by the gfx906 VM kernel and the
// CPU protocol test (tests/test_vm_ar.cpp, which runs one thread per emulated card on real atomics).
//
// Every card owns `rows` partial outputs split into tiles of `tile_rows`. For each tile a workgroup
//   1. pushes its partial tile into slot [me] of every card's receive buffer (its own included) through the peer
//      mapping, waits for the stores, fences at system scope and posts flag [me][tile] = epoch on every card;
//   2. waits (bounded) until flag [c][tile] == epoch for every card c on its own flag array, then reduces the tile in
//      card order 0, 1, ..., n-1. Every card therefore computes bit-identical sums, whatever the arrival order.
// Tiles are independent, so a fast tile reduces while slower ones are still in flight (no grid barrier). Only the
// receive-side loads bypass the caches (GLC on the device): they read lines a peer wrote over PCIe.
#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define VJ_AR_HD __host__ __device__ __forceinline__
#else
#define VJ_AR_HD inline
#endif

namespace vegajet::vmar {

constexpr uint32_t kMaxCards = 4;
constexpr uint32_t kSpinCap = 5000000u;

struct alignas(16) ArTileDesc {
    uint64_t partial;              // this card's FP32 partial [rows]
    uint64_t out;                  // reduced FP32 [rows] (may alias partial)
    uint64_t peer_rx[kMaxCards];   // card c's receive buffer [n][rows] as mapped on this card
    uint64_t peer_flag[kMaxCards]; // card c's flag array [n][tiles] (u32) as mapped on this card
    uint64_t rx;                   // this card's receive buffer
    uint64_t flag;                 // this card's flag array
    uint32_t me, n, rows, tile_rows, epoch, reserved[3];
};
static_assert(sizeof(ArTileDesc) == 128, "AR tile descriptor ABI");

VJ_AR_HD uint32_t ar_tiles(const ArTileDesc& d) { return (d.rows + d.tile_rows - 1u) / d.tile_rows; }

VJ_AR_HD float ar_load_rx(const float* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    float v;
    asm volatile("global_load_dword %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)" : "=v"(v) : "v"(p) : "memory");
    return v;
#else
    const uint32_t b = __atomic_load_n(reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED);
    float v;
    __builtin_memcpy(&v, &b, 4);
    return v;
#endif
}
VJ_AR_HD void ar_store(float* p, float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    *p = v;
#else
    uint32_t b;
    __builtin_memcpy(&b, &v, 4);
    __atomic_store_n(reinterpret_cast<uint32_t*>(p), b, __ATOMIC_RELAXED);
#endif
}
VJ_AR_HD uint64_t ar_clock() {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime());
#else
    return 0ull;
#endif
}
VJ_AR_HD void ar_fence_system() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __threadfence_system();
#else
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}
VJ_AR_HD void ar_pause() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_s_sleep(1);
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

// Step 1 for tile t, element range [lane0, end) with stride `step` (all lanes of a workgroup call it; `leader`
// posts the flags after the caller's barrier). Split in two so the device can put a workgroup barrier between.
// Back-to-back AllReduces: every AllReduce carries its own increasing epoch, the receive buffer holds two banks
// ([2][n][rows], bank = epoch & 1) and a flag counts as arrived once it has reached the epoch (wrap-safe >=). A card
// can be at most one AllReduce ahead of a peer (it needs that peer's flag to finish the next one), so the bank it
// pushes into is never the one the peer is still reducing, and a flag already advanced by one still satisfies the
// waiter instead of being missed.
VJ_AR_HD uint64_t ar_bank(const ArTileDesc& d) { return static_cast<uint64_t>(d.epoch & 1u) * d.n * d.rows; }
VJ_AR_HD void ar_push_tile(const ArTileDesc& d, uint32_t t, uint32_t lane0, uint32_t step) {
    const float* part = reinterpret_cast<const float*>(d.partial);
    const uint32_t r0 = t * d.tile_rows, r1 = r0 + d.tile_rows < d.rows ? r0 + d.tile_rows : d.rows;
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t vec_end = r0 + ((r1 - r0) & ~3u);
    const bool aligned = ((r0 & 3u) == 0u) && ((d.rows & 3u) == 0u) && ((d.partial & 15u) == 0u);
#endif
    for (uint32_t c = 0; c < d.n; ++c) {
        float* dst = reinterpret_cast<float*>(d.peer_rx[c]) + ar_bank(d) + static_cast<uint64_t>(d.me) * d.rows;
#if defined(__HIP_DEVICE_COMPILE__)
        if (aligned && (reinterpret_cast<uint64_t>(dst) & 15u) == 0u) {
            const float4* p4 = reinterpret_cast<const float4*>(part + r0);
            float4* d4 = reinterpret_cast<float4*>(dst + r0);
            const uint32_t n4 = (vec_end - r0) >> 2;
            for (uint32_t i = lane0; i < n4; i += step) d4[i] = p4[i];
            for (uint32_t r = vec_end + lane0; r < r1; r += step) ar_store(dst + r, part[r]);
            continue;
        }
#endif
        for (uint32_t r = r0 + lane0; r < r1; r += step) ar_store(dst + r, part[r]);
    }
    ar_fence_system();
}
VJ_AR_HD void ar_post_flags(const ArTileDesc& d, uint32_t t) {
    ar_fence_system();
    const uint32_t tiles = ar_tiles(d);
    for (uint32_t c = 0; c < d.n; ++c)
        __atomic_store_n(reinterpret_cast<uint32_t*>(d.peer_flag[c]) + static_cast<uint64_t>(d.me) * tiles + t, d.epoch,
                         __ATOMIC_RELEASE);
}
// Leader only: bounded wait for every card's flag of tile t. false = timed out (a peer never arrived).
// Uses s_memrealtime() (2.0 s at 100 MHz) on gfx906 so timeouts are clock-rate independent.
VJ_AR_HD bool ar_wait_tile(const ArTileDesc& d, uint32_t t) {
    const uint32_t tiles = ar_tiles(d);
    for (uint32_t c = 0; c < d.n; ++c) {
        const uint32_t* f = reinterpret_cast<const uint32_t*>(d.flag) + static_cast<uint64_t>(c) * tiles + t;
#if defined(__HIP_DEVICE_COMPILE__)
        constexpr uint64_t kTimeoutTicks = 200000000ULL;
        const uint64_t t0 = ar_clock();
        while (static_cast<int32_t>(__atomic_load_n(f, __ATOMIC_ACQUIRE) - d.epoch) < 0) {
            if ((ar_clock() - t0) >= kTimeoutTicks) return false;
            ar_pause();
        }
#else
        uint32_t spin = 0;
        while (static_cast<int32_t>(__atomic_load_n(f, __ATOMIC_ACQUIRE) - d.epoch) < 0) {
            if (++spin >= kSpinCap) return false;
            ar_pause();
        }
#endif
    }
    ar_fence_system();
    return true;
}
// Element r of the reduced tile, summed in card order.
VJ_AR_HD float ar_reduce_elem(const ArTileDesc& d, uint32_t r) {
    const float* rx = reinterpret_cast<const float*>(d.rx) + ar_bank(d);
    float s = 0.0f;
    for (uint32_t c = 0; c < d.n; ++c) s += ar_load_rx(rx + static_cast<uint64_t>(c) * d.rows + r);
    return s;
}

}  // namespace vegajet::vmar
