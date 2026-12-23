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
constexpr uint32_t kArFlagFp16Wire = 1u;  // pack 2x FP16 per u32 over PCIe BAR0, accumulate FP32 on RX
constexpr uint32_t kPeerFlagU32Stride = 1024u;  // 64 x 64 B isolated MTYPE_UC lines per peer (kArFlagPeerBytes / 4)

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

VJ_AR_HD uint32_t ar_load_rx_u32(const uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)" : "=v"(v) : "v"(p) : "memory");
    return v;
#else
    return __atomic_load_n(p, __ATOMIC_RELAXED);
#endif
}
VJ_AR_HD float ar_load_rx(const float* p) {
    const uint32_t b = ar_load_rx_u32(reinterpret_cast<const uint32_t*>(p));
    float v;
    __builtin_memcpy(&v, &b, 4);
    return v;
}
VJ_AR_HD uint16_t ar_f32_to_f16(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __half_as_ushort(__float2half_rn(f));
#else
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((u >> 23) & 0xffu) - 127 + 15;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    // Match the device RNE overflow boundary even in the truncating host model.
    if ((u & 0x7fffffffu) >= 0x477ff000u) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((u >> 13) & 0x3ffu));
#endif
}
// Check the converted bits, not FP32 finiteness: finite sums can overflow the wire.
VJ_AR_HD bool ar_finite_pair(uint32_t w) {
    return (w & 0x7c00u) != 0x7c00u && (w & 0x7c000000u) != 0x7c000000u;
}
VJ_AR_HD bool ar_finite_half(float value) {
    return (ar_f32_to_f16(value) & 0x7c00u) != 0x7c00u;
}
VJ_AR_HD uint32_t ar_pack_pair(float lo, float hi) {
    return uint32_t(ar_f32_to_f16(lo)) | (uint32_t(ar_f32_to_f16(hi)) << 16);
}
VJ_AR_HD float ar_f16_to_f32(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) u = sign;
    else if (exp == 31) u = sign | 0x7f800000u | (mant << 13);
    else u = sign | ((exp + 112u) << 23) | (mant << 13);
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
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
// Sticky spin abort. Once any wait of this rank has timed out (status bit 1 = 2u), every later wait of the step --
// in this and in the launches still queued behind it -- gives up instead of spinning its own full timeout: a lost
// peer then drains the rank in about one timeout and the host sees the status, instead of keeping the card busy at
// idle clocks for minutes (a supervisor kills such a process with waves resident). Polled every 64 iterations, so a
// wait that is satisfied quickly never reads it.
VJ_AR_HD bool ar_spin_abort(const uint32_t* status, uint32_t spin) {
#if defined(__HIP_DEVICE_COMPILE__)
    if ((spin & 63u) != 63u || !status) return false;
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(status) : "memory");
    return (v & 2u) != 0u;
#else
    return (spin & 63u) == 63u && status && (*status & 2u);
#endif
}
// Timeout forensics in the IO block: the first wait of a rank to time out records where and on what, in status[11]
// (site << 24 | tag << 16 | expected & 0xffff) and status[12] (the flag value it last read, where recorded); the host
// prints both when the step fails. Those words are IoBlock::reserved[10..11] (MTP draft id, sharded-head max logit),
// which the host reads only after a step whose status is 0 -- and a recorded timeout always sets status bit 1.
enum ArWaitSite : uint32_t { kSiteBarGlc = 1, kSiteTileFlag = 2, kSiteTileFlagPar = 3, kSiteStraightLocal = 4,
                             kSiteStraightPeer = 5, kSiteHeadPeer = 6, kSiteVmArgmax = 7, kSiteGridBarrier = 8,
                             kSiteArTile = 9 };
#if defined(__HIP_DEVICE_COMPILE__)
__device__ __forceinline__ void ar_note_timeout(uint32_t* status, uint32_t site, uint32_t tag,
                                                                 uint32_t expected, uint32_t observed) {
    if (!status) return;
    if (atomicCAS(status + 11, 0u, (site << 24) | ((tag & 0xffu) << 16) | (expected & 0xffffu)) == 0u)
        atomicExch(status + 12, observed);
    atomicOr(status, 2u);
}
// The same record without the observed flag (status[12] stays 0): for wait sites inlined into many copies.
__device__ __forceinline__ void ar_note_site(uint32_t* status, uint32_t site, uint32_t tag, uint32_t expected) {
    if (!status) return;
    // IoBlock status is global even when the descriptor was staged in LDS.
    using GlobalWord = uint32_t __attribute__((address_space(1)))*;
    auto word = reinterpret_cast<GlobalWord>(reinterpret_cast<uint64_t>(status));
    atomicCAS(word + 11, 0u, (site << 24) | ((tag & 0xffu) << 16) | (expected & 0xffffu));
    atomicOr(word, 2u);
}
#else
inline void ar_note_timeout(uint32_t* status, uint32_t, uint32_t, uint32_t, uint32_t) {
    if (status) *status |= 2u;
}
inline void ar_note_site(uint32_t* status, uint32_t, uint32_t, uint32_t) {
    if (status) *status |= 2u;
}
#endif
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
VJ_AR_HD uint32_t ar_row_stride(const ArTileDesc& d) { return d.reserved[1] > d.rows ? d.reserved[1] : d.rows; }
VJ_AR_HD uint64_t ar_bank(const ArTileDesc& d) {
    return static_cast<uint64_t>(d.epoch & 1u) * d.n * ar_row_stride(d);
}
VJ_AR_HD void ar_push_tile(const ArTileDesc& d, uint32_t t, uint32_t lane0, uint32_t step) {
    const float* part = reinterpret_cast<const float*>(d.partial);
    const uint32_t r0 = t * d.tile_rows, r1 = r0 + d.tile_rows < d.rows ? r0 + d.tile_rows : d.rows;
    const uint32_t row_stride = ar_row_stride(d);
    if ((d.reserved[0] & kArFlagFp16Wire) && ((r0 & 7u) == 0u) && ((r1 & 7u) == 0u) && ((row_stride & 7u) == 0u)) {
        const uint32_t pairs_row = row_stride >> 1;
        const uint64_t bank_p = static_cast<uint64_t>(d.epoch & 1u) * d.n * pairs_row;
        for (uint32_t c = 0; c < d.n; ++c) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(d.peer_rx[c]) + bank_p + static_cast<uint64_t>(d.me) * pairs_row;
#if defined(__HIP_DEVICE_COMPILE__)
            if ((reinterpret_cast<uint64_t>(dst) & 15u) == 0u) {
                const uint32_t q0 = r0 >> 3, nq = (r1 - r0) >> 3;
                uint4* d4 = reinterpret_cast<uint4*>(dst) + q0;
                for (uint32_t i = lane0; i < nq; i += step) {
                    const uint32_t r = r0 + (i << 3);
                    const uint32_t w0 = static_cast<uint32_t>(ar_f32_to_f16(part[r + 0u])) |
                                        (static_cast<uint32_t>(ar_f32_to_f16(part[r + 1u])) << 16);
                    const uint32_t w1 = static_cast<uint32_t>(ar_f32_to_f16(part[r + 2u])) |
                                        (static_cast<uint32_t>(ar_f32_to_f16(part[r + 3u])) << 16);
                    const uint32_t w2 = static_cast<uint32_t>(ar_f32_to_f16(part[r + 4u])) |
                                        (static_cast<uint32_t>(ar_f32_to_f16(part[r + 5u])) << 16);
                    const uint32_t w3 = static_cast<uint32_t>(ar_f32_to_f16(part[r + 6u])) |
                                        (static_cast<uint32_t>(ar_f32_to_f16(part[r + 7u])) << 16);
                    d4[i] = make_uint4(w0, w1, w2, w3);
                }
                continue;
            }
#endif
            const uint32_t p0 = r0 >> 1, np = (r1 - r0) >> 1;
            for (uint32_t i = lane0; i < np; i += step) {
                const uint32_t r = r0 + (i << 1);
                dst[p0 + i] = static_cast<uint32_t>(ar_f32_to_f16(part[r])) |
                              (static_cast<uint32_t>(ar_f32_to_f16(part[r + 1u])) << 16);
            }
        }
        ar_fence_system();
        return;
    }
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t vec_end = r0 + ((r1 - r0) & ~3u);
    const bool aligned = ((r0 & 3u) == 0u) && ((d.rows & 3u) == 0u) && ((d.partial & 15u) == 0u);
#endif
    for (uint32_t c = 0; c < d.n; ++c) {
        float* dst = reinterpret_cast<float*>(d.peer_rx[c]) + ar_bank(d) + static_cast<uint64_t>(d.me) * row_stride;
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
    if (ar_tiles(d) > 64u) return;
    ar_fence_system();
    const uint64_t off = static_cast<uint64_t>(d.me) * kPeerFlagU32Stride + static_cast<uint64_t>(t & 63u) * 16u;
    for (uint32_t c = 0; c < d.n; ++c)
        __atomic_store_n(reinterpret_cast<uint32_t*>(d.peer_flag[c]) + off, d.epoch, __ATOMIC_RELEASE);
}
// Leader only: bounded wait for every card's flag of tile t. false = timed out (a peer never arrived).
// Uses s_memrealtime() (2.0 s at 100 MHz) on gfx906 so timeouts are clock-rate independent.
// status (optional): the rank's IO status word -- a prior timeout aborts the wait (ar_spin_abort) and a timeout
// here records its forensics (ar_note_timeout).
VJ_AR_HD bool ar_wait_tile(const ArTileDesc& d, uint32_t t, uint32_t* status = nullptr) {
    if (d.epoch == 0u || ar_tiles(d) > 64u) return false;
    for (uint32_t c = 0; c < d.n; ++c) {
        const uint32_t* f = reinterpret_cast<const uint32_t*>(d.flag) +
                            static_cast<uint64_t>(c) * kPeerFlagU32Stride + static_cast<uint64_t>(t & 63u) * 16u;
#if defined(__HIP_DEVICE_COMPILE__)
        constexpr uint64_t kTimeoutTicks = 200000000ULL;
        const uint64_t t0 = ar_clock();
        for (uint32_t spin = 0u; static_cast<int32_t>(__atomic_load_n(f, __ATOMIC_ACQUIRE) - d.epoch) < 0; ++spin) {
            if ((ar_clock() - t0) >= kTimeoutTicks || ar_spin_abort(status, spin)) {
                ar_note_site(status, kSiteArTile, (c << 6) | (t & 63u), d.epoch);  // inlined in many kernels: no reload
                return false;
            }
            ar_pause();
        }
#else
        uint32_t spin = 0;
        while (static_cast<int32_t>(__atomic_load_n(f, __ATOMIC_ACQUIRE) - d.epoch) < 0) {
            if (++spin >= kSpinCap || ar_spin_abort(status, spin)) {
                ar_note_site(status, kSiteArTile, (c << 6) | (t & 63u), d.epoch);
                return false;
            }
            ar_pause();
        }
#endif
    }
    ar_fence_system();
    return true;
}
// Element r of the reduced tile, summed in card order.
VJ_AR_HD float ar_reduce_elem(const ArTileDesc& d, uint32_t r) {
    const uint32_t row_stride = ar_row_stride(d);
    if ((d.reserved[0] & kArFlagFp16Wire) && ((row_stride & 1u) == 0u)) {
        const uint32_t pairs_row = row_stride >> 1;
        const uint64_t bank_p = static_cast<uint64_t>(d.epoch & 1u) * d.n * pairs_row;
        const uint32_t* rx = reinterpret_cast<const uint32_t*>(d.rx) + bank_p;
        const uint32_t p = r >> 1, sh = (r & 1u) << 4;
        float s = 0.0f;
        for (uint32_t c = 0; c < d.n; ++c)
            s += ar_f16_to_f32(static_cast<uint16_t>((ar_load_rx_u32(rx + static_cast<uint64_t>(c) * pairs_row + p) >> sh) & 0xffffu));
        return s;
    }
    const float* rx = reinterpret_cast<const float*>(d.rx) + ar_bank(d);
    float s = 0.0f;
    for (uint32_t c = 0; c < d.n; ++c) s += ar_load_rx(rx + static_cast<uint64_t>(c) * row_stride + r);
    return s;
}

// Vectorized tile reduction (2 elements per FP16 word, batched glc loads without per-rank vmcnt(0) stalls).
VJ_AR_HD void ar_reduce_tile(const ArTileDesc& d, uint32_t t, uint32_t tid, uint32_t threads) {
    const uint32_t r0 = t * d.tile_rows;
    const uint32_t r1 = (r0 + d.tile_rows < d.rows) ? (r0 + d.tile_rows) : d.rows;
    const uint32_t row_stride = ar_row_stride(d);
    float* out = reinterpret_cast<float*>(d.out);
    if ((d.reserved[0] & kArFlagFp16Wire) && ((r0 & 1u) == 0u) && ((r1 & 1u) == 0u) && ((row_stride & 1u) == 0u)) {
        const uint32_t pairs_row = row_stride >> 1;
        const uint64_t bank_p = static_cast<uint64_t>(d.epoch & 1u) * d.n * pairs_row;
        const uint32_t* rx = reinterpret_cast<const uint32_t*>(d.rx) + bank_p;
        const uint32_t p0 = r0 >> 1, p1 = r1 >> 1;
        for (uint32_t p = p0 + tid; p < p1; p += threads) {
#if defined(__HIP_DEVICE_COMPILE__)
            if (d.n == 3u) {
                uint32_t w0, w1, w2;
                asm volatile(
                    "global_load_dword %0, %3, off glc slc\n\t"
                    "global_load_dword %1, %4, off glc slc\n\t"
                    "global_load_dword %2, %5, off glc slc\n\t"
                    "s_waitcnt vmcnt(0)"
                    : "=&v"(w0), "=&v"(w1), "=&v"(w2)
                    : "v"(rx + p), "v"(rx + pairs_row + p), "v"(rx + 2ull * pairs_row + p)
                    : "memory");
                out[p * 2u] = ar_f16_to_f32(static_cast<uint16_t>(w0 & 0xffffu)) +
                              ar_f16_to_f32(static_cast<uint16_t>(w1 & 0xffffu)) +
                              ar_f16_to_f32(static_cast<uint16_t>(w2 & 0xffffu));
                out[p * 2u + 1u] = ar_f16_to_f32(static_cast<uint16_t>(w0 >> 16)) +
                                   ar_f16_to_f32(static_cast<uint16_t>(w1 >> 16)) +
                                   ar_f16_to_f32(static_cast<uint16_t>(w2 >> 16));
                continue;
            }
#endif
            float s0 = 0.0f, s1 = 0.0f;
            for (uint32_t c = 0; c < d.n; ++c) {
                const uint32_t wc = ar_load_rx_u32(rx + static_cast<uint64_t>(c) * pairs_row + p);
                s0 += ar_f16_to_f32(static_cast<uint16_t>(wc & 0xffffu));
                s1 += ar_f16_to_f32(static_cast<uint16_t>(wc >> 16));
            }
            out[p * 2u] = s0;
            out[p * 2u + 1u] = s1;
        }
        return;
    }
    for (uint32_t r = r0 + tid; r < r1; r += threads) out[r] = ar_reduce_elem(d, r);
}

}  // namespace vegajet::vmar
