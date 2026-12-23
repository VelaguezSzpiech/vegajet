// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// VJ_DS41_BAR0_AR_OVERLAP=1: split-publish BAR0 AllReduce protocol helpers (host + device shared).
//
// The publish and poll halves below are the exact protocol of vjds41split::v5_publish_wait
// (ops/kernels/vj_ds41_verify_ar_post_v5.hip, which stays untouched so the protected stock object
// rebuilds byte-identically):
//   R1 every wave drains its own payload stores, one workgroup barrier, then the publisher lanes run
//      s_waitcnt vmcnt(0) and __threadfence_system() before storing the epoch flag (UC, glc+slc);
//   R2 every flag comparison is wrap-safe: (int32_t)(flag - epoch) >= 0;
//   R3 after all three source flags are observed, a system-scope acquire invalidate precedes the
//      workgroup barrier that releases the payload reads;
//   R4 fail-closed bounded timeout (s_memrealtime), sticky abort status bit 2, shared LDS verdict.
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "ops/kernels/vj_ds41_verify_ar_post_v5.hpp"
#include "ops/kernels/vj_ds41_bar0_ar_overlap_abi.hpp"

namespace vjbar0ov {
namespace sp = vjds41split;
namespace b = vjds41batch;
namespace v5 = sp::v5;
namespace bar = vegajet::bar0;
using v5::F4;
using v5::U4;
using v5::U2;

inline constexpr uint64_t kPeerStride = 4ull * vegajet::vmar::kPeerFlagU32Stride; // bytes per source card

VJ_FHD uint64_t tile_flag_slot(uint32_t tile) {
    return static_cast<uint64_t>(tile & (bar::kFlagTiles - 1u)) * 64ull;
}

// Byte-identical to vjwar6::push_rows / v5::push() reading the same FP32 partial: same element<8>
// lane map, same RNE FP16 pairing and same [bank][source][token][column] wire index. `a` only needs
// peer_rx[3], M, epoch, me. Optional swizzled LDS tile image: row stride RowStride words and column
// swizzle col -> col + (col >> 5), which makes both the 8-lane-per-row store and the 32-thread
// stride-4 combine read bank-conflict free; each pushed 8-column group stays contiguous because c is
// a multiple of 8 and (c >> 5) is constant across c..c+7.
template <class A, uint32_t RowStride = kRows, bool Swizzle = false>
VJ_FHD void push_rows(const A& a, uint32_t tile, uint32_t task, const float* y) {
    const uint32_t elem = v5::element<8>(tile, task);
    const uint32_t m = task / v5::pushes, c = (task % v5::pushes) * 8u;
    const float* src = y + m * RowStride + (Swizzle ? c + (c >> 5) : c);
    const F4 lo{src[0], src[1], src[2], src[3]};
    const F4 hi{src[4], src[5], src[6], src[7]};
    const U4 payload = v5::pack(lo, hi);
    const uint32_t index = v5::wire(a.M, a.epoch, a.me, elem) / 8u;
#if defined(__HIPCC__)
#pragma unroll
#endif
    for (uint32_t r = 0; r < b::kTp; ++r) {
        auto dst = vjg<U4>(a.peer_rx[r]) + index;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_nontemporal_store(payload, dst);
#else
        memcpy(dst, &payload, sizeof payload);
#endif
    }
}

#if defined(__HIP_DEVICE_COMPILE__)
// Local copies of the FitQ shared-expert dot helpers used by vj_ds41_fitq_w4_combine (from
// ops/kernels/vj_ds41_k7_moe.hip): same SRD, raw x4/x2 loads, XOR-8 signed-nibble dot, 8-lane
// DPP tree and 7-way left-to-right combine, so the fused combine evaluates every element in the
// identical instruction order without pulling in that header's ABI twins.
__device__ __forceinline__ uint64_t uniform_u64_fitq(uint64_t v) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32));
    return (static_cast<uint64_t>(hi) << 32) | lo;
}
__device__ __forceinline__ __amdgpu_buffer_rsrc_t fitq_srd(uint64_t base) {
    const uint64_t u = uniform_u64_fitq(base);
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF,
                                             0x00027000);
}
template <uint32_t kAux>
__device__ __forceinline__ uint4 fitq_ld_b128(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0u, kAux));
}
template <uint32_t kAux>
__device__ __forceinline__ uint32_t fitq_ld_b16(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, off, 0u, kAux);
}
__device__ __forceinline__ int32_t fitq_dot_q4_bias(const uint4 w, const uint4 xa, const uint4 xb) {
    const uint32_t x0 = w.x ^ 0x88888888u, x1 = w.y ^ 0x88888888u;
    const uint32_t x2 = w.z ^ 0x88888888u, x3 = w.w ^ 0x88888888u;
    int32_t d = __builtin_amdgcn_sdot4(static_cast<int32_t>(x0 & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), 0, false);
    d = __builtin_amdgcn_sdot4(static_cast<int32_t>((x0 >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), d, false);
    d = __builtin_amdgcn_sdot4(static_cast<int32_t>(x1 & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), d, false);
    d = __builtin_amdgcn_sdot4(static_cast<int32_t>((x1 >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), d, false);
    d = __builtin_amdgcn_sdot4(static_cast<int32_t>(x2 & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), d, false);
    d = __builtin_amdgcn_sdot4(static_cast<int32_t>((x2 >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), d, false);
    d = __builtin_amdgcn_sdot4(static_cast<int32_t>(x3 & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), d, false);
    d = __builtin_amdgcn_sdot4(static_cast<int32_t>((x3 >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), d, false);
    return d;
}
__device__ __forceinline__ float fitq_sum8(float v) {
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
    return v;
}
__device__ __forceinline__ float fitq_h2f(uint32_t h) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(h & 0xFFFFu)));
}
__device__ __forceinline__ bool fitq_slot_active(int32_t id, float w) { return id >= 0 && w != 0.0f; }
__device__ __forceinline__ float fitq_combine7(float s0, float s1, float s2, float s3, float s4, float s5,
                                                 float s6) {
    float s = s0; s += s1; s += s2; s += s3; s += s4; s += s5; s += s6; return s;
}

template <class T>
__device__ __forceinline__ T* fitq_gptr(uint64_t va) {
    return reinterpret_cast<T __attribute__((address_space(1)))*>(va);
}
__device__ __forceinline__ void fitq_mark_status(uint64_t status_va) {
    if (status_va != 0ull) atomicOr(vjg<uint32_t>(status_va), 1u);
}

__device__ __forceinline__ void abort_status(uint64_t status) {
    if (!status) return;
    atomicOr(vjg<uint32_t>(status), 2u);
    __threadfence_system();
}

// Push half of v5_publish_wait. Called after the producer's payload stores (one WG owns one 128-col
// tile): drain own stores -> WG barrier -> lanes 0..2 (one per peer) publish epoch into
// peer_flag[c][me][tile]. No poll and no consume here.
template <class A>
VJ_FHD void publish_only(const A& a, uint32_t tile, uint32_t tid) {
    bar::drain_own_stores();
    __syncthreads();
    if (tid < b::kTp) {
        const uint64_t pf = tid == 0u ? a.peer_flag[0] : tid == 1u ? a.peer_flag[1] : a.peer_flag[2];
        const uint64_t pub = pf + static_cast<uint64_t>(a.me) * kPeerStride + tile_flag_slot(tile);
        const uint32_t epoch = a.epoch;
        if (epoch != 0u) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __threadfence_system();
            bar::store_nt4(pub, epoch);
        }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}

// Poll + acquire half of v5_publish_wait: the exact bounded poll loop (wrap-safe >=, three parallel
// source slot loads, uniform ballot exit, timeout, sticky abort poll) followed by the acquire
// invalidate and the workgroup barrier. Returns the shared verdict; *s_ok must start at 1.
VJ_FHD bool wait_and_acquire(const sp::ArArgs& a, uint32_t tile, uint32_t tid, uint32_t* s_ok) {
    if (tid < b::kTp) {
        const uint32_t epoch = a.epoch;
        bool done = false, failed = epoch == 0u;
        if (!failed) {
            const uint64_t f = a.flag + static_cast<uint64_t>(tid) * kPeerStride + tile_flag_slot(tile);
            const uint64_t t0 = vegajet::vmar::ar_clock();
            uint32_t spin = 0u;
            constexpr uint64_t kAllPeers = (1ull << b::kTp) - 1ull;
            while (!done && !failed) {
                const uint32_t flag = bar::load_poll_word<true>(f);
                done = (__ballot(bar::epoch_reached(flag, epoch)) & kAllPeers) == kAllPeers;
                if (!done && (spin & 63u) == 63u) {
                    if ((vegajet::vmar::ar_clock() - t0) >= bar::kTimeoutTicks) failed = true;
                    else if (a.status && (bar::load_poll_word<true>(a.status) & 2u) != 0u) failed = true;
                }
                if (!done && !failed) vegajet::vmar::ar_pause();
                ++spin;
            }
        }
        if (!done && tid == 0u) {
            abort_status(a.status);
            *s_ok = 0u;
        }
    }
    if (tid == 0u) __threadfence_system();
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    return *s_ok != 0u;
}
#endif
} // namespace vjbar0ov
