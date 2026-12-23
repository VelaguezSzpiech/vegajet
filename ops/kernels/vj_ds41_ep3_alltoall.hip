// SPDX-License-Identifier: AGPL-3.0-only
// Token-level BAR0 All-to-All dispatch & combine kernels for Hybrid TP3-Attention / EP3-MoE
// on 3x MI50 (gfx906).
//
// Design invariants (matching vegajet-bar0-tp3 + gfx906-mi50-isa):
//   * Grid: <<<40, 256>>>  (40 spatial tiles x 128 FP32 columns = 5120 d_model; 40 <= 64 alias-free)
//   * Wire: COH-WC packed FP16 pairs (2x FP16/u32, RNE) + UC coherent flag lines (64 B stride)
//   * Release: every wave drains its own stores (vmcnt/lgkmcnt), WG barrier, leader vmcnt(0) +
//              __threadfence_system() before publishing epoch flags to peers
//   * Wait: wrap-safe (int32_t)(flag - epoch) >= 0, bounded s_memrealtime 2.0 s timeout, sticky
//           abort bit (2u) sampled in poll loop, broadcast ONCE via LDS + WG barrier (never splits WG)
//   * Acquire: __threadfence_system() (buffer_wbinvl1_vol on gfx906) after flags observed, before
//              reading peer RX payload
//   * Determinism: combine reduces cards strictly in order 0 -> 1 -> 2 in FP32 -> bit-identical
//   * Gate cleanliness: ZERO flat ops, ZERO inline-asm global_load_*/buffer_load_*, ZERO manual
//                       vmcnt(>0), ZERO spills/scratch, <= 48 VGPR (target <= 40), tiny .text
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

#include "core/ds41_ep3_moe.hpp"

namespace {
namespace ep3 = vegajet::ds41::ep3;

template <typename T>
using GPtr = T __attribute__((address_space(1)))*;
template <typename T>
using CPtr = const T __attribute__((address_space(1)))*;

__device__ __forceinline__ uint32_t nt_load_u32(uint64_t addr) {
    asm volatile("" ::: "memory");
    return __builtin_nontemporal_load(reinterpret_cast<CPtr<uint32_t>>(addr));
}

__device__ __forceinline__ void nt_store_u32(uint64_t addr, uint32_t val) {
    __builtin_nontemporal_store(val, reinterpret_cast<GPtr<uint32_t>>(addr));
}

__device__ __forceinline__ void drain_wave() {
    asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
}

__device__ __forceinline__ uint64_t bar0_clock() {
    return static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime());
}

__device__ __forceinline__ void bar0_pause() {
    asm volatile("s_sleep 1" ::: "memory");
}

__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
    const uint32_t a = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(lo)));
    const uint32_t b = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(hi)));
    return a | (b << 16);
}

__device__ __forceinline__ void unpack_f16x2(uint32_t w, float& lo, float& hi) {
    lo = __half2float(__ushort_as_half(static_cast<uint16_t>(w & 0xffffu)));
    hi = __half2float(__ushort_as_half(static_cast<uint16_t>(w >> 16)));
}

__device__ __forceinline__ uint64_t rx_pair_offset(uint32_t epoch, uint32_t sender,
                                                   uint32_t m, uint32_t m_stride,
                                                   uint32_t tile, uint32_t pair) {
    const uint64_t bank_slot = static_cast<uint64_t>(epoch & 1u) * ep3::kRanks + sender;
    const uint64_t row_off = (bank_slot * m_stride + m) * (ep3::kDim * 2ull);
    return row_off + static_cast<uint64_t>(tile) * (ep3::kTileCols * 2ull) +
           static_cast<uint64_t>(pair) * 4ull;
}

__device__ __forceinline__ uint64_t flag_byte_offset(uint32_t sender, uint32_t tile) {
    const uint64_t u32_off = static_cast<uint64_t>(sender) * ep3::kPeerFlagU32Stride +
                             static_cast<uint64_t>(tile & (ep3::kFlagTiles - 1u)) * 16ull;
    return u32_off * 4ull;
}

__device__ __forceinline__ void sticky_abort(uint64_t status_ptr, uint32_t bits) {
    if (!status_ptr) return;
    atomicOr(reinterpret_cast<GPtr<uint32_t>>(status_ptr), bits | ep3::kStatusAbort);
    __threadfence_system();
}

__device__ __forceinline__ bool args_valid(const ep3::Ep3AllToAllArgs& a, uint32_t tile) {
    return (tile < ep3::kTiles) && (a.me < ep3::kRanks) &&
           (a.m >= 1u) && (a.m <= ep3::kMaxM) &&
           (a.m_max >= a.m) && (a.m_max <= ep3::kMaxM) &&
           (a.epoch != 0u) && (a.in_ptr != 0u) && (a.out_ptr != 0u) &&
           (a.local_rx != 0u) && (a.local_flag != 0u) && (a.status_ptr != 0u) &&
           (a.peer_rx[0] != 0u) && (a.peer_rx[1] != 0u) && (a.peer_rx[2] != 0u) &&
           (a.peer_flag[0] != 0u) && (a.peer_flag[1] != 0u) && (a.peer_flag[2] != 0u);
}

// Publish this rank's flag[me][tile] = epoch to all 3 ranks (release side of R1).
__device__ __forceinline__ void publish_flags(const ep3::Ep3AllToAllArgs& a, uint32_t tile, uint32_t tid) {
    drain_wave();
    __syncthreads();
    if (tid == 0u) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __threadfence_system();
        const uint64_t off = flag_byte_offset(a.me, tile);
        nt_store_u32(a.peer_flag[0] + off, a.epoch);
        nt_store_u32(a.peer_flag[1] + off, a.epoch);
        nt_store_u32(a.peer_flag[2] + off, a.epoch);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }
}

// Wait for all 3 ranks' flag[c][tile] to reach epoch (wrap-safe + sticky abort + R3 acquire).
// Returns uniform WG verdict broadcast through a single shared word.
__device__ __forceinline__ bool wait_flags(const ep3::Ep3AllToAllArgs& a, uint32_t tile,
                                           uint32_t tid, uint32_t* s_ok) {
    if (tid == 0u) {
        uint32_t ok = 1u;
        const uint64_t t0 = bar0_clock();
        // Fast pre-check for sticky abort from another tile or prior op.
        if ((nt_load_u32(a.status_ptr) & ep3::kStatusAbort) != 0u) {
            ok = 0u;
        } else {
            for (uint32_t c = 0u; c < ep3::kRanks && ok; ++c) {
                const uint64_t faddr = a.local_flag + flag_byte_offset(c, tile);
                uint32_t spin = 0u;
                while (!ep3::epoch_reached(nt_load_u32(faddr), a.epoch)) {
                    if ((spin & 63u) == 63u) {
                        if ((bar0_clock() - t0) >= ep3::kTimeoutTicks ||
                            (nt_load_u32(a.status_ptr) & ep3::kStatusAbort) != 0u) {
                            sticky_abort(a.status_ptr, ep3::kStatusAbort);
                            ok = 0u;
                            break;
                        }
                    }
                    bar0_pause();
                    ++spin;
                }
            }
        }
        if (ok) __threadfence_system();  // R3: buffer_wbinvl1_vol acquire before payload reads
        *s_ok = ok;
    }
    __syncthreads();
    return (*s_ok != 0u);
}

// Push all M tokens' slice of tile `tile` into peer RX banks (dispatch or combine).
// When selective==true (dispatch), only pushes to peer c if dest_mask[m] has bit c set
// (always skips invalid NaN/Inf by setting sticky abort and suppressing flag publish).
template <bool kSelective>
__device__ __forceinline__ bool push_tile_payload(const ep3::Ep3AllToAllArgs& a, uint32_t tile,
                                                  uint32_t tid) {
    uint32_t bad = 0u;
    const uint32_t col_base = tile * ep3::kTileCols;
    const uint32_t total_pairs = a.m * (ep3::kTileCols >> 1);
    for (uint32_t task = tid; task < total_pairs; task += ep3::kThreadsPerTile) {
        const uint32_t m = task >> 6;         // / 64 pairs per tile
        const uint32_t pair = task & 63u;     // 0..63
        const uint32_t col = col_base + (pair << 1);
        const uint64_t src_idx = static_cast<uint64_t>(m) * ep3::kDim + col;
        CPtr<float> in_p = reinterpret_cast<CPtr<float>>(a.in_ptr) + src_idx;
        const float v0 = in_p[0];
        const float v1 = in_p[1];
        if (!ep3::fits_f16(v0) || !ep3::fits_f16(v1)) {
            bad = 1u;
            continue;
        }
        const uint32_t packed = pack_f16x2(v0, v1);
        const uint64_t off = rx_pair_offset(a.epoch, a.me, m, a.m_max, tile, pair);
        if constexpr (kSelective) {
            uint32_t mask = (1u << ep3::kRanks) - 1u;
            if (a.dest_mask_ptr != 0u) {
                mask = nt_load_u32(a.dest_mask_ptr + static_cast<uint64_t>(m) * 4ull);
            }
            if (mask & 1u) nt_store_u32(a.peer_rx[0] + off, packed);
            if (mask & 2u) nt_store_u32(a.peer_rx[1] + off, packed);
            if (mask & 4u) nt_store_u32(a.peer_rx[2] + off, packed);
        } else {
            nt_store_u32(a.peer_rx[0] + off, packed);
            nt_store_u32(a.peer_rx[1] + off, packed);
            nt_store_u32(a.peer_rx[2] + off, packed);
        }
    }

    if (__syncthreads_or(static_cast<int>(bad)) != 0) {
        drain_wave();
        if (tid == 0u) sticky_abort(a.status_ptr, ep3::kStatusBadInput);
        return false;
    }
    return true;
}

__device__ __forceinline__ void reduce_combine_tile(const ep3::Ep3AllToAllArgs& a,
                                                    uint32_t tile, uint32_t tid) {
    const uint32_t col_base = tile * ep3::kTileCols;
    const uint32_t total_pairs = a.m * (ep3::kTileCols >> 1);
    for (uint32_t task = tid; task < total_pairs; task += ep3::kThreadsPerTile) {
        const uint32_t m = task >> 6;
        const uint32_t pair = task & 63u;
        const uint32_t col = col_base + (pair << 1);
        float s0 = 0.0f, s1 = 0.0f;
        // Strict card order 0 -> 1 -> 2 guarantees bit-identical FP32 outputs on every rank.
        for (uint32_t c = 0u; c < ep3::kRanks; ++c) {
            const uint32_t w = nt_load_u32(a.local_rx + rx_pair_offset(a.epoch, c, m, a.m_max, tile, pair));
            float x0, x1;
            unpack_f16x2(w, x0, x1);
            s0 = (c == 0u) ? x0 : __fadd_rn(s0, x0);
            s1 = (c == 0u) ? x1 : __fadd_rn(s1, x1);
        }
        GPtr<float> out_p = reinterpret_cast<GPtr<float>>(a.out_ptr) +
                            static_cast<uint64_t>(m) * ep3::kDim + col;
        out_p[0] = s0;
        out_p[1] = s1;
    }
}

__device__ __forceinline__ void unpack_dispatch_tile(const ep3::Ep3AllToAllArgs& a,
                                                     uint32_t tile, uint32_t tid) {
    const uint32_t col_base = tile * ep3::kTileCols;
    const uint32_t total_pairs = a.m * (ep3::kTileCols >> 1);
    const uint32_t me_bit = 1u << a.me;
    for (uint32_t task = tid; task < total_pairs; task += ep3::kThreadsPerTile) {
        const uint32_t m = task >> 6;
        const uint32_t pair = task & 63u;
        const uint32_t col = col_base + (pair << 1);
        const bool wanted = (a.dest_mask_ptr == 0u) ||
                            ((nt_load_u32(a.dest_mask_ptr + static_cast<uint64_t>(m) * 4ull) & me_bit) != 0u);
        if (!wanted) continue;
        for (uint32_t c = 0u; c < ep3::kRanks; ++c) {
            const uint32_t w = nt_load_u32(a.local_rx + rx_pair_offset(a.epoch, c, m, a.m_max, tile, pair));
            float x0, x1;
            unpack_f16x2(w, x0, x1);
            const uint64_t dst_idx = (static_cast<uint64_t>(c) * a.m_max + m) * ep3::kDim + col;
            GPtr<float> out_p = reinterpret_cast<GPtr<float>>(a.out_ptr) + dst_idx;
            out_p[0] = x0;
            out_p[1] = x1;
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Split-phase Dispatch: post returns immediately (overlap with local experts)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4)
void vj_ds41_ep3_dispatch_post(ep3::Ep3AllToAllArgs a) {
    const uint32_t tile = blockIdx.x, tid = threadIdx.x;
    if (!args_valid(a, tile)) {
        if (tid == 0u && a.status_ptr) sticky_abort(a.status_ptr, ep3::kStatusBadInput | ep3::kStatusAbort);
        return;
    }
    if (!push_tile_payload<true>(a, tile, tid)) return;
    publish_flags(a, tile, tid);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}

extern "C" __global__ __launch_bounds__(256, 4)
void vj_ds41_ep3_dispatch_wait(ep3::Ep3AllToAllArgs a) {
    const uint32_t tile = blockIdx.x, tid = threadIdx.x;
    if (!args_valid(a, tile)) {
        if (tid == 0u && a.status_ptr) sticky_abort(a.status_ptr, ep3::kStatusBadInput | ep3::kStatusAbort);
        return;
    }
    __shared__ uint32_t s_ok;
    if (!wait_flags(a, tile, tid, &s_ok)) return;
    unpack_dispatch_tile(a, tile, tid);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}

// ---------------------------------------------------------------------------
// Split-phase Combine: post returns immediately (overlap with shared expert)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4)
void vj_ds41_ep3_combine_post(ep3::Ep3AllToAllArgs a) {
    const uint32_t tile = blockIdx.x, tid = threadIdx.x;
    if (!args_valid(a, tile)) {
        if (tid == 0u && a.status_ptr) sticky_abort(a.status_ptr, ep3::kStatusBadInput | ep3::kStatusAbort);
        return;
    }
    if (!push_tile_payload<false>(a, tile, tid)) return;
    publish_flags(a, tile, tid);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}

extern "C" __global__ __launch_bounds__(256, 4)
void vj_ds41_ep3_combine_reduce(ep3::Ep3AllToAllArgs a) {
    const uint32_t tile = blockIdx.x, tid = threadIdx.x;
    if (!args_valid(a, tile)) {
        if (tid == 0u && a.status_ptr) sticky_abort(a.status_ptr, ep3::kStatusBadInput | ep3::kStatusAbort);
        return;
    }
    __shared__ uint32_t s_ok;
    if (!wait_flags(a, tile, tid, &s_ok)) return;
    reduce_combine_tile(a, tile, tid);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}

// ---------------------------------------------------------------------------
// Fused Combine: single-launch post + wait + deterministic 0->1->2 FP32 reduce
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4)
void vj_ds41_ep3_alltoall_fused(ep3::Ep3AllToAllArgs a) {
    const uint32_t tile = blockIdx.x, tid = threadIdx.x;
    if (!args_valid(a, tile)) {
        if (tid == 0u && a.status_ptr) sticky_abort(a.status_ptr, ep3::kStatusBadInput | ep3::kStatusAbort);
        return;
    }
    __shared__ uint32_t s_ok;
    if (!push_tile_payload<false>(a, tile, tid)) return;
    publish_flags(a, tile, tid);
    if (!wait_flags(a, tile, tid, &s_ok)) return;
    reduce_combine_tile(a, tile, tid);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}
