// SPDX-License-Identifier: AGPL-3.0-only
// TP3 verify: one WG per shard tile, one BAR0 handoff for all token rows.
#ifndef VJ_ENGRAM_GATHER_CPU
#include <hip/hip_runtime.h>
#endif
#include "vj_bar0_direct_push.hiph"
#include "vj_ds41_engram_batch_gather.hpp"

namespace vegajet::engram_gather {
#if defined(__HIP_DEVICE_COMPILE__) || defined(VJ_ENGRAM_GATHER_CPU)
#ifdef VJ_ENGRAM_GATHER_CPU
using Word = uint32_t;
inline void store_nt4(uint64_t dst, uint32_t v) { *reinterpret_cast<Word*>(dst) = v; }
inline uint32_t load_nt4(uint64_t src) { return *reinterpret_cast<const Word*>(src); }
#else
using Word = uint32_t __attribute__((address_space(1)));
using bar0::store_nt4;
using bar0::load_nt4;
#endif

VJ_B0_DEV void push_rows(const BatchArgs& a, uint32_t i) {
    if (i >= kPitch) return;
    const auto& d = a.ar;
    const uint32_t lo = cut(kFull, d.me);
    const bool real = i < cut(kFull, d.me + 1) - lo;
    const auto src = reinterpret_cast<const Word*>(d.partial);
    const auto out = reinterpret_cast<Word*>(d.out);
#pragma unroll 1
    for (uint32_t m = 0; m < a.M; ++m) {
        const uint32_t v = real ? src[m * a.local_pitch + i] : 0u;
        const uint64_t off = batch_offset(d.epoch, d.me, a.M, m) + 4ull * i;
#pragma unroll
        for (uint32_t c = 0; c < kRanks; ++c)
            if (c != d.me) store_nt4(d.peer_rx[c] + off, v);
        if (real) out[m * kFull + lo + i] = v;
    }
}

VJ_B0_DEV void pull_rows(const BatchArgs& a, uint32_t i) {
    const auto& d = a.ar;
    const auto out = reinterpret_cast<Word*>(d.out);
#pragma unroll
    for (uint32_t c = 0; c < kRanks; ++c) {
        const uint32_t lo = cut(kFull, c);
        if (c == d.me || i >= cut(kFull, c + 1) - lo) continue;
#pragma unroll 1
        for (uint32_t m = 0; m < a.M; ++m) {
            const uint64_t off = batch_offset(d.epoch, c, a.M, m) + 4ull * i;
            out[m * kFull + lo + i] = load_nt4(d.rx + off);
        }
    }
}
#endif
} // namespace vegajet::engram_gather

#ifndef VJ_ENGRAM_GATHER_CPU
extern "C" __global__ __launch_bounds__(256) void vj_ds41_engram_batch_gather(
    const vegajet::engram_gather::BatchArgs a) {
#if defined(__HIP_DEVICE_COMPILE__)
    using namespace vegajet;
    using namespace engram_gather;
    const auto& d = a.ar;
    const uint32_t tile = blockIdx.x, tid = threadIdx.x, i = tile * kTile + tid;
    if (tile >= kTiles || !a.M || a.M > kMaxM || d.n != kRanks || d.me >= kRanks || !d.epoch ||
        d.rows != kPitch || d.tile_rows != kTile || a.local_pitch < cut(kFull, d.me + 1) - cut(kFull, d.me)) return;
    push_rows(a, i);
    // Even inactive lanes on tile 33 join both barriers. Drain every wave,
    // then leader release, bounded wrap-safe wait and acquire invalidate.
    if (!bar0::publish_and_wait(d, tile, tid, reinterpret_cast<uint32_t*>(a.status))) return;
    pull_rows(a, i);
    bar0::drain_own_stores();
#endif
}
#endif
