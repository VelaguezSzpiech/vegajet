// SPDX-License-Identifier: AGPL-3.0-only
// Same 40 spatial tiles and one publish per tile as ar_post_m. The wire is
// still [bank][source][token][column] FP16, independent of lane ownership.
#include <hip/hip_runtime.h>
#include "ops/kernels/vj_ds41_verify_ar_post_v5.hpp"

namespace {
namespace sp = vjds41split;
namespace b = vjds41batch;
namespace bar = vegajet::bar0;
using namespace sp::v5;

#if defined(__HIP_DEVICE_COMPILE__)
// Dual-BAR0 tile collective with the exact ar_post_m / direct-push discipline:
//   R1 every wave drains its payload stores (vmcnt/lgkmcnt) before ONE
//      workgroup barrier; then the leader wave runs s_waitcnt vmcnt(0) and a
//      system release fence before storing the source flag to all three peers;
//   R2 every flag comparison is wrap-safe: (int32_t)(flag - epoch) >= 0;
//   R3 after all three source flags are observed, a system-scope acquire
//      invalidate (buffer_wbinvl1_vol) precedes the workgroup barrier, so the
//      CU's L1 holds no pre-flag copy of a peer's WC payload before reduce.
// The three peers are published and polled by lanes 0..2 in parallel instead
// of one thread looping over c = 0, 1, 2: one store and one poll-load per
// round, one wait, and the descriptor fields live in registers (no LDS
// descriptor reads or repeated lgkmcnt drains inside the poll loop). The
// post-flag store wait is not part of the protocol: the poll below observes
// the local slot itself, and the kernel still drains at exit.
__device__ __forceinline__ void v5_abort(uint64_t status) {
    if (!status) return;
    atomicOr(vjg<uint32_t>(status), 2u);
    __threadfence_system();
}

template<bool Moe, unsigned PayloadWaves = 0>
__device__ __forceinline__ bool v5_publish_wait(const sp::ArArgs& a, uint32_t tile, uint32_t tid,
                                                uint32_t* s_ok, bool valid = true) {
    // A single bad token row vetoes the tile. One writer per payload wave;
    // reuse the release barrier so the three publishers see identical votes.
    __shared__ uint32_t bad[PayloadWaves ? PayloadWaves : 1];
    if constexpr (PayloadWaves) {
        const bool reject = __ballot(!valid) != 0;
        if (!(tid & 63u) && tid / 64u < PayloadWaves) bad[tid / 64u] = reject;
    }
    bar::drain_own_stores();
    __syncthreads();
    constexpr uint64_t kPeerStride = 4ull * vegajet::vmar::kPeerFlagU32Stride;  // bytes per source card
    const uint64_t slot = static_cast<uint64_t>(tile & (bar::kFlagTiles - 1u)) * 64ull;
    if (tid < b::kTp) {
        // Resolve the peer pointer, source index and epoch before the release
        // wait so the flag store issues immediately after the fence.
        const uint64_t pf = tid == 0u ? a.peer_flag[0] : tid == 1u ? a.peer_flag[1] : a.peer_flag[2];
        const uint64_t pub = pf + static_cast<uint64_t>(a.me) * kPeerStride + slot;
        const uint32_t epoch = a.epoch;
        constexpr uint64_t kAllPeers = (1ull << b::kTp) - 1ull;
        bool done = false, failed = epoch == 0u;
#pragma unroll
        for (unsigned w = 0; w < PayloadWaves; ++w) failed |= bad[w] != 0;
        if (!failed) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __threadfence_system();
            bar::store_nt4(pub, epoch);
            const uint64_t f = a.flag + static_cast<uint64_t>(tid) * kPeerStride + slot;
            const uint64_t t0 = vegajet::vmar::ar_clock();
            // Uniform ballot exit: all three lanes poll their own source slot
            // in one glc/slc load instruction; no per-lane loop state.
            uint32_t spin = 0u;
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
            v5_abort(a.status);
            *s_ok = 0u;
        }
    }
    // Acquire invalidate after the waiting lanes have observed every source
    // flag and before the barrier that releases the payload reads.
    if (tid == 0u) __threadfence_system();
    // Drain any remaining flag store before the release barrier (already
    // retired on the success path; also keeps failure paths fully drained).
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    return *s_ok != 0u;
}
#endif

template<bool Moe, bool Opt, bool Combine>
__device__ __forceinline__ void ar_post_t(const sp::ArArgs& a) {
    const uint32_t tid = threadIdx.x, tile = blockIdx.x, M = a.M;
    if (tile >= b::kTiles || M < b::kMinM || M > sp::kArV5MaxM) return;
    __shared__ uint32_t abort_down;
    __shared__ uint32_t s_ok;
    __shared__ Weights mix[4 * sp::kArV5MaxM];
    if (!tid) {
        s_ok = 1u;
        if constexpr (Moe) abort_down = reject_partial(a);
    }
    // Uniform attention path has no partial verdict.
    if constexpr (Moe) {
        __syncthreads();
        if (abort_down) return;
    }

    // Legacy: at most three waves push one 8-element pair per lane. Opt: one
    // 4-element quad per task, so M=2..6 exposes twice as many independent lanes
    // and M=9..12 steps twice through the task space. Both write the same wire.
    if constexpr (Opt) {
#if defined(__HIPCC__)
        #pragma nounroll
#endif
        for (uint32_t task = tid; task < M * quads; task += sp::kArV5Threads)
            push_opt<Combine>(a, tile, task);
    } else {
        if (tid < M * pushes) push<Combine>(a, tile, tid);
    }
    // The last wave stages the small transposed HC matrix while the other
    // waves push. The pre-publish barrier also makes mix visible.
    const uint32_t mk = tid - (sp::kArV5Threads - 64);
    if (a.hc && mk < 4 * M) mix[mk] = weights(vjgc<float>(a.comb), vjgc<float>(a.post), mk);

#if defined(__HIP_DEVICE_COMPILE__)
    const bool ok = v5_publish_wait<Moe>(a, tile, tid, &s_ok);
#else
    const bool ok = false;
#endif
    if constexpr (Opt) finish_opt_t<Moe>(a, tile, tid, ok, mix);
    else finish_t<Moe>(a, tile, tid, ok, mix);
}
template<bool Opt, bool Combine>
__device__ __forceinline__ void ar_post_dispatch(const sp::ArArgs& a) {
    if (a.write_out) ar_post_t<true, Opt, Combine>(a);
    else ar_post_t<false, Opt, Combine>(a);
}
} // namespace

#if defined(VJ_AR_V5_BODY_ONLY)
// Protocol/body only (vj_ds41_verify_wob_ar_v6.hip): no V5 entry points in the including object.
#elif defined(VJ_VERIFY_COMBINE_V5)
extern "C" __global__ __launch_bounds__(sp::kArV5Threads, 6)
void vj_ds41_verify_combine_v5(const sp::ArArgs a) {
    if (!a.write_out || a.M < b::kMinM || a.M > sp::kArV5MaxM || gridDim.x != b::kTiles) return;
    ar_post_t<true, false, true>(a);
    __builtin_amdgcn_s_waitcnt(0);
}
extern "C" __global__ __launch_bounds__(sp::kArV5Threads, 6)
void vj_ds41_verify_combine_v5_opt(const sp::ArArgs a) {
    if (!a.write_out || a.M < b::kMinM || a.M > sp::kArV5MaxM || gridDim.x != b::kTiles) return;
    ar_post_t<true, true, true>(a);
    __builtin_amdgcn_s_waitcnt(0);
}
#else
extern "C" __global__ __launch_bounds__(sp::kArV5Threads, 6)
void vj_ds41_verify_ar_post_v5(const sp::ArArgs a) {
    ar_post_dispatch<false, false>(a);
    // Drain every exit, including a failed Mega tile's verdict.
    __builtin_amdgcn_s_waitcnt(0);
}
extern "C" __global__ __launch_bounds__(sp::kArV5Threads, 6)
void vj_ds41_verify_ar_post_v5_opt(const sp::ArArgs a) {
    ar_post_dispatch<true, false>(a);
    __builtin_amdgcn_s_waitcnt(0);
}
#endif
