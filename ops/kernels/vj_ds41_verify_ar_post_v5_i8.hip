// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in VJ_DS41_VERIFY_BAR0_INT8=1 (default OFF): symmetric per-128-column
// FP16-scaled INT8 BAR0 wire variants of vj_ds41_verify_ar_post_v5 and
// vj_ds41_verify_combine_v5.
//
// Reuses v5_publish_wait with a workgroup payload veto so ALL BAR0 ordering/safety invariants
// are identical to FP16 V5:
//   - <=40 spatial tiles (kTiles == 40, kTile == 128)
//   - every wave drains its own stores before the pre-publish barrier
//   - s_waitcnt vmcnt(0) + __threadfence_system() before flag publish
//   - wrap-safe (int32_t)(flag - epoch) >= 0 polling with timeout + sticky abort
//   - buffer_wbinvl1_vol (__threadfence_system()) acquire before payload reads
//   - exact 128-byte sp::ArArgs kernarg ABI, zero flat ops, zero spills
#include <hip/hip_runtime.h>
#define VJ_AR_V5_BODY_ONLY
#include "ops/kernels/vj_ds41_verify_ar_post_v5.hip"
#include "ops/kernels/vj_ds41_verify_ar_post_v5_i8.hpp"

namespace {
template<bool Combine>
__device__ __forceinline__ void ar_post_i8_t(const sp::ArArgs& a) {
    const uint32_t tid = threadIdx.x, tile = blockIdx.x, M = a.M;
    if (tile >= b::kTiles || M < b::kMinM || M > sp::kArV5MaxM) return;
    __shared__ uint32_t abort_down;
    __shared__ uint32_t s_ok;
    __shared__ Weights mix[4 * sp::kArV5MaxM];
    if (!tid) {
        s_ok = 1u;
        if (a.write_out) abort_down = reject_partial(a);
    }
    if (a.write_out) {
        __syncthreads();
        if (abort_down) return;
    }

    const bool valid = sp::v5::i8::push_i8<Combine>(a, tile, tid);

    // The last wave stages the small transposed HC matrix before publish.
    const uint32_t mk = tid - (sp::kArV5Threads - 64);
    if (a.hc && mk < 4 * M) mix[mk] = weights(vjgc<float>(a.comb), vjgc<float>(a.post), mk);

#if defined(__HIP_DEVICE_COMPILE__)
    const bool ok = v5_publish_wait<false, sp::kArV5Threads / 64>(a, tile, tid, &s_ok, valid);
#else
    const bool ok = false;
#endif
    if (a.write_out) sp::v5::i8::finish_i8_t<true>(a, tile, tid, ok, mix);
    else sp::v5::i8::finish_i8_t<false>(a, tile, tid, ok, mix);
}
} // namespace

extern "C" __global__ __launch_bounds__(sp::kArV5Threads, 5)
void vj_ds41_verify_ar_post_v5_i8(const sp::ArArgs a) {
    ar_post_i8_t<false>(a);
    // Drain every exit, including a failed Mega tile's verdict.
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(sp::kArV5Threads, 5)
void vj_ds41_verify_combine_v5_i8(const sp::ArArgs a) {
    if (!a.write_out || a.M < b::kMinM || a.M > sp::kArV5MaxM || gridDim.x != b::kTiles) return;
    ar_post_i8_t<true>(a);
    __builtin_amdgcn_s_waitcnt(0);
}
