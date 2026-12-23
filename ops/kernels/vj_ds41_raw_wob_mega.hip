// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_WOB_MEGA_FUSED
#ifndef VJ_HC_FN_BF16
#define VJ_RAGGED_SOL
#endif
#include "vj_ds41_raw_wob_bar0.hip"
#include "vj_ds41_raw_mega_recv.hip"

extern "C" __global__ __launch_bounds__(512, 6) void vj_ds41_raw_wob_mega(vjwob::FusedArgs a) {
    // Phase-local LDS and registers; no device-call frame on gfx906.
    vjwob::project<512>(a.push, a.recv.hc.epoch);
    vegajet::bar0::drain_own_stores();
    __syncthreads();
    raw_boundary<false>(a.recv.router, a.recv.hc);
}
