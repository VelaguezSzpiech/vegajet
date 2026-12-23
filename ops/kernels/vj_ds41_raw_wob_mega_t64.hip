// SPDX-License-Identifier: AGPL-3.0-only
// 64-tile (80 rows/tile) WO-B + mega receive: 64 WGs x 512 threads fill all
// 60 MI50 CUs while keeping the exact per-row FP32/FP16 reduction order.
#define VJ_WOB_T64
#define VJ_WOB_MEGA_FUSED
#include "vj_ds41_raw_wob_bar0.hip"
#include "vj_ds41_raw_mega_recv.hip"

extern "C" __global__ __launch_bounds__(512, 6) void vj_ds41_raw_wob_mega_t64(vjwob::FusedArgs a) {
    vjwob::project<512>(a.push, a.recv.hc.epoch);
    vegajet::bar0::drain_own_stores();
    __syncthreads();
    raw_boundary<false>(a.recv.router, a.recv.hc);
}
