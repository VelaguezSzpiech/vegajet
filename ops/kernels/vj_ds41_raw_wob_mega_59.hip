// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_WOB_T59
#define VJ_WOB_MEGA_FUSED
#include <hip/hip_runtime.h>

// Both row pitches fit u24 (5120 x 128 and 136 x 640). Keep LLVM from
// folding the bounded multiply back into a full-rate-cost v_mul_lo_u32.
static __device__ __forceinline__ unsigned wob_offset24(unsigned row, unsigned pitch) {
    unsigned offset;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(offset) : "v"(row), "s"(pitch));
    return offset;
}
#include "vj_ds41_raw_wob_bar0.hip"
#include "vj_ds41_raw_mega_recv.hip"

extern "C" __global__ __launch_bounds__(512, 6) void vj_ds41_raw_wob_mega_59(vjwob::FusedArgs a) {
    vjwob::project<512>(a.push, a.recv.hc.epoch);
    vegajet::bar0::drain_own_stores();
    __syncthreads();
    raw_boundary<false>(a.recv.router, a.recv.hc);
}
