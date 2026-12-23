// SPDX-License-Identifier: AGPL-3.0-only
// Separate module: the default K7 code object does not contain these entry points.
#define VJ_DS41_K7_NO_ENTRIES
#define VJ_DS41_K7_ULTRA_ENTRIES
#include "ops/kernels/vj_ds41_k7_moe.hip"

extern "C" __global__ __launch_bounds__(512, 3)
void vj_ds41_k7_gu_fused_ultra(const vjds41spec::K7GuFusedArgs a) {
    vegajet::ds41k7::dev::gu_body<true, vjds41spec::K7GuFusedArgs, true>(a);
}

extern "C" __global__ __launch_bounds__(1024, 1)
void vj_ds41_k7_down_ultra(const vjds41spec::K7DownArgs a) {
    __shared__ vegajet::ds41k7::dev::K7DownSmem sm;
    (void)vegajet::ds41k7::dev::down_body_impl<true>(a, sm);
}
