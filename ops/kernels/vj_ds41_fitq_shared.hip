// SPDX-License-Identifier: AGPL-3.0-only
// Compile separately: no additional entries in the Q3 code object.
#define VJ_DS41_K7_NO_ENTRIES
#include "vj_ds41_k7_moe.hip"
#ifdef __HIPCC__
extern "C" __global__ __launch_bounds__(512, 3)
void vj_ds41_fitq_shared_gu(const vjds41spec::K7GuFusedArgs a) {
    if (a.dim != 5120 || a.inter != 768) return;
    vegajet::ds41k7::dev::gu_body<true, vjds41spec::K7GuFusedArgs, false, true>(a);
    vegajet::bar0::drain_own_stores();
}
extern "C" __global__ __launch_bounds__(1024, 1) __attribute__((amdgpu_num_vgpr(48)))
void vj_ds41_fitq_combine(const vjds41spec::K7DownArgs a) {
    if (a.inter != 768 || a.ar.rows != 5120 || a.ar.tile_rows != 88) return;
    __shared__ vegajet::ds41k7::dev::K7DownSmem sm;
    (void)vegajet::ds41k7::dev::down_body_impl<false, false, true>(a, sm);
    vegajet::bar0::drain_own_stores();
}
extern "C" __global__ __launch_bounds__(1024, 1) __attribute__((amdgpu_num_vgpr(48)))
void vj_ds41_fitq_combine_pair(const vjds41spec::K7DownArgs a) {
    if (a.inter != 768 || a.ar.rows != 5120 || a.ar.tile_rows != 88) return;
    __shared__ vegajet::ds41k7::dev::K7DownSmem sm;
    (void)vegajet::ds41k7::dev::down_body_impl<false, false, true, true>(a, sm);
    vegajet::bar0::drain_own_stores();
}
#endif
