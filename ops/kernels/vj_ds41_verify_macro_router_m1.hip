// SPDX-License-Identifier: AGPL-3.0-only
// Specialize the same Wave64 expert dot, Top-6 and GU schedule for the unpaired root.
#define VJ_MOE_PREP_HELPERS
#include "vj_ds41_verify_macro_router.hip"
extern "C" __global__ __launch_bounds__(256, 5) __attribute__((amdgpu_num_vgpr(40)))
void vj_verify_macro_router_m1(vjmacro::Router packet) {
    if (packet.route.M != 1u) return;
    macro_route(packet);
    __builtin_amdgcn_s_waitcnt(0);
}
