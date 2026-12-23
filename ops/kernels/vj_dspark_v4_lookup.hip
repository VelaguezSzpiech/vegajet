// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_dspark_v4_finish.hiph"
#include "vj_vm_desc.hpp"
#define VJ_DSPARK_V4_LOOKUP
#define VJ_HC_VERIFY_ROWS
#include "vj_ds41_hc_pre_fused.hip"
extern "C" __global__ __launch_bounds__(256,6) void vj_dspark_v4_lookup(vjdsparkv4::Lookup pair) {
    vj_dspark_lookup_pre(pair);
    __threadfence();
}
