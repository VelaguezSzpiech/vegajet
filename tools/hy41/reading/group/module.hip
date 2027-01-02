// SPDX-License-Identifier: AGPL-3.0-only
// Standalone code-object audit of the two changed symbols.
#define VJ_EXPERT_LIB
#include "ops/kernels/vj_hy41_prefill_expert.hip"
#include "paired.hiph"

extern "C" __global__ VJ_WG256 void vj_hy41_pre_up_iq4xs_v7_t2(VjHy41ExpertArgs a) {
    vj_r02_expert<false>(a);
}
extern "C" __global__ VJ_WG256 void vj_hy41_pre_down_iq4xs_v7_t2(VjHy41ExpertArgs a) {
    vj_r02_expert<true>(a);
}
