// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_dspark_v4_finish.hiph"
#include "vj_dspark_v4.hiph"
#undef VJ_HD
#define VJ_DSPARK_V4_ROUTER_ROW
#define VJ_ROUTER_ONLY_R (VJ_ROUTER_MAX_R + 1)
#include "vj_router_sqrtsoftplus_topp.hip"
namespace vjdsparkv4 {
extern "C" __global__ __launch_bounds__(256,6) void vj_dspark_v4_router(Router a) {
    // Reuse V3's exact batch dot/quant producer, including its 1-D grid
    // for Workgroup format. The final arrival covers every quant WG too.
    vjdsparkv3::vj_dspark_f32_v3_batch({a.logits.table,a.logits.n,0});
    if (!finish(a.arrived)) return;
    struct Row {
        const float *logits, *bias;
        int* ids;
        float* weights;
        int* eff;
        int tokens, experts, k, stride;
        float temp, scale, threshold;
        int minimum, renorm;
    };
    static_assert(sizeof(Row)==80);
    // R=2 also handles R=1: the second key is the same zero sentinel
    // used for the empty third slot. All other routing policy is shared.
    for (unsigned q = __builtin_amdgcn_readfirstlane(threadIdx.x/64); q < a.route.n; q += 4) {
        const auto r = record<Row>(a.route.table,q);
        vj_router_body<2,3>(r.logits,r.bias,r.ids,r.weights,r.eff,r.tokens,r.experts,r.k,r.stride,
                            r.temp,r.scale,r.threshold,r.minimum,r.renorm);
    }
    __threadfence();
}
} // namespace vjdsparkv4
