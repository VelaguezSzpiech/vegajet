// SPDX-License-Identifier: AGPL-3.0-only
// vj_m5n_stage1 with the router of vj_m5n_router_fast.hiph (--step-opts router-quick1).
#include "ops/kernels/vj_m5n_gdp_stage.hiph"
#include "ops/kernels/m5n/vj_m5n_attn_body.hiph"
#include "ops/kernels/m5n/vj_m5n_router_fast.hiph"
#include "ops/kernels/m5n/vj_m5n_stage_abi.hpp"

using vegajet::m5n::Stage1KA;

extern "C" __global__ __launch_bounds__(256, 4) void vj_m5n_stage1_quick(const Stage1KA) {
    // By reference to the kernarg segment: a by-value struct this large would be copied to scratch.
    const auto* k = (const __attribute__((address_space(4))) Stage1KA*)__builtin_amdgcn_kernarg_segment_ptr();
    uint32_t g = blockIdx.x;
    if (g < k->gdp_wgs) {
        const auto& a = *(const vegajet::m5n::GdpKA*)&k->gdp;
        vjm5ngdp::step4_stage_wg(a, g % a.nh, g / a.nh);
        return;
    }
    g -= k->gdp_wgs;
    if (g < k->ln_wgs) {
        layernorm_wg(*(const m5n::LayerNormArgs*)&k->ln, make_uint3(g, 0u, 0u));
        return;
    }
    uint32_t w = (g - k->ln_wgs) * 4u + __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    if (w < k->moe_waves) {
        if (w == 0u) router_topk_quick_wg<true>(*(const m5n::RouterArgs*)&k->router, 0u);
        else quant_wg(*(const m5n::QuantArgs*)&k->quant, make_uint3(w - 1u, 0u, 0u));
        return;
    }
    w -= k->moe_waves;
    if (w >= k->attn_waves) return;
    if (w < 4u) kv_append_wg(*(const m5n::KvAppendArgs*)&k->kv, make_uint3(w, 0u, 0u));
    else attn_q_wg(*(const m5n::AttnQArgs*)&k->q, make_uint3((w - 4u) & 1u, (w - 4u) >> 1, 0u));
}
