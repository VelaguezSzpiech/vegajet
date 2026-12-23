// SPDX-License-Identifier: AGPL-3.0-only
// vj_m5n_stage1_m with the GDP gate logits taken from the launch before (GdpKA::rec) and the plan's item bases from a scan.
#define VJ_GEMV_ROWS 2
#include "ops/kernels/vj_m5n_gdp_stage.hiph"
#include "ops/kernels/m5n/vj_m5n_attn_body.hiph"
#include "ops/kernels/m5n/vj_m5n_moe_body.hiph"
#include "ops/kernels/m5n/vj_m5n_stage_abi.hpp"

using namespace vegajet::m5n;
#define VJ_KERNARG(T) (const __attribute__((address_space(4))) T*)__builtin_amdgcn_kernarg_segment_ptr()

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_stage1_fast_m(const Stage1KA) {
    const auto* k = VJ_KERNARG(Stage1KA);
    uint32_t g = blockIdx.x;
    if (g < k->gdp_wgs) {
        const auto& a = *(const GdpKA*)&k->gdp;
        vjm5ngdp::step4_stage_wg<false>(a, g % a.nh, g / a.nh);
        return;
    }
    g -= k->gdp_wgs;
    if (g < k->ln_wgs) {
        layernorm_wg(*(const m5n::LayerNormArgs*)&k->ln, make_uint3(g, 0u, 0u));
        return;
    }
    g -= k->ln_wgs;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    if (k->moe_waves) {
        if (g == 0u) {  // wave t routes row t, then the group plans the expert items of all rows
            if (wave < k->plan.M) router_topk_wg(*(const m5n::RouterArgs*)&k->router, make_uint3(wave, 0u, 0u));
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __syncthreads();
            router_plan_wg<true>(*(const m5n::PlanArgs*)&k->plan, make_uint3(0u, 0u, 0u));
            return;
        }
        --g;
    }
    uint32_t w = g * 4u + wave;
    if (w < k->moe_waves) {
        quant_wg(*(const m5n::QuantArgs*)&k->quant, make_uint3(w % 12u, w / 12u, 0u));
        return;
    }
    w -= k->moe_waves;
    if (w >= k->attn_waves) return;
    const uint32_t kv = 4u * k->ln_wgs;  // attention blocks: one layernorm group per row
    if (w < kv) kv_append_wg(*(const m5n::KvAppendArgs*)&k->kv, make_uint3(w & 3u, w >> 2, 0u));
    else attn_q_wg(*(const m5n::AttnQArgs*)&k->q, make_uint3((w - kv) & 1u, (w - kv) >> 1, 0u));
}
