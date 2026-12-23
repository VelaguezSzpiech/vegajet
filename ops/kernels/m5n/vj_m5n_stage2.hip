// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/vj_gemv_q8_body.hiph"
#include "ops/kernels/m5n/vj_m5n_attn_body.hiph"
#include "ops/kernels/m5n/vj_m5n_moe_body.hiph"
#include "ops/kernels/m5n/vj_m5n_stage_abi.hpp"

using vegajet::m5n::Stage2KA;

extern "C" __global__ __launch_bounds__(256) void vj_m5n_stage2(const Stage2KA) {
    // By reference to the kernarg segment: a by-value struct this large would be copied to scratch.
    const auto* k = (const __attribute__((address_space(4))) Stage2KA*)__builtin_amdgcn_kernarg_segment_ptr();
    uint32_t g = blockIdx.x;
    if (g < k->o_wgs) {
        gemv_q8_body<true, false, true>(*(const GemvQ8FusedKA*)&k->o, g, 0u, VJ_GLOBAL_PTR(const float, k->o_norm));
        return;
    }
    g -= k->o_wgs;
    if (g < k->prep_wgs) {
        idx_prep_wg(*(const m5n::IdxPrepArgs*)&k->prep, make_uint3(g, 0u, 0u));
        return;
    }
    g -= k->prep_wgs;
    moe_up_wg<true>(*(const m5n::UpArgs*)&k->up, make_uint3(g % k->items, g / k->items, 0u));
}
