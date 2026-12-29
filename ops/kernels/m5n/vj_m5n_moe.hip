// SPDX-License-Identifier: AGPL-3.0-only
// Entry points of the latent MoE kernels; bodies and grids: vj_m5n_moe_body.hiph.
#include "ops/kernels/m5n/vj_m5n_ar.hiph"
#include "ops/kernels/m5n/vj_m5n_moe_body.hiph"

#ifndef M5N_EX8
extern "C" __global__ __launch_bounds__(64) void vj_m5n_quant(const QuantArgs a) { quant_wg(a, make_uint3(blockIdx.x, blockIdx.y, blockIdx.z)); }
extern "C" __global__ __launch_bounds__(64) void vj_m5n_router_topk(const RouterArgs a) { router_topk_wg(a, make_uint3(blockIdx.x, blockIdx.y, blockIdx.z)); }
extern "C" __global__ __launch_bounds__(256) void vj_m5n_router_plan(const PlanArgs a) { router_plan_wg(a, make_uint3(blockIdx.x, blockIdx.y, blockIdx.z)); }
#endif
extern "C" __global__ __launch_bounds__(256) void vj_m5n_moe_up(const UpArgs a) { moe_up_wg<false, true>(a, make_uint3(blockIdx.x, blockIdx.y, blockIdx.z)); }
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_moe_down(const DownArgs a) { moe_down_wg(a, make_uint3(blockIdx.x, blockIdx.y, blockIdx.z)); }
#ifndef M5N_EX8
extern "C" __global__ __launch_bounds__(64) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_moe_reduce(const ReduceArgs a) { moe_reduce_wg(a, make_uint3(blockIdx.x, blockIdx.y, blockIdx.z)); }
extern "C" __global__ __launch_bounds__(256) void vj_m5n_moe_norm(const NormArgs a) { moe_norm_wg(a, make_uint3(blockIdx.x, blockIdx.y, blockIdx.z)); }

// One token: all-reduce of [mixer partial | latent partial] whose latent tiles are computed here (moe_reduce of token 0),
// so the exchange does not wait for a separate launch. ar.x holds the mixer partial; elements from `split` on are ours.
extern "C" __global__ __launch_bounds__(256)
__attribute__((amdgpu_num_vgpr(48))) void vj_m5n_reduce_allreduce(const vegajet::m5n::AllreduceKA ar, const ReduceArgs a, const uint32_t split) {
    const uint32_t first = blockIdx.x * 256u, i = first + threadIdx.x;
    float v = 0.0f;
    if (first >= split) {
        if (i < ar.count) v = reduce_row<4>(a, 0u, i - split);
    } else {
        v = ar.x[i];
    }
    vegajet::m5n::ar_exchange(ar, v);
}
#endif
