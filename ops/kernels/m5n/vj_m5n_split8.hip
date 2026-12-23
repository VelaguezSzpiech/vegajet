// SPDX-License-Identifier: AGPL-3.0-only
// 5..8 rows (--step-opts router-split): the router's product and its top 10 in two groups of four rows side by side.
#define VJ_GEMV_ROWS 2
#define VJ_STAGE1_LANES vj_m5n_stage1_lanes_split
#define VJ_STAGE1_KA Stage1SplitKA
#define VJ_STAGE1_SPLIT
#define VJ_ROUTER_TOPK(args, t) router_topk_quick_wg(args, t)
#include "ops/kernels/m5n/vj_m5n_router_fast.hiph"
#include "ops/kernels/m5n/vj_m5n_lanes_body.hiph"
#include "ops/kernels/m5n/vj_m5n_set_wide.hiph"

extern "C" __global__ __launch_bounds__(256, 5) void vj_m5n_gemv_set_split_m5(const GemvSetFastKA) { set_wide<5u, true>(); }
extern "C" __global__ __launch_bounds__(256, 5) void vj_m5n_gemv_set_split_m6(const GemvSetFastKA) { set_wide<6u, true>(); }
extern "C" __global__ __launch_bounds__(256, 5) void vj_m5n_gemv_set_split_m7(const GemvSetFastKA) { set_wide<7u, true>(); }
extern "C" __global__ __launch_bounds__(256, 5) void vj_m5n_gemv_set_split_m8(const GemvSetFastKA) { set_wide<8u, true>(); }
