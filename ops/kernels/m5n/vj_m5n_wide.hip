// SPDX-License-Identifier: AGPL-3.0-only
// Other launch shapes of the 2..4-row step, same arithmetic per row (tune switches --step-opts of the engine).
#define VJ_GEMV_ROWS 2
#define VJ_STAGE1_LANES vj_m5n_stage1_lanes_quick
#define VJ_ROUTER_TOPK(args, t) router_topk_quick_wg(args, t)
#include "ops/kernels/m5n/vj_m5n_router_fast.hiph"
#include "ops/kernels/m5n/vj_m5n_lanes_body.hiph"

#define VJ_UP_WIDE vj_m5n_up_lat_wide_m4
#define VJ_UP_ROWS 4u
#include "ops/kernels/m5n/vj_m5n_up_wide_body.hiph"
