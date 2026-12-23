// SPDX-License-Identifier: AGPL-3.0-only
// Ordered after standalone raw_wob. Only the 40 wire owners and 18
// additional workers participate in the bounded H handoff, never WO-B.
#define VJ_RAW_MEGA
#define VJ_SOL_MEGA
#define VJ_RAGGED_SOL
#define VJ_HC_BOUNDARY_MEGA
#define VJ_HC_BOUNDARY_V3
#include "vj_ds41_raw_sol.hpp"
#include "vj_ds41_router_super.hip"
#include "vj_ds41_hc_boundary_fused.hip"

struct alignas(16) SolMegaArgs {
    vjds41spec::HcBoundaryArgs hc;
    uint64_t router, reserved;
};
static_assert(sizeof(SolMegaArgs) == 272);
extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_sol_mega(SolMegaArgs args) {
    raw_boundary(args.router, args.hc);
}
