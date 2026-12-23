// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_act_bridge.hip"
#define VJ_WOB_MEGA_FUSED
#define VJ_WOB_FITQ_STAGE0
#define VJ_RAGGED_SOL
#include "vj_ds41_raw_wob_bar0.hip"
#include "vj_ds41_raw_mega_recv.hip"

namespace vjwob {
struct Stage0Args {
    FusedArgs wob;
    fitq_act::Args frame;
};
static_assert(sizeof(Stage0Args) == 400 && offsetof(Stage0Args, frame) == 368);
}
extern "C" __global__ __launch_bounds__(512, 6) __attribute__((amdgpu_num_vgpr(40)))
void vj_ds41_raw_wob_stage0(vjwob::Stage0Args a) {
    vjwob::project<512>(a.wob.push, a.wob.recv.hc.epoch);
    vegajet::bar0::drain_own_stores();
    __syncthreads();
    raw_boundary<false>(a.wob.recv.router, a.frame, a.wob.recv.hc);
}
