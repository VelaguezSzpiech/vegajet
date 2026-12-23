// One WG per (independent projection, token). gridDim.y is exactly M.
#define VJ_DS41_MICRO_ROWS_ONLY
#include "vj_ds41_rms_quant.hip"
#include "vj_ds41_verify_micro_batch.hpp"

extern "C" __global__ __launch_bounds__(256)
void vj_ds41_micro_rms(vjmicro::Args args) {
    const uint32_t bx = blockIdx.x;
    uint32_t row = bx, group = 0u, groups = 1u;
    if (gridDim.x == vjmicro::kRmsWorkgroups) {
        if (args.rows[1].base.cols != 0u) {
            row = bx & 1u;
            group = bx >> 1;
            groups = vjmicro::kRmsWorkgroups >> 1;
        } else {
            group = bx;
            groups = vjmicro::kRmsWorkgroups;
        }
    }
    vjrmsq::rms_quant_row(vjmicro::at(args.rows[row], blockIdx.y), group, groups);
}

extern "C" __global__ __launch_bounds__(256)
void vj_ds41_micro_aux(vjmicro::Args args) {
    vjrmsq::quant_aux_row(vjmicro::at(args.rows[0], blockIdx.y));
}
