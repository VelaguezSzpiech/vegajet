// SPDX-License-Identifier: AGPL-3.0-only
// Spin-free dual W4A8 -> (Q RMS + packed quant, KV RMS). HC-Pre already
// supplies normalized Q8; never requantize it in each projection tile.
#define VJ_DENSE_V5_BODY_ONLY
#ifdef VJ_TRUNK_WIDE
#include "vj_ds41_verify_dense_v5_m12.hip"
#define VJ_ENTRY vj_ds41_verify_trunk_sol12
#else
#include "vj_ds41_verify_dense_v5.hip"
#ifdef VJ_TRUNK_LEAN
#define VJ_ENTRY vj_ds41_verify_trunk_sol4
#else
#define VJ_ENTRY vj_ds41_verify_trunk_sol
#endif
#endif
#define VJ_DS41_MICRO_ROWS_ONLY
#define VJ_DS41_RMS_QUANT_ROW_ONLY
#include "vj_ds41_rms_quant.hip"
#include "vj_ds41_verify_short.hpp"

extern "C" __global__ __launch_bounds__(192, 5) __attribute__((amdgpu_num_vgpr(40)))
void VJ_ENTRY(vjshort::Args f) {
    __shared__ unsigned last;
#ifdef VJ_TRUNK_WIDE
    vjburst::run<vjdensev3::kW4A8>(f.dense);
#elif defined(VJ_TRUNK_LEAN)
    vjsol::run<4, vjdensev3::kW4A8>(f.dense);
#else
    vjsol::run<6, vjdensev3::kW4A8>(f.dense);
#endif
    // Join both projections before writing ANY RMS result: the planner
    // may reuse dead activation storage. No spinning or grid residency bound.
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) {
        auto p = reinterpret_cast<unsigned __attribute__((address_space(1)))*>(f.counter);
        const unsigned limit = gridDim.x - 1;
        last = __builtin_amdgcn_atomic_inc32(p, limit, __ATOMIC_ACQ_REL, "agent") == limit;
    }
    __syncthreads();
    if (last) {
        __threadfence();
        asm volatile("buffer_wbinvl1_vol" ::: "memory");
        // Each wave already computes the full micro RMS sum. Give it all
        // 32-column blocks of one row, preserving the original XOR tree.
        for (unsigned i = threadIdx.x / 64; i < 2 * f.dense.M; i += 3) {
            if (i & 1)
                vjrmsq::rms_quant_row<true,2,true>(vjmicro::at(f.rms.rows[1], i / 2));
            else
                vjrmsq::rms_quant_row<true,2,true>(vjmicro::at(f.rms.rows[0], i / 2));
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
}
