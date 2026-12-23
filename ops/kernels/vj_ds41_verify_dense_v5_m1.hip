// SPDX-License-Identifier: AGPL-3.0-only
// One accumulator, same eight-lane DOT/FMA and 4,2,1 tree as verify row zero.
#define VJ_DENSE_V5_BODY_ONLY
#include "ops/kernels/vj_ds41_verify_dense_v5.hip"
#if !VJ_TB_CPU
namespace vjsol {
#define M1_ENTRY(name, fmt) \
    extern "C" __global__ __launch_bounds__(threads, 6) __attribute__((amdgpu_num_vgpr(40))) \
    void vj_verify_dense_v5_m1_##name(DualArgs a) { \
        if (a.M == 1) run<1, vjdensev3::fmt>(a); \
        __builtin_amdgcn_s_waitcnt(0); \
    }
M1_ENTRY(w4a4, kW4A4)
M1_ENTRY(q8, kQ8)
M1_ENTRY(w4a8, kW4A8)
#undef M1_ENTRY
} // namespace vjsol
#endif
