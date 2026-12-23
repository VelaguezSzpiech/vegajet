// SPDX-License-Identifier: AGPL-3.0-only
// Ultra-lean M=2 (MaxM=2) DS41 SOL v5 dense trunk GEMV entries.
//
// Reuses the proven v5 tile/consume bodies from vj_ds41_verify_dense_v5.hip but
// instantiates only the MaxM=2 template: half the staged activation LDS and
// half the per-block FMA work of the MaxM=4 object for an M=2 verify pass.
// Selected only when VJ_DS41_VERIFY_LEAN_M2=1 and M == 2.
#define VJ_DENSE_V5_BODY_ONLY
#include "ops/kernels/vj_ds41_verify_dense_v5.hip"

#if !VJ_TB_CPU
namespace vjsol {
#define VJ_DENSE_V5_M2_ENTRY(NAME, F)                                                                                  \
    extern "C" __global__ __launch_bounds__(threads, 6)                                                                \
        __attribute__((amdgpu_num_vgpr(40))) void vj_verify_dense_v5_m2_##NAME(DualArgs a) {                         \
        run<2, vjdensev3::F>(a);                                                                                       \
        __builtin_amdgcn_s_waitcnt(0);                                                                                 \
    }
VJ_DENSE_V5_M2_ENTRY(w4a4, kW4A4)
VJ_DENSE_V5_M2_ENTRY(q8, kQ8)
VJ_DENSE_V5_M2_ENTRY(w4a8, kW4A8)
#undef VJ_DENSE_V5_M2_ENTRY
} // namespace vjsol
#endif
