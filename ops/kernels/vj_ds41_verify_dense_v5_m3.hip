// SPDX-License-Identifier: AGPL-3.0-only
// No padded fourth accumulator or activation row. Preserve the v5 DualArgs ABI.
#define VJ_DENSE_V5_BODY_ONLY
#include "ops/kernels/vj_ds41_verify_dense_v5.hip"
#if !VJ_TB_CPU
namespace vjsol {
#define M3_ENTRY(NAME, F) \
    extern "C" __global__ __launch_bounds__(threads, 6) __attribute__((amdgpu_num_vgpr(40))) \
    void vj_verify_dense_v5_m3_##NAME(DualArgs a) { \
        run<3, vjdensev3::F>(a); \
        __builtin_amdgcn_s_waitcnt(0); \
    }
M3_ENTRY(w4a4, kW4A4)
M3_ENTRY(q8, kQ8)
M3_ENTRY(w4a8, kW4A8)
#undef M3_ENTRY
} // namespace vjsol
#endif
