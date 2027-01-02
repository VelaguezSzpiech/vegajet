// SPDX-License-Identifier: AGPL-3.0-only
// Far sparse verification. Each token sees a private region: 511 selected pools
// in rank order, then its causal prefix of the current pool. Gate weights are
// shared across tokens, KV and all reduction buffers are not. As for RMC,
// compile with -ffp-contract=off -mllvm -disable-machine-licm.
#define VJ_HY_RMC_BODY_ONLY
#include "ops/kernels/hy41/vj_hy41_rmc.hip"
#include "core/hy41_far.hpp"
using namespace vegajet::hy41;

// 10 or 11 heads per card: two chunks of 8. As in lin_beside, 32 partial
// sums of four 16-position blocks each. Every head folds its own 32 in order.
#ifdef HY41_EMU
#define RMP_REGS
#else
#define RMP_REGS __attribute__((amdgpu_num_vgpr(40)))
#endif
#define RMP_K(K) \
extern "C" __global__ __launch_bounds__(512, 3) RMP_REGS void vj_hy41_rmp_k##K(RmCoreKA args) { \
    RMC_ARGS(RmCoreKA, args); __shared__ Four lds[4u*kKvRow]; \
    const uint32_t g = q8s::uniform(blockIdx.x); \
    const uint32_t ng = rmc_gate_groups(rm_k.a.gate_tiles,K,true,4); \
    if (g < ng) { gate_role_512<K,true>(rm_k,g,reinterpret_cast<float*>(lds)); return; } \
    const uint32_t m = (g-ng)/64; \
    RmCoreKA one = rm_k; \
    rm_role(one.a,rm_k,m,0); \
    rm_shift(one.a.cache,rm_k.unused,m); \
    one.a.pos = far::near_pos(rm_k.a.pos+m); \
    core_sparse_512<1>(one,(g-ng)%64,64,lds); \
}
RMP_K(2)
RMP_K(3)
RMP_K(4)
