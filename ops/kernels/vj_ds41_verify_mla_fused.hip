// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_MLA_DECODE_FUSED=1: single-launch fused MLA latent attention + split
// merge + WoA Q8 emission for DS41 M-token verify.
//
// Two independent objects share the same body source:
//   * -DVJ_MLAF_SHORT_ONLY : vj_ds41_verify_mla_fused_short (wph=1, stock
//     macro_attn replacement; <=40 VGPR, 6-wave, ~7.4 KiB .text)
//   * -DVJ_MLAF_LONG_ONLY  : vj_ds41_verify_mla_fused_long  (wph=2..4, replaces
//     the stock splitkv partial + macro_reduce pair with one launch; <=48 VGPR,
//     5-wave, ~9 KiB .text)
// Both keep the stock wave ownership, split range, 64-lane reduction order,
// online-softmax order and split merge order: bit-identical results.
#include "ops/kernels/vj_ds41_verify_mla_fused.hpp"

#ifndef VJ_MLAF_LB
#if defined(VJ_MLAF_SHORT_ONLY)
#define VJ_MLAF_LB 6
#else
#define VJ_MLAF_LB 5
#endif
#endif

using namespace vjmlaf;

#if defined(VJ_MLAF_SHORT_ONLY)
#define VJ_MLAF_ENTRY vj_ds41_verify_mla_fused_short
#elif defined(VJ_MLAF_LONG_ONLY)
#define VJ_MLAF_ENTRY vj_ds41_verify_mla_fused_long
#else
#define VJ_MLAF_ENTRY vj_ds41_verify_mla_fused_m
#endif

extern "C" __global__ __launch_bounds__(256, VJ_MLAF_LB) void VJ_MLAF_ENTRY(vjmacro::Long p) {
    __shared__ vjmlaf::Shared sh;
    const uint32_t m = blockIdx.z;
#if defined(VJ_MLAF_SHORT_ONLY)
    (void)p;
    vjmlaf::run_body<false>(p, m, 1u, sh);
#elif defined(VJ_MLAF_LONG_ONLY)
    vjmlaf::run_body<true>(p, m, p.base.wph, sh);
#else
    if (gridDim.y == 1u && p.base.wph == 1u)
        vjmlaf::run_body<false>(p, m, 1u, sh);
    else
        vjmlaf::run_body<true>(p, m, p.base.wph, sh);
#endif
    __builtin_amdgcn_s_waitcnt(0);
}
