// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_ds41_raw_router_136_v2.hpp"
#define VJ_DS41_ROUTER_DPP_BODY_ONLY
#include "vj_ds41_router_dpp.hip"
#undef VJ_DS41_ROUTER_DPP_BODY_ONLY

namespace vjrawrouter {
// This object is a scalar cut. Batched callers must rebase a fresh row, not
// increase grid.x. Only the live 136 scores and FP32 bias entries are read.
VJ_RTR_DEV void run(Args a, uint32_t tok, uint32_t lane) {
    if (tok >= a.n_tokens || a.logits_stride < kExperts || a.slot_stride < kTopK) return;
#if defined(VJ_DS41_ROUTER_CPU_EMU)
    router_wave_cpu<3, kTopK, kExperts>(reinterpret_cast<const float*>(a.logits),
        reinterpret_cast<const float*>(a.bias), reinterpret_cast<int32_t*>(a.ids),
        reinterpret_cast<float*>(a.weights), tok, a.slot_stride, a.gate_temp, a.route_scale, a.logits_stride);
    if (a.k_eff_out && lane == 0) reinterpret_cast<int32_t*>(a.k_eff_out)[tok] = kTopK;
#else
    using Src = const float __attribute__((address_space(1)))*;
    using Ids = int32_t __attribute__((address_space(1)))*;
    using Weights = float __attribute__((address_space(1)))*;
    vj_rtr::router_wave<3, kTopK, kExperts, true>(reinterpret_cast<Src>(a.logits),
        reinterpret_cast<Src>(a.bias), reinterpret_cast<Ids>(a.ids), reinterpret_cast<Weights>(a.weights),
        tok, a.slot_stride, a.gate_temp, a.route_scale, lane, a.logits_stride);
    if (a.k_eff_out && lane == 0)
        __builtin_nontemporal_store(static_cast<int32_t>(kTopK), reinterpret_cast<Ids>(a.k_eff_out) + tok);
#endif
}
}  // namespace vjrawrouter

#if !defined(VJ_DS41_ROUTER_CPU_EMU)
extern "C" __global__ __launch_bounds__(64, 8)
void vj_ds41_raw_router_top6_136(const vjrawrouter::Args a) {
    vjrawrouter::run(a, blockIdx.x, threadIdx.x);
    // Publish IDs, weights and the count together to the next dispatch.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}
#endif
