// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_ds41_router_onepass.hpp"

#define VJ_DS41_ROUTER_LOGITS_DEVICE_ONLY
#include "vj_ds41_router_gemv.hip"
#undef VJ_DS41_ROUTER_LOGITS_DEVICE_ONLY
#define VJ_DS41_ROUTER_DPP_BODY_ONLY
#include "vj_ds41_router_dpp.hip"
#undef VJ_DS41_ROUTER_DPP_BODY_ONLY

extern "C" __global__ __launch_bounds__(vjds41onepass::kThreads, 6)
void vj_ds41_router_onepass(const vjds41onepass::Args a) {
    using namespace vjds41onepass;
    using namespace vegajet::ds41rg::dev;
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x;
    constexpr uint32_t groups8 = kDim / 8u;
    const auto wp = reinterpret_cast<GPtr<const U4>>(a.w) + static_cast<size_t>(row) * groups8;
    const auto x = reinterpret_cast<GPtr<const float>>(a.x);
    const auto logits = reinterpret_cast<GPtr<float>>(a.logits);

    // Keep the baseline's ten groups per lane in one FMA chain, then the Wave64 XOR tree.
    // Splitting the row across four waves changes rounding. The shared helper also bypasses
    // L1 for both x (written by the preceding dispatch) and BF16 weights.
    const float logit = router_bf16_row(wp, x, groups8, lane);
    if (lane == 0u) __builtin_nontemporal_store(logit, logits + row);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");

    const auto count = reinterpret_cast<GPtr<uint32_t>>(a.count);
    // The RMW itself acquires the preceding arrival and releases this row. Only the
    // last workgroup consumes the logits; no waiting workgroups or extra load are needed.
    uint32_t arrival = 0u;
    if (lane == 0u)
        arrival = __hip_atomic_fetch_add(count, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    if (__builtin_amdgcn_readfirstlane(arrival) != kGroups - 1u) return;

    // This is the same wave that acquired the release sequence. All lanes bypass L1.
    vj_rtr::router_wave<3, kTopK, kRows, true, true>(static_cast<GPtr<const float>>(logits),
        reinterpret_cast<GPtr<const float>>(a.bias), reinterpret_cast<GPtr<int32_t>>(a.ids),
        reinterpret_cast<GPtr<float>>(a.weights), 0, kTopK, a.gate_temp, a.route_scale, lane);

    // Every reuse of this rank/layer slot follows an AQL dispatch barrier.
    if (lane == 0u) __hip_atomic_store(count, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
}
