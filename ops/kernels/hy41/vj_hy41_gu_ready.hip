// SPDX-License-Identifier: AGPL-3.0-only
// Gate/up of the routed experts (vj_hy41_exp_row1.hip, unchanged), then one arrival per group for the down product that is already in flight
// (vj_hy41_down_sets_abi.hpp).
#define VJ_HY_EXP_ROLE hy41_gu_ready_role
#define VJ_HY_DOWN 0
#include "ops/kernels/hy41/vj_hy41_exp_row1.hip"
#include "ops/kernels/hy41/vj_hy41_down_sets_abi.hpp"

extern "C" __global__ __launch_bounds__(hy41_gu_ready_role::kThreads, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_VGPR)))
void VJ_HY_NAME(vegajet::hy41::GuReadyArgs k) {
    using namespace vegajet::hy41;
    __shared__ hy41_gu_ready_role::Shared scratch;
    hy41_gu_ready_role::run(k.gu, blockIdx.x, threadIdx.x, scratch);
    // The rows of a group (at most 32) are stored by its first wave, so the fence of that wave covers them.
    static_assert(kGuPart <= 64u);
    if (threadIdx.x >= 64u) return;
#ifdef HY41_EMU
    if (threadIdx.x == 0u) atomicAdd(simd::gp<uint32_t>(k.ready) + blockIdx.x / k.gu.gps / kSetExperts * 16u, 1u);
#else
    __atomic_thread_fence(__ATOMIC_RELEASE);
    if (threadIdx.x == 0u) __atomic_fetch_add(simd::gp<uint32_t>(k.ready) + blockIdx.x / k.gu.gps / kSetExperts * 16u, 1u, __ATOMIC_RELAXED);
#endif
}
