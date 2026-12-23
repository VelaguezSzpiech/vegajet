// SPDX-License-Identifier: AGPL-3.0-only
// One launch for the independent matrix products of a stage. Separate packets of a queue were measured to run one
// after another (stage time = sum of its kernels), so siblings share a grid instead of a barrier.
#include "ops/kernels/vj_gemv_q8_body.hiph"
#include "ops/kernels/m5n/vj_m5n_fmv.hiph"
#include "ops/kernels/m5n/vj_m5n_set_abi.hpp"

using vegajet::m5n::GemvSetKA;

namespace {
template <bool F32>
__device__ __forceinline__ void gemv_set_wg() {
    // Read through the kernarg pointer: indexing a by-value struct would copy it to scratch.
    const auto* a = (const __attribute__((address_space(4))) GemvSetKA*)__builtin_amdgcn_kernarg_segment_ptr();
    const uint32_t bx = blockIdx.x;
    uint32_t p = 0, first = 0;
    while (p < vegajet::m5n::kSetGemvs && bx >= a->end[p]) first = a->end[p++];
    if (p < vegajet::m5n::kSetGemvs) {
        gemv_q8_body<false, false, true>(*(const GemvQ8FusedKA*)(&a->g[p]), bx - first, 0u, nullptr);
        return;
    }
    const uint32_t f = bx < a->fend0 ? 0u : 1u;
    if (f) first = a->fend0;
    const vegajet::m5n::FmvKA fa{a->f[f].w, a->f[f].x, a->f[f].y, a->f[f].rows};
    if (F32 && !a->bf16[f]) vegajet::m5n::fmv_f32_wg(fa, bx - first, 0u);
    else vegajet::m5n::fmv_bf16_wg(fa, bx - first, 0u);
}
}  // namespace

// grid sum of the parts' workgroups, block 256, dynamic LDS = the largest part. One token. The fp32 products need more
// registers (fewer waves in flight), so sets without one use the first entry point.
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_gemv_set(const GemvSetKA) { gemv_set_wg<false>(); }
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_gemv_set_f32(const GemvSetKA) { gemv_set_wg<true>(); }
