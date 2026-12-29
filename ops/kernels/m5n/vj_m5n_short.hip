// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
#include "ops/kernels/vj_gemv_q8_body.hiph"
#include "ops/kernels/m5n/vj_m5n_fmv.hiph"
#include "ops/kernels/m5n/vj_m5n_set_abi.hpp"
using namespace vegajet::m5n;
static_assert(sizeof(GemvSetKA) == 864);
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(48))) void short_set(const GemvSetKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetKA*)__builtin_amdgcn_kernarg_segment_ptr();
    const unsigned bx = blockIdx.x;
    unsigned p = 0, first = 0;
    while (p < kSetGemvs && bx >= a->end[p])
        first = a->end[p++];
    if (p < kSetGemvs) {
        const auto& g = *(const GemvQ8FusedKA*)&a->g[p];
        if (g.m == 1)
            gemv_q8_body<false, false, true>(g, bx - first, 0u, nullptr);
        else
            gemv_q8_body<false, false>(g, bx - first, 0u, nullptr);
        return;
    }
    const unsigned f = VJ_UNIFORM(unsigned(bx >= a->fend0));
    if (f) first = a->fend0;
    const FmvKA fa{a->f[f].w, a->f[f].x, a->f[f].y, a->f[f].rows};
    for (unsigned t = 0; t < a->m; t++) {
        unsigned tid = threadIdx.x;
        VJ_OPAQUE(tid);
        if (f ? a->bf16[1] : a->bf16[0])
            fmv_bf16_wg(fa, bx - first, t, tid);
        else
            fmv_f32_wg(fa, bx - first, t, tid);
        __syncthreads();
    }
}
