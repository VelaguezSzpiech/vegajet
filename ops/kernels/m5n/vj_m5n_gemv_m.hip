// SPDX-License-Identifier: AGPL-3.0-only
// The matrix products that open a block, and single products, for the 2..4 rows of a verify step.
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
#include "ops/kernels/vj_m5n_gdp_stage.hiph"

using namespace vegajet::m5n;

// Kernargs by reference to their segment: by-value structs this large would be copied to scratch.
#define VJ_KERNARG(T) (const __attribute__((address_space(4))) T*)__builtin_amdgcn_kernarg_segment_ptr()

namespace {
template <uint32_t MM>
__device__ __forceinline__ void set_fast() {
    __shared__ fastm::SetLds<MM> lds;
    const auto* a = VJ_KERNARG(GemvSetFastKA);
    uint32_t g = blockIdx.x;
    // The groups with the longest chains of dependent loads start first.
    if (g < a->gate_wgs) return vjm5ngdp::gate_rows_wg(*(const GdpKA*)&a->gdp, g, lds.gate.ab, lds.gate.gs);
    g -= a->gate_wgs;
    if (g < a->router_wgs) return fastm::router_wg<MM>(*(const FmvKA*)&a->router, g, a->m, lds.x);
    g -= a->router_wgs;
    uint32_t s = 0, first = 0;
    while (s + 1u < a->nseg && g >= a->seg[s].wg_end) first = a->seg[s++].wg_end;
    fastm::seg_wg<MM>(*(const FastSeg*)&a->seg[s], g - first, a->rg, a->m, lds);
}
}  // namespace

extern "C" __global__ __launch_bounds__(256, 6) void vj_m5n_gemv_set_fast_m2(const GemvSetFastKA) { set_fast<2u>(); }
extern "C" __global__ __launch_bounds__(256, 6) void vj_m5n_gemv_set_fast_m3(const GemvSetFastKA) { set_fast<3u>(); }
extern "C" __global__ __launch_bounds__(256, 6) void vj_m5n_gemv_set_fast_m4(const GemvSetFastKA) { set_fast<4u>(); }
