// SPDX-License-Identifier: AGPL-3.0-only
#ifdef M5N_INT8_ROWS
#include "ops/kernels/m5n/vj_m5n_overlap_m_body.hiph"
#include "ops/kernels/m5n/vj_m5n_row_i8.hiph"
#define VJ_ROW_KERNEL vj_m5n_row_mix_i8
#else
#include "ops/kernels/m5n/vj_m5n_row_mix.hiph"
#define VJ_ROW_KERNEL vj_m5n_row_mix
#endif
using namespace vegajet::m5n;
extern "C" __global__ __launch_bounds__(1024)
    __attribute__((amdgpu_num_vgpr(48))) void VJ_ROW_KERNEL(const MixFastKA) {
    const auto* k = VJ_KERNARG(MixFastKA);
    const unsigned t = blockIdx.x;
    float* x = k->ar.x + t * 3072 + threadIdx.x;
    float u[3];
#pragma unroll
    for (unsigned e = 0; e < 3; e++)
        u[e] = x[1024 * e];
#ifdef M5N_INT8_ROWS
    if (!row8::Exchange<1024>::fetch(*(const AllreduceKA*)&k->ar, t, u)) return;
#else
    if (!row_fp16::fetch(*(const AllreduceKA*)&k->ar, t, u)) return;
#endif
#pragma unroll
    for (unsigned e = 0; e < 3; e++)
        x[1024 * e] = u[e];
    write_mix_wg<true>(*(const WriteMixKA*)&k->mix, t, u);
}
