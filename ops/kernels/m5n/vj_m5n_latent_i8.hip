// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/m5n/vj_m5n_overlap_m_body.hiph"
#include "ops/kernels/m5n/vj_m5n_row_i8.hiph"
extern "C" __global__ __launch_bounds__(256)
    __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_latent_i8(const UpLatFastKA) {
    static_assert(sizeof(UpLatFastKA) == 320 && m5n::kLatent == 768);
    __shared__ struct {
        float sq[12];
    } lds;
    const auto* k = VJ_KERNARG(UpLatFastKA);
    const uint32_t m = k->m, t = blockIdx.x, tid = threadIdx.x;
    const FastSeg& up = *(const FastSeg*)&k->up;
    if (t >= m) return;
    // The latent of row t, arithmetic of vj_m5n_up_lat.
    constexpr uint32_t E = m5n::kLatent / 256u;
    const AllreduceKA& ar = *(const AllreduceKA*)&k->ar;
    const m5n::ReduceArgs& red = *(const m5n::ReduceArgs*)&k->red;
    float v[E];
#pragma unroll
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t i = tid + e * 256u;
        v[e] = red.nchunk == 1u   ? reduce_row<1, true>(red, t, i)
               : red.nchunk == 2u ? reduce_row<2, true>(red, t, i)
                                  : reduce_row<4, true>(red, t, i);
    }
    if (!row8::Exchange<256>::fetch(ar, t, v)) return;
    float* x = ar.x + m * kMixDim + t * m5n::kLatent + tid;
#pragma unroll
    for (uint32_t e = 0; e < E; ++e)
        x[e * 256u] = v[e];
#pragma unroll
    for (uint32_t e = 0; e < E; ++e) {
        const float s = wave_add(v[e] * v[e]);
        if ((tid & 63u) == 0u) lds.sq[e * 4u + (tid >> 6)] = s;
    }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < 4u * E; ++w)
        total += lds.sq[w];
    const float inv = 1.0f / sqrtf(total * (1.0f / float(m5n::kLatent)) + k->norm.eps);
    float mine = 0.0f;
#pragma unroll
    for (uint32_t e = 0; e < E; ++e)
        if (k->lat_first == e * 256u) mine = v[e] * inv * k->norm.gamma[tid + e * 256u];
    k->norm.out[size_t(t) * up.y_stride + tid] = mine;
    const size_t at = size_t(t) * up.y_q_cols + up.rows + tid;
    fastm::store_q8_lane(mine, up.y_xq + at, (tid & 31u) == 0u ? up.y_xd + (at >> 5) : nullptr);
}
