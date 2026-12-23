// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/m5n/vj_m5n_ar.hiph"
#include "ops/kernels/m5n/vj_m5n_mix.hiph"
#include "ops/kernels/m5n/vj_m5n_moe_body.hiph"
#include "ops/kernels/m5n/vj_m5n_stage_abi.hpp"

extern "C" __global__ __launch_bounds__(1024) void vj_m5n_ar_mix(const vegajet::m5n::ArMixKA) {
    using namespace vegajet::m5n;
    // By reference to the kernarg segment: a by-value struct this large would be copied to scratch.
    const auto* k = (const __attribute__((address_space(4))) ArMixKA*)__builtin_amdgcn_kernarg_segment_ptr();
    const AllreduceKA& ar = *(const AllreduceKA*)&k->ar;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u) {
        constexpr uint32_t E = kMixDim / 1024u;
        float u[E];
#pragma unroll
        for (uint32_t e = 0; e < E; ++e) u[e] = ar.x[tid + e * 1024u];
        if (!ar_sum<E>(ar, 0u, 0u, 1024u, u)) return;
#pragma unroll
        for (uint32_t e = 0; e < E; ++e) ar.x[tid + e * 1024u] = u[e];
        write_mix_wg(*(const WriteMixKA*)&k->mix, 0u, u);
        return;
    }
    if (tid >= m5n::kLatent) return;  // whole waves leave; the barriers below count the other twelve
    __shared__ float sq[12];
    const m5n::ReduceArgs& red = *(const m5n::ReduceArgs*)&k->red;
    float v = red.nchunk == 1u ? reduce_row<1>(red, 0u, tid) : red.nchunk == 2u ? reduce_row<2>(red, 0u, tid) : reduce_row<4>(red, 0u, tid);
    if (!ar_sum<1>(ar, 1u, kMixDim, 0u, &v)) return;
    ar.x[kMixDim + tid] = v;
    const float s = wave_add(v * v);
    if ((tid & 63u) == 0u) sq[tid >> 6] = s;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < 12u; ++w) total += sq[w];
    const uint32_t to = tid - k->lat_first;
    if (to < 256u) k->norm.out[to] = v * (1.0f / sqrtf(total * (1.0f / float(m5n::kLatent)) + k->norm.eps)) * k->norm.gamma[tid];
}
