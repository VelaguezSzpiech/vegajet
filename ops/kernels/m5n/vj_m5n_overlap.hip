// SPDX-License-Identifier: AGPL-3.0-only
// Exchanges that share a launch with work that does not depend on them (one token, gated DeltaProduct + MoE blocks).
#include "ops/kernels/vj_gemv_q8_body.hiph"
#include "ops/kernels/m5n/vj_m5n_ar.hiph"
#include "ops/kernels/m5n/vj_m5n_mix.hiph"
#include "ops/kernels/m5n/vj_m5n_moe_body.hiph"
#include "ops/kernels/m5n/vj_m5n_stage_abi.hpp"

using namespace vegajet::m5n;

// Kernargs by reference to their segment: by-value structs this large would be copied to scratch.
#define VJ_KERNARG(T) (const __attribute__((address_space(4))) T*)__builtin_amdgcn_kernarg_segment_ptr()

extern "C" __global__ __launch_bounds__(1024) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_down_mix(const DownMixKA) {
    const auto* k = VJ_KERNARG(DownMixKA);
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x) {
        const uint32_t g = blockIdx.x - 1u, items = k->items;
        moe_down_wg<true>(*(const m5n::DownArgs*)&k->down, make_uint3(g % items, g / items % 3u, g / items / 3u), 256u);
        return;
    }
    const AllreduceKA& ar = *(const AllreduceKA*)&k->ar;
    constexpr uint32_t E = kMixDim / 1024u;
    float u[E];
#pragma unroll
    for (uint32_t e = 0; e < E; ++e) u[e] = ar.x[tid + e * 1024u];
    if (!ar_sum<E>(ar, 0u, 0u, 1024u, u)) return;
#pragma unroll
    for (uint32_t e = 0; e < E; ++e) ar.x[tid + e * 1024u] = u[e];
    write_mix_wg(*(const WriteMixKA*)&k->mix, 0u, u);
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_up_lat(const UpLatKA) {
    const auto* k = VJ_KERNARG(UpLatKA);
    if (blockIdx.x) {
        gemv_q8_body<false, true, true>(*(const GemvQ8FusedKA*)&k->up, blockIdx.x - 1u, 0u, nullptr);
        return;
    }
    constexpr uint32_t E = m5n::kLatent / 256u;
    __shared__ float sq[4u * E];
    const AllreduceKA& ar = *(const AllreduceKA*)&k->ar;
    const m5n::ReduceArgs& red = *(const m5n::ReduceArgs*)&k->red;
    const uint32_t tid = threadIdx.x;
    float v[E];
#pragma unroll
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t i = tid + e * 256u;
        v[e] = red.nchunk == 1u ? reduce_row<1, true>(red, 0u, i) : red.nchunk == 2u ? reduce_row<2, true>(red, 0u, i) : reduce_row<4, true>(red, 0u, i);
    }
    if (!ar_sum<E>(ar, 1u, kMixDim, 256u, v)) return;
#pragma unroll
    for (uint32_t e = 0; e < E; ++e) ar.x[kMixDim + tid + e * 256u] = v[e];
    // Sums of 64 consecutive elements, added in element order: the bits of vj_m5n_ar_mix(_m), so that a verify step of
    // several rows and a one-token step agree exactly.
#pragma unroll
    for (uint32_t e = 0; e < E; ++e) {
        const float s = wave_add(v[e] * v[e]);
        if ((tid & 63u) == 0u) sq[e * 4u + (tid >> 6)] = s;
    }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < 4u * E; ++w) total += sq[w];
    const float inv = 1.0f / sqrtf(total * (1.0f / float(m5n::kLatent)) + k->norm.eps);
#pragma unroll
    for (uint32_t e = 0; e < E; ++e)
        if (k->lat_first == e * 256u) k->norm.out[tid] = v[e] * inv * k->norm.gamma[tid + e * 256u];
}
