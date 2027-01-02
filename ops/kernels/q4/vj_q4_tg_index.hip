// SPDX-License-Identifier: AGPL-3.0-only
// Single-token, full-index sibling projection. The rank's two BF16 matrices share
// the same 2048-element FP32 input. Schedule Q and K as one work list; each wave
// computes one row, preserving the existing FP32 FMA and wave-reduction order.
#include "ops/kernels/q4/q4_dev.hiph"
#include "ops/kernels/q4/q4_abi_attn.hpp"

using namespace vegajet::q4;

extern "C" __global__ __launch_bounds__(256) void vj_q4_tg_index_m1(IndexProjectKA a) {
    // Reject partial projections: other scan modes can require different row ownership.
    if (a.m != 1u || a.first != 0u || a.count != 1u || blockIdx.x >= 160u) return;
    const uint32_t t = threadIdx.x, lane = t & 63u;
    const uint32_t out = blockIdx.x * 4u + Q4_UNIFORM(t >> 6);
    const bool key = blockIdx.x >= 128u;
    const uint32_t row = key ? out - 512u : out;
    const Srd weights = make_srd(VJ_GLOBAL_PTR(const void, key ? a.k : a.q), (key ? 128u : 512u) * 4096u);
    const auto* x = reinterpret_cast<const float4*>(VJ_GLOBAL_PTR(const float, a.x));
    __shared__ float4 activation[512];
    activation[t] = x[t];
    activation[t + 256u] = x[t + 256u];
    uint4 w[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j)
        w[j] = buf_ld<uint4, 3>(weights, lane << 4, row * 4096u + j * 1024u);
    __syncthreads();
    float acc = 0.f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t i = j * 128u + 2u * lane;
        const float4 lo = activation[i], hi = activation[i + 1u];
        Q4_SCHED_BARRIER();
        acc = fmaf(bf16_bits_to_f32(uint16_t(w[j].x)), lo.x, acc);
        acc = fmaf(bf16_bits_to_f32(uint16_t(w[j].x >> 16)), lo.y, acc);
        acc = fmaf(bf16_bits_to_f32(uint16_t(w[j].y)), lo.z, acc);
        acc = fmaf(bf16_bits_to_f32(uint16_t(w[j].y >> 16)), lo.w, acc);
        acc = fmaf(bf16_bits_to_f32(uint16_t(w[j].z)), hi.x, acc);
        acc = fmaf(bf16_bits_to_f32(uint16_t(w[j].z >> 16)), hi.y, acc);
        acc = fmaf(bf16_bits_to_f32(uint16_t(w[j].w)), hi.z, acc);
        acc = fmaf(bf16_bits_to_f32(uint16_t(w[j].w >> 16)), hi.w, acc);
    }
    acc = vjred::sum64_dpp(acc);
    if (!lane) VJ_GLOBAL_PTR(float, a.y)[out] = acc;
}
