// SPDX-License-Identifier: AGPL-3.0-only
// 3072-wide input, same fp32 LayerNorm and rounded Q8_0 scales as the decode GEMV.
#include "ops/kernels/m5n/m5n_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
using namespace vegajet::m5n::fastm;
extern "C" __global__ __launch_bounds__(256)
    __attribute__((amdgpu_num_vgpr(48))) void norm3072(const ::m5n::LayerNormArgs a) {
    constexpr unsigned D = 3072;
    __shared__ float red[4];
    const unsigned n = blockIdx.x, tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    const auto x = a.in + n * D;
    auto q = reinterpret_cast<int8_t*>(a.out) + n * (D + D / 8);
    auto scale = reinterpret_cast<float*>(q + D);
    float s = 0.0f;
#pragma unroll UNROLL
    for (unsigned i = tid; i < D; i += 256)
        s += x[i];
    for (uint32_t o = 32; o; o >>= 1)
        s += __shfl_xor(s, o, 64);
    if (!lane) red[wave] = s;
    __syncthreads();
    float mean = ((red[0] + red[1]) + (red[2] + red[3])) / float(D);
    __syncthreads();
    float v = 0;
#pragma unroll UNROLL
    for (unsigned i = tid; i < D; i += 256)
        v += (x[i] - mean) * (x[i] - mean);
    for (uint32_t o = 32; o; o >>= 1)
        v += __shfl_xor(v, o, 64);
    if (!lane) red[wave] = v;
    __syncthreads();
    float inv = 1.0f / sqrtf(((red[0] + red[1]) + (red[2] + red[3])) / float(D) + a.eps);
#pragma unroll OUTPUT
    for (unsigned i = tid; i < D; i += 256) {
        float value = (x[i] - mean) * inv * a.w[i] + a.b[i];
        store_q8_lane(value, q + i, (lane & 31u) ? nullptr : scale + (i >> 5));
    }
}
