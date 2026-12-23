// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/m5n/vj_m5n_fmv.hiph"
#include "ops/kernels/m5n/vj_m5n_mtp_abi.hpp"

using namespace vegajet::m5n;

extern "C" __global__ __launch_bounds__(1024) void vj_m5n_mtp_front(const MtpFrontKA) {
    const auto* a = (const __attribute__((address_space(4))) MtpFrontKA*)__builtin_amdgcn_kernarg_segment_ptr();
    constexpr uint32_t E = kMixDim / 1024u;
    __shared__ float part[2][16];
    const uint32_t tid = threadIdx.x, t = blockIdx.x;
    const size_t row = size_t(a->tok[t]);
    const float* h = t ? a->h + size_t(t - 1u) * kMixDim : a->h0;
    float e[E], p[E], qe = 0.0f, qh = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < E; ++k) {
        const uint32_t i = tid + k * 1024u;
        const uint16_t bits = a->d[row * (kMixDim / 32u) + i / 32u];
        _Float16 d;
        __builtin_memcpy(&d, &bits, 2);
        e[k] = float(a->q[row * kMixDim + i]) * float(d);
        p[k] = h[i];
        qe += e[k] * e[k];
        qh += p[k] * p[k];
    }
    qe = wave_add(qe);
    qh = wave_add(qh);
    if ((tid & 63u) == 0u) part[0][tid >> 6] = qe, part[1][tid >> 6] = qh;
    __syncthreads();
    qe = qh = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < 16u; ++w) qe += part[0][w], qh += part[1][w];
    const float ke = 1.0f / sqrtf(qe / float(kMixDim) + 1e-5f), kh = 1.0f / sqrtf(qh / float(kMixDim) + 1e-5f);
    float* x = a->x + size_t(t) * 2u * kMixDim;
#pragma unroll
    for (uint32_t k = 0; k < E; ++k) {
        const uint32_t i = tid + k * 1024u;
        x[i] = e[k] * ke * a->enorm[i];
        x[kMixDim + i] = p[k] * kh * a->hnorm[i];
    }
}
