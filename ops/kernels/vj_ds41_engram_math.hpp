// SPDX-License-Identifier: AGPL-3.0-only
// Shared host / device math of the DS41 Engram residual injection (see vj_ds41_engram.hip).
//   dot[c]  = sum(x[c] * qk[c] * key[c]) * rsqrt(mean(x[c]^2) + eps) * rsqrt(mean(key[c]^2) + eps) * dim^-0.5
//   gate[c] = sigmoid(copysign(sqrt(max(|dot[c]|, 1e-6)), dot[c]))
//   x[c]   += gate[c] * value
// All arithmetic is FP32; eps is held in FP32 (1e-20 for this checkpoint family).
#pragma once

#include <stdint.h>
#include <math.h>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define VJ_DS41_ENGRAM_HD __host__ __device__ inline
#else
#define VJ_DS41_ENGRAM_HD inline
#endif

namespace vj_ds41 {

VJ_DS41_ENGRAM_HD float engram_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// FP32 reciprocal sqrt. The device uses the hardware rsqrt; the host (glibc has no rsqrtf) uses 1/sqrtf.
VJ_DS41_ENGRAM_HD float engram_rsqrt(float v) {
#if defined(__HIPCC__) || defined(__CUDACC__)
    return rsqrtf(v);
#else
    return 1.0f / sqrtf(v);
#endif
}

// dot from the three reduced sums (sum_xqk = sum(x * qk * key), sum_x2 = sum(x^2), sum_k2 = sum(key^2)).
VJ_DS41_ENGRAM_HD float engram_dot(float sum_xqk, float sum_x2, float sum_k2, uint32_t dim, float eps) {
    const float mean_x = sum_x2 / static_cast<float>(dim);
    const float mean_k = sum_k2 / static_cast<float>(dim);
    const float rstd = engram_rsqrt(mean_x + eps) * engram_rsqrt(mean_k + eps);
    const float inv_sqrt_dim = 1.0f / sqrtf(static_cast<float>(dim));
    return sum_xqk * rstd * inv_sqrt_dim;
}

// Signed-root gate: copysign(sqrt(max(|dot|, 1e-6)), dot) through a sigmoid. sign(0) = +1, as torch.copysign.
VJ_DS41_ENGRAM_HD float engram_gate(float dot) {
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    return engram_sigmoid(copysignf(mag, dot));
}

VJ_DS41_ENGRAM_HD float engram_delta(float x, float gate, float value) { return x + gate * value; }

}  // namespace vj_ds41
