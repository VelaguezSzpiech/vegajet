// SPDX-License-Identifier: AGPL-3.0-only
// DeepSeek-V4.1-Flash-1214 manifold-constrained hyper-connection (mHC) kernels, gfx906, compile-only gated.
// Transcribes the checkpoint's own inference/kernel.py hc_split_sinkhorn_kernel and model.py hc_pre / hc_post:
//   pre[j]    = sigmoid(mixes[j]       * scale[0] + base[j])      + eps
//   post[j]   = 2 * sigmoid(mixes[j+hc] * scale[1] + base[j+hc])
//   comb[j,k] = mixes[2hc + j*hc + k]  * scale[2] + base[2hc + j*hc + k]
//   comb = softmax_k(comb) + eps ; comb /= (colsum + eps) ; repeat (iters-1) x { comb /= (rowsum + eps); comb /= (colsum + eps) }
//   hc_pre : y[d]    = sum_k pre[k] * x[k][d]
//   hc_post: y[k][d] = post[k] * f[d] + sum_j comb[j][k] * res[j][d]
// NOT the ERNIE `vj_hc_mix` (vj-models-prep): that one is the mHC-paper tanh/alpha form with an optional exp() and a
// different Sinkhorn start; it does not match this checkpoint, so it is deliberately not ported.
// `mixes` is expected already scaled by rsqrt(mean(x^2) + norm_eps) (model.py hc_mixes), which the VM's HcNorm + GemvF32
// pair produces. Streams are fp32, token-major [n][hc][dim]. hc is fixed at 4 (hc_mult).
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "ops/kernels/vj_ds41_hc_math.hpp"

// one thread per token; grid = ceil(n / 64) x 1, block = 64
extern "C" __global__ __launch_bounds__(64) void vj_ds41_hc_split_sinkhorn(
    const float* __restrict__ mixes, const float* __restrict__ scale, const float* __restrict__ base,
    float* __restrict__ pre, float* __restrict__ post, float* __restrict__ comb, uint32_t n, uint32_t iters, float eps) {
    const uint32_t t = blockIdx.x * 64u + threadIdx.x;
    if (t >= n) return;
    vj_ds41::hc_split_sinkhorn(mixes + (size_t)t * 24u, scale, base, pre + (size_t)t * 4u, post + (size_t)t * 4u,
                               comb + (size_t)t * 16u, iters, eps);
}

// grid = (ceil(dim / 256), n), block = 256
extern "C" __global__ __launch_bounds__(256) void vj_ds41_hc_pre(const float* __restrict__ x, const float* __restrict__ pre,
                                                                 float* __restrict__ y, uint32_t n, uint32_t dim) {
    const uint32_t d = blockIdx.x * 256u + threadIdx.x, t = blockIdx.y;
    if (d >= dim || t >= n) return;
    const float* p = pre + (size_t)t * 4u;
    const float* xs = x + (size_t)t * 4u * dim + d;
    y[(size_t)t * dim + d] = p[0] * xs[0] + p[1] * xs[dim] + p[2] * xs[2u * (size_t)dim] + p[3] * xs[3u * (size_t)dim];
}

// grid = (ceil(dim / 256), n), block = 256. `res` and `y` may alias (every thread reads its 4 residual lanes first).
extern "C" __global__ __launch_bounds__(256) void vj_ds41_hc_post(
    const float* __restrict__ f, const float* res, const float* __restrict__ post, const float* __restrict__ comb,
    float* y, uint32_t n, uint32_t dim) {
    const uint32_t d = blockIdx.x * 256u + threadIdx.x, t = blockIdx.y;
    if (d >= dim || t >= n) return;
    const float* c = comb + (size_t)t * 16u;
    const float* po = post + (size_t)t * 4u;
    const float* r = res + (size_t)t * 4u * dim + d;
    const float r0 = r[0], r1 = r[dim], r2 = r[2u * (size_t)dim], r3 = r[3u * (size_t)dim];
    const float fv = f[(size_t)t * dim + d];
    float* o = y + (size_t)t * 4u * dim + d;
#pragma unroll
    for (uint32_t k = 0; k < 4u; ++k)
        o[(size_t)k * dim] = po[k] * fv + (c[0 * 4 + k] * r0 + c[1 * 4 + k] * r1 + c[2 * 4 + k] * r2 + c[3 * 4 + k] * r3);
}

// fp32 -> bf16 (RNE, NaN quieted): the VM keeps activations fp32, the grouped wo_a kernel reads bf16.
// grid = ceil(n / 256), block = 256
extern "C" __global__ __launch_bounds__(256) void vj_ds41_f32_to_bf16(const float* __restrict__ x,
                                                                      uint16_t* __restrict__ y, uint32_t n) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    uint32_t u = __float_as_uint(x[i]);
    if ((u & 0x7fffffffu) > 0x7f800000u) y[i] = (uint16_t)((u >> 16) | 0x40u);
    else { u += 0x7fffu + ((u >> 16) & 1u); y[i] = (uint16_t)(u >> 16); }
}
