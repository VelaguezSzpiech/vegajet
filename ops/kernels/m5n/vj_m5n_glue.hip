// SPDX-License-Identifier: AGPL-3.0-only
// Engine glue kernels of the Mistral 5 Nano raw decode path (one token): wide-residual read/write, squared
// ReLU-tanh activation, small fp32 matrix-vector (router gate) and causal attention of one query token.
#include <hip/hip_runtime.h>

#include "ops/kernels/m5n/vj_m5n_ar.hiph"
#include "ops/kernels/m5n/vj_m5n_fmv.hiph"
#include "ops/kernels/m5n/vj_m5n_mix.hiph"
#include "ops/kernels/m5n/vj_m5n_glue_abi.hpp"

using namespace vegajet::m5n;

namespace {
}  // namespace

// Fused wide-residual write and normed reads (abi: WriteMixKA); one 1024-thread group per forward row. Every load is
// issued before the first wait and there is one barrier, so the cost is about one memory round trip.
extern "C" __global__ __launch_bounds__(1024) void vj_m5n_write_mix(const WriteMixKA a) { write_mix_wg(a, blockIdx.x); }

extern "C" __global__ __launch_bounds__(256) void vj_m5n_embed(const EmbedKA a) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= a.dim) return;
    const uint16_t bits = a.d[size_t(a.token) * (a.dim / 32u) + i / 32u];
    _Float16 d;
    __builtin_memcpy(&d, &bits, 2);
    const float v = float(a.q[size_t(a.token) * a.dim + i]) * float(d);
    a.s[i] = v;
    a.s[a.dim + i] = v;
    a.s[2u * a.dim + i] = v;
}

namespace {
__device__ __forceinline__ void wave_best(float& v, uint32_t& at) {  // ties: lowest index
    for (int o = 32; o > 0; o >>= 1) {
        const float ov = __shfl_xor(v, o, 64);
        const uint32_t oi = __shfl_xor(at, o, 64);
        if (ov > v || (ov == v && oi < at)) { v = ov; at = oi; }
    }
}
}  // namespace

extern "C" __global__ __launch_bounds__(256) void vj_m5n_argmax_part(const ArgmaxKA a) {
    __shared__ float val[4];
    __shared__ uint32_t idx[4];
    constexpr uint32_t E = kArgmaxPer / 256u;
    const float* x = a.x + size_t(blockIdx.y) * a.n;
    const uint32_t first = blockIdx.x * kArgmaxPer + threadIdx.x;
    float v[E];
#pragma unroll
    for (uint32_t e = 0; e < E; ++e) v[e] = first + e * 256u < a.n ? x[first + e * 256u] : -INFINITY;
    float best = -INFINITY;
    uint32_t at = 0xFFFFFFFFu;
#pragma unroll
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t i = first + e * 256u;
        const float c = i < a.n && !isfinite(v[e]) ? 3.4e38f : v[e];  // a non-finite logit must surface at the host
        if (c > best) { best = c; at = i; }
    }
    wave_best(best, at);
    if ((threadIdx.x & 63u) == 0u) { val[threadIdx.x >> 6] = best; idx[threadIdx.x >> 6] = at; }
    __syncthreads();
    if (threadIdx.x) return;
    for (int w = 1; w < 4; ++w)
        if (val[w] > val[0] || (val[w] == val[0] && idx[w] < idx[0])) { val[0] = val[w]; idx[0] = idx[w]; }
    uint32_t* out = a.part + 2u * (size_t(blockIdx.y) * kArgmaxParts + blockIdx.x);
    out[0] = __float_as_uint(val[0]);
    out[1] = idx[0];
}

extern "C" __global__ __launch_bounds__(64) void vj_m5n_argmax_final(const ArgmaxKA a) {
    const uint32_t t = threadIdx.x, *p = a.part + 2u * (size_t(blockIdx.x) * kArgmaxParts + t);
    float best = -INFINITY;
    uint32_t at = 0xFFFFFFFFu;
    if (t < argmax_parts(a.n)) { best = __uint_as_float(p[0]); at = p[1]; }
    wave_best(best, at);
    if (t) return;
    a.out[2u * blockIdx.x] = __float_as_uint(best);
    a.out[2u * blockIdx.x + 1u] = a.base + at;
}

extern "C" __global__ __launch_bounds__(256) void vj_m5n_allreduce(const AllreduceKA a) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    ar_exchange(a, i < a.count ? a.x[i] : 0.0f);
}

// y = relu(16 tanh(x / 16))^2; grid ceil(n/256), block 256.
extern "C" __global__ __launch_bounds__(256) void vj_m5n_act(const ActKA a) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= a.n) return;
    const float c = 16.0f * tanhf(fmaxf(a.x[i], 0.0f) * 0.0625f);
    a.y[i] = c * c;
}

// y[t][r] = W[r] . x[t] for a small fp32 matrix (abi: FmvKA): four rows per group, 16 B loads, two batches.
extern "C" __global__ __launch_bounds__(256) void vj_m5n_fmv(const FmvKA a) { fmv_f32_wg(a, blockIdx.x, blockIdx.y); }

extern "C" __global__ __launch_bounds__(256) void vj_m5n_fmv_bf16(const FmvKA a) { fmv_bf16_wg(a, blockIdx.x, blockIdx.y); }
