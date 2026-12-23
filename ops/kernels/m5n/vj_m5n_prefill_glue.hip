// SPDX-License-Identifier: AGPL-3.0-only
// Prefill-only (M >= 5) relatives of the kernels in vj_m5n_glue.hip, in their own code object.
#include <hip/hip_runtime.h>

#include "ops/kernels/m5n/vj_m5n_fmv.hiph"
#include "ops/kernels/m5n/vj_m5n_gemm_q8_abi.hpp"
#include "ops/kernels/m5n/m5n_dev.hiph"

using namespace vegajet::m5n;

// Batched embed: grid (ceil(dim/256), M), block 256. Eliminates M serial single-token embed launches.
extern "C" __global__ __launch_bounds__(256) void vj_m5n_embed_batch(const EmbedBatchKA a) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (i >= a.dim || t >= a.M) return;
    const uint32_t tok = a.toks[t];
    const uint16_t bits = a.d[size_t(tok) * (a.dim / 32u) + i / 32u];
    _Float16 d;
    __builtin_memcpy(&d, &bits, 2);
    const float v = float(a.q[size_t(tok) * a.dim + i]) * float(d);
    float* dst = a.s + size_t(t) * 3u * a.dim;
    dst[i] = v;
    dst[a.dim + i] = v;
    dst[2u * a.dim + i] = v;
}

namespace {
__device__ __forceinline__ void glue_quant_3x1024(const float (&v)[3], uint32_t tid, int8_t* out_q, float* out_s,
                                                  uint32_t row_idx) {
    const uint32_t lane32 = tid & 31u;
    const uint32_t blk_base = tid >> 5;
#pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        const float val = v[e];
        const float amax = ::m5n::wave32_max(fabsf(val));
        const float sc = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        uint32_t w = static_cast<uint32_t>(static_cast<int>(rintf(val * inv))) & 255u;
        w |= __shfl_xor(w << 8, 1, 64);
        w |= __shfl_xor(w << 16, 2, 64);
        const uint32_t col = e * 1024u + tid;
        if ((lane32 & 3u) == 0u)
            *reinterpret_cast<uint32_t*>(out_q + size_t(row_idx) * kMixDim + col) = w;
        if (lane32 == 0u)
            out_s[size_t(row_idx) * (kMixDim / 32u) + e * 32u + blk_base] = sc;
    }
}
}  // namespace

// Wide-residual write + up to 2 RMSNorm reads with optional FP32 & fused Q8 outputs (deletes standalone quant launches).
// Grid: M, block: 1024.
extern "C" __global__ __launch_bounds__(1024) void vj_m5n_write_mix_q8(const WriteMixQ8KA a) {
    constexpr uint32_t E = kMixDim / 1024u;
    __shared__ float part[2][16];
    const uint32_t tid = threadIdx.x, t = blockIdx.x;
    const size_t row = size_t(t) * kMixDim;
    float* S = a.s + 3u * row;
    const bool two = a.nreads > 1u, one = a.nreads > 0u, wr = a.u != nullptr, add = a.u2 != nullptr;
    float st[E][3], u[E], u2[E], g0[E], g1[E];
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) {
        const uint32_t i = tid + e * 1024u;
#pragma unroll
        for (uint32_t s = 0u; s < 3u; ++s) st[e][s] = S[s * kMixDim + i];
        u[e] = wr ? a.u[row + i] : 0.0f;
        u2[e] = add ? a.u2[row + i] : 0.0f;
        g0[e] = one ? a.read[0].gamma[i] : 0.0f;
        g1[e] = two ? a.read[1].gamma[i] : 0.0f;
    }
    float v0[E], v1[E], q0 = 0.0f, q1 = 0.0f;
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) {
        const uint32_t i = tid + e * 1024u;
        if (wr) {
            const float w = u[e] + u2[e];
#pragma unroll
            for (uint32_t s = 0u; s < 3u; ++s) {
                st[e][s] = st[e][s] * a.keep[s] + a.write[s] * w;
                S[s * kMixDim + i] = st[e][s];
            }
        }
        v0[e] = a.read[0].g[0] * st[e][0] + a.read[0].g[1] * st[e][1] + a.read[0].g[2] * st[e][2];
        v1[e] = a.read[1].g[0] * st[e][0] + a.read[1].g[1] * st[e][1] + a.read[1].g[2] * st[e][2];
        q0 += v0[e] * v0[e];
        q1 += v1[e] * v1[e];
    }
    if (!one) return;
    q0 = wave_add(q0);
    q1 = wave_add(q1);
    if ((tid & 63u) == 0u) { part[0][tid >> 6] = q0; part[1][tid >> 6] = q1; }
    __syncthreads();
    q0 = q1 = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < 16u; ++w) { q0 += part[0][w]; q1 += part[1][w]; }
    const float k0 = rsqrtf(q0 / float(kMixDim) + a.eps), k1 = rsqrtf(q1 / float(kMixDim) + a.eps);
    float o0[E];
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) {
        o0[e] = v0[e] * k0 * g0[e];
        if (a.read[0].out_f) a.read[0].out_f[row + tid + e * 1024u] = o0[e];
    }
    if (a.read[0].out_q) glue_quant_3x1024(o0, tid, a.read[0].out_q, a.read[0].out_s, t);
    if (!two) return;
    float o1[E];
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) {
        o1[e] = v1[e] * k1 * g1[e];
        if (a.read[1].out_f) a.read[1].out_f[row + tid + e * 1024u] = o1[e];
    }
    if (a.read[1].out_q) glue_quant_3x1024(o1, tid, a.read[1].out_q, a.read[1].out_s, t);
}
