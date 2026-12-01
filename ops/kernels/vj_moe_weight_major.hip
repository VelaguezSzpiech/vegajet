// SPDX-License-Identifier: AGPL-3.0-only
// VJ-305 MonoMoE: standalone wave64 weight-major union MoE FP16 GEMV kernel.
//
// Iterates active experts in the batch union (blockIdx.y) and output rows (blockIdx.x),
// streaming each active expert's weight row once per token tile across all routed tokens
// in [expert_offsets[active_idx], expert_offsets[active_idx + 1]) and accumulating
// route_weights[r] * dot(W[expert, row], x[token]) into out[token, row].
//
// Grid:  (rows, n_active, 1)
// Block: (64, 1, 1) -- single wave64 per workgroup, 0 B LDS, 0 B private spill.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint64_t uniform_u64(uint64_t v) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32));
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

__device__ __forceinline__ float uniform_f32(float v) {
    return __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(v)));
}

__device__ __forceinline__ float wave64_sum(float v) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, 64);
    }
    return v;
}

} // namespace

extern "C" __global__ __launch_bounds__(64, 4)
void vj_moe_weight_major_f16(
    const __half*   __restrict__ weights,         // [n_experts, rows, cols] row-major FP16
    const float*    __restrict__ x,               // [n_tokens, cols] FP32 activations
    const uint32_t* __restrict__ active_experts,  // [n_active] active expert IDs
    const uint32_t* __restrict__ expert_offsets,  // [n_active + 1] CSR offsets into token_indices/route_weights
    const uint32_t* __restrict__ token_indices,   // [n_routes] token index per grouped route
    const float*    __restrict__ route_weights,   // [n_routes] router weight per grouped route
    float*          __restrict__ out,             // [n_tokens, rows] FP32 output (zeroed by caller)
    uint32_t n_active,
    uint32_t rows,
    uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const uint32_t active_idx = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (row >= rows || active_idx >= n_active) return;

    const uint32_t start = __builtin_amdgcn_readfirstlane(expert_offsets[active_idx]);
    const uint32_t end = __builtin_amdgcn_readfirstlane(expert_offsets[active_idx + 1u]);
    if (start >= end) return;

    const uint32_t expert_id = __builtin_amdgcn_readfirstlane(active_experts[active_idx]);
    const uint64_t row_elems = static_cast<uint64_t>(expert_id) * rows + row;
    const __half* w_row = reinterpret_cast<const __half*>(
        uniform_u64(reinterpret_cast<uint64_t>(weights) + row_elems * cols * sizeof(__half)));
    const uint32_t vec_cols = cols & ~7u;

    constexpr uint32_t kTokTile = 8u;
    #pragma nounroll
    for (uint32_t t0 = start; t0 < end; t0 += kTokTile) {
        const uint32_t n_tok = min(kTokTile, end - t0);
        uint32_t tok[kTokTile];
        float rw[kTokTile];
        float acc[kTokTile];
        #pragma unroll
        for (uint32_t t = 0u; t < kTokTile; ++t) {
            if (t < n_tok) {
                tok[t] = __builtin_amdgcn_readfirstlane(token_indices[t0 + t]);
                rw[t] = uniform_f32(route_weights[t0 + t]);
            } else {
                tok[t] = 0u;
                rw[t] = 0.0f;
            }
            acc[t] = 0.0f;
        }

        // Vectorized weight-major loop: 8 FP16 weights per lane per iteration (512 elements/wave).
        #pragma nounroll
        for (uint32_t c = lane * 8u; c < vec_cols; c += 64u * 8u) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + c);
            const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
            const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
            const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
            const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));

            #pragma unroll
            for (uint32_t t = 0u; t < kTokTile; ++t) {
                if (t < n_tok) {
                    const float* x_tok = reinterpret_cast<const float*>(
                        uniform_u64(reinterpret_cast<uint64_t>(x) + static_cast<uint64_t>(tok[t]) * cols * sizeof(float)));
                    const float4 xa = *reinterpret_cast<const float4*>(x_tok + c);
                    const float4 xb = *reinterpret_cast<const float4*>(x_tok + c + 4u);
                    float a = acc[t];
                    a = fmaf(w0.x, xa.x, fmaf(w0.y, xa.y, fmaf(w1.x, xa.z, fmaf(w1.y, xa.w, a))));
                    a = fmaf(w2.x, xb.x, fmaf(w2.y, xb.y, fmaf(w3.x, xb.z, fmaf(w3.y, xb.w, a))));
                    acc[t] = a;
                }
            }
        }

        // Scalar tail for cols not divisible by 8.
        if (vec_cols < cols) {
            for (uint32_t c = vec_cols + lane; c < cols; c += 64u) {
                const float wf = __half2float(w_row[c]);
                for (uint32_t t = 0u; t < n_tok; ++t) {
                    const float* x_tok = reinterpret_cast<const float*>(
                        uniform_u64(reinterpret_cast<uint64_t>(x) + static_cast<uint64_t>(tok[t]) * cols * sizeof(float)));
                    acc[t] = fmaf(wf, x_tok[c], acc[t]);
                }
            }
        }

        #pragma unroll
        for (uint32_t t = 0u; t < kTokTile; ++t) {
            const float dot = wave64_sum(acc[t]);
            if (lane == 0u && t < n_tok) {
                atomicAdd(&out[static_cast<uint64_t>(tok[t]) * rows + row], rw[t] * dot);
            }
        }
    }
}
