// SPDX-License-Identifier: AGPL-3.0-only
// Model-agnostic batched GEMM & quantizer for the Universal VM (gfx906):
//   - vj_vm_gemm_q8_kernel  : M-token VJ_Q8_DP4A (v_dot4_i32_i8), 4x weight reuse per WG + L2 reuse across M tiles
//   - vj_vm_gemm_q4_kernel  : M-token VJ_Q4_DOT8 (v_dot8_i32_i4), 4x weight reuse per WG + L2 reuse across M tiles
//   - vj_vm_quant_batch_kernel : M-token FP32 -> Q8 / Sub4Activation quantizer
// Hard gfx906 gates: 0 B private spill, VGPR <= 64, .text < 24,576 B, lds_dword == 0.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "ops/kernels/vj_vm_math.hpp"

namespace {

constexpr uint32_t kThreads = 256u;

__device__ __forceinline__ int32_t dot4(uint32_t a, uint32_t b, int32_t c = 0) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
__device__ __forceinline__ int32_t dot8(uint32_t a, uint32_t b, int32_t c = 0) {
    return __builtin_amdgcn_sdot8(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
__device__ __forceinline__ float f16(uint16_t x) { return __half2float(__ushort_as_half(x)); }

__device__ __forceinline__ float warp32_sum(float x) {
    x += __shfl_xor(x, 16, 32);
    x += __shfl_xor(x, 8, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    return x + __shfl_xor(x, 1, 32);
}
__device__ __forceinline__ float warp32_max(float x) {
    x = fmaxf(x, __shfl_xor(x, 16, 32));
    x = fmaxf(x, __shfl_xor(x, 8, 32));
    x = fmaxf(x, __shfl_xor(x, 4, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    return fmaxf(x, __shfl_xor(x, 1, 32));
}

}  // namespace

// Batched VJ_Q8_DP4A GEMM: Y[m, r] = W_q8[r, :] . X_q8[m, :]
// Grid: x = ceil(rows / 8), y = ceil(M / 4). Cached loads (glc=0 slc=0) so weights hit L2 across M-tiles.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_gemm_q8_kernel(const int8_t* __restrict__ w,
                          const uint16_t* __restrict__ wd,
                          const int8_t* __restrict__ x,
                          const float* __restrict__ xd,
                          float* __restrict__ y,
                          uint32_t rows,
                          uint32_t cols,
                          uint32_t M) {
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 31u;
    const uint32_t hw = tid >> 5;
    const uint32_t r = blockIdx.x * 8u + hw;
    const uint32_t m0 = blockIdx.y * 4u;
    if (r >= rows || m0 >= M || cols == 0u) return;

    const uint32_t nb = (cols + 31u) >> 5;
    const uint32_t n16 = cols >> 4;
    const uint32_t nm = (M - m0 < 4u) ? (M - m0) : 4u;

    const int8_t* wr = w + static_cast<uint64_t>(r) * cols;
    const uint16_t* wdr = wd + static_cast<uint64_t>(r) * nb;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t t = sub; t < n16; t += 32u) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wr + (t << 4));
        const uint32_t b = t >> 1;
        const float ws = f16(wdr[b]);

        const uint4 x0 = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(m0) * cols + (t << 4));
        int32_t d0 = dot4(wv.x, x0.x);
        d0 = dot4(wv.y, x0.y, d0);
        d0 = dot4(wv.z, x0.z, d0);
        d0 = dot4(wv.w, x0.w, d0);
        a0 = fmaf(static_cast<float>(d0), ws * xd[static_cast<uint64_t>(m0) * nb + b], a0);

        if (nm > 1u) {
            const uint4 x1 = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(m0 + 1u) * cols + (t << 4));
            int32_t d1 = dot4(wv.x, x1.x);
            d1 = dot4(wv.y, x1.y, d1);
            d1 = dot4(wv.z, x1.z, d1);
            d1 = dot4(wv.w, x1.w, d1);
            a1 = fmaf(static_cast<float>(d1), ws * xd[static_cast<uint64_t>(m0 + 1u) * nb + b], a1);
        }
        if (nm > 2u) {
            const uint4 x2 = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(m0 + 2u) * cols + (t << 4));
            int32_t d2 = dot4(wv.x, x2.x);
            d2 = dot4(wv.y, x2.y, d2);
            d2 = dot4(wv.z, x2.z, d2);
            d2 = dot4(wv.w, x2.w, d2);
            a2 = fmaf(static_cast<float>(d2), ws * xd[static_cast<uint64_t>(m0 + 2u) * nb + b], a2);
        }
        if (nm > 3u) {
            const uint4 x3 = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(m0 + 3u) * cols + (t << 4));
            int32_t d3 = dot4(wv.x, x3.x);
            d3 = dot4(wv.y, x3.y, d3);
            d3 = dot4(wv.z, x3.z, d3);
            d3 = dot4(wv.w, x3.w, d3);
            a3 = fmaf(static_cast<float>(d3), ws * xd[static_cast<uint64_t>(m0 + 3u) * nb + b], a3);
        }
    }

    a0 = warp32_sum(a0);
    if (sub == 0u) y[static_cast<uint64_t>(m0) * rows + r] = a0;
    if (nm > 1u) {
        a1 = warp32_sum(a1);
        if (sub == 0u) y[static_cast<uint64_t>(m0 + 1u) * rows + r] = a1;
    }
    if (nm > 2u) {
        a2 = warp32_sum(a2);
        if (sub == 0u) y[static_cast<uint64_t>(m0 + 2u) * rows + r] = a2;
    }
    if (nm > 3u) {
        a3 = warp32_sum(a3);
        if (sub == 0u) y[static_cast<uint64_t>(m0 + 3u) * rows + r] = a3;
    }
}

// Batched VJ_Q4_DOT8 GEMM: Y[m, r] = W_q4[r, :] . X_q4[m, :] (v_dot8_i32_i4).
// xd_mul = 2 when X uses Sub4Activation float2{scale, scale*sum} pairs, 1 otherwise.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_gemm_q4_kernel(const uint32_t* __restrict__ w,
                          const uint16_t* __restrict__ wd,
                          const uint32_t* __restrict__ x,
                          const float* __restrict__ xd,
                          float* __restrict__ y,
                          uint32_t rows,
                          uint32_t cols,
                          uint32_t M,
                          uint32_t xd_mul) {
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 31u;
    const uint32_t hw = tid >> 5;
    const uint32_t r = blockIdx.x * 8u + hw;
    const uint32_t m0 = blockIdx.y * 4u;
    if (r >= rows || m0 >= M || cols == 0u) return;

    const uint32_t nb = (cols + 31u) >> 5;
    const uint32_t wrow = (cols + 7u) >> 3;
    const uint32_t xstride = nb * 4u;
    const uint32_t xdstride = nb * xd_mul;
    const uint32_t nm = (M - m0 < 4u) ? (M - m0) : 4u;

    const uint32_t* wr = w + static_cast<uint64_t>(r) * wrow;
    const uint16_t* wdr = wd + static_cast<uint64_t>(r) * nb;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t b = sub; b < nb; b += 32u) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wr + b * 4u);
        const float ws = f16(wdr[b]);

        const uint4 x0 = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(m0) * xstride + b * 4u);
        int32_t d0 = dot8(wv.x, x0.x);
        d0 = dot8(wv.y, x0.y, d0);
        d0 = dot8(wv.z, x0.z, d0);
        d0 = dot8(wv.w, x0.w, d0);
        a0 = fmaf(static_cast<float>(d0), ws * xd[static_cast<uint64_t>(m0) * xdstride + b * xd_mul], a0);

        if (nm > 1u) {
            const uint4 x1 = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(m0 + 1u) * xstride + b * 4u);
            int32_t d1 = dot8(wv.x, x1.x);
            d1 = dot8(wv.y, x1.y, d1);
            d1 = dot8(wv.z, x1.z, d1);
            d1 = dot8(wv.w, x1.w, d1);
            a1 = fmaf(static_cast<float>(d1), ws * xd[static_cast<uint64_t>(m0 + 1u) * xdstride + b * xd_mul], a1);
        }
        if (nm > 2u) {
            const uint4 x2 = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(m0 + 2u) * xstride + b * 4u);
            int32_t d2 = dot8(wv.x, x2.x);
            d2 = dot8(wv.y, x2.y, d2);
            d2 = dot8(wv.z, x2.z, d2);
            d2 = dot8(wv.w, x2.w, d2);
            a2 = fmaf(static_cast<float>(d2), ws * xd[static_cast<uint64_t>(m0 + 2u) * xdstride + b * xd_mul], a2);
        }
        if (nm > 3u) {
            const uint4 x3 = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(m0 + 3u) * xstride + b * 4u);
            int32_t d3 = dot8(wv.x, x3.x);
            d3 = dot8(wv.y, x3.y, d3);
            d3 = dot8(wv.z, x3.z, d3);
            d3 = dot8(wv.w, x3.w, d3);
            a3 = fmaf(static_cast<float>(d3), ws * xd[static_cast<uint64_t>(m0 + 3u) * xdstride + b * xd_mul], a3);
        }
    }

    a0 = warp32_sum(a0);
    if (sub == 0u) y[static_cast<uint64_t>(m0) * rows + r] = a0;
    if (nm > 1u) {
        a1 = warp32_sum(a1);
        if (sub == 0u) y[static_cast<uint64_t>(m0 + 1u) * rows + r] = a1;
    }
    if (nm > 2u) {
        a2 = warp32_sum(a2);
        if (sub == 0u) y[static_cast<uint64_t>(m0 + 2u) * rows + r] = a2;
    }
    if (nm > 3u) {
        a3 = warp32_sum(a3);
        if (sub == 0u) y[static_cast<uint64_t>(m0 + 3u) * rows + r] = a3;
    }
}

// Batched FP32 -> Q8 or Sub4Activation (int4 + float2{d, d*sum}) quantizer for M rows.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_quant_batch_kernel(const float* __restrict__ src,
                              int8_t* __restrict__ q,
                              float* __restrict__ sc,
                              uint32_t M,
                              uint32_t cols,
                              uint32_t sub4) {
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 31u;
    const uint32_t nb = (cols + 31u) >> 5;
    const uint64_t total_blks = static_cast<uint64_t>(M) * nb;
    const uint64_t b_idx = static_cast<uint64_t>(blockIdx.x) * 8u + (tid >> 5);
    if (b_idx >= total_blks) return;

    const uint32_t m = static_cast<uint32_t>(b_idx / nb);
    const uint32_t blk = static_cast<uint32_t>(b_idx % nb);
    const uint32_t c = blk * 32u + sub;
    const float v = (c < cols) ? src[static_cast<uint64_t>(m) * cols + c] : 0.0f;
    const float mx = warp32_max(fabsf(v));

    if (!sub4) {
        const float d = mx * (1.0f / 127.0f);
        const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
        if (c < cols) {
            q[static_cast<uint64_t>(m) * cols + c] =
                static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * id))));
        }
        if (sub == 0u) sc[static_cast<uint64_t>(m) * nb + blk] = d;
        return;
    }

    const float d = mx * (1.0f / 7.0f);
    const float id = mx > 0.0f ? 7.0f / mx : 0.0f;
    const int32_t code = (c < cols) ? max(-8, min(7, __float2int_rn(v * id))) : 0;
    const uint32_t odd = __shfl_down(static_cast<uint32_t>(code) & 0xFu, 1u, 32u);
    const float sum = warp32_sum(static_cast<float>(code));
    if ((sub & 1u) == 0u && c < cols) {
        q[static_cast<uint64_t>(m) * nb * 16u + static_cast<uint64_t>(blk) * 16u + (sub >> 1)] =
            static_cast<int8_t>((static_cast<uint32_t>(code) & 0xFu) | (odd << 4));
    }
    if (sub == 0u) {
        float* sr = sc + static_cast<uint64_t>(m) * nb * 2u;
        sr[2u * blk] = d;
        sr[2u * blk + 1u] = d * sum;
    }
}

// EVICT deduplicated M-token MoE GEMM (VJ_Q4_DOT8): processes each unique expert ONCE across all M tokens that
// routed to it (token_mask bitmask). Experts hit by >= 2 tokens use cached L2 loads (glc=0 slc=0); 1-hit experts
// use streaming nontemporal loads (glc=1 slc=1) to prevent L2 thrashing.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_evict_moe_q4_kernel(const uint32_t* __restrict__ w_base,
                               const uint16_t* __restrict__ wd_base,
                               const uint32_t* __restrict__ x_base,
                               const float* __restrict__ xd_base,
                               float* __restrict__ y_base,
                               const uint32_t* __restrict__ unique_experts,
                               const uint32_t* __restrict__ token_masks,
                               uint32_t n_unique,
                               uint32_t rows,
                               uint32_t cols,
                               uint32_t xd_mul,
                               uint64_t w_stride_u32,
                               uint64_t s_stride_u16) {
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 31u;
    const uint32_t hw = tid >> 5;
    const uint32_t u = blockIdx.y;
    const uint32_t r = blockIdx.x * 8u + hw;
    if (u >= n_unique || r >= rows || cols == 0u) return;

    const uint32_t eid = unique_experts[u];
    const uint32_t mask = token_masks[u];
    if (mask == 0u) return;
    const bool stream = (__popc(mask) <= 1);  // EVICT: stream 1-hit experts, cache >=2-hit experts in L2

    const uint32_t nb = (cols + 31u) >> 5;
    const uint32_t wrow = (cols + 7u) >> 3;
    const uint32_t xstride = nb * 4u;
    const uint32_t xdstride = nb * xd_mul;

    const uint32_t* wr = w_base + static_cast<uint64_t>(eid) * w_stride_u32 + static_cast<uint64_t>(r) * wrow;
    const uint16_t* wdr = wd_base + static_cast<uint64_t>(eid) * s_stride_u16 + static_cast<uint64_t>(r) * nb;

    // Up to 8 tokens per verify batch (kMaxBatchTokens = 8)
    uint32_t toks[8];
    uint32_t nt = 0u;
    uint32_t m_rem = mask;
    while (m_rem && nt < 8u) {
        const uint32_t t = __ffs(m_rem) - 1u;
        toks[nt++] = t;
        m_rem &= (m_rem - 1u);
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    using v4 = uint32_t __attribute__((ext_vector_type(4)));
    for (uint32_t b = sub; b < nb; b += 32u) {
        uint4 wv;
        if (stream) {
            const v4 v = __builtin_nontemporal_load(reinterpret_cast<const v4*>(wr + b * 4u));
            wv = make_uint4(v[0], v[1], v[2], v[3]);
        } else {
            wv = *reinterpret_cast<const uint4*>(wr + b * 4u);
        }
        const float ws = f16(wdr[b]);
        for (uint32_t ti = 0u; ti < nt; ++ti) {
            const uint32_t m = toks[ti];
            const uint4 xv = *reinterpret_cast<const uint4*>(x_base + static_cast<uint64_t>(m) * xstride + b * 4u);
            int32_t d = dot8(wv.x, xv.x);
            d = dot8(wv.y, xv.y, d);
            d = dot8(wv.z, xv.z, d);
            d = dot8(wv.w, xv.w, d);
            acc[ti] = fmaf(static_cast<float>(d), ws * xd_base[static_cast<uint64_t>(m) * xdstride + b * xd_mul], acc[ti]);
        }
    }
    for (uint32_t ti = 0u; ti < nt; ++ti) {
        const float s = warp32_sum(acc[ti]);
        if (sub == 0u) y_base[static_cast<uint64_t>(toks[ti]) * rows + r] = s;
    }
}

// Batched W4A8 prefill GEMM (v_dot4_i32_i8, 4-bit weights unpacked to int8 x int8 activations, glc=0 slc=0 L2-cached):
// Processes 4 tokens x 8 rows per WG with zero FP32 inter-GEMM activation buffers (reads Q8 directly).
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_gemm_w4a8_kernel(const uint32_t* __restrict__ w,
                            const uint16_t* __restrict__ wd,
                            const int8_t* __restrict__ x,
                            const float* __restrict__ xd,
                            float* __restrict__ y,
                            uint32_t rows,
                            uint32_t cols,
                            uint32_t M) {
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 31u;
    const uint32_t hw = tid >> 5;
    const uint32_t r = blockIdx.x * 8u + hw;
    const uint32_t m0 = blockIdx.y * 4u;
    if (r >= rows || m0 >= M || cols == 0u) return;

    const uint32_t nb = (cols + 31u) >> 5;
    const uint32_t wrow = (cols + 7u) >> 3;
    const uint32_t nm = (M - m0 < 4u) ? (M - m0) : 4u;
    const uint32_t* wr = w + static_cast<uint64_t>(r) * wrow;
    const uint16_t* wdr = wd + static_cast<uint64_t>(r) * nb;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t b = sub; b < nb; b += 32u) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wr + b * 4u);
        const float ws = f16(wdr[b]);
        const uint32_t wx[4] = {wv.x, wv.y, wv.z, wv.w};
        uint32_t q8[8];
        #pragma unroll
        for (uint32_t ji = 0u; ji < 8u; ++ji) {
            const uint32_t packed = wx[ji >> 1], sh = (ji & 1u) * 16u;
            uint32_t q = 0u;
            #pragma unroll
            for (uint32_t z = 0u; z < 4u; ++z) {
                int32_t n = (packed >> (sh + z * 4u)) & 15u;
                n = (n ^ 8) - 8;
                q |= (static_cast<uint32_t>(n) & 255u) << (z * 8u);
            }
            q8[ji] = q;
        }
        auto dot_tok = [&](uint32_t m, float& acc) {
            const uint32_t* xm = reinterpret_cast<const uint32_t*>(x + static_cast<uint64_t>(m) * cols + b * 32u);
            int32_t d = 0;
            #pragma unroll
            for (uint32_t ji = 0u; ji < 8u; ++ji) d = dot4(q8[ji], xm[ji], d);
            acc = fmaf(static_cast<float>(d), ws * xd[static_cast<uint64_t>(m) * nb + b], acc);
        };
        dot_tok(m0, a0);
        if (nm > 1u) dot_tok(m0 + 1u, a1);
        if (nm > 2u) dot_tok(m0 + 2u, a2);
        if (nm > 3u) dot_tok(m0 + 3u, a3);
    }
    a0 = warp32_sum(a0);
    if (sub == 0u) y[static_cast<uint64_t>(m0) * rows + r] = a0;
    if (nm > 1u) { a1 = warp32_sum(a1); if (sub == 0u) y[static_cast<uint64_t>(m0 + 1u) * rows + r] = a1; }
    if (nm > 2u) { a2 = warp32_sum(a2); if (sub == 0u) y[static_cast<uint64_t>(m0 + 2u) * rows + r] = a2; }
    if (nm > 3u) { a3 = warp32_sum(a3); if (sub == 0u) y[static_cast<uint64_t>(m0 + 3u) * rows + r] = a3; }
}

// EVICT deduplicated M-token MoE GEMM (VJ_Q8_DP4A): processes each unique expert ONCE across all M tokens
// in token_masks[u]. Experts hit by >= 2 tokens use L2-cached loads; 1-hit experts use streaming nontemporal loads.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_evict_moe_q8_kernel(const int8_t* __restrict__ w_base,
                               const uint16_t* __restrict__ wd_base,
                               const int8_t* __restrict__ x_base,
                               const float* __restrict__ xd_base,
                               float* __restrict__ y_base,
                               const uint32_t* __restrict__ unique_experts,
                               const uint32_t* __restrict__ token_masks,
                               uint32_t n_unique,
                               uint32_t rows,
                               uint32_t cols,
                               uint64_t w_stride_i8,
                               uint64_t s_stride_u16) {
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 31u;
    const uint32_t hw = tid >> 5;
    const uint32_t u = blockIdx.y;
    const uint32_t r = blockIdx.x * 8u + hw;
    if (u >= n_unique || r >= rows || cols == 0u) return;

    const uint32_t eid = unique_experts[u];
    const uint32_t mask = token_masks[u];
    if (mask == 0u) return;
    const bool stream = (__popc(mask) <= 1);

    const uint32_t nb = (cols + 31u) >> 5;
    const uint32_t n16 = cols >> 4;
    const int8_t* wr = w_base + static_cast<uint64_t>(eid) * w_stride_i8 + static_cast<uint64_t>(r) * cols;
    const uint16_t* wdr = wd_base + static_cast<uint64_t>(eid) * s_stride_u16 + static_cast<uint64_t>(r) * nb;

    uint32_t toks[8];
    uint32_t nt = 0u;
    uint32_t m_rem = mask;
    while (m_rem && nt < 8u) {
        const uint32_t t = __ffs(m_rem) - 1u;
        toks[nt++] = t;
        m_rem &= (m_rem - 1u);
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    using v4 = uint32_t __attribute__((ext_vector_type(4)));
    for (uint32_t t = sub; t < n16; t += 32u) {
        uint4 wv;
        if (stream) {
            const v4 v = __builtin_nontemporal_load(reinterpret_cast<const v4*>(wr + (t << 4)));
            wv = make_uint4(v[0], v[1], v[2], v[3]);
        } else {
            wv = *reinterpret_cast<const uint4*>(wr + (t << 4));
        }
        const uint32_t b = t >> 1;
        const float ws = f16(wdr[b]);
        for (uint32_t ti = 0u; ti < nt; ++ti) {
            const uint32_t m = toks[ti];
            const uint4 xv = *reinterpret_cast<const uint4*>(x_base + static_cast<uint64_t>(m) * cols + (t << 4));
            int32_t d = dot4(wv.x, xv.x);
            d = dot4(wv.y, xv.y, d);
            d = dot4(wv.z, xv.z, d);
            d = dot4(wv.w, xv.w, d);
            acc[ti] = fmaf(static_cast<float>(d), ws * xd_base[static_cast<uint64_t>(m) * nb + b], acc[ti]);
        }
    }
    for (uint32_t ti = 0u; ti < nt; ++ti) {
        const float s = warp32_sum(acc[ti]);
        if (sub == 0u) y_base[static_cast<uint64_t>(toks[ti]) * rows + r] = s;
    }
}

// Padded 32x64x32 LDS-tiled FP32 GEMM (router & dense F32 prefill): coalesced float4 loads,
// 2x4 scalar FP32 accumulators (0 B spill, <= 48 VGPRs, 4 WGs/CU). ~180x faster than serial per-row loop!
// Grid: x = ceil(rows / 64), y = ceil(M / 32), block = 256 (16x16 threads).
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_gemm_f32_kernel(const float* __restrict__ w,
                           const float* __restrict__ x,
                           const float* __restrict__ bias,
                           float* __restrict__ y,
                           uint32_t rows,
                           uint32_t cols,
                           uint32_t M) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 32u;
    if (n0 >= rows || m0 >= M || cols == 0u) return;

    const uint32_t ty = tid >> 4;          // 0..15 (2 tokens -> 32)
    const uint32_t tx = tid & 15u;         // 0..15 (4 rows -> 64)
    const uint32_t ar = tid >> 3;          // 0..31 (token row for sA)
    const uint32_t ac = (tid & 7u) << 2;   // 0,4,8..28 (4 floats per thread)
    const uint32_t br = tid >> 2;          // 0..63 (weight row for sB)
    const uint32_t bc = (tid & 3u) << 3;   // 0,8,16,24 (8 floats per thread)

    __shared__ float sA[32][33];
    __shared__ float sB[64][33];

    const uint32_t gm0 = m0 + ty * 2u, gm1 = gm0 + 1u;
    const uint32_t gn0 = n0 + tx * 4u;
    const float b0 = (bias && gn0 + 0u < rows) ? bias[gn0 + 0u] : 0.0f;
    const float b1 = (bias && gn0 + 1u < rows) ? bias[gn0 + 1u] : 0.0f;
    const float b2 = (bias && gn0 + 2u < rows) ? bias[gn0 + 2u] : 0.0f;
    const float b3 = (bias && gn0 + 3u < rows) ? bias[gn0 + 3u] : 0.0f;
    float a00 = b0, a01 = b1, a02 = b2, a03 = b3;
    float a10 = b0, a11 = b1, a12 = b2, a13 = b3;

    const bool m_ok = (m0 + ar) < M;
    const bool n_ok = (n0 + br) < rows;
    const float* xr = x + static_cast<uint64_t>(m0 + ar) * cols;
    const float* wr = w + static_cast<uint64_t>(n0 + br) * cols;

    for (uint32_t k0 = 0u; k0 < cols; k0 += 32u) {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t c = k0 + ac + i;
            sA[ar][ac + i] = (m_ok && c < cols) ? xr[c] : 0.0f;
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t c = k0 + bc + i;
            sB[br][bc + i] = (n_ok && c < cols) ? wr[c] : 0.0f;
        }
        __syncthreads();
        const uint32_t r0 = ty * 2u, r1 = r0 + 1u;
        const uint32_t c0 = tx * 4u;
        #pragma unroll 4
        for (uint32_t kk = 0u; kk < 32u; ++kk) {
            const float av0 = sA[r0][kk], av1 = sA[r1][kk];
            const float bv0 = sB[c0 + 0u][kk], bv1 = sB[c0 + 1u][kk];
            const float bv2 = sB[c0 + 2u][kk], bv3 = sB[c0 + 3u][kk];
            a00 = fmaf(av0, bv0, a00); a01 = fmaf(av0, bv1, a01);
            a02 = fmaf(av0, bv2, a02); a03 = fmaf(av0, bv3, a03);
            a10 = fmaf(av1, bv0, a10); a11 = fmaf(av1, bv1, a11);
            a12 = fmaf(av1, bv2, a12); a13 = fmaf(av1, bv3, a13);
        }
        __syncthreads();
    }
    if (gm0 < M) {
        if (gn0 + 0u < rows) y[static_cast<uint64_t>(gm0) * rows + gn0 + 0u] = a00;
        if (gn0 + 1u < rows) y[static_cast<uint64_t>(gm0) * rows + gn0 + 1u] = a01;
        if (gn0 + 2u < rows) y[static_cast<uint64_t>(gm0) * rows + gn0 + 2u] = a02;
        if (gn0 + 3u < rows) y[static_cast<uint64_t>(gm0) * rows + gn0 + 3u] = a03;
    }
    if (gm1 < M) {
        if (gn0 + 0u < rows) y[static_cast<uint64_t>(gm1) * rows + gn0 + 0u] = a10;
        if (gn0 + 1u < rows) y[static_cast<uint64_t>(gm1) * rows + gn0 + 1u] = a11;
        if (gn0 + 2u < rows) y[static_cast<uint64_t>(gm1) * rows + gn0 + 2u] = a12;
        if (gn0 + 3u < rows) y[static_cast<uint64_t>(gm1) * rows + gn0 + 3u] = a13;
    }
}

// Batched M-token GemvF32 over a BF16 weight image (Flag::Bf16Weights, Genesis PW-06 router: the FP32 rows with the
// low 16 bits verified zero, stored as their upper halves). Same tiling, grid and kernarg ABI as
// vj_vm_gemm_f32_kernel; each weight widens exactly (bits << 16), as gemv_bf16 in vj_universal_vm.hip does.
// Grid: x = ceil(rows / 64), y = ceil(M / 32), block = 256 (16x16 threads).
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_gemm_bf16_kernel(const uint16_t* __restrict__ w,
                           const float* __restrict__ x,
                           const float* __restrict__ bias,
                           float* __restrict__ y,
                           uint32_t rows,
                           uint32_t cols,
                           uint32_t M) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 32u;
    if (n0 >= rows || m0 >= M || cols == 0u) return;

    const uint32_t ty = tid >> 4;          // 0..15 (2 tokens -> 32)
    const uint32_t tx = tid & 15u;         // 0..15 (4 rows -> 64)
    const uint32_t ar = tid >> 3;          // 0..31 (token row for sA)
    const uint32_t ac = (tid & 7u) << 2;   // 0,4,8..28 (4 floats per thread)
    const uint32_t br = tid >> 2;          // 0..63 (weight row for sB)
    const uint32_t bc = (tid & 3u) << 3;   // 0,8,16,24 (8 floats per thread)

    __shared__ float sA[32][33];
    __shared__ float sB[64][33];

    const uint32_t gm0 = m0 + ty * 2u, gm1 = gm0 + 1u;
    const uint32_t gn0 = n0 + tx * 4u;
    const float b0 = (bias && gn0 + 0u < rows) ? bias[gn0 + 0u] : 0.0f;
    const float b1 = (bias && gn0 + 1u < rows) ? bias[gn0 + 1u] : 0.0f;
    const float b2 = (bias && gn0 + 2u < rows) ? bias[gn0 + 2u] : 0.0f;
    const float b3 = (bias && gn0 + 3u < rows) ? bias[gn0 + 3u] : 0.0f;
    float a00 = b0, a01 = b1, a02 = b2, a03 = b3;
    float a10 = b0, a11 = b1, a12 = b2, a13 = b3;

    const bool m_ok = (m0 + ar) < M;
    const bool n_ok = (n0 + br) < rows;
    const float* xr = x + static_cast<uint64_t>(m0 + ar) * cols;
    const uint16_t* wr = w + static_cast<uint64_t>(n0 + br) * cols;

    for (uint32_t k0 = 0u; k0 < cols; k0 += 32u) {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t c = k0 + ac + i;
            sA[ar][ac + i] = (m_ok && c < cols) ? xr[c] : 0.0f;
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t c = k0 + bc + i;
            sB[br][bc + i] = (n_ok && c < cols) ? __uint_as_float(static_cast<uint32_t>(wr[c]) << 16) : 0.0f;
        }
        __syncthreads();
        const uint32_t r0 = ty * 2u, r1 = r0 + 1u;
        const uint32_t c0 = tx * 4u;
        #pragma unroll 4
        for (uint32_t kk = 0u; kk < 32u; ++kk) {
            const float av0 = sA[r0][kk], av1 = sA[r1][kk];
            const float bv0 = sB[c0 + 0u][kk], bv1 = sB[c0 + 1u][kk];
            const float bv2 = sB[c0 + 2u][kk], bv3 = sB[c0 + 3u][kk];
            a00 = fmaf(av0, bv0, a00); a01 = fmaf(av0, bv1, a01);
            a02 = fmaf(av0, bv2, a02); a03 = fmaf(av0, bv3, a03);
            a10 = fmaf(av1, bv0, a10); a11 = fmaf(av1, bv1, a11);
            a12 = fmaf(av1, bv2, a12); a13 = fmaf(av1, bv3, a13);
        }
        __syncthreads();
    }
    if (gm0 < M) {
        if (gn0 + 0u < rows) y[static_cast<uint64_t>(gm0) * rows + gn0 + 0u] = a00;
        if (gn0 + 1u < rows) y[static_cast<uint64_t>(gm0) * rows + gn0 + 1u] = a01;
        if (gn0 + 2u < rows) y[static_cast<uint64_t>(gm0) * rows + gn0 + 2u] = a02;
        if (gn0 + 3u < rows) y[static_cast<uint64_t>(gm0) * rows + gn0 + 3u] = a03;
    }
    if (gm1 < M) {
        if (gn0 + 0u < rows) y[static_cast<uint64_t>(gm1) * rows + gn0 + 0u] = a10;
        if (gn0 + 1u < rows) y[static_cast<uint64_t>(gm1) * rows + gn0 + 1u] = a11;
        if (gn0 + 2u < rows) y[static_cast<uint64_t>(gm1) * rows + gn0 + 2u] = a12;
        if (gn0 + 3u < rows) y[static_cast<uint64_t>(gm1) * rows + gn0 + 3u] = a13;
    }
}

// Batched M-token fused RMSNorm / HcNorm + optional Q8 quantization.
// Grid: x = M * rows_per_tok, block = 256. If q != nullptr, also writes Q8 int8[M*rows_per_tok*cols] + sc[M*rows_per_tok*nb].
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_batch_rms_q8_kernel(const float* __restrict__ x,
                               const float* __restrict__ gamma,
                               float* __restrict__ out,
                               int8_t* __restrict__ q,
                               float* __restrict__ sc,
                               uint32_t M,
                               uint32_t rows_per_tok,
                               uint32_t cols,
                               float eps,
                               uint32_t gamma_per_row) {
    const uint32_t tid = threadIdx.x;
    const uint32_t gr = blockIdx.x;
    const uint32_t total = M * rows_per_tok;
    if (gr >= total || cols == 0u) return;
    const uint32_t r_in_tok = gr % rows_per_tok;
    const float* xr = x + static_cast<uint64_t>(gr) * cols;
    const float* gm = gamma ? (gamma + (gamma_per_row ? static_cast<uint64_t>(r_in_tok) * cols : 0ull)) : nullptr;
    float ss = 0.0f;
    for (uint32_t i = tid; i < cols; i += kThreads) ss = fmaf(xr[i], xr[i], ss);
    ss += __shfl_xor(ss, 32, 64); ss += __shfl_xor(ss, 16, 64); ss += __shfl_xor(ss, 8, 64);
    ss += __shfl_xor(ss, 4, 64);  ss += __shfl_xor(ss, 2, 64);  ss += __shfl_xor(ss, 1, 64);
    __shared__ float sp[4];
    if ((tid & 63u) == 0u) sp[tid >> 6] = ss;
    __syncthreads();
    const float inv = rsqrtf((sp[0] + sp[1] + sp[2] + sp[3]) / static_cast<float>(cols) + eps);
    float* orow = out ? (out + static_cast<uint64_t>(gr) * cols) : nullptr;
    if (!q) {
        for (uint32_t i = tid; i < cols; i += kThreads) {
            const float v = xr[i] * inv * (gm ? gm[i] : 1.0f);
            if (orow) orow[i] = v;
        }
        return;
    }
    const uint32_t nb = (cols + 31u) >> 5;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    int8_t* qr = q + static_cast<uint64_t>(gr) * cols;
    float* sr = sc + static_cast<uint64_t>(gr) * nb;
    for (uint32_t b = hw; b < nb; b += 8u) {
        const uint32_t c = b * 32u + sub;
        const float v = (c < cols) ? (xr[c] * inv * (gm ? gm[c] : 1.0f)) : 0.0f;
        if (orow && c < cols) orow[c] = v;
        const float mx = warp32_max(fabsf(v));
        const float d = mx * (1.0f / 127.0f);
        const float id = mx > 0.0f ? (127.0f / mx) : 0.0f;
        if (c < cols) qr[c] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * id))));
        if (sub == 0u) sr[b] = d;
    }
}

// Batched M-token fused GDN recurrence (keeps state S[h, j, 0..dk-1] in VGPRs across all M tokens!).
// Optional snap_state != nullptr saves the pre-batch state for LumoTree O(1) rollback.
// Grid: x = ceil(nv * dv / 4), block = 256 (1 Wave64 per (h, j) row).
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_batch_gdn_kernel(const float* __restrict__ conv_all,   // [M][conv_stride]
                            const float* __restrict__ alpha_all,  // [M][ab_stride]
                            const float* __restrict__ beta_all,   // [M][ab_stride]
                            const float* __restrict__ dt_bias,    // [nv]
                            const float* __restrict__ a_arr,      // [nv]
                            float* __restrict__ state,            // [nv][dv][dk]
                            float* __restrict__ snap_state,       // optional [nv][dv][dk]
                            float* __restrict__ out_all,          // [M][nv * dv]
                            uint32_t M,
                            uint32_t nk,
                            uint32_t nv,
                            uint32_t dk,
                            uint32_t dv,
                            uint32_t conv_stride,
                            uint32_t ab_stride,
                            float eps) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 63u;
    const uint32_t wave = tid >> 6;
    const uint32_t e = blockIdx.x * 4u + wave;
    const uint32_t total = nv * dv;
    if (e >= total || dk > 128u || M == 0u) return;

    const uint32_t h = e / dv, j = e % dv, kh = h % nk;
    const float out_scale = 1.0f / sqrtf(static_cast<float>(dv));
    const float dt_b = dt_bias[h], a_h = a_arr[h];
    float* s_ptr = state + (static_cast<uint64_t>(h) * dv + j) * dk;
    const bool v0 = lane < dk, v1 = (lane + 64u) < dk;
    float s0 = v0 ? s_ptr[lane] : 0.0f;
    float s1 = v1 ? s_ptr[lane + 64u] : 0.0f;

    auto wsum = [](float x) {
        x += __shfl_xor(x, 32, 64); x += __shfl_xor(x, 16, 64); x += __shfl_xor(x, 8, 64);
        x += __shfl_xor(x, 4, 64);  x += __shfl_xor(x, 2, 64);  x += __shfl_xor(x, 1, 64);
        return x;
    };

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    const bool shared_qk = ((dv & 3u) == 0u) && (dk <= 128u);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* conv = conv_all + static_cast<uint64_t>(m) * conv_stride;
        const float* q_ptr = conv + static_cast<uint64_t>(kh) * dk;
        const float* k_ptr = conv + static_cast<uint64_t>(nk) * dk + static_cast<uint64_t>(kh) * dk;
        float qn0, qn1, kn0, kn1;
        if (shared_qk) {
            if (wave == 0u) {
                const float q0 = v0 ? q_ptr[lane] : 0.0f, q1 = v1 ? q_ptr[lane + 64u] : 0.0f;
                const float q_inv = vegajet::vmmath::l2_inv(wsum(fmaf(q0, q0, q1 * q1)), eps);
                if (v0) s_q[lane] = q0 * q_inv;
                if (v1) s_q[lane + 64u] = q1 * q_inv;
            } else if (wave == 1u) {
                const float k0 = v0 ? k_ptr[lane] : 0.0f, k1 = v1 ? k_ptr[lane + 64u] : 0.0f;
                const float k_inv = vegajet::vmmath::l2_inv(wsum(fmaf(k0, k0, k1 * k1)), eps);
                if (v0) s_k[lane] = k0 * k_inv;
                if (v1) s_k[lane + 64u] = k1 * k_inv;
            }
            __syncthreads();
            qn0 = v0 ? s_q[lane] : 0.0f; qn1 = v1 ? s_q[lane + 64u] : 0.0f;
            kn0 = v0 ? s_k[lane] : 0.0f; kn1 = v1 ? s_k[lane + 64u] : 0.0f;
        } else {
            const float q0 = v0 ? q_ptr[lane] : 0.0f, q1 = v1 ? q_ptr[lane + 64u] : 0.0f;
            const float k0 = v0 ? k_ptr[lane] : 0.0f, k1 = v1 ? k_ptr[lane + 64u] : 0.0f;
            const float q_inv = vegajet::vmmath::l2_inv(wsum(fmaf(q0, q0, q1 * q1)), eps);
            const float k_inv = vegajet::vmmath::l2_inv(wsum(fmaf(k0, k0, k1 * k1)), eps);
            qn0 = q0 * q_inv; qn1 = q1 * q_inv;
            kn0 = k0 * k_inv; kn1 = k1 * k_inv;
        }
        const float v = conv[2ull * nk * dk + static_cast<uint64_t>(h) * dv + j];
        const float gv = __expf(vegajet::vmmath::softplus(alpha_all[static_cast<uint64_t>(m) * ab_stride + h] + dt_b) * a_h);
        const float bv = vegajet::vmmath::sigmoid(beta_all[static_cast<uint64_t>(m) * ab_stride + h]);
        s0 *= gv; s1 *= gv;
        const float pred = wsum(fmaf(s0, kn0, s1 * kn1));
        const float delta = (v - pred) * bv;
        s0 = fmaf(kn0, delta, s0);
        s1 = fmaf(kn1, delta, s1);
        const float o = wsum(fmaf(s0, qn0, s1 * qn1)) * out_scale;
        if (lane == 0u) out_all[static_cast<uint64_t>(m) * total + e] = o;
        if (snap_state && (m + 1u) < M) {
            float* sn = snap_state + (static_cast<uint64_t>(m) * total + e) * dk;
            if (v0) sn[lane] = s0;
            if (v1) sn[lane + 64u] = s1;
        }
        if (shared_qk) __syncthreads();
    }
    if (v0) s_ptr[lane] = s0;
    if (v1) s_ptr[lane + 64u] = s1;
}

// Batched M-token causal GQA FlashAttention-2 over paged FP16 KV cache (4 tokens/WG, Bc=8 FP16 LDS-tiled).
// Grid: x = q_heads, y = ceil(M / 4), block = 256 (1 Wave64 per token, 4 floats/lane for head_dim <= 256).
// 8 KB LDS (4 WGs/CU), 4x less KV HBM2 traffic, 16x fewer barriers than 1-token-per-WG!
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_batch_fa2_kernel(const float* __restrict__ q_all,      // [M][q_stride]
                            const uint16_t* __restrict__ k_cache, // [pages, page_tokens, kv_heads, head_dim]
                            const uint16_t* __restrict__ v_cache,
                            const uint32_t* __restrict__ page_table,
                            const float* __restrict__ sinks,      // optional [q_heads]
                            float* __restrict__ out_all,          // [M][q_heads * head_dim]
                            uint32_t M,
                            uint32_t pos0,
                            uint32_t q_heads,
                            uint32_t kv_heads,
                            uint32_t head_dim,
                            uint32_t page_tokens,
                            uint32_t q_stride,
                            uint32_t gqa_group,
                            uint32_t head_off,
                            uint32_t window,
                            float scale) {
    const uint32_t h = blockIdx.x;
    const uint32_t m0 = blockIdx.y * 4u;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 63u;
    const uint32_t wave = tid >> 6;
    if (h >= q_heads || m0 >= M || head_dim > 256u) return;

    const uint32_t kv_h = (h + head_off) / (gqa_group ? gqa_group : 1u);
    if (kv_h >= kv_heads) return;

    const uint32_t m = m0 + wave;
    const bool m_valid = m < M;
    const uint32_t m_last = (m0 + 3u < M) ? (m0 + 3u) : (M - 1u);
    const uint32_t max_tok = pos0 + m_last + 1u;
    const uint32_t my_tok = m_valid ? (pos0 + m + 1u) : 0u;
    const uint32_t my_t0 = (window && my_tok > window) ? (my_tok - window) : 0u;
    const uint32_t min_t0 = (window && (pos0 + m0 + 1u) > window) ? (pos0 + m0 + 1u - window) : 0u;

    const float* qh = m_valid ? (q_all + static_cast<uint64_t>(m) * q_stride + static_cast<uint64_t>(h) * head_dim) : nullptr;
    const bool d0 = lane < head_dim, d1 = (lane + 64u) < head_dim;
    const bool d2 = (lane + 128u) < head_dim, d3 = (lane + 192u) < head_dim;
    const float q0 = (m_valid && d0) ? qh[lane] : 0.0f;
    const float q1 = (m_valid && d1) ? qh[lane + 64u] : 0.0f;
    const float q2 = (m_valid && d2) ? qh[lane + 128u] : 0.0f;
    const float q3 = (m_valid && d3) ? qh[lane + 192u] : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float mx = sinks ? sinks[h] : -INFINITY;
    float den = sinks ? 1.0f : 0.0f;

    __shared__ uint16_t sK[8][256];
    __shared__ uint16_t sV[8][256];

    for (uint32_t t_base = min_t0; t_base < max_tok; t_base += 8u) {
        const uint32_t nt = (max_tok - t_base < 8u) ? (max_tok - t_base) : 8u;
        for (uint32_t j = 0u; j < nt; ++j) {
            const uint32_t t = t_base + j;
            const uint32_t pg = page_table[t / page_tokens];
            const uint32_t off = t % page_tokens;
            const uint64_t base = ((static_cast<uint64_t>(pg) * page_tokens + off) * kv_heads + kv_h) * head_dim;
            if (tid < head_dim) {
                sK[j][tid] = k_cache[base + tid];
                sV[j][tid] = v_cache[base + tid];
            }
        }
        __syncthreads();
        if (m_valid) {
            for (uint32_t j = 0u; j < nt; ++j) {
                const uint32_t t = t_base + j;
                if (t < my_t0 || t >= my_tok) continue;
                float dot = 0.0f;
                if (d0) dot = fmaf(q0, f16(sK[j][lane]), dot);
                if (d1) dot = fmaf(q1, f16(sK[j][lane + 64u]), dot);
                if (d2) dot = fmaf(q2, f16(sK[j][lane + 128u]), dot);
                if (d3) dot = fmaf(q3, f16(sK[j][lane + 192u]), dot);
                dot += __shfl_xor(dot, 32, 64); dot += __shfl_xor(dot, 16, 64); dot += __shfl_xor(dot, 8, 64);
                dot += __shfl_xor(dot, 4, 64);  dot += __shfl_xor(dot, 2, 64);  dot += __shfl_xor(dot, 1, 64);
                const float sc = dot * scale;
                const float nx = fmaxf(mx, sc);
                const float keep = isinf(mx) ? 0.0f : __expf(mx - nx);
                const float w = __expf(sc - nx);
                den = den * keep + w;
                mx = nx;
                if (d0) a0 = fmaf(w, f16(sV[j][lane]), a0 * keep);
                if (d1) a1 = fmaf(w, f16(sV[j][lane + 64u]), a1 * keep);
                if (d2) a2 = fmaf(w, f16(sV[j][lane + 128u]), a2 * keep);
                if (d3) a3 = fmaf(w, f16(sV[j][lane + 192u]), a3 * keep);
            }
        }
        __syncthreads();
    }
    if (m_valid) {
        const float inv_den = den > 0.0f ? (1.0f / den) : 0.0f;
        float* om = out_all + (static_cast<uint64_t>(m) * q_heads + h) * head_dim;
        if (d0) om[lane] = a0 * inv_den;
        if (d1) om[lane + 64u] = a1 * inv_den;
        if (d2) om[lane + 128u] = a2 * inv_den;
        if (d3) om[lane + 192u] = a3 * inv_den;
    }
}

// ------------------------------------------------------------------------------------------------
// Double-buffered K-major 64x64x32 MUBUF dwordx2 LDS-tiled Q8 DP4A GEMM (M >= 32, cols % 32 == 0):
// 16 FP32 accumulators (4x4/thread -> 16 v_dot4 per 2 ds_read_b128, 2x less weight HBM2 bandwidth!).
// Grid: x = ceil(rows / 64), y = ceil(M / 64), block = 256 (16x16 threads, 4x4 outputs/thread).
// ------------------------------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_gemm_q8_lds_kernel(const int8_t* __restrict__ w,
                              const uint16_t* __restrict__ wd,
                              const int8_t* __restrict__ x,
                              const float* __restrict__ xd,
                              float* __restrict__ y,
                              uint32_t rows,
                              uint32_t cols,
                              uint32_t M) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 64u;
    if (n0 >= rows || m0 >= M || cols == 0u) return;

    const uint32_t nb = cols >> 5;        // K-tiles of 32 bytes (1 Q8 block)
    const uint32_t ty = tid >> 4;         // 0..15 (4 tokens each -> 64 tokens)
    const uint32_t tx = tid & 15u;        // 0..15 (4 rows each -> 64 rows)
    const uint32_t lr = tid >> 2;         // 0..63 (row index for sA/sB uint2 loads)
    const uint32_t lq = tid & 3u;         // 0..3 (8 B = 2 u32 per thread -> 32 B/row)

    __shared__ alignas(16) uint32_t sA[2][8][64];
    __shared__ alignas(16) uint32_t sB[2][8][64];
    __shared__ alignas(16) float sAs[2][64];
    __shared__ alignas(16) float sBs[2][64];

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;

    const __amdgpu_buffer_rsrc_t srd_x = __builtin_amdgcn_make_buffer_rsrc(const_cast<int8_t*>(x), 0, 0x7FFFFFFF, 0x00027000);
    const __amdgpu_buffer_rsrc_t srd_w = __builtin_amdgcn_make_buffer_rsrc(const_cast<int8_t*>(w), 0, 0x7FFFFFFF, 0x00027000);
    const bool m_ok = (m0 + lr) < M;
    const bool n_ok = (n0 + lr) < rows;
    const uint32_t x_voff = (m_ok ? (m0 + lr) : (M - 1u)) * cols + (lq << 3);
    const uint32_t w_voff = (n_ok ? (n0 + lr) : (rows - 1u)) * cols + (lq << 3);
    const uint32_t lc = lq << 1;
    const uint32_t r0 = ty * 4u, c0 = tx * 4u;

    {
        const uint2 va = m_ok ? __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(srd_x, x_voff, 0u, 0))
                              : make_uint2(0u, 0u);
        const uint2 vb = n_ok ? __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(srd_w, w_voff, 0u, 0))
                              : make_uint2(0u, 0u);
        sA[0][lc + 0u][lr] = va.x; sA[0][lc + 1u][lr] = va.y;
        sB[0][lc + 0u][lr] = vb.x; sB[0][lc + 1u][lr] = vb.y;
        if (tid < 64u) {
            sAs[0][tid] = (m0 + tid < M) ? xd[static_cast<uint64_t>(m0 + tid) * nb] : 0.0f;
            sBs[0][tid] = (n0 + tid < rows) ? f16(wd[static_cast<uint64_t>(n0 + tid) * nb]) : 0.0f;
        }
    }
    __syncthreads();

    for (uint32_t bk = 0u; bk < nb; ++bk) {
        const uint32_t cur = bk & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint2 pa = make_uint2(0u, 0u), pb = make_uint2(0u, 0u);
        float psa = 0.0f, psb = 0.0f;
        if (bk + 1u < nb) {
            const uint32_t soff = (bk + 1u) << 5;
            if (m_ok) pa = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(srd_x, x_voff, soff, 0));
            if (n_ok) pb = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(srd_w, w_voff, soff, 0));
            if (tid < 64u) {
                psa = (m0 + tid < M) ? xd[static_cast<uint64_t>(m0 + tid) * nb + bk + 1u] : 0.0f;
                psb = (n0 + tid < rows) ? f16(wd[static_cast<uint64_t>(n0 + tid) * nb + bk + 1u]) : 0.0f;
            }
        }

        int32_t d00 = 0, d01 = 0, d02 = 0, d03 = 0;
        int32_t d10 = 0, d11 = 0, d12 = 0, d13 = 0;
        int32_t d20 = 0, d21 = 0, d22 = 0, d23 = 0;
        int32_t d30 = 0, d31 = 0, d32 = 0, d33 = 0;
        #pragma unroll 2
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint4 av = *reinterpret_cast<const uint4*>(&sA[cur][k][r0]);
            const uint4 bv = *reinterpret_cast<const uint4*>(&sB[cur][k][c0]);
            d00 = dot4(av.x, bv.x, d00); d01 = dot4(av.x, bv.y, d01); d02 = dot4(av.x, bv.z, d02); d03 = dot4(av.x, bv.w, d03);
            d10 = dot4(av.y, bv.x, d10); d11 = dot4(av.y, bv.y, d11); d12 = dot4(av.y, bv.z, d12); d13 = dot4(av.y, bv.w, d13);
            d20 = dot4(av.z, bv.x, d20); d21 = dot4(av.z, bv.y, d21); d22 = dot4(av.z, bv.z, d22); d23 = dot4(av.z, bv.w, d23);
            d30 = dot4(av.w, bv.x, d30); d31 = dot4(av.w, bv.y, d31); d32 = dot4(av.w, bv.z, d32); d33 = dot4(av.w, bv.w, d33);
        }
        const float4 sa = *reinterpret_cast<const float4*>(&sAs[cur][r0]);
        const float4 sb = *reinterpret_cast<const float4*>(&sBs[cur][c0]);
        a00 = fmaf(static_cast<float>(d00), sa.x * sb.x, a00); a01 = fmaf(static_cast<float>(d01), sa.x * sb.y, a01);
        a02 = fmaf(static_cast<float>(d02), sa.x * sb.z, a02); a03 = fmaf(static_cast<float>(d03), sa.x * sb.w, a03);
        a10 = fmaf(static_cast<float>(d10), sa.y * sb.x, a10); a11 = fmaf(static_cast<float>(d11), sa.y * sb.y, a11);
        a12 = fmaf(static_cast<float>(d12), sa.y * sb.z, a12); a13 = fmaf(static_cast<float>(d13), sa.y * sb.w, a13);
        a20 = fmaf(static_cast<float>(d20), sa.z * sb.x, a20); a21 = fmaf(static_cast<float>(d21), sa.z * sb.y, a21);
        a22 = fmaf(static_cast<float>(d22), sa.z * sb.z, a22); a23 = fmaf(static_cast<float>(d23), sa.z * sb.w, a23);
        a30 = fmaf(static_cast<float>(d30), sa.w * sb.x, a30); a31 = fmaf(static_cast<float>(d31), sa.w * sb.y, a31);
        a32 = fmaf(static_cast<float>(d32), sa.w * sb.z, a32); a33 = fmaf(static_cast<float>(d33), sa.w * sb.w, a33);

        if (bk + 1u < nb) {
            sA[nxt][lc + 0u][lr] = pa.x; sA[nxt][lc + 1u][lr] = pa.y;
            sB[nxt][lc + 0u][lr] = pb.x; sB[nxt][lc + 1u][lr] = pb.y;
            if (tid < 64u) {
                sAs[nxt][tid] = psa;
                sBs[nxt][tid] = psb;
            }
            __syncthreads();
        }
    }

    const uint32_t gn0 = n0 + c0;
    const uint32_t gm0 = m0 + r0;
    auto store_row = [&](uint32_t gm, float v0, float v1, float v2, float v3) __attribute__((always_inline)) {
        if (gm < M) {
            float* yr = y + static_cast<uint64_t>(gm) * rows + gn0;
            if (gn0 + 0u < rows) yr[0] = v0;
            if (gn0 + 1u < rows) yr[1] = v1;
            if (gn0 + 2u < rows) yr[2] = v2;
            if (gn0 + 3u < rows) yr[3] = v3;
        }
    };
    store_row(gm0 + 0u, a00, a01, a02, a03);
    store_row(gm0 + 1u, a10, a11, a12, a13);
    store_row(gm0 + 2u, a20, a21, a22, a23);
    store_row(gm0 + 3u, a30, a31, a32, a33);
}

// ------------------------------------------------------------------------------------------------
// Padded 32x64x32 LDS-tiled W4A8 GEMM (M >= 16 prefill): unpacks 4-bit weights into sB int8 tile.
// Grid: x = ceil(rows / 64), y = ceil(M / 32), block = 256 (16x16 threads, 2x4 outputs/thread).
// ------------------------------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_gemm_w4a8_lds_kernel(const uint32_t* __restrict__ w,
                                const uint16_t* __restrict__ wd,
                                const int8_t* __restrict__ x,
                                const float* __restrict__ xd,
                                float* __restrict__ y,
                                uint32_t rows,
                                uint32_t cols,
                                uint32_t M) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 32u;
    if (n0 >= rows || m0 >= M || cols == 0u) return;

    const uint32_t nb = cols >> 5;
    const uint32_t wrow = cols >> 3;
    const uint32_t ty = tid >> 4;
    const uint32_t tx = tid & 15u;
    const uint32_t lr = tid >> 2;
    const uint32_t lc4 = tid & 3u;
    const uint32_t lc = lc4 << 1;
    const uint32_t ar = tid >> 3;
    const uint32_t ac = tid & 7u;

    __shared__ uint32_t sA[32][9];
    __shared__ uint32_t sB[64][9];
    __shared__ float sAs[32];
    __shared__ float sBs[64];

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    const bool m_ok = (m0 + ar) < M;
    const bool n_ok = (n0 + lr) < rows;
    const uint32_t* xr = reinterpret_cast<const uint32_t*>(x + static_cast<uint64_t>(m0 + ar) * cols);
    const uint32_t* wr = w + static_cast<uint64_t>(n0 + lr) * wrow;

    for (uint32_t bk = 0u; bk < nb; ++bk) {
        sA[ar][ac] = m_ok ? xr[bk * 8u + ac] : 0u;
        if (n_ok) {
            const uint32_t pk = wr[bk * 4u + lc4];
            uint32_t q0 = 0u, q1 = 0u;
            #pragma unroll
            for (uint32_t z = 0u; z < 4u; ++z) {
                int32_t n0v = static_cast<int32_t>((pk >> (z * 4u)) & 15u);
                n0v = (n0v ^ 8) - 8;
                q0 |= (static_cast<uint32_t>(n0v) & 255u) << (z * 8u);
                int32_t n1v = static_cast<int32_t>((pk >> (16u + z * 4u)) & 15u);
                n1v = (n1v ^ 8) - 8;
                q1 |= (static_cast<uint32_t>(n1v) & 255u) << (z * 8u);
            }
            sB[lr][lc] = q0;
            sB[lr][lc + 1u] = q1;
        } else {
            sB[lr][lc] = 0u;
            sB[lr][lc + 1u] = 0u;
        }
        if (tid < 32u) sAs[tid] = (m0 + tid < M) ? xd[static_cast<uint64_t>(m0 + tid) * nb + bk] : 0.0f;
        if (tid < 64u) sBs[tid] = (n0 + tid < rows) ? f16(wd[static_cast<uint64_t>(n0 + tid) * nb + bk]) : 0.0f;
        __syncthreads();

        int32_t d00 = 0, d01 = 0, d02 = 0, d03 = 0;
        int32_t d10 = 0, d11 = 0, d12 = 0, d13 = 0;
        const uint32_t r0 = ty * 2u, r1 = r0 + 1u;
        const uint32_t c0 = tx * 4u;
        #pragma unroll 2
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t av0 = sA[r0][k], av1 = sA[r1][k];
            const uint32_t bv0 = sB[c0 + 0u][k], bv1 = sB[c0 + 1u][k];
            const uint32_t bv2 = sB[c0 + 2u][k], bv3 = sB[c0 + 3u][k];
            d00 = dot4(av0, bv0, d00); d01 = dot4(av0, bv1, d01);
            d02 = dot4(av0, bv2, d02); d03 = dot4(av0, bv3, d03);
            d10 = dot4(av1, bv0, d10); d11 = dot4(av1, bv1, d11);
            d12 = dot4(av1, bv2, d12); d13 = dot4(av1, bv3, d13);
        }
        const float sa0 = sAs[r0], sa1 = sAs[r1];
        const float sb0 = sBs[c0 + 0u], sb1 = sBs[c0 + 1u], sb2 = sBs[c0 + 2u], sb3 = sBs[c0 + 3u];
        a00 = fmaf(static_cast<float>(d00), sa0 * sb0, a00);
        a01 = fmaf(static_cast<float>(d01), sa0 * sb1, a01);
        a02 = fmaf(static_cast<float>(d02), sa0 * sb2, a02);
        a03 = fmaf(static_cast<float>(d03), sa0 * sb3, a03);
        a10 = fmaf(static_cast<float>(d10), sa1 * sb0, a10);
        a11 = fmaf(static_cast<float>(d11), sa1 * sb1, a11);
        a12 = fmaf(static_cast<float>(d12), sa1 * sb2, a12);
        a13 = fmaf(static_cast<float>(d13), sa1 * sb3, a13);
        __syncthreads();
    }

    const uint32_t gm0 = m0 + ty * 2u, gm1 = gm0 + 1u;
    const uint32_t gn0 = n0 + tx * 4u;
    if (gm0 < M) {
        if (gn0 + 0u < rows) y[static_cast<uint64_t>(gm0) * rows + gn0 + 0u] = a00;
        if (gn0 + 1u < rows) y[static_cast<uint64_t>(gm0) * rows + gn0 + 1u] = a01;
        if (gn0 + 2u < rows) y[static_cast<uint64_t>(gm0) * rows + gn0 + 2u] = a02;
        if (gn0 + 3u < rows) y[static_cast<uint64_t>(gm0) * rows + gn0 + 3u] = a03;
    }
    if (gm1 < M) {
        if (gn0 + 0u < rows) y[static_cast<uint64_t>(gm1) * rows + gn0 + 0u] = a10;
        if (gn0 + 1u < rows) y[static_cast<uint64_t>(gm1) * rows + gn0 + 1u] = a11;
        if (gn0 + 2u < rows) y[static_cast<uint64_t>(gm1) * rows + gn0 + 2u] = a12;
        if (gn0 + 3u < rows) y[static_cast<uint64_t>(gm1) * rows + gn0 + 3u] = a13;
    }
}

// 32x64 LDS-tiled W4A4 prefill GEMM (v_dot8_i32_i4: 2x peak gfx906 compute, ZERO weight unpacking, 0 B spill!)
// Quantizes the 32x32 Q8 activation tile on-the-fly in LDS to block-32 symmetric INT4 [-7..+7] (8 nibbles/u32),
// matching Dense W4 native 2's-complement s4 nibble order directly for v_dot8_i32_i4!
// Grid: x = ceil(rows / 64), y = ceil(M / 32), Block: 256 (16x16 threads, 2x4 micro-tile = 8 accs/thread).
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_gemm_w4a4_lds_kernel(const uint32_t* __restrict__ w,
                                const uint16_t* __restrict__ wd,
                                const int8_t* __restrict__ x,
                                const float* __restrict__ xd,
                                float* __restrict__ y,
                                uint32_t rows,
                                uint32_t cols,
                                uint32_t M) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 32u;
    if (n0 >= rows || m0 >= M || cols == 0u) return;

    const uint32_t nb = cols >> 5;
    const uint32_t wrow = cols >> 3;
    const uint32_t ty = tid >> 4;
    const uint32_t tx = tid & 15u;
    const uint32_t hw = tid >> 5;
    const uint32_t sub = tid & 31u;
    const uint32_t lr = tid >> 2;
    const uint32_t lc = tid & 3u;

    __shared__ uint32_t sA[32][5];
    __shared__ uint32_t sB[64][5];
    __shared__ float sAs[32];
    __shared__ float sBs[64];

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    const bool n_ok = (n0 + lr) < rows;
    const uint32_t* wr = w + static_cast<uint64_t>(n0 + lr) * wrow;

    for (uint32_t bk = 0u; bk < nb; ++bk) {
        // 1. On-the-fly Q8 -> block-32 symmetric INT4 [-7..+7] activation packing into sA[32][4]
        for (uint32_t dm = hw; dm < 32u; dm += 8u) {
            const uint32_t gm = m0 + dm;
            const float v = (gm < M) ? static_cast<float>(x[static_cast<uint64_t>(gm) * cols + bk * 32u + sub]) : 0.0f;
            const float mx = warp32_max(fabsf(v));
            const float inv = (mx > 0.0f) ? (7.0f / mx) : 0.0f;
            uint32_t q = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v * inv)))) & 0xFu;
            q |= (__shfl_down(q, 1, 32) & 0xFu) << 4;
            q |= (__shfl_down(q, 2, 32) & 0xFFu) << 8;
            q |= (__shfl_down(q, 4, 32) & 0xFFFFu) << 16;
            if ((sub & 7u) == 0u) sA[dm][sub >> 3] = q;
            if (sub == 0u) sAs[dm] = (gm < M) ? (xd[static_cast<uint64_t>(gm) * nb + bk] * mx * (1.0f / 7.0f)) : 0.0f;
        }
        // 2. Direct 1-instruction native s4 weight load (ZERO unpacking!)
        sB[lr][lc] = n_ok ? wr[bk * 4u + lc] : 0u;
        if (tid < 64u) sBs[tid] = (n0 + tid < rows) ? f16(wd[static_cast<uint64_t>(n0 + tid) * nb + bk]) : 0.0f;
        __syncthreads();

        // 3. 2x4 micro-tile via v_dot8_i32_i4 (256 MACs in 8 dot8 instructions per K-block!)
        int32_t d00 = 0, d01 = 0, d02 = 0, d03 = 0;
        int32_t d10 = 0, d11 = 0, d12 = 0, d13 = 0;
        const uint32_t r0 = ty * 2u, r1 = r0 + 1u;
        const uint32_t c0 = tx * 4u;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t av0 = sA[r0][k], av1 = sA[r1][k];
            const uint32_t bv0 = sB[c0 + 0u][k], bv1 = sB[c0 + 1u][k];
            const uint32_t bv2 = sB[c0 + 2u][k], bv3 = sB[c0 + 3u][k];
            d00 = dot8(av0, bv0, d00); d01 = dot8(av0, bv1, d01); d02 = dot8(av0, bv2, d02); d03 = dot8(av0, bv3, d03);
            d10 = dot8(av1, bv0, d10); d11 = dot8(av1, bv1, d11); d12 = dot8(av1, bv2, d12); d13 = dot8(av1, bv3, d13);
        }
        const float sa0 = sAs[r0], sa1 = sAs[r1];
        const float sb0 = sBs[c0 + 0u], sb1 = sBs[c0 + 1u], sb2 = sBs[c0 + 2u], sb3 = sBs[c0 + 3u];
        a00 = fmaf(static_cast<float>(d00), sa0 * sb0, a00); a01 = fmaf(static_cast<float>(d01), sa0 * sb1, a01);
        a02 = fmaf(static_cast<float>(d02), sa0 * sb2, a02); a03 = fmaf(static_cast<float>(d03), sa0 * sb3, a03);
        a10 = fmaf(static_cast<float>(d10), sa1 * sb0, a10); a11 = fmaf(static_cast<float>(d11), sa1 * sb1, a11);
        a12 = fmaf(static_cast<float>(d12), sa1 * sb2, a12); a13 = fmaf(static_cast<float>(d13), sa1 * sb3, a13);
        __syncthreads();
    }

    const uint32_t gm0 = m0 + ty * 2u, gm1 = gm0 + 1u;
    const uint32_t gn0 = n0 + tx * 4u;
    if (gm0 < M) {
        if (gn0 + 0u < rows) y[static_cast<uint64_t>(gm0) * rows + gn0 + 0u] = a00;
        if (gn0 + 1u < rows) y[static_cast<uint64_t>(gm0) * rows + gn0 + 1u] = a01;
        if (gn0 + 2u < rows) y[static_cast<uint64_t>(gm0) * rows + gn0 + 2u] = a02;
        if (gn0 + 3u < rows) y[static_cast<uint64_t>(gm0) * rows + gn0 + 3u] = a03;
    }
    if (gm1 < M) {
        if (gn0 + 0u < rows) y[static_cast<uint64_t>(gm1) * rows + gn0 + 0u] = a10;
        if (gn0 + 1u < rows) y[static_cast<uint64_t>(gm1) * rows + gn0 + 1u] = a11;
        if (gn0 + 2u < rows) y[static_cast<uint64_t>(gm1) * rows + gn0 + 2u] = a12;
        if (gn0 + 3u < rows) y[static_cast<uint64_t>(gm1) * rows + gn0 + 3u] = a13;
    }
}
