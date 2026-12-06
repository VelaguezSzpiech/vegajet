// SPDX-License-Identifier: AGPL-3.0-only
// Model-agnostic batched GEMM & quantizer for the Universal VM (gfx906):
//   - vj_vm_gemm_q8_kernel  : M-token VJ_Q8_DP4A (v_dot4_i32_i8), 4x weight reuse per WG + L2 reuse across M tiles
//   - vj_vm_gemm_q4_kernel  : M-token VJ_Q4_DOT8 (v_dot8_i32_i4), 4x weight reuse per WG + L2 reuse across M tiles
//   - vj_vm_quant_batch_kernel : M-token FP32 -> Q8 / Sub4Activation quantizer
// Hard gfx906 gates: 0 B private spill, VGPR <= 64, .text < 24,576 B, lds_dword == 0.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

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
