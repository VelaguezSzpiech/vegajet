// SPDX-License-Identifier: AGPL-3.0-only
// Model-agnostic batched M-token VM op kernels for gfx906 (prefill_batch & step_batch):
//   - vj_vm_batch_ar_res_rms_q8_kernel : M-token residual add + RMSNorm + Q8/Sub4 quant
//   - vj_vm_batch_qk_rope_kernel       : M-token per-head QK RMSNorm + split-half RoPE at pos0 + m
//   - vj_vm_batch_kv_store_kernel      : M-token FP32 -> FP16 paged KV cache store at pos0 + m
//   - vj_vm_batch_router_topk_kernel   : M-token MoE router top-k (softmax / sigmoid + bias + norm)
//   - vj_vm_batch_moe_q8_kernel        : M-token routed expert VJ_Q8_DP4A GEMM
//   - vj_vm_batch_moe_q4_kernel        : M-token routed expert VJ_Q4_DOT8 / VJ_Q4_A8 GEMM
//   - vj_vm_batch_act_mul_q8_kernel    : M-token SiLU / GeGLU / SwigluClamp + Q8/Sub4 quant
//   - vj_vm_batch_moe_combine_kernel   : M-token weighted expert combine (+ optional shared)
//   - vj_vm_batch_hc_ops_kernel        : M-token HcActScale / HcReduce / HcPost / GatedNorm / GdnConv / ResidualAddF32
//   - vj_vm_batch_ar_kernel            : M-token push-only P2P BAR0 AllReduce (FP16 wire)
// Hard gfx906 gates: 0 B private spill, VGPR <= 64, .text < 24,576 B, lds_dword == 0.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "ops/kernels/vj_vm_ar.hpp"
#include "ops/kernels/vj_vm_desc.hpp"
#include "ops/kernels/vj_vm_math.hpp"
#include "ops/kernels/vj_vm_router.hpp"

namespace {

namespace vmm = vegajet::vmmath;
constexpr uint32_t kThreads = 256u;

template <int P>
__device__ __forceinline__ float swz32(float x) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), P));
}
__device__ __forceinline__ float warp32_sum(float x) {
    x += swz32<0x401F>(x);
    x += swz32<0x201F>(x);
    x += swz32<0x101F>(x);
    x += swz32<0x081F>(x);
    return x + swz32<0x041F>(x);
}
__device__ __forceinline__ float warp32_max(float x) {
    x = fmaxf(x, swz32<0x401F>(x));
    x = fmaxf(x, swz32<0x201F>(x));
    x = fmaxf(x, swz32<0x101F>(x));
    x = fmaxf(x, swz32<0x081F>(x));
    return fmaxf(x, swz32<0x041F>(x));
}
__device__ __forceinline__ float wave64_sum(float x) {
    x = warp32_sum(x);
    return x + __shfl_xor(x, 32, 64);
}
__device__ __forceinline__ int32_t dot4(uint32_t a, uint32_t b, int32_t c = 0) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
__device__ __forceinline__ int32_t dot8(uint32_t a, uint32_t b, int32_t c = 0) {
    return __builtin_amdgcn_sdot8(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
__device__ __forceinline__ float f16(uint16_t x) { return __half2float(__ushort_as_half(x)); }

__device__ __forceinline__ void quant_block_b(bool s4, uint32_t b, uint32_t c, uint32_t cols, float v, int8_t* q,
                                              float* sc, uint32_t sub, float scale_mul = 1.0f) {
    const float mx = warp32_max(fabsf(v));
    if (!s4) {
        const float d = mx * (1.0f / 127.0f) * scale_mul, id = mx > 0.0f ? 127.0f / mx : 0.0f;
        if (c < cols) q[c] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * id))));
        if (sub == 0u) sc[b] = d;
        return;
    }
    const float d = mx * (1.0f / 7.0f) * scale_mul, id = mx > 0.0f ? 7.0f / mx : 0.0f;
    const int32_t code = (c < cols) ? max(-8, min(7, __float2int_rn(v * id))) : 0;
    const uint32_t odd = __shfl_down(static_cast<uint32_t>(code) & 0xFu, 1u, 32u);
    const float sum = warp32_sum(static_cast<float>(code));
    if ((sub & 1u) == 0u && c < cols)
        q[static_cast<uint64_t>(b) * 16u + (sub >> 1)] =
            static_cast<int8_t>((static_cast<uint32_t>(code) & 0xFu) | (odd << 4));
    if (sub == 0u) {
        sc[2u * b] = d;
        sc[2u * b + 1u] = d * sum;
    }
}

}  // namespace

// 1. Batched M-token ArResRmsQ8: res[m] += x[m]; rms(res[m]) * g -> Q8/Sub4. Grid: x = M, block = 256.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_batch_ar_res_rms_q8_kernel(const float* __restrict__ x_all,
                                      float* __restrict__ res_all,
                                      const float* __restrict__ g,
                                      int8_t* __restrict__ q_all,
                                      float* __restrict__ sc_all,
                                      uint32_t M,
                                      uint32_t cols,
                                      uint32_t sub4,
                                      float eps) {
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m >= M || cols == 0u) return;
    const float* x = x_all + static_cast<uint64_t>(m) * cols;
    float* res = res_all + static_cast<uint64_t>(m) * cols;
    float ss = 0.0f;
    for (uint32_t i = tid; i < cols; i += kThreads) {
        const float v = x[i] + res[i];
        res[i] = v;
        ss = fmaf(v, v, ss);
    }
    __shared__ float sp[4];
    ss = wave64_sum(ss);
    if ((tid & 63u) == 0u) sp[tid >> 6] = ss;
    __syncthreads();
    const float inv = rsqrtf((sp[0] + sp[1] + sp[2] + sp[3]) / static_cast<float>(cols) + eps);
    const uint32_t nb = (cols + 31u) >> 5;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    int8_t* q = q_all + static_cast<uint64_t>(m) * (sub4 ? nb * 16u : cols);
    float* sc = sc_all + static_cast<uint64_t>(m) * nb * (sub4 ? 2u : 1u);
    for (uint32_t b = hw; b < nb; b += 8u) {
        const uint32_t c = b * 32u + sub;
        const float v = (c < cols) ? (g ? (res[c] * inv * g[c]) : res[c]) : 0.0f;
        quant_block_b(sub4 != 0u, b, c, cols, v, q, sc, sub, g ? 1.0f : inv);
    }
}

// 2. Batched M-token QkNormRopeKv at pos0 + m (in-place on v_all [M][tok_stride]).
// Grid: x = ceil(heads / 4), y = M, block = 256.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_batch_qk_rope_kernel(float* __restrict__ v_all,
                                const float* __restrict__ g,
                                const float* __restrict__ invf,
                                uint32_t M,
                                uint32_t pos0,
                                uint32_t heads,
                                uint32_t hd,
                                uint32_t rot,
                                uint32_t tok_stride,
                                uint32_t skip_rms,
                                float eps) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6, lane = tid & 63u;
    const uint32_t h = blockIdx.x * 4u + wave;
    const uint32_t m = blockIdx.y;
    const bool active = (h < heads && m < M);
    const uint32_t rdim = rot ? rot : hd;
    const uint32_t half = rdim >> 1;
    __shared__ float s_qk[1024];  // 4 waves x 256 floats (4 KiB): B1 LDS staging eliminates partial-RoPE global RAW
    float* sb = s_qk + wave * 256u;
    float* vh = active ? (v_all + static_cast<uint64_t>(m) * tok_stride + static_cast<uint64_t>(h) * hd) : nullptr;
    if (active && hd <= 256u) {
        float ss = 0.0f;
        for (uint32_t i = lane; i < hd; i += 64u) {
            const float x = vh[i];
            sb[i] = x;
            ss = fmaf(x, x, ss);
        }
        const float inv = skip_rms ? 1.0f : rsqrtf(wave64_sum(ss) / static_cast<float>(hd) + eps);
        if (!skip_rms) {
            for (uint32_t i = lane; i < hd; i += 64u) sb[i] = sb[i] * inv * g[i];
        }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __syncthreads();
    if (active && hd <= 256u) {
        const float theta = static_cast<float>(pos0 + m);
        for (uint32_t p = lane; p < half; p += 64u) {
            const float a = sb[p], b = sb[p + half];
            float s, c;
            if (invf) {
                sincosf(theta * invf[p], &s, &c);
            } else {
                const float ang = theta * __powf(10000.0f, -2.0f * static_cast<float>(p) / static_cast<float>(rdim));
                __sincosf(ang, &s, &c);
            }
            vh[p] = a * c - b * s;
            vh[p + half] = a * s + b * c;
        }
        if (!skip_rms) {
            for (uint32_t p = rdim + lane; p < hd; p += 64u) vh[p] = sb[p];
        }
    }
}

// 3. Batched M-token FP32 -> FP16 PagedKvStore at pos0 + m. Grid: x = ceil(width / 256), y = M, block = 256.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_batch_kv_store_kernel(const float* __restrict__ k_all,
                                 const float* __restrict__ v_all,
                                 uint16_t* __restrict__ k_cache,
                                 uint16_t* __restrict__ v_cache,
                                 const uint32_t* __restrict__ page_table,
                                 uint32_t M,
                                 uint32_t pos0,
                                 uint32_t page_tokens,
                                 uint32_t kv_heads,
                                 uint32_t head_dim) {
    const uint32_t m = blockIdx.y;
    const uint32_t width = kv_heads * head_dim;
    const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
    if (m >= M || i >= width) return;
    const uint32_t pos = pos0 + m;
    const uint32_t pg = page_table[pos / page_tokens];
    const uint32_t off = pos % page_tokens;
    const uint64_t dst = (static_cast<uint64_t>(pg) * page_tokens + off) * width + i;
    const uint64_t src = static_cast<uint64_t>(m) * width + i;
    k_cache[dst] = __half_as_ushort(__float2half_rn(k_all[src]));
    v_cache[dst] = __half_as_ushort(__float2half_rn(v_all[src]));
}

// 4. Batched M-token MoeRouterTopK (1 WG per token m). Grid: x = M, block = 256.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_batch_router_topk_kernel(const float* __restrict__ logits_all,
                                    const float* __restrict__ bias,
                                    uint32_t* __restrict__ ids_all,
                                    float* __restrict__ wt_all,
                                    uint32_t M,
                                    uint32_t experts,
                                    uint32_t k,
                                    uint32_t flags,
                                    float scale) {
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m >= M || experts == 0u || k == 0u) return;
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    const bool sig = (flags & vegajet::vm::SigmoidRouter) != 0u;
    const bool norm = (flags & vegajet::vm::RouterNorm) != 0u;
    const float* lg = logits_all + static_cast<uint64_t>(m) * experts;
    uint32_t* out_ids = ids_all + static_cast<uint64_t>(m) * k;
    float* out_w = wt_all + static_cast<uint64_t>(m) * k;
    if (experts == 1u && k == 1u) {
        if (tid == 0u) {
            out_ids[0] = 0u;
            float w0 = sig ? (1.0f / (1.0f + __expf(-lg[0]))) : 1.0f;
            if (sig && scale != 0.0f && scale != 1.0f) w0 *= scale;
            out_w[0] = w0;
        }
        return;
    }

    __shared__ float s_prob[512];
    __shared__ float s_sel[512];
    __shared__ float s_val[4];
    __shared__ uint32_t s_idx[4];

    for (uint32_t e = tid; e < experts && e < 512u; e += kThreads) {
        const float z = lg[e];
        if (sig) {
            const float p = 1.0f / (1.0f + __expf(-z));
            s_prob[e] = p;
            s_sel[e] = p + (bias ? bias[e] : 0.0f);
        } else {
            s_prob[e] = z;
            s_sel[e] = z;
        }
    }
    __syncthreads();
    float mx = -INFINITY;
    for (uint32_t j = 0u; j < k; ++j) {
        float bv = -INFINITY;
        uint32_t bi = 0xffffffffu;
        for (uint32_t e = tid; e < experts && e < 512u; e += kThreads) {
            const float v = s_sel[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
        #pragma unroll
        for (uint32_t off = 32u; off > 0u; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 64);
            const uint32_t oi = __shfl_xor(bi, off, 64);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { s_val[wave] = bv; s_idx[wave] = bi; }
        __syncthreads();
        if (tid == 0u) {
            float gv = s_val[0];
            uint32_t gi = s_idx[0];
            for (uint32_t w = 1u; w < 4u; ++w)
                if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) { gv = s_val[w]; gi = s_idx[w]; }
            if (j == 0u) mx = gv;
            out_ids[j] = gi;
            if (gi < 512u) s_sel[gi] = -INFINITY;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (sig) {
            float sum = 0.0f;
            for (uint32_t j = 0u; j < k; ++j) { const float p = s_prob[out_ids[j]]; out_w[j] = p; sum += p; }
            if (norm) {
                const float d = sum < vegajet::vmmath::kRouterNormClamp ? vegajet::vmmath::kRouterNormClamp : sum;
                for (uint32_t j = 0u; j < k; ++j) out_w[j] /= d;
            }
            if (scale != 0.0f && scale != 1.0f)
                for (uint32_t j = 0u; j < k; ++j) out_w[j] *= scale;
        } else {
            float denom = 0.0f;
            for (uint32_t j = 0u; j < k; ++j) { const float ev = __expf(s_prob[out_ids[j]] - mx); out_w[j] = ev; denom += ev; }
            for (uint32_t j = 0u; j < k; ++j) out_w[j] /= denom;
        }
    }
}

// 5. Batched M-token routed expert VJ_Q8_DP4A GEMM with inline EVICT expert deduplication.
// When n_experts > 0 (M >= 2): grid.y = n_experts; each WG scans ids_all[0..M*k) once in LDS,
// skips 0-hit experts, uses nontemporal streaming for 1-hit experts, and 4x-reuses weights for >=2-hit experts!
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_batch_moe_q8_kernel(const int8_t* __restrict__ w_base,
                               const uint16_t* __restrict__ wd_base,
                               const int8_t* __restrict__ x_all,
                               const float* __restrict__ xd_all,
                               const uint32_t* __restrict__ ids_all,
                               float* __restrict__ y_all,
                               uint32_t M,
                               uint32_t k,
                               uint32_t rows,
                               uint32_t cols,
                               uint32_t split_act,
                               uint64_t w_stride_i8,
                               uint64_t s_stride_u16,
                               uint32_t n_experts) {
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t r = blockIdx.x * 8u + hw;
    if (cols == 0u) return;
    const uint32_t nb = (cols + 31u) >> 5;
    const uint32_t n16 = cols >> 4;
    if (n_experts == 0u || M <= 1u) {
        const uint32_t mk = blockIdx.y;
        if (r >= rows || mk >= M * k) return;
        const uint32_t m = mk / k;
        const uint32_t eid = ids_all[mk];
        const int8_t* wr = w_base + static_cast<uint64_t>(eid) * w_stride_i8 + static_cast<uint64_t>(r) * cols;
        const uint16_t* wdr = wd_base + static_cast<uint64_t>(eid) * s_stride_u16 + static_cast<uint64_t>(r) * nb;
        const uint64_t xrow = split_act ? static_cast<uint64_t>(mk) : static_cast<uint64_t>(m);
        const int8_t* xm = x_all + xrow * cols;
        const float* xdm = xd_all + xrow * nb;
        float a = 0.0f;
        for (uint32_t t = sub; t < n16; t += 32u) {
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + (t << 4));
            const uint4 xv = *reinterpret_cast<const uint4*>(xm + (t << 4));
            const uint32_t b = t >> 1;
            int32_t d = dot4(wv.x, xv.x);
            d = dot4(wv.y, xv.y, d);
            d = dot4(wv.z, xv.z, d);
            d = dot4(wv.w, xv.w, d);
            a = fmaf(static_cast<float>(d), f16(wdr[b]) * xdm[b], a);
        }
        a = warp32_sum(a);
        if (sub == 0u) y_all[static_cast<uint64_t>(mk) * rows + r] = a;
        return;
    }
    const uint32_t eid = blockIdx.y;
    if (eid >= n_experts) return;
    __shared__ uint32_t s_mk[512];
    __shared__ uint32_t s_cnt;
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();
    const uint32_t tot_mk = M * k;
    for (uint32_t idx = tid; idx < tot_mk; idx += kThreads) {
        if (ids_all[idx] == eid) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < 512u) s_mk[pos] = idx;
        }
    }
    __syncthreads();
    const uint32_t cnt = (s_cnt < 512u) ? s_cnt : 512u;
    if (cnt == 0u || r >= rows) return;
    const bool stream = (cnt <= 1u);
    const int8_t* wr = w_base + static_cast<uint64_t>(eid) * w_stride_i8 + static_cast<uint64_t>(r) * cols;
    const uint16_t* wdr = wd_base + static_cast<uint64_t>(eid) * s_stride_u16 + static_cast<uint64_t>(r) * nb;
    using v4 = uint32_t __attribute__((ext_vector_type(4)));
    for (uint32_t c0 = 0u; c0 < cnt; c0 += 4u) {
        const uint32_t nc = (cnt - c0 < 4u) ? (cnt - c0) : 4u;
        const uint32_t mk0 = s_mk[c0];
        const uint32_t mk1 = (nc > 1u) ? s_mk[c0 + 1u] : mk0;
        const uint32_t mk2 = (nc > 2u) ? s_mk[c0 + 2u] : mk0;
        const uint32_t mk3 = (nc > 3u) ? s_mk[c0 + 3u] : mk0;
        const uint64_t xr0 = split_act ? static_cast<uint64_t>(mk0) : static_cast<uint64_t>(mk0 / k);
        const uint64_t xr1 = split_act ? static_cast<uint64_t>(mk1) : static_cast<uint64_t>(mk1 / k);
        const uint64_t xr2 = split_act ? static_cast<uint64_t>(mk2) : static_cast<uint64_t>(mk2 / k);
        const uint64_t xr3 = split_act ? static_cast<uint64_t>(mk3) : static_cast<uint64_t>(mk3 / k);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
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
            const uint4 x0 = *reinterpret_cast<const uint4*>(x_all + xr0 * cols + (t << 4));
            int32_t d0 = dot4(wv.x, x0.x); d0 = dot4(wv.y, x0.y, d0); d0 = dot4(wv.z, x0.z, d0); d0 = dot4(wv.w, x0.w, d0);
            a0 = fmaf(static_cast<float>(d0), ws * xd_all[xr0 * nb + b], a0);
            if (nc > 1u) {
                const uint4 x1 = *reinterpret_cast<const uint4*>(x_all + xr1 * cols + (t << 4));
                int32_t d1 = dot4(wv.x, x1.x); d1 = dot4(wv.y, x1.y, d1); d1 = dot4(wv.z, x1.z, d1); d1 = dot4(wv.w, x1.w, d1);
                a1 = fmaf(static_cast<float>(d1), ws * xd_all[xr1 * nb + b], a1);
            }
            if (nc > 2u) {
                const uint4 x2 = *reinterpret_cast<const uint4*>(x_all + xr2 * cols + (t << 4));
                int32_t d2 = dot4(wv.x, x2.x); d2 = dot4(wv.y, x2.y, d2); d2 = dot4(wv.z, x2.z, d2); d2 = dot4(wv.w, x2.w, d2);
                a2 = fmaf(static_cast<float>(d2), ws * xd_all[xr2 * nb + b], a2);
            }
            if (nc > 3u) {
                const uint4 x3 = *reinterpret_cast<const uint4*>(x_all + xr3 * cols + (t << 4));
                int32_t d3 = dot4(wv.x, x3.x); d3 = dot4(wv.y, x3.y, d3); d3 = dot4(wv.z, x3.z, d3); d3 = dot4(wv.w, x3.w, d3);
                a3 = fmaf(static_cast<float>(d3), ws * xd_all[xr3 * nb + b], a3);
            }
        }
        a0 = warp32_sum(a0);
        if (sub == 0u) y_all[static_cast<uint64_t>(mk0) * rows + r] = a0;
        if (nc > 1u) { a1 = warp32_sum(a1); if (sub == 0u) y_all[static_cast<uint64_t>(mk1) * rows + r] = a1; }
        if (nc > 2u) { a2 = warp32_sum(a2); if (sub == 0u) y_all[static_cast<uint64_t>(mk2) * rows + r] = a2; }
        if (nc > 3u) { a3 = warp32_sum(a3); if (sub == 0u) y_all[static_cast<uint64_t>(mk3) * rows + r] = a3; }
    }
}

// 6. Batched M-token routed expert VJ_Q4_DOT8 / VJ_Q4_A8 GEMM with inline EVICT expert deduplication.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_batch_moe_q4_kernel(const uint32_t* __restrict__ w_base,
                               const uint16_t* __restrict__ wd_base,
                               const uint8_t* __restrict__ x_all,
                               const float* __restrict__ xd_all,
                               const uint32_t* __restrict__ ids_all,
                               float* __restrict__ y_all,
                               uint32_t M,
                               uint32_t k,
                               uint32_t rows,
                               uint32_t cols,
                               uint32_t split_act,
                               uint32_t act4,
                               uint32_t xd_mul,
                               uint64_t w_stride_u32,
                               uint64_t s_stride_u16,
                               uint32_t n_experts) {
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t r = blockIdx.x * 8u + hw;
    if (cols == 0u) return;
    const uint32_t nb = (cols + 31u) >> 5;
    const uint32_t wrow = (cols + 7u) >> 3;
    const uint64_t xrow_bytes = act4 ? static_cast<uint64_t>(nb) * 16u : static_cast<uint64_t>(cols);
    const uint64_t xdrow_elems = static_cast<uint64_t>(nb) * xd_mul;
    if (n_experts == 0u || M <= 1u || !act4) {
        const uint32_t mk = blockIdx.y;
        if (r >= rows || mk >= M * k) return;
        const uint32_t m = mk / k;
        const uint32_t eid = ids_all[mk];
        const uint32_t* wr = w_base + static_cast<uint64_t>(eid) * w_stride_u32 + static_cast<uint64_t>(r) * wrow;
        const uint16_t* wdr = wd_base + static_cast<uint64_t>(eid) * s_stride_u16 + static_cast<uint64_t>(r) * nb;
        const uint64_t xrow = split_act ? static_cast<uint64_t>(mk) : static_cast<uint64_t>(m);
        const uint8_t* xm = x_all + xrow * xrow_bytes;
        const float* xdm = xd_all + xrow * xdrow_elems;
        float a = 0.0f;
        for (uint32_t b = sub; b < nb; b += 32u) {
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + b * 4u);
            const float ws = f16(wdr[b]);
            if (act4) {
                const uint4 xv = *reinterpret_cast<const uint4*>(xm + b * 16u);
                int32_t d = dot8(wv.x, xv.x);
                d = dot8(wv.y, xv.y, d);
                d = dot8(wv.z, xv.z, d);
                d = dot8(wv.w, xv.w, d);
                a = fmaf(static_cast<float>(d), ws * xdm[b * xd_mul], a);
            } else {
                const uint32_t wx[4] = {wv.x, wv.y, wv.z, wv.w};
                const uint32_t* xb = reinterpret_cast<const uint32_t*>(xm + b * 32u);
                int32_t d = 0;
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
                    d = dot4(q, xb[ji], d);
                }
                a = fmaf(static_cast<float>(d), ws * xdm[b], a);
            }
        }
        a = warp32_sum(a);
        if (sub == 0u) y_all[static_cast<uint64_t>(mk) * rows + r] = a;
        return;
    }
    const uint32_t eid = blockIdx.y;
    if (eid >= n_experts) return;
    __shared__ uint32_t s_mk[512];
    __shared__ uint32_t s_cnt;
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();
    const uint32_t tot_mk = M * k;
    for (uint32_t idx = tid; idx < tot_mk; idx += kThreads) {
        if (ids_all[idx] == eid) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < 512u) s_mk[pos] = idx;
        }
    }
    __syncthreads();
    const uint32_t cnt = (s_cnt < 512u) ? s_cnt : 512u;
    if (cnt == 0u || r >= rows) return;
    const bool stream = (cnt <= 1u);
    const uint32_t* wr = w_base + static_cast<uint64_t>(eid) * w_stride_u32 + static_cast<uint64_t>(r) * wrow;
    const uint16_t* wdr = wd_base + static_cast<uint64_t>(eid) * s_stride_u16 + static_cast<uint64_t>(r) * nb;
    using v4 = uint32_t __attribute__((ext_vector_type(4)));
    for (uint32_t c0 = 0u; c0 < cnt; c0 += 4u) {
        const uint32_t nc = (cnt - c0 < 4u) ? (cnt - c0) : 4u;
        const uint32_t mk0 = s_mk[c0];
        const uint32_t mk1 = (nc > 1u) ? s_mk[c0 + 1u] : mk0;
        const uint32_t mk2 = (nc > 2u) ? s_mk[c0 + 2u] : mk0;
        const uint32_t mk3 = (nc > 3u) ? s_mk[c0 + 3u] : mk0;
        const uint64_t xr0 = split_act ? static_cast<uint64_t>(mk0) : static_cast<uint64_t>(mk0 / k);
        const uint64_t xr1 = split_act ? static_cast<uint64_t>(mk1) : static_cast<uint64_t>(mk1 / k);
        const uint64_t xr2 = split_act ? static_cast<uint64_t>(mk2) : static_cast<uint64_t>(mk2 / k);
        const uint64_t xr3 = split_act ? static_cast<uint64_t>(mk3) : static_cast<uint64_t>(mk3 / k);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t b = sub; b < nb; b += 32u) {
            uint4 wv;
            if (stream) {
                const v4 v = __builtin_nontemporal_load(reinterpret_cast<const v4*>(wr + b * 4u));
                wv = make_uint4(v[0], v[1], v[2], v[3]);
            } else {
                wv = *reinterpret_cast<const uint4*>(wr + b * 4u);
            }
            const float ws = f16(wdr[b]);
            const uint4 x0 = *reinterpret_cast<const uint4*>(x_all + xr0 * xrow_bytes + b * 16u);
            int32_t d0 = dot8(wv.x, x0.x); d0 = dot8(wv.y, x0.y, d0); d0 = dot8(wv.z, x0.z, d0); d0 = dot8(wv.w, x0.w, d0);
            a0 = fmaf(static_cast<float>(d0), ws * xd_all[xr0 * xdrow_elems + b * xd_mul], a0);
            if (nc > 1u) {
                const uint4 x1 = *reinterpret_cast<const uint4*>(x_all + xr1 * xrow_bytes + b * 16u);
                int32_t d1 = dot8(wv.x, x1.x); d1 = dot8(wv.y, x1.y, d1); d1 = dot8(wv.z, x1.z, d1); d1 = dot8(wv.w, x1.w, d1);
                a1 = fmaf(static_cast<float>(d1), ws * xd_all[xr1 * xdrow_elems + b * xd_mul], a1);
            }
            if (nc > 2u) {
                const uint4 x2 = *reinterpret_cast<const uint4*>(x_all + xr2 * xrow_bytes + b * 16u);
                int32_t d2 = dot8(wv.x, x2.x); d2 = dot8(wv.y, x2.y, d2); d2 = dot8(wv.z, x2.z, d2); d2 = dot8(wv.w, x2.w, d2);
                a2 = fmaf(static_cast<float>(d2), ws * xd_all[xr2 * xdrow_elems + b * xd_mul], a2);
            }
            if (nc > 3u) {
                const uint4 x3 = *reinterpret_cast<const uint4*>(x_all + xr3 * xrow_bytes + b * 16u);
                int32_t d3 = dot8(wv.x, x3.x); d3 = dot8(wv.y, x3.y, d3); d3 = dot8(wv.z, x3.z, d3); d3 = dot8(wv.w, x3.w, d3);
                a3 = fmaf(static_cast<float>(d3), ws * xd_all[xr3 * xdrow_elems + b * xd_mul], a3);
            }
        }
        a0 = warp32_sum(a0);
        if (sub == 0u) y_all[static_cast<uint64_t>(mk0) * rows + r] = a0;
        if (nc > 1u) { a1 = warp32_sum(a1); if (sub == 0u) y_all[static_cast<uint64_t>(mk1) * rows + r] = a1; }
        if (nc > 2u) { a2 = warp32_sum(a2); if (sub == 0u) y_all[static_cast<uint64_t>(mk2) * rows + r] = a2; }
        if (nc > 3u) { a3 = warp32_sum(a3); if (sub == 0u) y_all[static_cast<uint64_t>(mk3) * rows + r] = a3; }
    }
}

// 7. Batched M-token ActMulQ8 (SiLU / GeGLU / SwigluClamp -> Q8 or Sub4Activation).
// Grid: x = ceil(M * nb / 8), block = 256.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_batch_act_mul_q8_kernel(const float* __restrict__ gate_all,
                                   const float* __restrict__ up_all,
                                   int8_t* __restrict__ q_all,
                                   float* __restrict__ sc_all,
                                   uint32_t M,
                                   uint32_t cols,
                                   uint32_t flags,
                                   float eps) {
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 31u;
    const uint32_t nb = (cols + 31u) >> 5;
    const uint64_t b_idx = static_cast<uint64_t>(blockIdx.x) * 8u + (tid >> 5);
    if (b_idx >= static_cast<uint64_t>(M) * nb) return;
    const uint32_t m = static_cast<uint32_t>(b_idx / nb);
    const uint32_t blk = static_cast<uint32_t>(b_idx % nb);
    const uint32_t c = blk * 32u + sub;
    float v = 0.0f;
    if (c < cols) {
        const uint64_t idx = static_cast<uint64_t>(m) * cols + c;
        float g = gate_all[idx], u = up_all[idx];
        if (flags & vegajet::vm::SwigluClamp) {
            g = fminf(g, eps);
            u = fmaxf(-eps, fminf(u, eps));
        }
        const float act = (flags & vegajet::vm::GeGluActivation)
                              ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                              : (g / (1.0f + __expf(-g)));
        v = act * u;
    }
    const bool s4 = (flags & vegajet::vm::Sub4Activation) != 0u;
    int8_t* qr = q_all + static_cast<uint64_t>(m) * (s4 ? nb * 16u : cols);
    float* sr = sc_all + static_cast<uint64_t>(m) * nb * (s4 ? 2u : 1u);
    quant_block_b(s4, blk, c, cols, v, qr, sr, sub);
}

// 8. Batched M-token MoeExpertCombine (+ optional shared expert). Grid: x = ceil(M * cols / 256), block = 256.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_batch_moe_combine_kernel(const float* __restrict__ x_all,
                                    const float* __restrict__ sh_all,
                                    const float* __restrict__ w_all,
                                    float* __restrict__ y_all,
                                    uint32_t M,
                                    uint32_t k,
                                    uint32_t cols) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= static_cast<uint64_t>(M) * cols) return;
    const uint32_t m = static_cast<uint32_t>(i / cols);
    const uint32_t d = static_cast<uint32_t>(i % cols);
    float a = sh_all ? sh_all[i] : 0.0f;
    for (uint32_t j = 0u; j < k; ++j)
        a = fmaf(w_all[static_cast<uint64_t>(m) * k + j], x_all[(static_cast<uint64_t>(m) * k + j) * cols + d], a);
    y_all[i] = a;
}

// 9. Batched M-token HcActScale / HcReduce / HcPost / GatedNorm / GdnConv (mode 0..4).
// Compact multi-mode kernel keeps total .text well under 24,576 B and VGPR <= 48.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_batch_hc_ops_kernel(uint32_t mode,
                               const float* __restrict__ a,
                               const float* __restrict__ b_in,
                               const float* __restrict__ c_in,
                               void* __restrict__ out0,
                               void* __restrict__ out1,
                               void* __restrict__ out2,
                               uint32_t M,
                               uint32_t p0,
                               uint32_t p1,
                               uint32_t p2,
                               uint32_t flags,
                               float eps) {
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    if (mode == 0u) {  // HcActScale (+ optional Q8): a=in[M][p2], p0=hc_rank, p1=hc_streams, p2=in_stride
        const uint32_t nb = (p0 + 31u) >> 5;
        const uint64_t bi = static_cast<uint64_t>(blockIdx.x) * 8u + hw;
        if (bi >= static_cast<uint64_t>(M) * nb) return;
        const uint32_t m = static_cast<uint32_t>(bi / nb), blk = static_cast<uint32_t>(bi % nb);
        const uint32_t col = blk * 32u + sub;
        const float v = (col < p0) ? vegajet::vmmath::hc_act_scale(a[static_cast<uint64_t>(m) * p2 + col], p1) : 0.0f;
        if (out0 && col < p0) reinterpret_cast<float*>(out0)[static_cast<uint64_t>(m) * p0 + col] = v;
        if (flags & vegajet::vm::CanonicalQ8_1)
            quant_block_b(false, blk, col, p0, v, reinterpret_cast<int8_t*>(out1) + static_cast<uint64_t>(m) * p0,
                          reinterpret_cast<float*>(out2) + static_cast<uint64_t>(m) * nb, sub);
    } else if (mode == 1u) {  // HcReduce (+ optional Q8): a=xn[M][hc][d], b_in=gate[M][hc][d], p0=hc, p1=d
        const uint32_t nb = (p1 + 31u) >> 5;
        const uint64_t bi = static_cast<uint64_t>(blockIdx.x) * 8u + hw;
        if (bi >= static_cast<uint64_t>(M) * nb) return;
        const uint32_t m = static_cast<uint32_t>(bi / nb), blk = static_cast<uint32_t>(bi % nb);
        const uint32_t col = blk * 32u + sub;
        const float* xm = a + static_cast<uint64_t>(m) * p0 * p1;
        const float* gm = b_in + static_cast<uint64_t>(m) * p0 * p1;
        const float v = (col < p1) ? vegajet::vmmath::hc_gated_mean(xm, gm, p0, p1, col) : 0.0f;
        if (out0 && col < p1) reinterpret_cast<float*>(out0)[static_cast<uint64_t>(m) * p1 + col] = v;
        if (flags & vegajet::vm::CanonicalQ8_1)
            quant_block_b(false, blk, col, p1, v, reinterpret_cast<int8_t*>(out1) + static_cast<uint64_t>(m) * p1,
                          reinterpret_cast<float*>(out2) + static_cast<uint64_t>(m) * nb, sub);
    } else if (mode == 2u) {  // HcPost (gated): out0=$hc[M][hc][d], a=block_out[M][d], b_in=inject[M][p2]+off, p0=hc, p1=d, p2=inj_stride
        const uint64_t i = static_cast<uint64_t>(blockIdx.x) * kThreads + tid;
        const uint64_t tot = static_cast<uint64_t>(M) * p0 * p1;
        if (i >= tot) return;
        const uint32_t m = static_cast<uint32_t>(i / (uint64_t(p0) * p1));
        const uint32_t rem = static_cast<uint32_t>(i % (uint64_t(p0) * p1));
        const uint32_t ch = rem / p1, col = rem % p1;
        const float w = vegajet::vmmath::hc_post_weight_gated(b_in + static_cast<uint64_t>(m) * p2, p0, ch);
        float* hc = reinterpret_cast<float*>(out0);
        hc[i] = fmaf(a[static_cast<uint64_t>(m) * p1 + col], w, hc[i]);
    } else if (mode == 3u) {  // GatedNorm (+ Q8): a=x[M][rows][cols], b_in=w[cols], c_in=z[M][z_stride]+z_off, p0=rows, p1=cols, p2=z_stride
        const uint32_t nb = (p1 + 31u) >> 5;
        if (flags & vegajet::vm::GateOnly) {
            const uint32_t tot = p0 * p1;
            const uint32_t tnb = (tot + 31u) >> 5;
            const uint64_t bi = static_cast<uint64_t>(blockIdx.x) * 8u + hw;
            if (bi >= static_cast<uint64_t>(M) * tnb) return;
            const uint32_t m = static_cast<uint32_t>(bi / tnb), blk = static_cast<uint32_t>(bi % tnb);
            const uint32_t col = blk * 32u + sub;
            const float v = (col < tot) ? a[static_cast<uint64_t>(m) * tot + col] *
                                              vegajet::vmmath::sigmoid(c_in[static_cast<uint64_t>(m) * p2 + col])
                                        : 0.0f;
            if (flags & vegajet::vm::CanonicalQ8_1)
                quant_block_b(false, blk, col, tot, v, reinterpret_cast<int8_t*>(out0) + static_cast<uint64_t>(m) * tot,
                              reinterpret_cast<float*>(out1) + static_cast<uint64_t>(m) * tnb, sub);
            else if (col < tot)
                reinterpret_cast<float*>(out0)[static_cast<uint64_t>(m) * tot + col] = v;
            return;
        }
        const uint32_t mr = blockIdx.x;
        if (mr >= M * p0) return;
        const uint32_t m = mr / p0, r = mr % p0;
        const float* xr = a + static_cast<uint64_t>(mr) * p1;
        const float* zr = c_in + static_cast<uint64_t>(m) * p2 + static_cast<uint64_t>(r) * p1;
        float ss = 0.0f;
        for (uint32_t i = tid; i < p1; i += kThreads) ss = fmaf(xr[i], xr[i], ss);
        __shared__ float sp[4];
        ss = wave64_sum(ss);
        if ((tid & 63u) == 0u) sp[tid >> 6] = ss;
        __syncthreads();
        const float inv = vegajet::vmmath::rms_inv(sp[0] + sp[1] + sp[2] + sp[3], p1, eps);
        for (uint32_t b = hw; b < nb; b += 8u) {
            const uint32_t col = b * 32u + sub;
            const bool fq = (flags & vegajet::vm::CanonicalQ8_1) != 0u;
            const bool collapse = (b_in == nullptr && fq);
            float v = 0.0f;
            if (col < p1) {
                const float g = zr[col];
                const float gv = (flags & vegajet::vm::SiluGate) ? (g / (1.0f + __expf(-g))) : (1.0f / (1.0f + __expf(-g)));
                v = collapse ? (xr[col] * gv) : (xr[col] * inv * (b_in ? b_in[col] : 1.0f) * gv);
            }
            if (fq)
                quant_block_b(false, b, col, p1, v, reinterpret_cast<int8_t*>(out0) + static_cast<uint64_t>(mr) * p1,
                              reinterpret_cast<float*>(out1) + static_cast<uint64_t>(mr) * nb, sub, collapse ? inv : 1.0f);
            else if (col < p1)
                reinterpret_cast<float*>(out0)[static_cast<uint64_t>(mr) * p1 + col] = v;
        }
    } else if (mode == 4u) {  // GdnConv (sequential over m=0..M-1 per channel c): a=x[M][p2], b_in=w[p0][p1], out0=state[p0][p1-1], out1=o[M][p0]
        const uint32_t c = blockIdx.x * kThreads + tid;
        if (c >= p0) return;
        const uint32_t K = p1;
        float* st = reinterpret_cast<float*>(out0) + static_cast<uint64_t>(c) * (K - 1u);
        const float* wc = b_in + static_cast<uint64_t>(c) * K;
        float* om = reinterpret_cast<float*>(out1);
        float* sn_base = reinterpret_cast<float*>(out2);
        for (uint32_t m = 0u; m < M; ++m) {
            const float xv = a[static_cast<uint64_t>(m) * p2 + c];
            om[static_cast<uint64_t>(m) * p0 + c] = vegajet::vmmath::gdn_conv_channel(st, wc, xv, K);
            vegajet::vmmath::gdn_conv_shift(st, xv, K);
            if (sn_base && (m + 1u) < M) {
                float* sn = sn_base + (static_cast<uint64_t>(m) * p0 + c) * (K - 1u);
                for (uint32_t k = 0u; k + 1u < K; ++k) sn[k] = st[k];
            }
        }
    }
}

// 10. Batched M-token push-only P2P BAR0 AllReduce (FP16 wire over kArSlotBytes = 2 MiB).
// Grid: x = tiles (e.g. min(64, ceil(total_rows / tile_rows))), block = 256.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_batch_ar_kernel(const vegajet::vmar::ArTileDesc* __restrict__ desc, uint32_t* __restrict__ status) {
    const auto& d = *desc;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t tiles = vegajet::vmar::ar_tiles(d);
    for (uint32_t t = wg; t < tiles; t += nwg) {
        vegajet::vmar::ar_push_tile(d, t, tid, kThreads);
        __syncthreads();
        if (tid == 0u) vegajet::vmar::ar_post_flags(d, t);
    }
    __shared__ uint32_t ar_ok;
    for (uint32_t t = wg; t < tiles; t += nwg) {
        if (tid == 0u) ar_ok = vegajet::vmar::ar_wait_tile(d, t, status) ? 1u : 0u;
        __syncthreads();
        if (!ar_ok) {
            if (tid == 0u && status) atomicOr(status, 2u);
            return;
        }
        vegajet::vmar::ar_reduce_tile(d, t, tid, kThreads);
        __syncthreads();
    }
}

// 11. Batched M-token argmax over logits[M][vocab] -> out_pairs[2*M] = {global_idx, float_bits(max_val)}.
// Grid: x = M, block = 256.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_batch_argmax_kernel(const float* __restrict__ logits,
                               uint32_t* __restrict__ out_pairs,
                               uint32_t M,
                               uint32_t vocab,
                               uint32_t row_offset) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const float* row = logits + static_cast<uint64_t>(m) * vocab;
    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < vocab; i += kThreads) {
        const float v = row[i];
        const uint32_t gi = row_offset + i;
        if (v > best_v || (v == best_v && gi < best_i)) { best_v = v; best_i = gi; }
    }
    __shared__ float sv[kThreads];
    __shared__ uint32_t si[kThreads];
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (uint32_t s = kThreads >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            const float ov = sv[tid + s];
            const uint32_t oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) { sv[tid] = ov; si[tid] = oi; }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out_pairs[2u * m] = si[0];
        out_pairs[2u * m + 1u] = __float_as_uint(sv[0]);
    }
}

// 11. Batched M-token PleGate: per (m, c), RMS-normed key*nw_k dot hid*nw_q -> ple_gate -> val[m]*gate.
// Grid: x = M * hc, block = 256.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_batch_ple_gate_kernel(const float* __restrict__ key_all,
                                 const float* __restrict__ hid_all,
                                 const float* __restrict__ val_all,
                                 const float* __restrict__ nw,
                                 float* __restrict__ out_all,
                                 uint32_t M,
                                 uint32_t hc,
                                 uint32_t d,
                                 float eps) {
    const uint32_t idx = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (hc == 0u || d == 0u) return;
    const uint32_t m = idx / hc;
    const uint32_t c = idx - m * hc;
    if (m >= M) return;
    const uint64_t hd_stride = static_cast<uint64_t>(hc) * d;
    const uint64_t mb = static_cast<uint64_t>(m) * hd_stride + static_cast<uint64_t>(c) * d;
    const float* key = key_all + mb;
    const float* hid = hid_all + mb;
    const float* val = val_all + static_cast<uint64_t>(m) * d;
    float* out = out_all + mb;
    const uint64_t nwb = static_cast<uint64_t>(c) * d;
    float kk = 0.0f, qq = 0.0f, kq = 0.0f;
    for (uint32_t i = tid; i < d; i += kThreads) {
        const float k = key[i], q = hid[i];
        kk = fmaf(k, k, kk);
        qq = fmaf(q, q, qq);
        kq = fmaf(k * nw[nwb + i], q * nw[hd_stride + nwb + i], kq);
    }
    __shared__ float sk[4], sq[4], skq[4];
    kk = wave64_sum(kk);
    qq = wave64_sum(qq);
    kq = wave64_sum(kq);
    if ((tid & 63u) == 0u) {
        const uint32_t w = tid >> 6;
        sk[w] = kk;
        sq[w] = qq;
        skq[w] = kq;
    }
    __syncthreads();
    const float ik = vmm::rms_inv(sk[0] + sk[1] + sk[2] + sk[3], d, eps);
    const float iq = vmm::rms_inv(sq[0] + sq[1] + sq[2] + sq[3], d, eps);
    const float gate = vmm::ple_gate((skq[0] + skq[1] + skq[2] + skq[3]) * ik * iq, d);
    for (uint32_t i = tid; i < d; i += kThreads) out[i] = val[i] * gate;
}

// 12. Batched M-token PleConv: causal dilated depthwise conv across m=0..M-1 + silu residual.
// Grid: x = ceil(channels / 256), block = 256.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_batch_ple_conv_kernel(const float* __restrict__ xn_all,
                                 const float* __restrict__ w,
                                 float* __restrict__ hist,
                                 const float* __restrict__ gated_all,
                                 float* __restrict__ hid_all,
                                 float* __restrict__ snap_slots,
                                 uint32_t M,
                                 uint32_t channels,
                                 uint32_t K,
                                 uint32_t dil) {
    const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
    if (c >= channels) return;
    const uint32_t H = (K - 1u) * dil;
    float* hh = hist + static_cast<uint64_t>(c) * H;
    const float* wc = w + static_cast<uint64_t>(c) * K;
    for (uint32_t m = 0u; m < M; ++m) {
        const uint64_t off = static_cast<uint64_t>(m) * channels + c;
        const float v = xn_all[off];
        hid_all[off] += gated_all[off] + vmm::silu(vmm::ple_conv_channel(hh, wc, v, K, dil));
        vmm::ple_conv_shift(hh, v, K, dil);
        if (snap_slots && (m + 1u) < M) {
            float* sn = snap_slots + (static_cast<uint64_t>(m) * channels + c) * H;
            for (uint32_t h = 0u; h < H; ++h) sn[h] = hh[h];
        }
    }
}

// 13. Batched M-token Embedded MTP input fusion:
//     cat[m][s] = [rms_norm(emb[m], enorm) ; rms_norm(hid[m][s], hnorm[s])] -> Q8_1 / Sub4.
//     hpre != null: hid is the PRE-norm FP32 residual r and the hidden the nextn block expects is the trunk's
//     post-head-norm h = rms_norm(r, hpre) (llama.cpp h_nextn = build_norm(inpL, output_norm)); the kernel applies
//     both norms exactly: h = r * hpre * a, a = rsqrt(mean(r^2) + eps); hnorm(h) = h * hn * rsqrt(mean(h^2) + eps).
// Grid: x = M * hc, block = 256.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_mtp_fuse_kernel(const float* __restrict__ emb_all,
                           const float* __restrict__ hid_all,
                           const float* __restrict__ enorm,
                           const float* __restrict__ hnorm,
                           int8_t* __restrict__ cat_q,
                           float* __restrict__ cat_sc,
                           uint32_t M,
                           uint32_t hc,
                           uint32_t E,
                           uint32_t sub4,
                           float eps,
                           const float* __restrict__ hpre) {
    const uint32_t idx = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (hc == 0u || E == 0u) return;
    const uint32_t m = idx / hc;
    const uint32_t s = idx - m * hc;
    if (m >= M) return;
    const float* emb = emb_all + static_cast<uint64_t>(m) * E;
    const float* hs = hid_all + (static_cast<uint64_t>(m) * hc + s) * E;
    const float* hn = hnorm + static_cast<uint64_t>(s) * E;
    const bool pre = hpre != nullptr;
    float se = 0.0f, sh = 0.0f, sr = 0.0f;
    for (uint32_t i = tid; i < E; i += kThreads) {
        const float ev = emb[i], rv = hs[i];
        const float hv = pre ? rv * hpre[i] : rv;
        se = fmaf(ev, ev, se);
        sh = fmaf(hv, hv, sh);
        sr = fmaf(rv, rv, sr);
    }
    __shared__ float sp_e[4], sp_h[4], sp_r[4];
    se = wave64_sum(se);
    sh = wave64_sum(sh);
    sr = wave64_sum(sr);
    if ((tid & 63u) == 0u) {
        sp_e[tid >> 6] = se;
        sp_h[tid >> 6] = sh;
        sp_r[tid >> 6] = sr;
    }
    __syncthreads();
    const float fE = static_cast<float>(E);
    const float ie = rsqrtf((sp_e[0] + sp_e[1] + sp_e[2] + sp_e[3]) / fE + eps);
    // pre: a = 1 / rms(r) (the trunk head norm), h = (r * hpre) * a, so mean(h^2) = a^2 * mean((r * hpre)^2).
    const float a = pre ? rsqrtf((sp_r[0] + sp_r[1] + sp_r[2] + sp_r[3]) / fE + eps) : 1.0f;
    const float ih = a * rsqrtf(a * a * (sp_h[0] + sp_h[1] + sp_h[2] + sp_h[3]) / fE + eps);
    const uint32_t nb_e = (E + 31u) >> 5;
    const uint32_t nb_tot = 2u * nb_e;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint64_t row = static_cast<uint64_t>(m) * hc + s;
    int8_t* q = cat_q + row * (sub4 ? nb_tot * 16u : 2u * E);
    float* sc = cat_sc + row * nb_tot * (sub4 ? 2u : 1u);
    for (uint32_t b = hw; b < nb_e; b += 8u) {
        const uint32_t c = b * 32u + sub;
        const float v = (c < E) ? (emb[c] * ie * enorm[c]) : 0.0f;
        quant_block_b(sub4 != 0u, b, c, E, v, q, sc, sub);
    }
    for (uint32_t b = hw; b < nb_e; b += 8u) {
        const uint32_t c = b * 32u + sub;
        const float v = (c < E) ? ((pre ? hs[c] * hpre[c] : hs[c]) * ih * hn[c]) : 0.0f;
        quant_block_b(sub4 != 0u, nb_e + b, E + c, 2u * E, v, q, sc, sub);
    }
}

// 14. Token-expert-sorted 32x64x32 padded LDS-tiled grouped MoE W8A8 GEMM (v_dot4_i32_i8).
// Loads each active expert's weights ONCE per 32 routed tokens (8x less HBM2 traffic on Flint Q8_0 prefill!).
// Grid: x = ceil(rows / 64), y = n_experts, block = 256 (16x16 threads, 2x4 scalar accumulators, 0 B spill).
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_grouped_moe_q8_lds_kernel(const int8_t* __restrict__ w_base,
                                     const uint16_t* __restrict__ wd_base,
                                     const int8_t* __restrict__ x_all,
                                     const float* __restrict__ xd_all,
                                     const uint32_t* __restrict__ ids_all,
                                     float* __restrict__ y_all,
                                     uint32_t M,
                                     uint32_t k,
                                     uint32_t rows,
                                     uint32_t cols,
                                     uint32_t split_act,
                                     uint64_t w_stride_i8,
                                     uint64_t s_stride_u16,
                                     uint32_t n_experts) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t eid = blockIdx.y;
    if (n0 >= rows || eid >= n_experts || cols == 0u || M > 512u) return;

    __shared__ uint32_t s_mk[512];
    __shared__ uint32_t s_cnt;
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();
    const uint32_t tot_mk = M * k;
    for (uint32_t idx = tid; idx < tot_mk; idx += kThreads) {
        if (ids_all[idx] == eid) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < 512u) s_mk[pos] = idx;
        }
    }
    __syncthreads();
    const uint32_t cnt = (s_cnt < 512u) ? s_cnt : 512u;
    if (cnt == 0u) return;

    const uint32_t nb = cols >> 5;
    const int8_t* we = w_base + static_cast<uint64_t>(eid) * w_stride_i8;
    const uint16_t* wde = wd_base + static_cast<uint64_t>(eid) * s_stride_u16;
    if (cnt <= 4u) {
        const uint32_t sub = tid & 31u, hw = tid >> 5, n16 = cols >> 4;
        const uint32_t mk0 = s_mk[0], mk1 = (cnt > 1u) ? s_mk[1] : mk0;
        const uint32_t mk2 = (cnt > 2u) ? s_mk[2] : mk0, mk3 = (cnt > 3u) ? s_mk[3] : mk0;
        const uint64_t xr0 = split_act ? mk0 : (mk0 / k);
        const uint64_t xr1 = split_act ? mk1 : (mk1 / k);
        const uint64_t xr2 = split_act ? mk2 : (mk2 / k);
        const uint64_t xr3 = split_act ? mk3 : (mk3 / k);
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint32_t r = n0 + p * 8u + hw;
            if (r >= rows) break;
            const int8_t* wr = we + static_cast<uint64_t>(r) * cols;
            const uint16_t* wdr = wde + static_cast<uint64_t>(r) * nb;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t t = sub; t < n16; t += 32u) {
                const uint4 wv = *reinterpret_cast<const uint4*>(wr + (t << 4));
                const uint32_t b = t >> 1;
                const float ws = f16(wdr[b]);
                const uint4 x0 = *reinterpret_cast<const uint4*>(x_all + xr0 * cols + (t << 4));
                int32_t d0 = dot4(wv.x, x0.x); d0 = dot4(wv.y, x0.y, d0); d0 = dot4(wv.z, x0.z, d0); d0 = dot4(wv.w, x0.w, d0);
                a0 = fmaf(static_cast<float>(d0), ws * xd_all[xr0 * nb + b], a0);
                if (cnt > 1u) {
                    const uint4 x1 = *reinterpret_cast<const uint4*>(x_all + xr1 * cols + (t << 4));
                    int32_t d1 = dot4(wv.x, x1.x); d1 = dot4(wv.y, x1.y, d1); d1 = dot4(wv.z, x1.z, d1); d1 = dot4(wv.w, x1.w, d1);
                    a1 = fmaf(static_cast<float>(d1), ws * xd_all[xr1 * nb + b], a1);
                }
                if (cnt > 2u) {
                    const uint4 x2 = *reinterpret_cast<const uint4*>(x_all + xr2 * cols + (t << 4));
                    int32_t d2 = dot4(wv.x, x2.x); d2 = dot4(wv.y, x2.y, d2); d2 = dot4(wv.z, x2.z, d2); d2 = dot4(wv.w, x2.w, d2);
                    a2 = fmaf(static_cast<float>(d2), ws * xd_all[xr2 * nb + b], a2);
                }
                if (cnt > 3u) {
                    const uint4 x3 = *reinterpret_cast<const uint4*>(x_all + xr3 * cols + (t << 4));
                    int32_t d3 = dot4(wv.x, x3.x); d3 = dot4(wv.y, x3.y, d3); d3 = dot4(wv.z, x3.z, d3); d3 = dot4(wv.w, x3.w, d3);
                    a3 = fmaf(static_cast<float>(d3), ws * xd_all[xr3 * nb + b], a3);
                }
            }
            a0 = warp32_sum(a0); if (sub == 0u) y_all[static_cast<uint64_t>(mk0) * rows + r] = a0;
            if (cnt > 1u) { a1 = warp32_sum(a1); if (sub == 0u) y_all[static_cast<uint64_t>(mk1) * rows + r] = a1; }
            if (cnt > 2u) { a2 = warp32_sum(a2); if (sub == 0u) y_all[static_cast<uint64_t>(mk2) * rows + r] = a2; }
            if (cnt > 3u) { a3 = warp32_sum(a3); if (sub == 0u) y_all[static_cast<uint64_t>(mk3) * rows + r] = a3; }
        }
        return;
    }

    const uint32_t ty = tid >> 4;         // 0..15 (2 tokens each -> 32 tokens)
    const uint32_t tx = tid & 15u;        // 0..15 (4 rows each -> 64 rows)
    const uint32_t lr = tid >> 2;         // 0..63
    const uint32_t lc = (tid & 3u) << 1;  // 0, 2, 4, 6
    const uint32_t ar = tid >> 3;         // 0..31
    const uint32_t ac = tid & 7u;         // 0..7
    const uint32_t r0 = ty * 2u, c0 = tx * 4u;

    __shared__ alignas(16) uint32_t sA[2][8][32];
    __shared__ alignas(16) uint32_t sB[2][8][64];
    __shared__ alignas(16) float sAs[2][32];
    __shared__ alignas(16) float sBs[2][64];

    const bool n_ok = (n0 + lr) < rows;
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(we + static_cast<uint64_t>(n0 + lr) * cols);
    const uint16_t* wdr_s = wde + static_cast<uint64_t>(n0 + lr) * nb;

    for (uint32_t m0 = 0u; m0 < cnt; m0 += 32u) {
        const uint32_t nm = (cnt - m0 < 32u) ? (cnt - m0) : 32u;
        const bool m_ok = ar < nm;
        const uint32_t mk_ar = m_ok ? s_mk[m0 + ar] : 0u;
        const uint64_t xrow_ar = split_act ? static_cast<uint64_t>(mk_ar) : static_cast<uint64_t>(mk_ar / k);
        const uint32_t* xr = reinterpret_cast<const uint32_t*>(x_all + xrow_ar * cols);
        const float* xdr = xd_all + xrow_ar * nb;

        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

        {
            sA[0][ac][ar] = m_ok ? xr[ac] : 0u;
            const uint2 v = n_ok ? *reinterpret_cast<const uint2*>(wr + lc) : make_uint2(0u, 0u);
            sB[0][lc][lr] = v.x;
            sB[0][lc + 1u][lr] = v.y;
            if (ac == 0u) sAs[0][ar] = m_ok ? xdr[0] : 0.0f;
            if (lc == 0u) sBs[0][lr] = n_ok ? f16(wdr_s[0]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll 1
        for (uint32_t bk = 0u; bk < nb; ++bk) {
            const uint32_t cur = bk & 1u, nxt = cur ^ 1u;
            uint32_t pa = 0u;
            uint2 pb = make_uint2(0u, 0u);
            float psa = 0.0f, psb = 0.0f;
            if (bk + 1u < nb) {
                const uint32_t nbk = bk + 1u;
                if (m_ok) pa = xr[nbk * 8u + ac];
                if (n_ok) pb = *reinterpret_cast<const uint2*>(wr + nbk * 8u + lc);
                if (ac == 0u) psa = m_ok ? xdr[nbk] : 0.0f;
                if (lc == 0u) psb = n_ok ? f16(wdr_s[nbk]) : 0.0f;
            }

            int32_t d00 = 0, d01 = 0, d02 = 0, d03 = 0;
            int32_t d10 = 0, d11 = 0, d12 = 0, d13 = 0;
            #pragma unroll 1
            for (uint32_t kk = 0u; kk < 8u; ++kk) {
                const uint2 av = *reinterpret_cast<const uint2*>(&sA[cur][kk][r0]);
                const uint4 bv = *reinterpret_cast<const uint4*>(&sB[cur][kk][c0]);
                d00 = dot4(av.x, bv.x, d00); d01 = dot4(av.x, bv.y, d01);
                d02 = dot4(av.x, bv.z, d02); d03 = dot4(av.x, bv.w, d03);
                d10 = dot4(av.y, bv.x, d10); d11 = dot4(av.y, bv.y, d11);
                d12 = dot4(av.y, bv.z, d12); d13 = dot4(av.y, bv.w, d13);
            }
            const float2 sa = *reinterpret_cast<const float2*>(&sAs[cur][r0]);
            const float4 sb = *reinterpret_cast<const float4*>(&sBs[cur][c0]);
            a00 = fmaf(static_cast<float>(d00), sa.x * sb.x, a00);
            a01 = fmaf(static_cast<float>(d01), sa.x * sb.y, a01);
            a02 = fmaf(static_cast<float>(d02), sa.x * sb.z, a02);
            a03 = fmaf(static_cast<float>(d03), sa.x * sb.w, a03);
            a10 = fmaf(static_cast<float>(d10), sa.y * sb.x, a10);
            a11 = fmaf(static_cast<float>(d11), sa.y * sb.y, a11);
            a12 = fmaf(static_cast<float>(d12), sa.y * sb.z, a12);
            a13 = fmaf(static_cast<float>(d13), sa.y * sb.w, a13);

            if (bk + 1u < nb) {
                sA[nxt][ac][ar] = pa;
                sB[nxt][lc][lr] = pb.x;
                sB[nxt][lc + 1u][lr] = pb.y;
                if (ac == 0u) sAs[nxt][ar] = psa;
                if (lc == 0u) sBs[nxt][lr] = psb;
                __syncthreads();
            }
        }
        const uint32_t g_c0 = n0 + c0;
        if (r0 < nm) {
            const uint64_t yo = static_cast<uint64_t>(s_mk[m0 + r0]) * rows + g_c0;
            if (g_c0 + 0u < rows) y_all[yo + 0u] = a00;
            if (g_c0 + 1u < rows) y_all[yo + 1u] = a01;
            if (g_c0 + 2u < rows) y_all[yo + 2u] = a02;
            if (g_c0 + 3u < rows) y_all[yo + 3u] = a03;
        }
        if (r0 + 1u < nm) {
            const uint64_t yo = static_cast<uint64_t>(s_mk[m0 + r0 + 1u]) * rows + g_c0;
            if (g_c0 + 0u < rows) y_all[yo + 0u] = a10;
            if (g_c0 + 1u < rows) y_all[yo + 1u] = a11;
            if (g_c0 + 2u < rows) y_all[yo + 2u] = a12;
            if (g_c0 + 3u < rows) y_all[yo + 3u] = a13;
        }
        __syncthreads();
    }
}

// 15. Token-expert-sorted 32x64x32 padded LDS-tiled grouped MoE Q4_DOT8 GEMM (v_dot8_i32_i4).
// Grid: x = ceil(rows / 64), y = n_experts, block = 256 (16x16 threads, 2x4 scalar accumulators, 0 B spill).
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_grouped_moe_q4_lds_kernel(const uint32_t* __restrict__ w_base,
                                     const uint16_t* __restrict__ wd_base,
                                     const uint32_t* __restrict__ x_all,
                                     const float* __restrict__ xd_all,
                                     const uint32_t* __restrict__ ids_all,
                                     float* __restrict__ y_all,
                                     uint32_t M,
                                     uint32_t k,
                                     uint32_t rows,
                                     uint32_t cols,
                                     uint32_t split_act,
                                     uint32_t xd_mul,
                                     uint64_t w_stride_u32,
                                     uint64_t s_stride_u16,
                                     uint32_t n_experts) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t eid = blockIdx.y;
    if (n0 >= rows || eid >= n_experts || cols == 0u || M > 512u) return;

    __shared__ uint32_t s_mk[512];
    __shared__ uint32_t s_cnt;
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();
    const uint32_t tot_mk = M * k;
    for (uint32_t idx = tid; idx < tot_mk; idx += kThreads) {
        if (ids_all[idx] == eid) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < 512u) s_mk[pos] = idx;
        }
    }
    __syncthreads();
    const uint32_t cnt = (s_cnt < 512u) ? s_cnt : 512u;
    if (cnt == 0u) return;

    const uint32_t nb = cols >> 5;
    const uint32_t wrow = nb * 4u;
    const uint32_t xdrow = nb * xd_mul;
    const uint32_t* we = w_base + static_cast<uint64_t>(eid) * w_stride_u32;
    const uint16_t* wde = wd_base + static_cast<uint64_t>(eid) * s_stride_u16;
    if (cnt <= 4u) {
        const uint32_t sub = tid & 31u, hw = tid >> 5;
        const uint32_t mk0 = s_mk[0], mk1 = (cnt > 1u) ? s_mk[1] : mk0;
        const uint32_t mk2 = (cnt > 2u) ? s_mk[2] : mk0, mk3 = (cnt > 3u) ? s_mk[3] : mk0;
        const uint64_t xr0 = split_act ? mk0 : (mk0 / k);
        const uint64_t xr1 = split_act ? mk1 : (mk1 / k);
        const uint64_t xr2 = split_act ? mk2 : (mk2 / k);
        const uint64_t xr3 = split_act ? mk3 : (mk3 / k);
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint32_t r = n0 + p * 8u + hw;
            if (r >= rows) break;
            const uint32_t* wr = we + static_cast<uint64_t>(r) * wrow;
            const uint16_t* wdr = wde + static_cast<uint64_t>(r) * nb;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t b = sub; b < nb; b += 32u) {
                const uint4 wv = *reinterpret_cast<const uint4*>(wr + b * 4u);
                const float ws = f16(wdr[b]);
                const uint4 x0 = *reinterpret_cast<const uint4*>(x_all + xr0 * wrow + b * 4u);
                int32_t d0 = dot8(wv.x, x0.x); d0 = dot8(wv.y, x0.y, d0); d0 = dot8(wv.z, x0.z, d0); d0 = dot8(wv.w, x0.w, d0);
                a0 = fmaf(static_cast<float>(d0), ws * xd_all[xr0 * xdrow + b * xd_mul], a0);
                if (cnt > 1u) {
                    const uint4 x1 = *reinterpret_cast<const uint4*>(x_all + xr1 * wrow + b * 4u);
                    int32_t d1 = dot8(wv.x, x1.x); d1 = dot8(wv.y, x1.y, d1); d1 = dot8(wv.z, x1.z, d1); d1 = dot8(wv.w, x1.w, d1);
                    a1 = fmaf(static_cast<float>(d1), ws * xd_all[xr1 * xdrow + b * xd_mul], a1);
                }
                if (cnt > 2u) {
                    const uint4 x2 = *reinterpret_cast<const uint4*>(x_all + xr2 * wrow + b * 4u);
                    int32_t d2 = dot8(wv.x, x2.x); d2 = dot8(wv.y, x2.y, d2); d2 = dot8(wv.z, x2.z, d2); d2 = dot8(wv.w, x2.w, d2);
                    a2 = fmaf(static_cast<float>(d2), ws * xd_all[xr2 * xdrow + b * xd_mul], a2);
                }
                if (cnt > 3u) {
                    const uint4 x3 = *reinterpret_cast<const uint4*>(x_all + xr3 * wrow + b * 4u);
                    int32_t d3 = dot8(wv.x, x3.x); d3 = dot8(wv.y, x3.y, d3); d3 = dot8(wv.z, x3.z, d3); d3 = dot8(wv.w, x3.w, d3);
                    a3 = fmaf(static_cast<float>(d3), ws * xd_all[xr3 * xdrow + b * xd_mul], a3);
                }
            }
            a0 = warp32_sum(a0); if (sub == 0u) y_all[static_cast<uint64_t>(mk0) * rows + r] = a0;
            if (cnt > 1u) { a1 = warp32_sum(a1); if (sub == 0u) y_all[static_cast<uint64_t>(mk1) * rows + r] = a1; }
            if (cnt > 2u) { a2 = warp32_sum(a2); if (sub == 0u) y_all[static_cast<uint64_t>(mk2) * rows + r] = a2; }
            if (cnt > 3u) { a3 = warp32_sum(a3); if (sub == 0u) y_all[static_cast<uint64_t>(mk3) * rows + r] = a3; }
        }
        return;
    }

    const uint32_t ty = tid >> 4;
    const uint32_t tx = tid & 15u;
    const uint32_t br = tid >> 2;   // 0..63
    const uint32_t bc = tid & 3u;   // 0..3
    const uint32_t r0 = ty * 2u, c0 = tx * 4u;

    __shared__ alignas(16) uint32_t sA[2][4][32];
    __shared__ alignas(16) uint32_t sB[2][4][64];
    __shared__ alignas(16) float sAs[2][32];
    __shared__ alignas(16) float sBs[2][64];

    const bool n_ok = (n0 + br) < rows;
    const uint32_t* wr = we + static_cast<uint64_t>(n0 + br) * wrow;
    const uint16_t* wdr_s = wde + static_cast<uint64_t>(n0 + br) * nb;

    for (uint32_t m0 = 0u; m0 < cnt; m0 += 32u) {
        const uint32_t nm = (cnt - m0 < 32u) ? (cnt - m0) : 32u;
        const bool m_ok = (br < 32u) && (br < nm);
        const uint32_t mk_ar = m_ok ? s_mk[m0 + br] : 0u;
        const uint64_t xrow_ar = split_act ? static_cast<uint64_t>(mk_ar) : static_cast<uint64_t>(mk_ar / k);
        const uint32_t* xr = x_all + xrow_ar * wrow;
        const float* xdr = xd_all + xrow_ar * xdrow;

        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

        {
            if (br < 32u) {
                sA[0][bc][br] = m_ok ? xr[bc] : 0u;
                if (bc == 0u) sAs[0][br] = m_ok ? xdr[0] : 0.0f;
            }
            sB[0][bc][br] = n_ok ? wr[bc] : 0u;
            if (bc == 0u) sBs[0][br] = n_ok ? f16(wdr_s[0]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll 1
        for (uint32_t bk = 0u; bk < nb; ++bk) {
            const uint32_t cur = bk & 1u, nxt = cur ^ 1u;
            uint32_t pa = 0u, pb = 0u;
            float psa = 0.0f, psb = 0.0f;
            if (bk + 1u < nb) {
                const uint32_t nbk = bk + 1u;
                if (m_ok) pa = xr[nbk * 4u + bc];
                if (n_ok) pb = wr[nbk * 4u + bc];
                if (bc == 0u) {
                    if (br < 32u) psa = m_ok ? xdr[nbk * xd_mul] : 0.0f;
                    psb = n_ok ? f16(wdr_s[nbk]) : 0.0f;
                }
            }

            int32_t d00 = 0, d01 = 0, d02 = 0, d03 = 0;
            int32_t d10 = 0, d11 = 0, d12 = 0, d13 = 0;
            #pragma unroll 1
            for (uint32_t kk = 0u; kk < 4u; ++kk) {
                const uint2 av = *reinterpret_cast<const uint2*>(&sA[cur][kk][r0]);
                const uint4 bv = *reinterpret_cast<const uint4*>(&sB[cur][kk][c0]);
                d00 = dot8(av.x, bv.x, d00); d01 = dot8(av.x, bv.y, d01);
                d02 = dot8(av.x, bv.z, d02); d03 = dot8(av.x, bv.w, d03);
                d10 = dot8(av.y, bv.x, d10); d11 = dot8(av.y, bv.y, d11);
                d12 = dot8(av.y, bv.z, d12); d13 = dot8(av.y, bv.w, d13);
            }
            const float2 sa = *reinterpret_cast<const float2*>(&sAs[cur][r0]);
            const float4 sb = *reinterpret_cast<const float4*>(&sBs[cur][c0]);
            a00 = fmaf(static_cast<float>(d00), sa.x * sb.x, a00);
            a01 = fmaf(static_cast<float>(d01), sa.x * sb.y, a01);
            a02 = fmaf(static_cast<float>(d02), sa.x * sb.z, a02);
            a03 = fmaf(static_cast<float>(d03), sa.x * sb.w, a03);
            a10 = fmaf(static_cast<float>(d10), sa.y * sb.x, a10);
            a11 = fmaf(static_cast<float>(d11), sa.y * sb.y, a11);
            a12 = fmaf(static_cast<float>(d12), sa.y * sb.z, a12);
            a13 = fmaf(static_cast<float>(d13), sa.y * sb.w, a13);

            if (bk + 1u < nb) {
                if (br < 32u) {
                    sA[nxt][bc][br] = pa;
                    if (bc == 0u) sAs[nxt][br] = psa;
                }
                sB[nxt][bc][br] = pb;
                if (bc == 0u) sBs[nxt][br] = psb;
                __syncthreads();
            }
        }
        const uint32_t g_c0 = n0 + c0;
        if (r0 < nm) {
            const uint64_t yo = static_cast<uint64_t>(s_mk[m0 + r0]) * rows + g_c0;
            if (g_c0 + 0u < rows) y_all[yo + 0u] = a00;
            if (g_c0 + 1u < rows) y_all[yo + 1u] = a01;
            if (g_c0 + 2u < rows) y_all[yo + 2u] = a02;
            if (g_c0 + 3u < rows) y_all[yo + 3u] = a03;
        }
        if (r0 + 1u < nm) {
            const uint64_t yo = static_cast<uint64_t>(s_mk[m0 + r0 + 1u]) * rows + g_c0;
            if (g_c0 + 0u < rows) y_all[yo + 0u] = a10;
            if (g_c0 + 1u < rows) y_all[yo + 1u] = a11;
            if (g_c0 + 2u < rows) y_all[yo + 2u] = a12;
            if (g_c0 + 3u < rows) y_all[yo + 3u] = a13;
        }
        __syncthreads();
    }
}
