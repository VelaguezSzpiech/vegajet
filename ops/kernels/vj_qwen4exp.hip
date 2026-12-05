// SPDX-License-Identifier: AGPL-3.0-only
// Qwen4Exp (qwen4exp) decode kernels for gfx906, milestone 3 v1: correctness first, one token per step, f32
// activations, weights in their GGUF formats (Q8_0 / BF16 / F16 / F32). Math mirrors models/qwen4exp/qwen4exp_ref.cpp
// (which mirrors llama.cpp src/models/qwen4exp.cpp). Kernarg structs: ops/qwen4exp_launch.hpp.
#include <hip/hip_runtime.h>
#include "ops/qwen4exp_launch.hpp"

using namespace vegajet::qwen4exp_gpu;

namespace {

__device__ __forceinline__ float h2f(uint16_t h) {
    _Float16 v;
    __builtin_memcpy(&v, &h, 2);
    return static_cast<float>(v);
}
__device__ __forceinline__ uint16_t f2h(float f) {
    _Float16 v = static_cast<_Float16>(f);
    uint16_t h;
    __builtin_memcpy(&h, &v, 2);
    return h;
}
__device__ __forceinline__ float bf2f(uint32_t v16) { return __uint_as_float(v16 << 16); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }
// Global (address space 1) view of a device pointer: loads become global_load (vmcnt only) instead of flat_load
// (vmcnt + lgkmcnt), so the compiler can keep several weight loads in flight with partial s_waitcnt vmcnt(N).
template <class T>
__device__ __forceinline__ const __attribute__((address_space(1))) T* gp(const void* p) {
    return (const __attribute__((address_space(1))) T*)(reinterpret_cast<uintptr_t>(p));
}
template <class T>
__device__ __forceinline__ const __attribute__((address_space(1))) T* gp(uint64_t va) {
    return (const __attribute__((address_space(1))) T*)(va);
}
// MUBUF resource for a wave-uniform base (readfirstlane'd): buffer loads take one 32-bit VGPR offset plus an immediate
// offset, so batched loads share one address register.
__device__ __forceinline__ __amdgpu_buffer_rsrc_t brsrc(uint64_t va) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va >> 32));
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>((uint64_t(hi) << 32) | lo), static_cast<short>(0),
                                             0x7FFFFFFF, 0x00027000);
}
__device__ __forceinline__ uint4 bld4(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    const auto v = __builtin_amdgcn_raw_buffer_load_b128(r, off, 0, 0);
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ float wave_sum(float v) {
    for (int d = 32; d > 0; d >>= 1) v += __shfl_xor(v, d, 64);
    return v;
}
__device__ __forceinline__ float wave_max(float v) {
    for (int d = 32; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor(v, d, 64));
    return v;
}

// Producer-side q8 quantization: exactly vj_q4x_quant_q8 for element i of a row whose 32-blocks map to aligned
// half-waves (i % 32 == lane % 32, all 32 lanes of the block active). q / d point at the row start.
__device__ __forceinline__ void q8_store(float v, uint32_t i, int8_t* q, float* d) {
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float dd = amax / 127.0f, id = dd != 0.0f ? 1.0f / dd : 0.0f;
    q[i] = static_cast<int8_t>(roundf(v * id));
    if ((i & 31u) == 0u) {
        const _Float16 dh = static_cast<_Float16>(dd);
        d[i >> 5] = static_cast<float>(dh);
    }
}
// block-wide sum for blockDim.x == 64 * nw (nw <= 4); every thread gets the total
__device__ float block_sum(float v, float* red) {
    v = wave_sum(v);
    const int w = threadIdx.x >> 6, l = threadIdx.x & 63, nw = (blockDim.x + 63) >> 6;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += red[i];
    __syncthreads();
    return t;
}
__device__ float block_max(float v, float* red) {
    v = wave_max(v);
    const int w = threadIdx.x >> 6, l = threadIdx.x & 63, nw = (blockDim.x + 63) >> 6;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float t = red[0];
    for (int i = 1; i < nw; ++i) t = fmaxf(t, red[i]);
    __syncthreads();
    return t;
}

} // namespace

// One weight row dotted with M token vectors (compile-time M: no per-token guards, tight code for M = 1).
template <uint32_t M>
__device__ __forceinline__ void gemv_row(const GemvKA& k, const uint8_t* row, const float* x, float (&acc)[M]) {
    const uint32_t lane = threadIdx.x & 63;
#pragma unroll
    for (uint32_t t = 0; t < M; ++t) acc[t] = 0.0f;
    if (k.type == kTypeQ8_0) {
        const uint32_t nb = k.cols >> 5;
        for (uint32_t b = lane; b < nb; b += 64) {
            const uint16_t* blk = reinterpret_cast<const uint16_t*>(row + uint64_t(b) * 34u);
            const float d = h2f(blk[0]);
            float s[M];
#pragma unroll
            for (uint32_t t = 0; t < M; ++t) s[t] = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; j += 2) {
                const uint16_t p0 = blk[1 + j], p1 = blk[2 + j];
                const float w0 = float(int8_t(p0 & 0xff)), w1 = float(int8_t(p0 >> 8));
                const float w2 = float(int8_t(p1 & 0xff)), w3 = float(int8_t(p1 >> 8));
#pragma unroll
                for (uint32_t t = 0; t < M; ++t) {
                    const float4 xv = reinterpret_cast<const float4*>(x + uint64_t(t) * k.x_stride + b * 32u)[j >> 1];
                    s[t] += w0 * xv.x + w1 * xv.y;
                    s[t] += w2 * xv.z + w3 * xv.w;
                }
            }
#pragma unroll
            for (uint32_t t = 0; t < M; ++t) acc[t] += s[t] * d;
        }
    } else if (k.type == kTypeBF16) {
        const uint32_t* w2 = reinterpret_cast<const uint32_t*>(row);
        for (uint32_t i = lane; i < (k.cols >> 1); i += 64) {
            const uint32_t p = w2[i];
            const float a0 = bf2f(p & 0xffffu), a1 = bf2f(p >> 16);
#pragma unroll
            for (uint32_t t = 0; t < M; ++t) {
                const float* xt = x + uint64_t(t) * k.x_stride;
                acc[t] += a0 * xt[2 * i] + a1 * xt[2 * i + 1];
            }
        }
    } else if (k.type == kTypeF16) {
        const uint16_t* w1 = reinterpret_cast<const uint16_t*>(row);
        for (uint32_t i = lane; i < k.cols; i += 64) {
            const float a0 = h2f(w1[i]);
#pragma unroll
            for (uint32_t t = 0; t < M; ++t) acc[t] += a0 * x[uint64_t(t) * k.x_stride + i];
        }
    } else {
        const float* w1 = reinterpret_cast<const float*>(row);
        for (uint32_t i = lane; i < k.cols; i += 64) {
            const float a0 = w1[i];
#pragma unroll
            for (uint32_t t = 0; t < M; ++t) acc[t] += a0 * x[uint64_t(t) * k.x_stride + i];
        }
    }
}

template <uint32_t M>
__device__ __forceinline__ void gemv_m(const GemvKA& k, const uint8_t* row, const float* x, uint32_t slot, uint32_t r) {
    float acc[M];
    gemv_row<M>(k, row, x, acc);
#pragma unroll
    for (uint32_t t = 0; t < M; ++t) {
        const float a = wave_sum(acc[t]);
        if ((threadIdx.x & 63) == 0) {
            float* y = reinterpret_cast<float*>(k.y) + uint64_t(slot + t) * k.y_stride + r;
            *y = k.accumulate ? *y + a * k.scale : a * k.scale;
        }
    }
}

// y[slot][r] (+)= scale * W[row0(slot) + r] . x[slot]; one wave per row, 4 rows per 256-thread group.
// row0(slot) = ids ? ids[slot] * rows : row0. Grid (ceil(rows / 4), slots).
// ids == 0 && m > 1: the wave dots each weight row with m token vectors (x + t * x_stride -> y + t * y_stride),
// so a verify pass streams the weights once. ids != 0: x = x + (slot / x_group) * x_stride.
extern "C" __global__ __launch_bounds__(256) void vj_q4x_gemv(GemvKA k) {
    const uint32_t wave = threadIdx.x >> 6, slot = blockIdx.y;
    const uint32_t r = blockIdx.x * 4u + wave;
    if (r >= k.rows) return;
    const uint32_t M = k.ids ? 1u : (k.m ? k.m : 1u);
    const uint64_t base_row = k.ids ? uint64_t(reinterpret_cast<const int32_t*>(k.ids)[slot]) * k.rows : k.row0;
    const uint8_t* row = reinterpret_cast<const uint8_t*>(k.w) + (base_row + r) * uint64_t(k.row_bytes);
    const uint32_t xslot = k.ids ? (k.x_group ? slot / k.x_group : slot) : slot;
    const float* x = reinterpret_cast<const float*>(k.x) + uint64_t(xslot) * k.x_stride;
    switch (M) {
        case 1: gemv_m<1>(k, row, x, slot, r); break;
        case 2: gemv_m<2>(k, row, x, slot, r); break;
        case 3: gemv_m<3>(k, row, x, slot, r); break;
        default: gemv_m<4>(k, row, x, slot, r); break;
    }
}

// y[g] = rms_norm(x[g]) * w[g] for `groups` groups of n (one 256-thread group each); w may be 0
extern "C" __global__ __launch_bounds__(256) void vj_q4x_rms_groups(RmsKA k) {
    __shared__ float red[4];
    const uint32_t g = blockIdx.x;
    const float* x = reinterpret_cast<const float*>(k.x) + uint64_t(g) * k.n;
    float* y = reinterpret_cast<float*>(k.y) + uint64_t(g) * k.n;
    const float* w = k.w ? reinterpret_cast<const float*>(k.w) + uint64_t(k.w_mod ? g % k.w_mod : g) * k.w_stride : nullptr;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < k.n; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss, red);
    const float sc = rsqrtf(ss / float(k.n) + k.eps);
    for (uint32_t i = threadIdx.x; i < k.n; i += blockDim.x) y[i] = x[i] * sc * (w ? w[i] : 1.0f);
}

// x[i] *= scale; then x[i] = silu(x[i]) for i < n_silu
extern "C" __global__ __launch_bounds__(256) void vj_q4x_scale_silu(ScaleSiluKA k) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= k.n) return;
    float* x = reinterpret_cast<float*>(k.x);
    float v = x[i] * k.scale;
    if ((k.row ? i % k.row : i) < k.n_silu) v = silu(v);
    x[i] = v;
}

// out[i] = mean_s xn[s*E + i] * sigmoid(gate[s*E + i])
extern "C" __global__ __launch_bounds__(256) void vj_q4x_hc_mix_out(HcMixOutKA k) {
    const uint32_t gi = blockIdx.x * 256u + threadIdx.x;
    if (gi >= k.E * k.m) return;
    const uint32_t t = gi / k.E, i = gi - t * k.E;
    const float* xn = reinterpret_cast<const float*>(k.xn) + uint64_t(t) * k.hc * k.E;
    const float* g = reinterpret_cast<const float*>(k.gate) + uint64_t(t) * k.hc * k.E;
    float a = 0.0f;
    for (uint32_t s = 0; s < k.hc; ++s) a += xn[s * k.E + i] * sigm(g[s * k.E + i]);
    reinterpret_cast<float*>(k.out)[gi] = a / float(k.hc);
}

// res[s*E + i] += out[i] * 2 * sigmoid(inject[s])
template <class KAR = HcCombineKA>
__device__ __forceinline__ void vj_q4x_hc_combine_d(KAR k, uint32_t bx, uint32_t by, uint32_t gx) {
    const uint32_t i = bx * 256u + threadIdx.x;
    const uint32_t D = k.E * k.hc;
    if (i >= D * k.m) return;
    const uint32_t t = i / D, rem = i - t * D, s = rem / k.E, e = rem - s * k.E;
    const float w = 2.0f * sigm(reinterpret_cast<const float*>(k.inject)[uint64_t(t) * k.inj_stride + s]);
    reinterpret_cast<float*>(k.res)[i] += reinterpret_cast<const float*>(k.out)[uint64_t(t) * k.E + e] * w;
}
extern "C" __global__ __launch_bounds__(256) void vj_q4x_hc_combine(HcCombineKA k) { vj_q4x_hc_combine_d(k, blockIdx.x, blockIdx.y, gridDim.x); }

// GDN causal conv (kernel K = 4) + silu over C channels; the state keeps the last K-1 inputs, oldest first
template <class KAR = GdnConvKA>
__device__ __forceinline__ void vj_q4x_gdn_conv_d(KAR k, uint32_t bx, uint32_t by, uint32_t gx) {
    const uint32_t c = bx * 256u + threadIdx.x;
    if (c >= k.C) return;
    float* st = reinterpret_cast<float*>(k.state);
    const float* w = reinterpret_cast<const float*>(k.w) + uint64_t(c) * 4u;
    float s0 = st[c], s1 = st[k.C + c], s2 = st[2 * k.C + c];
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float* rec = reinterpret_cast<float*>(k.rec);
    const uint32_t M = k.m ? k.m : 1u;
    for (uint32_t t = 0; t < M; ++t) {
        const float xin = reinterpret_cast<const float*>(k.x)[uint64_t(t) * k.x_stride + c];
        reinterpret_cast<float*>(k.out)[uint64_t(t) * k.C + c] = silu(w0 * s0 + w1 * s1 + w2 * s2 + w3 * xin);
        s0 = s1;
        s1 = s2;
        s2 = xin;
        if (rec && t + 1 < M) {
            float* r = rec + uint64_t(t) * 3u * k.C;
            r[c] = s0;
            r[k.C + c] = s1;
            r[2 * k.C + c] = s2;
        }
    }
    st[c] = s0;
    st[k.C + c] = s1;
    st[2 * k.C + c] = s2;
}
extern "C" __global__ __launch_bounds__(256) void vj_q4x_gdn_conv(GdnConvKA k) { vj_q4x_gdn_conv_d(k, blockIdx.x, blockIdx.y, gridDim.x); }

// One gated-DeltaNet step per value head (grid = n_v heads, 128 threads = head dim), then RMSNorm * sigmoid(z).
// conv = [q (nk*d) | k (nk*d) | v (nv*d)] after conv+silu; ba = [beta logits (nv) | alpha logits (nv)].
// State per head d x d stored transposed as ggml does: s[j*d + i] = S[i][j]; thread j owns row j.
extern "C" __global__ __launch_bounds__(128) void vj_q4x_gdn_step(GdnStepKA k) {
    __shared__ float qs[128], ks[128], red[2];
    const uint32_t h = blockIdx.x, j = threadIdx.x, d = 128;
    const uint32_t kh = h % k.nk;  // ggml gated_delta_net: q/k head = v head % n_k_heads
    const uint32_t M = k.m ? k.m : 1u;
    const float dt = reinterpret_cast<const float*>(k.dt)[h], A = reinterpret_cast<const float*>(k.a)[h];
    const float nw = reinterpret_cast<const float*>(k.norm_w)[j];
    // state layout (internal): element (row j, col i) of head h at h*d*d + i*d + j, so the 128 threads of a
    // group read consecutive floats for every i (coalesced); rollback records use the same layout
    float* s = reinterpret_cast<float*>(k.state) + uint64_t(h) * d * d + j;
    for (uint32_t t = 0; t < M; ++t) {
        const float* conv = reinterpret_cast<const float*>(k.conv) + uint64_t(t) * k.conv_stride;
        float qv = conv[kh * d + j], kv = conv[k.nk * d + kh * d + j];
        const float vv = conv[2 * k.nk * d + h * d + j];
        const float qq = block_sum(qv * qv, red), kk = block_sum(kv * kv, red);
        qv *= rsqrtf(qq + k.eps);
        kv *= rsqrtf(kk + k.eps);
        qs[j] = qv;
        ks[j] = kv;
        __syncthreads();
        const float* ba = reinterpret_cast<const float*>(k.ba) + uint64_t(t) * k.ba_stride;
        const float beta = sigm(ba[h]);
        const float al = ba[k.nv + h] + dt;
        const float sp = al > 20.0f ? al : log1pf(__expf(al));
        const float decay = __expf(sp * A);
        float dot = 0.0f;
#pragma unroll 8
        for (uint32_t i = 0; i < d; ++i) dot += s[uint64_t(i) * d] * ks[i];
        const float delta = (vv - decay * dot) * beta;
        float o = 0.0f;
#pragma unroll 8
        for (uint32_t i = 0; i < d; ++i) {
            const float nsv = s[uint64_t(i) * d] * decay + ks[i] * delta;
            s[uint64_t(i) * d] = nsv;
            o += nsv * qs[i];
        }
        if (k.rec && t + 1 < M) {  // exact FP32 rollback record: state after token t
            float* r = reinterpret_cast<float*>(k.rec) + (uint64_t(t) * k.nv + h) * d * d + j;
#pragma unroll 8
            for (uint32_t i = 0; i < d; ++i) r[uint64_t(i) * d] = s[uint64_t(i) * d];
        }
        o *= rsqrtf(float(d));
        const float oo = block_sum(o * o, red);
        const float z = reinterpret_cast<const float*>(k.z)[uint64_t(t) * k.z_stride + h * d + j];
        o = o * rsqrtf(oo / float(d) + k.eps) * nw * sigm(z);
        reinterpret_cast<float*>(k.out)[uint64_t(t) * k.out_stride + h * d + j] = o;
        if (k.q8q)  // d % 32 == 0: head h's 32-blocks are half-waves of this WG
            q8_store(o, h * d + j, reinterpret_cast<int8_t*>(k.q8q) + uint64_t(t) * k.out_stride,
                     reinterpret_cast<float*>(k.q8d) + uint64_t(t) * (k.out_stride >> 5));
        __syncthreads();  // qs/ks are rewritten by the next token
    }
}

// Same step for two value heads per 256-thread workgroup (head 2*bx + tid/128): the super-kernel phase form.
// Arithmetic and reduction order per head are identical to vj_q4x_gdn_step (half-block sums = red[2h] + red[2h+1]),
// so the results are bit-identical. Every thread reaches every __syncthreads (a missing second head computes nothing).
__device__ __forceinline__ float half_block_sum(float v, float* red) {
    v = wave_sum(v);
    const int w = threadIdx.x >> 6, l = threadIdx.x & 63, h2 = (w >> 1) * 2;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float t = 0.0f;
    t += red[h2];
    t += red[h2 + 1];
    __syncthreads();
    return t;
}
template <class KAR = GdnStepKA>
__device__ __forceinline__ void vj_q4x_gdn_step2_d(KAR k, uint32_t bx, uint32_t, uint32_t) {
    __shared__ float qs2[2][128], ks2[2][128], red2[4];
    const uint32_t half = threadIdx.x >> 7, j = threadIdx.x & 127u, d = 128;
    const uint32_t h = 2u * bx + half;
    const bool on = h < k.nv;
    const uint32_t hh = on ? h : 0u;
    const uint32_t kh = hh % k.nk;
    const uint32_t M = k.m ? k.m : 1u;
    const float dt = reinterpret_cast<const float*>(k.dt)[hh], A = reinterpret_cast<const float*>(k.a)[hh];
    const float nw = reinterpret_cast<const float*>(k.norm_w)[j];
    float* s = reinterpret_cast<float*>(k.state) + uint64_t(hh) * d * d + j;
    float* qs = qs2[half];
    float* ks = ks2[half];
    for (uint32_t t = 0; t < M; ++t) {
        const float* conv = reinterpret_cast<const float*>(k.conv) + uint64_t(t) * k.conv_stride;
        float qv = conv[kh * d + j], kv = conv[k.nk * d + kh * d + j];
        const float vv = conv[2 * k.nk * d + hh * d + j];
        const float qq = half_block_sum(qv * qv, red2), kk = half_block_sum(kv * kv, red2);
        qv *= rsqrtf(qq + k.eps);
        kv *= rsqrtf(kk + k.eps);
        qs[j] = qv;
        ks[j] = kv;
        __syncthreads();
        const float* ba = reinterpret_cast<const float*>(k.ba) + uint64_t(t) * k.ba_stride;
        const float beta = sigm(ba[hh]);
        const float al = ba[k.nv + hh] + dt;
        const float sp = al > 20.0f ? al : log1pf(__expf(al));
        const float decay = __expf(sp * A);
        float o = 0.0f;
        if (on) {
            float dot = 0.0f;
#pragma unroll 8
            for (uint32_t i = 0; i < d; ++i) dot += s[uint64_t(i) * d] * ks[i];
            const float delta = (vv - decay * dot) * beta;
#pragma unroll 8
            for (uint32_t i = 0; i < d; ++i) {
                const float nsv = s[uint64_t(i) * d] * decay + ks[i] * delta;
                s[uint64_t(i) * d] = nsv;
                o += nsv * qs[i];
            }
            if (k.rec && t + 1 < M) {
                float* r = reinterpret_cast<float*>(k.rec) + (uint64_t(t) * k.nv + hh) * d * d + j;
#pragma unroll 8
                for (uint32_t i = 0; i < d; ++i) r[uint64_t(i) * d] = s[uint64_t(i) * d];
            }
        }
        o *= rsqrtf(float(d));
        const float oo = half_block_sum(o * o, red2);
        if (on) {
            const float z = reinterpret_cast<const float*>(k.z)[uint64_t(t) * k.z_stride + hh * d + j];
            o = o * rsqrtf(oo / float(d) + k.eps) * nw * sigm(z);
            reinterpret_cast<float*>(k.out)[uint64_t(t) * k.out_stride + hh * d + j] = o;
            if (k.q8q)
                q8_store(o, hh * d + j, reinterpret_cast<int8_t*>(k.q8q) + uint64_t(t) * k.out_stride,
                         reinterpret_cast<float*>(k.q8d) + uint64_t(t) * (k.out_stride >> 5));
        }
        __syncthreads();
    }
}
extern "C" __global__ __launch_bounds__(256) void vj_q4x_gdn_step2(GdnStepKA k) { vj_q4x_gdn_step2_d(k, blockIdx.x, 0, 0); }


// Full-attention prep: grid = n_head + n_head_kv groups of 256 threads (head_dim 256).
// q heads: RMSNorm(q)*q_norm, RoPE (NEOX over n_rot dims) -> q; copy gate. kv heads: RMSNorm(k)*k_norm, RoPE,
// append k and v to the f16 caches at `cell`.
extern "C" __global__ __launch_bounds__(256) void vj_q4x_attn_prep(AttnPrepKA k) {
    __shared__ float buf[256], red[4];
    const uint32_t g = blockIdx.x, i = threadIdx.x, hd = k.head_dim, t = blockIdx.y;
    const bool is_q = g < k.n_head;
    const uint32_t h = is_q ? g : g - k.n_head;
    const float* qf = reinterpret_cast<const float*>(k.qf) + uint64_t(t) * 2u * k.n_head * hd;
    const float* kcur = reinterpret_cast<const float*>(k.kc) + uint64_t(t) * k.n_head_kv * hd;
    const float* vcur = reinterpret_cast<const float*>(k.vc) + uint64_t(t) * k.n_head_kv * hd;
    const float* src = is_q ? qf + uint64_t(h) * 2u * hd : kcur + uint64_t(h) * hd;
    const float* nw = reinterpret_cast<const float*>(is_q ? k.q_norm : k.k_norm);
    const float x = i < hd ? src[i] : 0.0f;
    const float ss = block_sum(x * x, red);
    float y = x * rsqrtf(ss / float(hd) + k.eps) * (i < hd ? nw[i] : 0.0f);
    buf[i] = y;
    __syncthreads();
    const uint32_t half = k.n_rot / 2;
    if (i < k.n_rot) {
        const uint32_t p = i < half ? i : i - half;
        const float theta = float(k.pos + t) * powf(k.rope_base, -2.0f * float(p) / float(k.n_rot));
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float x0 = buf[p], x1 = buf[p + half];
        y = i < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    if (i >= hd) return;
    if (is_q) {
        const uint64_t qo = uint64_t(t) * k.n_head * hd + h * hd + i;
        reinterpret_cast<float*>(k.q)[qo] = y;
        reinterpret_cast<float*>(k.gate)[qo] = qf[uint64_t(h) * 2u * hd + hd + i];
    } else {
        const uint64_t off = (uint64_t(k.cell + t) * k.n_head_kv + h) * hd + i;
        reinterpret_cast<uint16_t*>(k.kcache)[off] = f2h(y);
        reinterpret_cast<uint16_t*>(k.vcache)[off] = f2h(vcur[h * hd + i]);
    }
}

// Decode attention over cells [0, n_cells): grid = n_head, 256 threads; scores live in LDS (n_cells <= 8192).
// out[h] = softmax(q.k * scale) . v, times sigmoid(gate).
extern "C" __global__ __launch_bounds__(256) void vj_q4x_attn(AttnKA k) {
    __shared__ float sc[kMaxAttnCells];
    __shared__ float qs[256], red[4];
    const uint32_t h = blockIdx.x, t = threadIdx.x, hd = k.head_dim, tok = blockIdx.y;
    // TP: this rank holds Q heads [q_off, q_off + n_head) and KV heads [kv_off, kv_off + n_head_kv) of a model with
    // gqa Q heads per KV head (k.pad = q_off); gqa == 0 = all heads local
    const uint32_t kvh = k.gqa ? (h + k.pad) / k.gqa - k.kv_off : h / (k.n_head / k.n_head_kv);
    const uint32_t n_cells = k.n_cells + tok;  // causal: token tok sees cells [0, n_cells + tok)
    const uint64_t qo = uint64_t(tok) * k.n_head * hd + uint64_t(h) * hd;
    if (t < hd) qs[t] = reinterpret_cast<const float*>(k.q)[qo + t];
    __syncthreads();
    const uint16_t* kc = reinterpret_cast<const uint16_t*>(k.kcache);
    const uint16_t* vc = reinterpret_cast<const uint16_t*>(k.vcache);
    float mx = -3.0e38f;
    for (uint32_t c = t; c < n_cells; c += 256) {
        const uint16_t* kr = kc + (uint64_t(c) * k.n_head_kv + kvh) * hd;
        float d = 0.0f;
        for (uint32_t i = 0; i < hd; ++i) d += qs[i] * h2f(kr[i]);
        d *= k.scale;
        sc[c] = d;
        mx = fmaxf(mx, d);
    }
    mx = block_max(mx, red);
    float sum = 0.0f;
    for (uint32_t c = t; c < n_cells; c += 256) {
        const float e = __expf(sc[c] - mx);
        sc[c] = e;
        sum += e;
    }
    sum = block_sum(sum, red);
    __syncthreads();
    if (t >= hd) return;
    float acc = 0.0f;
    for (uint32_t c = 0; c < n_cells; ++c) acc += sc[c] * h2f(vc[(uint64_t(c) * k.n_head_kv + kvh) * hd + t]);
    const float g = reinterpret_cast<const float*>(k.gate)[qo + t];
    const float ov = acc / sum * sigm(g);
    reinterpret_cast<float*>(k.out)[qo + t] = ov;
    if (k.q8q) {  // hd % 32 == 0: threads >= hd left as whole half-waves
        const uint32_t K = k.n_head * hd, row = uint32_t(qo / K);
        q8_store(ov, uint32_t(qo - uint64_t(row) * K) + t, reinterpret_cast<int8_t*>(k.q8q) + uint64_t(row) * K,
                 reinterpret_cast<float*>(k.q8d) + uint64_t(row) * (K >> 5));
    }
}

// MoE router: softmax over n_expert logits, top n_used (ties -> lower id), weights normalised to sum 1.
extern "C" __global__ __launch_bounds__(256) void vj_q4x_moe_router(RouterKA k) {
    __shared__ float p[256], red[4];
    __shared__ int pick;
    const uint32_t t = threadIdx.x, tok = blockIdx.x;
    const float* lg = reinterpret_cast<const float*>(k.logits) + uint64_t(tok) * k.n_expert;
    int32_t* ids = reinterpret_cast<int32_t*>(k.ids) + tok * k.n_used;
    float* wts = reinterpret_cast<float*>(k.weights) + tok * k.n_used;
    const float l = t < k.n_expert ? lg[t] : -3.0e38f;
    const float mx = block_max(l, red);
    const float e = t < k.n_expert ? __expf(l - mx) : 0.0f;
    const float s = block_sum(e, red);
    p[t] = t < k.n_expert ? e / s : -1.0f;
    __syncthreads();
    float wsum = 0.0f;
    for (uint32_t j = 0; j < k.n_used; ++j) {
        // argmax with lowest index on ties: pack value and index into one comparison per wave
        float v = p[t];
        int idx = int(t);
        for (int d = 32; d > 0; d >>= 1) {
            const float ov = __shfl_xor(v, d, 64);
            const int oi = __shfl_xor(idx, d, 64);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        __shared__ float wv[4];
        __shared__ int wi[4];
        if ((t & 63) == 0) { wv[t >> 6] = v; wi[t >> 6] = idx; }
        __syncthreads();
        if (t == 0) {
            float bv = wv[0];
            int bi = wi[0];
            for (int w = 1; w < 4; ++w)
                if (wv[w] > bv || (wv[w] == bv && wi[w] < bi)) { bv = wv[w]; bi = wi[w]; }
            pick = bi;
            ids[j] = bi;
            wts[j] = bv;
        }
        __syncthreads();
        wsum += p[pick];
        __syncthreads();
        if (t == uint32_t(pick)) p[t] = -1.0f;
        __syncthreads();
    }
    if (t < k.n_used) wts[t] /= wsum;
}

// g[i] = silu(g[i]) * u[i]
template <class KAR = SwigluKA>
__device__ __forceinline__ void vj_q4x_swiglu_d(KAR k, uint32_t bx, uint32_t by, uint32_t gx) {
    const uint32_t i = bx * 256u + threadIdx.x;
    if (i >= k.n) return;
    float* g = reinterpret_cast<float*>(k.g);
    const float v = silu(g[i]) * reinterpret_cast<const float*>(k.u)[i];
    g[i] = v;
    if (k.q8q) q8_store(v, i, reinterpret_cast<int8_t*>(k.q8q), reinterpret_cast<float*>(k.q8d));  // n % 32 == 0
}
extern "C" __global__ __launch_bounds__(256) void vj_q4x_swiglu(SwigluKA k) { vj_q4x_swiglu_d(k, blockIdx.x, blockIdx.y, gridDim.x); }

// out[i] = sum_j w[j] * d[j*E + i] + (shared ? sd[i] * sigmoid(*sg) : 0)
template <class KAR = MoeCombineKA>
__device__ __forceinline__ void vj_q4x_moe_combine_d(KAR k, uint32_t bx, uint32_t by, uint32_t gx) {
    const uint32_t gi = bx * 256u + threadIdx.x;
    if (gi >= k.E * k.m) return;
    const uint32_t t = gi / k.E, i = gi - t * k.E;
    const float* w = reinterpret_cast<const float*>(k.weights) + t * k.n_used;
    const float* d = reinterpret_cast<const float*>(k.d) + uint64_t(t) * k.n_used * k.E;
    float a = 0.0f;
    for (uint32_t j = 0; j < k.n_used; ++j) a += w[j] * d[j * k.E + i];
    if (k.sd) a += reinterpret_cast<const float*>(k.sd)[gi] * sigm(reinterpret_cast<const float*>(k.sg)[t]);
    reinterpret_cast<float*>(k.out)[gi] = a;
}
extern "C" __global__ __launch_bounds__(256) void vj_q4x_moe_combine(MoeCombineKA k) { vj_q4x_moe_combine_d(k, blockIdx.x, blockIdx.y, gridDim.x); }

// PLE block after the gather and the key/value projections; grid = hc (one stream per group), 256 threads.
// gate_s = sigmoid(sgn(s)*sqrt(max(|s|,1e-6))), s = <norm(key_s), norm(res_s)>/sqrt(E); gated = value*gate_s;
// normed = norm(gated)*nconv; conv = silu(sum_k w[k,c] * normed[c, t-(K-1-k)*dil]); res_s += gated + conv.
// hist holds (K-1)*dil earlier normed rows [slot][hc*E], oldest first; updated here.
extern "C" __global__ __launch_bounds__(256) void vj_q4x_ple_post(PlePostKA k) {
    __shared__ float red[4];
    const uint32_t s = blockIdx.x, E = k.E, D = k.E * k.hc, M = k.m ? k.m : 1u;
    const float* nk = reinterpret_cast<const float*>(k.nkey) + s * E;
    const float* nq = reinterpret_cast<const float*>(k.nquery) + s * E;
    const float* nc = reinterpret_cast<const float*>(k.nconv) + s * E;
    float* hist = reinterpret_cast<float*>(k.hist);
    const uint16_t* cw = reinterpret_cast<const uint16_t*>(k.conv_w);
    const uint32_t K = k.K, dil = k.dil, hist_n = (K - 1) * dil;
    for (uint32_t t = 0; t < M; ++t) {
        const float* key = reinterpret_cast<const float*>(k.key) + uint64_t(t) * D + s * E;
        float* res = reinterpret_cast<float*>(k.res) + uint64_t(t) * D + s * E;
        const float* val = reinterpret_cast<const float*>(k.value) + uint64_t(t) * E;
        float a = 0.0f, b = 0.0f;
        for (uint32_t i = threadIdx.x; i < E; i += 256) { a += key[i] * key[i]; b += res[i] * res[i]; }
        a = block_sum(a, red);
        b = block_sum(b, red);
        const float ra = rsqrtf(a / float(E) + k.eps), rb = rsqrtf(b / float(E) + k.eps);
        float dot = 0.0f;
        for (uint32_t i = threadIdx.x; i < E; i += 256) dot += key[i] * ra * nk[i] * res[i] * rb * nq[i];
        dot = block_sum(dot, red) * rsqrtf(float(E));
        const float sg = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);
        const float gate = sigm(sg * sqrtf(fmaxf(fabsf(dot), 1e-6f)));
        float gg = 0.0f;
        for (uint32_t i = threadIdx.x; i < E; i += 256) { const float v = val[i] * gate; gg += v * v; }
        gg = block_sum(gg, red);
        const float rg = rsqrtf(gg / float(E) + k.eps);
        for (uint32_t i = threadIdx.x; i < E; i += 256) {
            const uint32_t ch = s * E + i;
            const float gated = val[i] * gate;
            const float normed = gated * rg * nc[i];
            float acc = 0.0f;
            for (uint32_t kk = 0; kk < K; ++kk) {
                const uint32_t back = (K - 1 - kk) * dil;
                const float xv = back == 0 ? normed : hist[uint64_t(hist_n - back) * D + ch];
                acc += h2f(cw[uint64_t(ch) * K + kk]) * xv;
            }
            for (uint32_t sl = 0; sl + 1 < hist_n; ++sl) hist[uint64_t(sl) * D + ch] = hist[uint64_t(sl + 1) * D + ch];
            hist[uint64_t(hist_n - 1) * D + ch] = normed;
            if (k.rec && t + 1 < M) {
                float* r = reinterpret_cast<float*>(k.rec) + uint64_t(t) * hist_n * D;
                for (uint32_t sl = 0; sl < hist_n; ++sl) r[uint64_t(sl) * D + ch] = hist[uint64_t(sl) * D + ch];
            }
            res[i] += gated + silu(acc);
        }
        __syncthreads();
    }
}

// out[t] = {argmax (lowest id on ties), max} of row t; grid = rows, 256 threads
extern "C" __global__ __launch_bounds__(256) void vj_q4x_argmax(ArgmaxKA k) {
    __shared__ float wv[4];
    __shared__ int wi[4];
    const float* x = reinterpret_cast<const float*>(k.x) + uint64_t(blockIdx.x) * k.stride;
    float v = -3.0e38f;
    int idx = 0x7fffffff;
    for (uint32_t i = threadIdx.x; i < k.n; i += 256) {
        const float xv = x[i];
        if (xv > v) { v = xv; idx = int(i); }
    }
    for (int d = 32; d > 0; d >>= 1) {
        const float ov = __shfl_xor(v, d, 64);
        const int oi = __shfl_xor(idx, d, 64);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if ((threadIdx.x & 63) == 0) { wv[threadIdx.x >> 6] = v; wi[threadIdx.x >> 6] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = wv[0];
        int bi = wi[0];
        for (int w = 1; w < 4; ++w)
            if (wv[w] > bv || (wv[w] == bv && wi[w] < bi)) { bv = wv[w]; bi = wi[w]; }
        reinterpret_cast<int32_t*>(k.out)[2 * blockIdx.x] = bi;
        reinterpret_cast<float*>(k.out)[2 * blockIdx.x + 1] = bv;
    }
}

// ---- DP4A path ---------------------------------------------------------------------------------------------------
template <class KAR = QuantQ8KA>
__device__ __forceinline__ void vj_q4x_quant_q8_d(KAR k, uint32_t bx, uint32_t by, uint32_t gx) {
    const uint32_t r = by, i = bx * 256u + threadIdx.x;
    if (r >= k.rows) return;
    const float* x = reinterpret_cast<const float*>(k.x) + uint64_t(r) * k.x_stride;
    const float v = i < k.K ? x[i] : 0.0f;
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float dd = amax / 127.0f, id = dd != 0.0f ? 1.0f / dd : 0.0f;
    if (i >= k.K) return;
    reinterpret_cast<int8_t*>(k.q)[uint64_t(r) * k.q_stride + i] = static_cast<int8_t>(roundf(v * id));
    if ((i & 31u) == 0u) {
        const _Float16 dh = static_cast<_Float16>(dd);
        reinterpret_cast<float*>(k.d)[uint64_t(r) * k.d_stride + (i >> 5)] = static_cast<float>(dh);
    }
}
extern "C" __global__ __launch_bounds__(256) void vj_q4x_quant_q8(QuantQ8KA k) { vj_q4x_quant_q8_d(k, blockIdx.x, blockIdx.y, gridDim.x); }

namespace {
__device__ __forceinline__ int32_t sdot4(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
template <uint32_t M>
__device__ __forceinline__ void gemv_q8_rows(const GemvQ8KA& k, uint32_t G, uint32_t lr, uint32_t row, uint32_t slot) {
    const uint64_t base_row = k.ids ? uint64_t(reinterpret_cast<const int32_t*>(k.ids)[slot]) * k.rows : 0;
    const uint32_t xslot = k.ids ? (k.x_group ? slot / k.x_group : slot) : slot;
    const uint64_t grow = base_row + row;
    const uint4* w4 = reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(k.wq) + grow * k.cols);
    const uint16_t* wd = reinterpret_cast<const uint16_t*>(k.wd) + grow * (k.cols >> 5);
    const int8_t* xq = reinterpret_cast<const int8_t*>(k.xq) + uint64_t(xslot) * k.xq_stride;
    const float* xd = reinterpret_cast<const float*>(k.xd) + uint64_t(xslot) * k.xd_stride;
    const uint32_t n16 = k.cols >> 4;
    float acc[M];
#pragma unroll
    for (uint32_t t = 0; t < M; ++t) acc[t] = 0.0f;
#pragma unroll(M == 1 ? 4 : 1)  // more loads in flight for decode; M > 1 is VGPR-bound (stream gate <= 48)
    for (uint32_t i = lr; i < n16; i += G) {
        const uint4 w = w4[i];
        _Float16 wh;
        const uint16_t wbits = wd[i >> 1];
        __builtin_memcpy(&wh, &wbits, 2);
        const float ws = static_cast<float>(wh);
#pragma unroll
        for (uint32_t t = 0; t < M; ++t) {
            const uint4 x = reinterpret_cast<const uint4*>(xq + uint64_t(t) * k.xq_stride)[i];
            const int32_t dp = sdot4(w.w, x.w, sdot4(w.z, x.z, sdot4(w.y, x.y, sdot4(w.x, x.x, 0))));
            acc[t] = fmaf(ws * xd[uint64_t(t) * k.xd_stride + (i >> 1)], static_cast<float>(dp), acc[t]);
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < M; ++t) {
        float a = acc[t];
        for (uint32_t o = G >> 1; o > 0; o >>= 1) a += __shfl_xor(a, int(o), 64);
        if (lr == 0) {
            float* y = reinterpret_cast<float*>(k.y) + uint64_t(slot + t) * k.y_stride + row;
            *y = k.accumulate ? *y + a * k.scale : a * k.scale;
        }
    }
}
} // namespace

// Grid (ceil(rows / (4 * 64 / G)), slots), 256 threads; G = lanes per row = min(64, cols / 16).
template <class KAR = GemvQ8KA>
__device__ __forceinline__ void vj_q4x_gemv_q8_d(KAR k, uint32_t bx, uint32_t by, uint32_t gx) {
    const uint32_t n16 = k.cols >> 4;
    // lanes per row: host override in k.pad (16/32/64; fewer lanes = more independent loads per lane)
    const uint32_t G = k.pad ? k.pad : (n16 >= 64u ? 64u : (n16 >= 32u ? 32u : 16u));
    const uint32_t rpw = 64u / G, lane = threadIdx.x & 63u;
    const uint32_t row = (bx * 4u + (threadIdx.x >> 6)) * rpw + lane / G;
    if (row >= k.rows) return;  // whole sub-groups exit together: the shuffle partners share the row
    const uint32_t lr = lane & (G - 1u), slot = by;
    const uint32_t M = k.ids ? 1u : (k.m ? k.m : 1u);
    switch (M) {
        case 1: gemv_q8_rows<1>(k, G, lr, row, slot); break;
        case 2: gemv_q8_rows<2>(k, G, lr, row, slot); break;
        case 3: gemv_q8_rows<3>(k, G, lr, row, slot); break;
        default: gemv_q8_rows<4>(k, G, lr, row, slot); break;
    }
}
extern "C" __global__ __launch_bounds__(256) void vj_q4x_gemv_q8(GemvQ8KA k) { vj_q4x_gemv_q8_d(k, blockIdx.x, blockIdx.y, gridDim.x); }

// ---- K-quant / IQ4_NL GEMV (GGUF blocks read in place, q8 activations, v_dot4) ----------------------------------
// One lane per 32-element sub-block per iteration; lanes per row G = min(64, cols / 32). Types: Q4_K 12, Q5_K 13,
// Q6_K 14, IQ4_NL 20 (ggml block layouts). Weight value = d*sc*q - dmin*m (Q4_K/Q5_K), d*sc16*(q-32) (Q6_K),
// d*kvalues[q] (IQ4_NL). Kernarg: GemvQ8KA with pad = ggml type id; wd unused; wq = raw blocks, row_bytes from type.
namespace {
__constant__ int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ float half_at(const uint8_t* p) {
    uint16_t b = uint16_t(p[0] | (uint16_t(p[1]) << 8));
    _Float16 h;
    __builtin_memcpy(&h, &b, 2);
    return static_cast<float>(h);
}
__device__ __forceinline__ uint32_t u32_at(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
__device__ __forceinline__ void scale_min_k4(uint32_t j, const uint8_t* q, uint32_t& sc, uint32_t& m) {
    if (j < 4) {
        sc = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        sc = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}
__device__ __forceinline__ uint32_t kq_row_bytes(uint32_t type, uint32_t cols) {
    switch (type) {
        case 12: return cols / 256u * 144u;
        case 13: return cols / 256u * 176u;
        case 14: return cols / 256u * 210u;
        default: return cols / 32u * 18u;  // IQ4_NL
    }
}

// contribution of sub-block `sb` of a row (type TY) against 8 words of q8 activations (xw) with scale xs
template <uint32_t TY>
__device__ __forceinline__ float kq_sub(const uint8_t* row, uint32_t sb, const uint32_t* __restrict__ xw, float xs) {
    if constexpr (TY == 20) {  // IQ4_NL: block of 32 = 18 bytes
        const uint8_t* b = row + uint64_t(sb) * 18u;
        int32_t acc = 0;
#pragma unroll 2
        for (int w = 0; w < 4; ++w) {  // elements 4w..4w+3 (low nibbles) and 16+4w.. (high nibbles)
            const uint32_t q = u32_at(b + 2 + 4 * w);
            uint32_t lo = 0, hi = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t byte = (q >> (8 * e)) & 0xFFu;
                lo |= uint32_t(uint8_t(kIq4nl[byte & 0xFu])) << (8 * e);
                hi |= uint32_t(uint8_t(kIq4nl[byte >> 4])) << (8 * e);
            }
            acc = sdot4(lo, xw[w], acc);
            acc = sdot4(hi, xw[4 + w], acc);
        }
        return half_at(b) * xs * float(acc);
    } else if constexpr (TY == 14) {  // Q6_K: ql[128] qh[64] scales[16] d
        const uint32_t sbk = sb >> 3, sub = sb & 7u;
        const uint8_t* b = row + uint64_t(sbk) * 210u;
        const uint32_t h = sub >> 2, kk = sub & 3u;
        const uint8_t* ql = b + 64u * h + (kk & 1u) * 32u;
        const uint8_t* qh = b + 128u + 32u * h;
        const uint32_t nsh = (kk >= 2u) ? 4u : 0u, hsh = 2u * kk;
        int32_t s0 = 0, s1 = 0, x0 = 0, x1 = 0;
#pragma unroll 2
        for (int w = 0; w < 4; ++w) {
            const uint32_t v0 = ((u32_at(ql + 4 * w) >> nsh) & 0x0F0F0F0Fu) | (((u32_at(qh + 4 * w) >> hsh) & 0x03030303u) << 4);
            const uint32_t v1 = ((u32_at(ql + 16 + 4 * w) >> nsh) & 0x0F0F0F0Fu) | (((u32_at(qh + 16 + 4 * w) >> hsh) & 0x03030303u) << 4);
            s0 = sdot4(v0, xw[w], s0);
            x0 = sdot4(0x01010101u, xw[w], x0);
            s1 = sdot4(v1, xw[4 + w], s1);
            x1 = sdot4(0x01010101u, xw[4 + w], x1);
        }
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192u + 8u * h + 2u * kk);
        return half_at(b + 208u) * xs * (float(sc[0]) * float(s0 - 32 * x0) + float(sc[1]) * float(s1 - 32 * x1));
    } else {  // Q4_K (12) / Q5_K (13): d dmin scales[12] (qh[32] for Q5_K) qs[128]
        const uint32_t sbk = sb >> 3, sub = sb & 7u;
        const uint8_t* b = row + uint64_t(sbk) * (TY == 12 ? 144u : 176u);
        uint32_t sc, m;
        scale_min_k4(sub, b + 4, sc, m);
        const uint8_t* qs = b + (TY == 12 ? 16u : 48u) + 32u * (sub >> 1);
        const uint32_t nsh = (sub & 1u) * 4u;
        int32_t acc = 0, sumx = 0;
#pragma unroll 2
        for (int w = 0; w < 8; ++w) {
            uint32_t v = (u32_at(qs + 4 * w) >> nsh) & 0x0F0F0F0Fu;
            if constexpr (TY == 13) v |= ((u32_at(b + 16u + 4 * w) >> sub) & 0x01010101u) << 4;
            acc = sdot4(v, xw[w], acc);
            sumx = sdot4(0x01010101u, xw[w], sumx);
        }
        return xs * (half_at(b) * float(sc) * float(acc) - half_at(b + 2) * float(m) * float(sumx));
    }
}

template <uint32_t TY, uint32_t M>
__device__ __forceinline__ void gemv_kq_rows(const GemvQ8KA& k, uint32_t G, uint32_t lr, uint32_t row, uint32_t slot) {
    const uint32_t rb = TY == 12 ? k.cols / 256u * 144u : TY == 13 ? k.cols / 256u * 176u
                      : TY == 14 ? k.cols / 256u * 210u : k.cols / 32u * 18u;
    const uint64_t base_row = k.ids ? uint64_t(reinterpret_cast<const int32_t*>(k.ids)[slot]) * k.rows : 0;
    const uint32_t xslot = k.ids ? (k.x_group ? slot / k.x_group : slot) : slot;
    const uint8_t* rowp = reinterpret_cast<const uint8_t*>(k.wq) + (base_row + row) * uint64_t(rb);
    const int8_t* xq = reinterpret_cast<const int8_t*>(k.xq) + uint64_t(xslot) * k.xq_stride;
    const float* xd = reinterpret_cast<const float*>(k.xd) + uint64_t(xslot) * k.xd_stride;
    const uint32_t nsb = k.cols >> 5;
    float acc[M];
#pragma unroll
    for (uint32_t t = 0; t < M; ++t) acc[t] = 0.0f;
    for (uint32_t sb = lr; sb < nsb; sb += G) {
#pragma unroll
        for (uint32_t t = 0; t < M; ++t) {
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(xq + uint64_t(t) * k.xq_stride + sb * 32u);
            acc[t] += kq_sub<TY>(rowp, sb, xw, xd[uint64_t(t) * k.xd_stride + sb]);
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < M; ++t) {
        float a = acc[t];
        for (uint32_t o = G >> 1; o > 0; o >>= 1) a += __shfl_xor(a, int(o), 64);
        if (lr == 0) {
            float* y = reinterpret_cast<float*>(k.y) + uint64_t(slot + t) * k.y_stride + row;
            *y = k.accumulate ? *y + a * k.scale : a * k.scale;
        }
    }
}

template <uint32_t TY>
__device__ __forceinline__ void gemv_kq(const GemvQ8KA& k) {
    const uint32_t nsb = k.cols >> 5;
    const uint32_t G = nsb >= 64u ? 64u : (nsb >= 32u ? 32u : 16u);
    const uint32_t rpw = 64u / G, lane = threadIdx.x & 63u;
    const uint32_t row = (blockIdx.x * 4u + (threadIdx.x >> 6)) * rpw + lane / G;
    if (row >= k.rows) return;
    // one token per slot (VGPR gate): multi-token dense calls launch one slot per token instead
    gemv_kq_rows<TY, 1>(k, G, lane & (G - 1u), row, blockIdx.y);
}
} // namespace

// One kernel per block format (code size / VGPR gate). Grid (ceil(rows / (4 * 64 / G)), slots), 256 threads.
extern "C" __global__ __launch_bounds__(256) void vj_q4x_gemv_q4k(GemvQ8KA k) { gemv_kq<12>(k); }
extern "C" __global__ __launch_bounds__(256) void vj_q4x_gemv_q5k(GemvQ8KA k) { gemv_kq<13>(k); }
extern "C" __global__ __launch_bounds__(256) void vj_q4x_gemv_q6k(GemvQ8KA k) { gemv_kq<14>(k); }
extern "C" __global__ __launch_bounds__(256) void vj_q4x_gemv_iq4nl(GemvQ8KA k) { gemv_kq<20>(k); }

// VJ_Q4_TIMELINE: one-thread stamp of the GPU constant clock (100 MHz on gfx906) after each dispatch
extern "C" __global__ __launch_bounds__(64) void vj_q4x_stamp(StampKA k) {
    if (threadIdx.x == 0) reinterpret_cast<uint64_t*>(k.buf)[k.idx] = __builtin_amdgcn_s_memrealtime();
}

// ---- --hbm-probe: HBM2 streaming-read probe (diagnostic) ---------------------------------------------------------
// mode & 0xF == 0: persistent grid-stride stream, `unroll` 16-byte loads in flight per lane before use.
// mode & 0xF == 1: GEMV-shaped: one wave per row of row_bytes (<= 8192) at row pitch `pitch`, all loads issued
//                  before use, wave exits after its row (like vj_q4x_gemv_q8 at M = 1).
// mode & 0x10: non-temporal loads (glc slc). out[blockIdx.x] = xor of everything read (keeps the loads alive).
namespace {
template <bool NT>
__device__ __forceinline__ uint4 ld16(const uint4* p) {
    if constexpr (NT) {
        typedef unsigned int v4u __attribute__((ext_vector_type(4)));
        const v4u v = __builtin_nontemporal_load(reinterpret_cast<const v4u*>(p));
        return uint4{v.x, v.y, v.z, v.w};
    } else {
        return *p;
    }
}
template <uint32_t U, bool NT>
__device__ __forceinline__ uint32_t bw_stream(const BwKA& k) {
    const uint4* b = reinterpret_cast<const uint4*>(k.base);
    const uint64_t n = k.bytes / 16u, stride = uint64_t(gridDim.x) * 256u;
    uint32_t acc = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * 256u + threadIdx.x; i < n; i += stride * U) {
        uint4 v[U];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) v[u] = (i + u * stride < n) ? ld16<NT>(b + i + u * stride) : uint4{0, 0, 0, 0};
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    return acc;
}
template <bool NT>
__device__ __forceinline__ uint32_t bw_rows(const BwKA& k) {
    const uint64_t rows = k.bytes / k.pitch;
    const uint64_t row = uint64_t(blockIdx.x) * 4u + (threadIdx.x >> 6);
    if (row >= rows) return 0;
    const uint4* r = reinterpret_cast<const uint4*>(k.base + row * k.pitch);
    const uint32_t lane = threadIdx.x & 63u, steps = k.row_bytes / 1024u;
    uint4 v[8];
#pragma unroll
    for (uint32_t s = 0; s < 8; ++s) v[s] = s < steps ? ld16<NT>(r + s * 64u + lane) : uint4{0, 0, 0, 0};
    uint32_t acc = 0;
#pragma unroll
    for (uint32_t s = 0; s < 8; ++s) acc ^= v[s].x ^ v[s].y ^ v[s].z ^ v[s].w;
    return acc;
}
} // namespace

extern "C" __global__ __launch_bounds__(256) void vj_q4x_bw_read(BwKA k) {
    const bool nt = (k.mode & 0x10u) != 0;
    uint32_t acc = 0;
    if ((k.mode & 0xFu) == 1u) {
        acc = nt ? bw_rows<true>(k) : bw_rows<false>(k);
    } else {
        switch (k.unroll) {
            case 1: acc = nt ? bw_stream<1, true>(k) : bw_stream<1, false>(k); break;
            case 2: acc = nt ? bw_stream<2, true>(k) : bw_stream<2, false>(k); break;
            case 4: acc = nt ? bw_stream<4, true>(k) : bw_stream<4, false>(k); break;
            default: acc = nt ? bw_stream<8, true>(k) : bw_stream<8, false>(k); break;
        }
    }
    acc ^= __shfl_xor(acc, 1, 64);
    if (threadIdx.x == 0) reinterpret_cast<uint32_t*>(k.out)[blockIdx.x] = acc;
}

// ---- two-stage argmax (exact: lowest index on ties, NaN never wins) ------------------------------------------------
// Stage 1: grid (P, rows), 256 threads; WG p scans [p*chunk, min(n, (p+1)*chunk)) with 4-wide loads and writes
// {max, idx} to part[row * P + p]. Stage 2: grid rows, 256 threads; reduces the P partials -> out[2*row] = idx,
// out[2*row+1] = max (bit pattern of the float), the same layout as vj_q4x_argmax.
namespace {
__device__ __forceinline__ void amax_merge(float& v, int& i, float ov, int oi) {
    if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
}
__device__ __forceinline__ void amax_block(float& v, int& idx, float* wv, int* wi) {
    for (int d = 32; d > 0; d >>= 1) amax_merge(v, idx, __shfl_xor(v, d, 64), __shfl_xor(idx, d, 64));
    if ((threadIdx.x & 63) == 0) { wv[threadIdx.x >> 6] = v; wi[threadIdx.x >> 6] = idx; }
    __syncthreads();
    if (threadIdx.x == 0)
        for (int w = 1; w < 4; ++w) amax_merge(v, idx, wv[w], wi[w]);
}
} // namespace

extern "C" __global__ __launch_bounds__(256) void vj_q4x_argmax_part(ArgmaxPartKA k) {
    __shared__ float wv[4];
    __shared__ int wi[4];
    const float* x = reinterpret_cast<const float*>(k.x) + uint64_t(blockIdx.y) * k.stride;
    const uint32_t b = blockIdx.x * k.chunk, e = min(k.n, b + k.chunk);
    float v = -3.0e38f;
    int idx = 0x7fffffff;
    // chunk is a multiple of 1024 and x rows are 16-byte aligned when stride % 4 == 0: 4-wide main loop
    uint32_t i = b + threadIdx.x * 4u;
    if ((k.stride & 3u) == 0u) {
        for (; i + 3u < e; i += 1024u) {
            const float4 q = *reinterpret_cast<const float4*>(x + i);
            if (q.x > v) { v = q.x; idx = int(i); }
            if (q.y > v) { v = q.y; idx = int(i + 1); }
            if (q.z > v) { v = q.z; idx = int(i + 2); }
            if (q.w > v) { v = q.w; idx = int(i + 3); }
        }
    }
    for (; i < e; ++i) {  // tail (or unaligned rows): this thread's remaining elements of its 4-group, in order
        const uint32_t g0 = i;
        for (uint32_t j = g0; j < min(e, g0 + 4u); ++j)
            if (x[j] > v) { v = x[j]; idx = int(j); }
        i = g0 + 1023u;  // next 4-group of this thread (loop adds 1)
    }
    amax_block(v, idx, wv, wi);
    if (threadIdx.x == 0) {
        float* p = reinterpret_cast<float*>(k.part) + (uint64_t(blockIdx.y) * gridDim.x + blockIdx.x) * 2u;
        p[0] = v;
        reinterpret_cast<int32_t*>(p)[1] = idx;
    }
}

extern "C" __global__ __launch_bounds__(256) void vj_q4x_argmax_reduce(ArgmaxRedKA k) {
    __shared__ float wv[4];
    __shared__ int wi[4];
    const float* p = reinterpret_cast<const float*>(k.part) + uint64_t(blockIdx.x) * k.parts * 2u;
    float v = -3.0e38f;
    int idx = 0x7fffffff;
    for (uint32_t i = threadIdx.x; i < k.parts; i += 256u)
        amax_merge(v, idx, p[2u * i], reinterpret_cast<const int32_t*>(p)[2u * i + 1u]);
    amax_block(v, idx, wv, wi);
    if (threadIdx.x == 0) {
        reinterpret_cast<int32_t*>(k.out)[2 * blockIdx.x] = idx;
        reinterpret_cast<float*>(k.out)[2 * blockIdx.x + 1] = v;
    }
}

// ---- fused hyper-connection mixer (3 dispatches instead of 7; bit-identical to the unfused DP4A path) ------------
// vj_q4x_hc_rmsq: rms_groups + q8 quantization, distributed: grid (D / 256, m), 256 threads. Workgroup (b, t) owns
// elements [256 b, 256 b + 256) of token t; it recomputes its stream's rms scale with the exact vj_q4x_rms_groups
// reduction, writes xn and the q8 activations (layout of vj_q4x_quant_q8: q row stride D, d row stride D / 32).
template <class KAR = HcRmsqKA>
__device__ __forceinline__ void vj_q4x_hc_rmsq_d(KAR k, uint32_t bx, uint32_t by, uint32_t gx) {
    __shared__ float red[4];
    const uint32_t E = k.E, D = E * k.H, t = by, tid = threadIdx.x;
    const uint32_t i = bx * 256u + tid, s = (bx * 256u) / E;
    const float* x = reinterpret_cast<const float*>(k.res) + uint64_t(t) * D + uint64_t(s) * E;
    const float xi = reinterpret_cast<const float*>(k.res)[uint64_t(t) * D + i];
    const float wi = reinterpret_cast<const float*>(k.normw)[i];
    float ss = 0.0f;
    for (uint32_t j = tid; j < E; j += 256u) ss += x[j] * x[j];
    ss = block_sum(ss, red);
    const float sc = rsqrtf(ss / float(E) + k.eps);
    const float v = xi * sc * wi;
    reinterpret_cast<float*>(k.xn)[uint64_t(t) * D + i] = v;
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float dd = amax / 127.0f, id = dd != 0.0f ? 1.0f / dd : 0.0f;
    reinterpret_cast<int8_t*>(k.xq)[uint64_t(t) * D + i] = static_cast<int8_t>(roundf(v * id));
    if ((i & 31u) == 0u)
        reinterpret_cast<float*>(k.xd)[uint64_t(t) * (D >> 5) + (i >> 5)] = static_cast<float>(static_cast<_Float16>(dd));
}
extern "C" __global__ __launch_bounds__(256) void vj_q4x_hc_rmsq(HcRmsqKA k) { vj_q4x_hc_rmsq_d(k, blockIdx.x, blockIdx.y, gridDim.x); }

// vj_q4x_hc_down: down_inject GEMV (planar VJ_Q8_DP4A, 64 lanes per row, vj_q4x_gemv_q8's per-lane order) + scale +
// SiLU on rows < nsilu (vj_q4x_scale_silu). Grid ceil(rows / 4), 256 threads, one wave per row.
namespace {
template <uint32_t M>
__device__ __forceinline__ void hc_down_dot(const HcDownKA& k, uint32_t row, uint32_t lr) {
    const uint32_t D = k.D, n16 = D >> 4, nb = D >> 5;
    const uint4* w4 = reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(k.wq) + uint64_t(row) * D);
    const uint16_t* wd = reinterpret_cast<const uint16_t*>(k.wd) + uint64_t(row) * nb;
    const int8_t* xq = reinterpret_cast<const int8_t*>(k.xq);
    const float* xd = reinterpret_cast<const float*>(k.xd);
    float acc[M];
#pragma unroll
    for (uint32_t t = 0; t < M; ++t) acc[t] = 0.0f;
#pragma unroll(M == 1 ? 4 : 1)
    for (uint32_t i = lr; i < n16; i += 64u) {
        const uint4 w = w4[i];
        _Float16 wh;
        const uint16_t wbits = wd[i >> 1];
        __builtin_memcpy(&wh, &wbits, 2);
        const float ws = static_cast<float>(wh);
#pragma unroll
        for (uint32_t t = 0; t < M; ++t) {
            const uint4 x = reinterpret_cast<const uint4*>(xq + uint64_t(t) * D)[i];
            const int32_t dp = sdot4(w.w, x.w, sdot4(w.z, x.z, sdot4(w.y, x.y, sdot4(w.x, x.x, 0))));
            acc[t] = fmaf(ws * xd[uint64_t(t) * nb + (i >> 1)], static_cast<float>(dp), acc[t]);
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < M; ++t) {
        float a = acc[t];
        for (uint32_t o = 32; o > 0; o >>= 1) a += __shfl_xor(a, int(o), 64);
        if (lr == 0) {
            float v = a * k.scale;
            v = v * 1.0f;  // vj_q4x_scale_silu applies its scale (1.0) before the SiLU
            if (row < k.nsilu) v = silu(v);
            reinterpret_cast<float*>(k.li)[uint64_t(t) * k.rows + row] = v;
        }
    }
}
} // namespace

template <class KAR = HcDownKA>
__device__ __forceinline__ void vj_q4x_hc_down_d(KAR k, uint32_t bx, uint32_t by, uint32_t gx) {
    const uint32_t row = bx * 4u + (threadIdx.x >> 6);
    if (row >= k.rows) return;
    const uint32_t lr = threadIdx.x & 63u;
    switch (k.m) {
        case 1: hc_down_dot<1>(k, row, lr); break;
        case 2: hc_down_dot<2>(k, row, lr); break;
        case 3: hc_down_dot<3>(k, row, lr); break;
        default: hc_down_dot<4>(k, row, lr); break;
    }
}
// Reference (pre-staging) dispatch of the same GEMV, kept for in-process A/B (VJ_Q4_VAR bit 0 = 0).
extern "C" __global__ __launch_bounds__(256) void vj_q4x_hc_down_ref(HcDownKA k) {
    vj_q4x_hc_down_d(k, blockIdx.x, blockIdx.y, gridDim.x);
}
// Standalone kernel, m == 1: the q8 activation row (D <= 8192) is staged in LDS once per workgroup and each lane issues
// 4 iterations of weight loads (MUBUF, one offset VGPR) before consuming them, instead of one dependent global round
// trip per iteration. Same per-lane accumulation order as hc_down_dot<1> (bit-identical). The super-kernel
// interpreters keep vj_q4x_hc_down_d (no register headroom there).
extern "C" __global__ __launch_bounds__(256) void vj_q4x_hc_down(HcDownKA k) {
    __shared__ uint4 sx[512];
    __shared__ float sxd[256];
    const uint32_t D = k.D;
    if (k.m != 1 || D > 8192u || (D & 1023u) != 0u) {
        vj_q4x_hc_down_d(k, blockIdx.x, blockIdx.y, gridDim.x);
        return;
    }
    const uint32_t tid = threadIdx.x, n16 = D >> 4, nb = D >> 5;
    {
        const auto x4 = gp<uint4>(k.xq);
        const auto xd = gp<float>(k.xd);
        for (uint32_t i = tid; i < n16; i += 256u) sx[i] = x4[i];
        for (uint32_t i = tid; i < nb; i += 256u) sxd[i] = xd[i];
    }
    __syncthreads();
    const uint32_t row = blockIdx.x * 4u + (tid >> 6), lr = tid & 63u;
    if (row >= k.rows) return;
    const __amdgpu_buffer_rsrc_t rw = brsrc(k.wq + uint64_t(row) * D), rd = brsrc(k.wd + uint64_t(row) * nb * 2u);
    float acc = 0.0f;
    for (uint32_t i0 = lr; i0 < n16; i0 += 256u) {  // n16 % 256 == 0: 4 full iterations per batch
        uint4 w[4];
        uint16_t wb[4];
        const uint32_t o16 = i0 * 16u, oh = (i0 >> 1) * 2u;
#pragma unroll
        for (uint32_t u = 0; u < 4u; ++u) {
            w[u] = bld4(rw, o16 + 1024u * u);
            wb[u] = __builtin_amdgcn_raw_buffer_load_b16(rd, oh + 64u * u, 0, 0);
        }
        __builtin_amdgcn_sched_barrier(0);  // keep the 8 loads in flight together
#pragma unroll
        for (uint32_t u = 0; u < 4u; ++u) {
            const uint32_t i = i0 + 64u * u;
            _Float16 wh;
            __builtin_memcpy(&wh, &wb[u], 2);
            const float ws = static_cast<float>(wh);
            const uint4 x = sx[i];
            const int32_t dp = sdot4(w[u].w, x.w, sdot4(w[u].z, x.z, sdot4(w[u].y, x.y, sdot4(w[u].x, x.x, 0))));
            acc = fmaf(ws * sxd[i >> 1], static_cast<float>(dp), acc);
        }
    }
    for (uint32_t o = 32; o > 0; o >>= 1) acc += __shfl_xor(acc, int(o), 64);
    if (lr == 0) {
        float v = acc * k.scale;
        v = v * 1.0f;
        if (row < k.nsilu) v = silu(v);
        reinterpret_cast<float*>(k.li)[row] = v;
    }
}

// vj_q4x_hc_post: q8 quantization of li[:, 0:K] (in LDS) + up GEMV (planar VJ_Q8_DP4A, 16 lanes per row as
// vj_q4x_gemv_q8 picks for K = 256) for the 4 stream rows of 4 channels + hc_mix_out epilogue. The weight row and
// the xn values are loaded before the quantization so their latency overlaps it. Grid E / 4, 256 threads.
template <class KAR = HcPostKA>
__device__ __forceinline__ void vj_q4x_hc_post_d(KAR k, uint32_t bx, uint32_t by, uint32_t gx) {
    __shared__ __attribute__((aligned(16))) int8_t sq[4 * 256];
    __shared__ float sd[4 * 8];
    __shared__ float sg[4 * 16];
    const uint32_t E = k.E, K = k.K, M = k.m, tid = threadIdx.x;
    const uint32_t r = tid >> 4, lr = tid & 15u;  // 16 rows of this WG, 16 lanes each (K = 256: one 16-byte load)
    const uint32_t ch = bx * 4u + (r >> 2), s = r & 3u;
    const uint32_t row = s * E + ch, nb = K >> 5;
    const uint4 w = reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(k.wq) + uint64_t(row) * K)[lr];
    const uint16_t wbits = reinterpret_cast<const uint16_t*>(k.wd)[uint64_t(row) * nb + (lr >> 1)];
    float xnv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (tid < 4u * M) {
        const uint32_t t = tid >> 2, c = bx * 4u + (tid & 3u);
        const float* xn = reinterpret_cast<const float*>(k.xn) + uint64_t(t) * 4u * E;
        for (uint32_t q = 0; q < 4u; ++q) xnv[q] = xn[q * E + c];
    }
    const float* li = reinterpret_cast<const float*>(k.li);
    for (uint32_t t = 0; t < M; ++t) {  // identical to vj_q4x_quant_q8 on this row (K <= 256)
        const float v = tid < K ? li[uint64_t(t) * k.li_stride + tid] : 0.0f;
        float amax = fabsf(v);
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
        const float dd = amax / 127.0f, id = dd != 0.0f ? 1.0f / dd : 0.0f;
        if (tid < K) {
            sq[t * K + tid] = static_cast<int8_t>(roundf(v * id));
            if ((tid & 31u) == 0u) sd[t * nb + (tid >> 5)] = static_cast<float>(static_cast<_Float16>(dd));
        }
    }
    __syncthreads();
    _Float16 wh;
    __builtin_memcpy(&wh, &wbits, 2);
    const float ws = static_cast<float>(wh);
    for (uint32_t t = 0; t < M; ++t) {
        const uint4 x = reinterpret_cast<const uint4*>(sq + t * K)[lr];
        const int32_t dp = sdot4(w.w, x.w, sdot4(w.z, x.z, sdot4(w.y, x.y, sdot4(w.x, x.x, 0))));
        float a = fmaf(ws * sd[t * nb + (lr >> 1)], static_cast<float>(dp), 0.0f);
        for (uint32_t o = 8; o > 0; o >>= 1) a += __shfl_xor(a, int(o), 64);
        if (lr == 0) sg[t * 16u + r] = a * 1.0f;  // up GEMV scale 1.0
    }
    __syncthreads();
    if (tid < 4u * M) {  // hc_mix_out: out[c] = mean_s xn[s*E + c] * sigmoid(gate[s*E + c])
        const uint32_t t = tid >> 2, c4 = tid & 3u, c = bx * 4u + c4;
        float a = 0.0f;
        for (uint32_t q = 0; q < 4u; ++q) a += xnv[q] * sigm(sg[t * 16u + c4 * 4u + q]);
        reinterpret_cast<float*>(k.out)[uint64_t(t) * E + c] = a / float(4u);
    }
}
extern "C" __global__ __launch_bounds__(256) void vj_q4x_hc_post(HcPostKA k) { vj_q4x_hc_post_d(k, blockIdx.x, blockIdx.y, gridDim.x); }

// ---- fused MoE front (bottleneck #2): 8 dispatches per layer -> 2, bit-identical to the unfused DP4A path -------
// vj_q4x_moe_a, segments by blockIdx.x: [quant cur -> xq/xd (vj_q4x_quant_q8 layout)] [router F32 logits, one wave
// per row, vj_q4x_gemv arithmetic] [shared-expert gate scalar (F32, 1 row)].
template <class KAR = MoeAKA>
__device__ __forceinline__ void vj_q4x_moe_a_d(KAR k, uint32_t bx, uint32_t by, uint32_t gx) {
    const uint32_t tid = threadIdx.x, E = k.E;
    if (bx < k.quant_wgs) {
        const uint32_t per = E / 256u, t = bx / per, i = (bx - t * per) * 256u + tid;
        const float v = reinterpret_cast<const float*>(k.cur)[uint64_t(t) * E + i];
        float amax = fabsf(v);
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
        const float dd = amax / 127.0f, id = dd != 0.0f ? 1.0f / dd : 0.0f;
        reinterpret_cast<int8_t*>(k.xq)[uint64_t(t) * E + i] = static_cast<int8_t>(roundf(v * id));
        if ((i & 31u) == 0u)
            reinterpret_cast<float*>(k.xd)[uint64_t(t) * (E >> 5) + (i >> 5)] = static_cast<float>(static_cast<_Float16>(dd));
        return;
    }
    const bool router = bx < k.quant_wgs + k.router_wgs;
    const uint32_t r = router ? (bx - k.quant_wgs) * 4u + (tid >> 6) : (tid >> 6);
    if (r >= (router ? k.ne : 1u)) return;
    GemvKA g{};
    g.w = router ? k.rw : k.shw;
    g.x = k.cur;
    g.y = router ? k.rl : k.sg;
    g.rows = router ? k.ne : 1u;
    g.cols = E;
    g.type = kTypeF32;
    g.row_bytes = E * 4u;
    g.x_stride = E;
    g.y_stride = router ? k.ne : 1u;
    g.scale = 1.0f;
    g.m = k.m;
    const uint8_t* row = reinterpret_cast<const uint8_t*>(g.w) + uint64_t(r) * g.row_bytes;
    const float* x = reinterpret_cast<const float*>(k.cur);
    switch (k.m) {
        case 1: gemv_m<1>(g, row, x, 0, r); break;
        case 2: gemv_m<2>(g, row, x, 0, r); break;
        case 3: gemv_m<3>(g, row, x, 0, r); break;
        default: gemv_m<4>(g, row, x, 0, r); break;
    }
}
extern "C" __global__ __launch_bounds__(256) void vj_q4x_moe_a(MoeAKA k) { vj_q4x_moe_a_d(k, blockIdx.x, blockIdx.y, gridDim.x); }

namespace {
// planar VJ_Q8_DP4A rows . q8 activations: exactly vj_q4x_gemv_q8 / gemv_q8_rows<M> (scale 1.0, no accumulate)
template <uint32_t M>
__device__ __forceinline__ void q8_rows_dot(const int8_t* wq, const uint16_t* wdp, const int8_t* xq, const float* xd,
                                            uint32_t cols, uint32_t G, uint32_t lr, uint64_t grow, float* y,
                                            uint32_t y_stride, uint32_t row) {
    const uint4* w4 = reinterpret_cast<const uint4*>(wq + grow * cols);
    const uint16_t* wd = wdp + grow * (cols >> 5);
    const uint32_t n16 = cols >> 4;
    float acc[M];
#pragma unroll
    for (uint32_t t = 0; t < M; ++t) acc[t] = 0.0f;
#pragma unroll(M == 1 ? 4 : 1)
    for (uint32_t i = lr; i < n16; i += G) {
        const uint4 w = w4[i];
        _Float16 wh;
        const uint16_t wbits = wd[i >> 1];
        __builtin_memcpy(&wh, &wbits, 2);
        const float ws = static_cast<float>(wh);
#pragma unroll
        for (uint32_t t = 0; t < M; ++t) {
            const uint4 x = reinterpret_cast<const uint4*>(xq + uint64_t(t) * cols)[i];
            const int32_t dp = sdot4(w.w, x.w, sdot4(w.z, x.z, sdot4(w.y, x.y, sdot4(w.x, x.x, 0))));
            acc[t] = fmaf(ws * xd[uint64_t(t) * (cols >> 5) + (i >> 1)], static_cast<float>(dp), acc[t]);
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < M; ++t) {
        float a = acc[t];
        for (uint32_t o = G >> 1; o > 0; o >>= 1) a += __shfl_xor(a, int(o), 64);
        if (lr == 0) y[uint64_t(t) * y_stride + row] = a * 1.0f;
    }
}
} // namespace

namespace {
// 4 consecutive planar q8 rows . one q8 activation row, loads of all 4 rows in flight; every row keeps exactly the
// per-lane accumulation order and lane reduction of gemv_q8_rows<1> (bit-identical outputs)
__device__ __forceinline__ void q8_rows4_dot(const int8_t* wq, const uint16_t* wdp, const int8_t* xq, const float* xd,
                                             uint32_t cols, uint32_t G, uint32_t lr, uint64_t grow0, float* y) {
    const uint32_t n16 = cols >> 4, nb = cols >> 5;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t i = lr; i < n16; i += G) {
        uint4 w[4];
        uint16_t wb[4];
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            w[q] = reinterpret_cast<const uint4*>(wq + (grow0 + q) * cols)[i];
            wb[q] = wdp[(grow0 + q) * nb + (i >> 1)];
        }
        const uint4 x = reinterpret_cast<const uint4*>(xq)[i];
        const float xs = xd[i >> 1];
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            _Float16 wh;
            __builtin_memcpy(&wh, &wb[q], 2);
            const float ws = static_cast<float>(wh);
            const int32_t dp = sdot4(w[q].w, x.w, sdot4(w[q].z, x.z, sdot4(w[q].y, x.y, sdot4(w[q].x, x.x, 0))));
            acc[q] = fmaf(ws * xs, static_cast<float>(dp), acc[q]);
        }
    }
#pragma unroll
    for (uint32_t q = 0; q < 4u; ++q) {
        float a = acc[q];
        for (uint32_t o = G >> 1; o > 0; o >>= 1) a += __shfl_xor(a, int(o), 64);
        if (lr == 0) y[q] = a * 1.0f;
    }
}

// softmax + top-n_used of one token's router logits in one wave, exactly vj_q4x_moe_router's result
__device__ __forceinline__ void moe_topk_wave(const float* lg, uint32_t ne, uint32_t nu, uint32_t lane, int32_t* ids_out,
                                              float* w_out) {
    float v[4], p[4];
#pragma unroll
    for (uint32_t w = 0; w < 4u; ++w) v[w] = w * 64u + lane < ne ? lg[w * 64u + lane] : -3.0e38f;
    float mx = wave_max(v[0]);
#pragma unroll
    for (uint32_t w = 1; w < 4u; ++w) mx = fmaxf(mx, wave_max(v[w]));
    float ssum = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < 4u; ++w) {
        const float e = w * 64u + lane < ne ? __expf(v[w] - mx) : 0.0f;
        p[w] = e;
        ssum += wave_sum(e);
    }
#pragma unroll
    for (uint32_t w = 0; w < 4u; ++w) p[w] = w * 64u + lane < ne ? p[w] / ssum : -1.0f;
    float wsum = 0.0f;
    for (uint32_t q = 0; q < nu; ++q) {
        float bv = p[0];
        int bi = int(lane);
#pragma unroll
        for (uint32_t w = 1; w < 4u; ++w)
            if (p[w] > bv) { bv = p[w]; bi = int(w * 64u + lane); }
        for (int d = 32; d > 0; d >>= 1) {
            const float ov = __shfl_xor(bv, d, 64);
            const int oi = __shfl_xor(bi, d, 64);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        wsum += bv;
        if (lane == q) { ids_out[q] = bi; w_out[q] = bv; }
#pragma unroll
        for (uint32_t w = 0; w < 4u; ++w)
            if (int(w * 64u + lane) == bi) p[w] = -1.0f;
    }
    if (lane < nu) w_out[lane] = w_out[lane] / wsum;
}
} // namespace

// vj_q4x_moe_b (persistent): wave t < m recomputes token t's softmax + top-n_used (vj_q4x_moe_router result);
// workgroup 0 writes ids / weights; then every wave loops over row quads: routed gate/up rows of every
// (token, slot) [4 rows per task, loads in flight together], then shared-expert gate/up rows (one row per task,
// all m tokens). 64 lanes per row (vj_q4x_gemv_q8 for K >= 1024). Grid = persistent workgroups, 256 threads.
template <class KAR = MoeBKA>
__device__ __forceinline__ void vj_q4x_moe_b_d(KAR k, uint32_t bx, uint32_t by, uint32_t gx) {
    __shared__ int32_t s_ids[4 * 8];
    __shared__ float s_w[4 * 8];
    const uint32_t tid = threadIdx.x, wave = tid >> 6, lane = tid & 63u, E = k.E;
    if (wave < k.m)
        moe_topk_wave(reinterpret_cast<const float*>(k.rl) + uint64_t(wave) * k.ne, k.ne, k.nu, lane, s_ids + wave * 8u,
                      s_w + wave * 8u);
    __syncthreads();
    if (bx == 0 && tid < k.m * k.nu) {
        const uint32_t t = tid / k.nu, j = tid - t * k.nu;
        reinterpret_cast<int32_t*>(k.ids)[tid] = s_ids[t * 8u + j];
        reinterpret_cast<float*>(k.wts)[tid] = s_w[t * 8u + j];
    }
    const uint32_t G = 64u;  // E >= 1024 (host-checked): vj_q4x_gemv_q8 uses 64 lanes per row
    const uint32_t quads_per_mat = k.ff / 4u, routed_quads = k.m * k.nu * 2u * quads_per_mat;
    const uint32_t total = routed_quads + 2u * k.fs;
    for (uint32_t task = bx * 4u + wave; task < total; task += gx * 4u) {
        if (task < routed_quads) {
            const uint32_t slot = task / (2u * quads_per_mat), rem = task - slot * 2u * quads_per_mat;
            const bool up = rem >= quads_per_mat;
            const uint32_t row0 = (up ? rem - quads_per_mat : rem) * 4u;
            const uint32_t t = slot / k.nu, j = slot - t * k.nu;
            const uint64_t grow0 = uint64_t(s_ids[t * 8u + j]) * k.ff + row0;
            q8_rows4_dot(reinterpret_cast<const int8_t*>(up ? k.uq : k.gq), reinterpret_cast<const uint16_t*>(up ? k.ud : k.gd),
                         reinterpret_cast<const int8_t*>(k.xq) + uint64_t(t) * E,
                         reinterpret_cast<const float*>(k.xd) + uint64_t(t) * (E >> 5), E, G, lane, grow0,
                         reinterpret_cast<float*>(up ? k.u : k.g) + uint64_t(slot) * k.ff + row0);
        } else {
            const uint32_t q = task - routed_quads;
            const bool up = q >= k.fs;
            const uint32_t row = up ? q - k.fs : q;
            const int8_t* wq = reinterpret_cast<const int8_t*>(up ? k.usq : k.gsq);
            const uint16_t* wd = reinterpret_cast<const uint16_t*>(up ? k.usd : k.gsd);
            const int8_t* xq = reinterpret_cast<const int8_t*>(k.xq);
            const float* xd = reinterpret_cast<const float*>(k.xd);
            float* y = reinterpret_cast<float*>(up ? k.us : k.gs);
            switch (k.m) {
                case 1: q8_rows_dot<1>(wq, wd, xq, xd, E, G, lane, row, y, k.fs, row); break;
                case 2: q8_rows_dot<2>(wq, wd, xq, xd, E, G, lane, row, y, k.fs, row); break;
                case 3: q8_rows_dot<3>(wq, wd, xq, xd, E, G, lane, row, y, k.fs, row); break;
                default: q8_rows_dot<4>(wq, wd, xq, xd, E, G, lane, row, y, k.fs, row); break;
            }
        }
    }
}
extern "C" __global__ __launch_bounds__(256) void vj_q4x_moe_b(MoeBKA k) { vj_q4x_moe_b_d(k, blockIdx.x, blockIdx.y, gridDim.x); }

// ---- TP AllReduce over PEER_BAR_P2P mailboxes (FP32 wire, canonical rank order) -----------------------------------
// One workgroup: x (this rank's partial, m rows of n floats, n % 4 == 0, m * n <= 16384) is pushed to every peer's
// RX bank, the peer flags are raised to `epoch`, the local flags awaited (>= epoch: a fast peer may already have
// raised the next epoch), then out = ((p0 + p1) + p2) [+ p3] in rank order on every rank, so all ranks hold the
// bit-identical sum. The own partial is read from x, the peers' from the local RX banks.
__device__ __forceinline__ void vj_q4x_tp_ar_d(TpArKA k, uint32_t bx, uint32_t by, uint32_t gx) {
    const uint32_t tid = threadIdx.x, n4 = (k.m * k.n) >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(k.x);
    for (uint32_t i = tid; i < n4; i += 256u) {
        const float4 v = x4[i];
#pragma unroll
        for (uint32_t r = 0; r < 4u; ++r)  // fixed trip count: constant indices into k.tx (no stack copy)
            if (r < k.nranks && r != k.rank) reinterpret_cast<float4*>(k.tx[r])[i] = v;
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (uint32_t r = 0; r < 4u; ++r)
            if (r < k.nranks && r != k.rank) __atomic_store_n(reinterpret_cast<uint32_t*>(k.pfl[r]), k.epoch, __ATOMIC_RELEASE);
#pragma unroll
        for (uint32_t r = 0; r < 4u; ++r)
            if (r < k.nranks && r != k.rank) {
                const uint32_t* f = reinterpret_cast<const uint32_t*>(k.lfl[r]);
                while (int32_t(__atomic_load_n(f, __ATOMIC_ACQUIRE) - k.epoch) < 0) __builtin_amdgcn_s_sleep(2);
            }
        __threadfence_system();
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();  // peer data arrived after this kernel (or super-kernel phase) started
    float4* o4 = reinterpret_cast<float4*>(k.out);
    for (uint32_t i = tid; i < n4; i += 256u) {
#pragma clang fp contract(off)
        float4 a = k.rank == 0 ? x4[i] : reinterpret_cast<const float4*>(k.rx[0])[i];
#pragma unroll
        for (uint32_t r = 1; r < 4u; ++r) {
            if (r >= k.nranks) break;
            const float4 b = r == k.rank ? x4[i] : reinterpret_cast<const float4*>(k.rx[r])[i];
            a.x = a.x + b.x;
            a.y = a.y + b.y;
            a.z = a.z + b.z;
            a.w = a.w + b.w;
        }
        o4[i] = a;
    }
}
extern "C" __global__ __launch_bounds__(256) void vj_q4x_tp_ar(TpArKA k) { vj_q4x_tp_ar_d(k, blockIdx.x, blockIdx.y, gridDim.x); }

// ---- PLE n-gram rows from a VRAM shard (TP): out[t][head][j] = row (rows[t][head]) dequantized when the row is in
// [row_lo, row_hi), else 0. The ranks' outputs are then summed (vj_q4x_tp_ar): exactly one rank contributes each
// element, so the sum equals the host dequant_row. Q8_0 rows of `dim` values (dim / 32 blocks of 34 B).
// Grid (heads, m), dim threads.
extern "C" __global__ __launch_bounds__(256) void vj_q4x_ple_gather(PleGatherKA k) {
    const uint32_t hd = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    if (j >= k.dim) return;
    const int32_t row = reinterpret_cast<const int32_t*>(k.rows)[t * k.heads + hd];
    float v = 0.0f;
    if (row >= int32_t(k.row_lo) && row < int32_t(k.row_hi)) {
        const uint8_t* r = reinterpret_cast<const uint8_t*>(k.table) + uint64_t(row - int32_t(k.row_lo)) * (k.dim / 32u) * 34u;
        const uint8_t* blk = r + (j >> 5) * 34u;
        const float d = h2f(uint16_t(blk[0] | (uint16_t(blk[1]) << 8)));  // non-finite scales zeroed at upload
        v = static_cast<float>(static_cast<int8_t>(blk[2 + (j & 31u)])) * d;
    }
    reinterpret_cast<float*>(k.out)[(uint64_t(t) * k.heads + hd) * k.dim + j] = v;
}

// ---- grid-barrier cost probe (--bar-probe): a persistent grid of k.wgs workgroups crosses k.n barriers (sense
// reversal, s_sleep spin, the pattern the super-kernels use). k.bar = 64 zeroed bytes. Each WG touches its own
// float in k.sink between barriers so the work is not empty.
extern "C" __global__ __launch_bounds__(256) void vj_q4x_bar_probe(BarProbeKA k) {
    uint32_t* bar = reinterpret_cast<uint32_t*>(k.bar);
    float* sink = reinterpret_cast<float*>(k.sink);
    float acc = 0.0f;
    for (uint32_t i = 0; i < k.n; ++i) {
        acc += float(i) * 0.5f;
        __syncthreads();
        if (threadIdx.x == 0) {
            sink[blockIdx.x] = acc;
            __builtin_amdgcn_s_waitcnt(0);
            __threadfence();
            const uint32_t sense = (k.base + i + 1u) & 1u ? 1u : 2u;
            const uint32_t arr = atomicAdd(&bar[0], 1u) + 1u;
            if (arr == k.wgs) {
                __atomic_store_n(&bar[0], 0u, __ATOMIC_RELAXED);
                __atomic_store_n(&bar[16], sense, __ATOMIC_RELEASE);
            } else {
                for (uint32_t spin = 0; spin < 20000000u; ++spin) {
                    if (__atomic_load_n(&bar[16], __ATOMIC_ACQUIRE) == sense) break;
                    if (k.sleep == 0) continue;
                    if (k.sleep == 1) __builtin_amdgcn_s_sleep(1); else __builtin_amdgcn_s_sleep(2);
                }
            }
            __builtin_amdgcn_buffer_wbinvl1();
        }
        __syncthreads();
    }
}

// ==== Persistent per-layer super-kernels (VJ_Q4_SUPER) ==============================================================
// The host records a layer segment's dispatches (op, grid, kernel args) once per batch size and stores them as a step
// program in VRAM. One persistent grid of `wgs` workgroups runs the steps in order: each step loops its recorded
// workgroup indices over the grid, then a grid barrier. Same bodies, same geometry, same arguments as the separate
// dispatches, so the results are bit-identical. Per launch only the AllReduce epochs change (epoch_base).
enum : uint32_t {
    kOpHcRmsq = 1, kOpHcDown, kOpHcPost, kOpQuant, kOpGemvQ8, kOpGdnConv, kOpGdnStep2, kOpTpAr, kOpHcCombine,
    kOpMoeA, kOpMoeB, kOpSwiglu, kOpMoeCombine
};
// grid barrier: 64-bit arrival counter (bar[0], never reset); barrier number b (global, per rank) completes at
// (b + 1) * wgs. The last arrival publishes b + 1 to a release word on its own 64 B line (bar[8]); the others poll
// that word, not the contended counter.
__device__ __forceinline__ void super_barrier(unsigned long long* cnt, unsigned long long target) {
    // every wave drains and releases its own stores (a fence orders only the issuing wave), then the workgroup arrives
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long* rel = cnt + 8;
        const unsigned long long wgs = gridDim.x, b1 = target / wgs;
        if (atomicAdd(cnt, 1ull) + 1ull == target) {
            __atomic_store_n(rel, b1, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(rel, __ATOMIC_ACQUIRE) < b1) __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();  // other workgroups' writes of the previous step
    __builtin_amdgcn_s_dcache_inv();    // uniform loads of those writes may go through the scalar cache
}
// step arguments are uniform and read-only: load them through the constant address space (scalar loads into SGPRs,
// like real kernel arguments) instead of a stack copy in VGPRs
template <class KA>
using ConstRef = const __attribute__((address_space(4))) KA&;
template <class KA>
__device__ __forceinline__ ConstRef<KA> step_ka(const SuperStep* st) {
    return *reinterpret_cast<const __attribute__((address_space(4))) KA*>(reinterpret_cast<uintptr_t>(st->ka));
}
__device__ __forceinline__ TpArKA step_ar(const SuperStep* st, uint32_t epoch_base) {
    TpArKA a = step_ka<TpArKA>(st);  // recorded: epoch = 1-based ordinal in the segment, banks of parity 0
    a.epoch = epoch_base + a.epoch - 1u;
    const uint64_t bank = (a.epoch & 1u) ? kSuperArSlotBytes : 0ull;
    for (uint32_t r = 0; r < 4u; ++r) {
        if (a.tx[r]) a.tx[r] += bank;
        if (a.rx[r]) a.rx[r] += bank;
    }
    return a;
}
// one step: load its arguments once (scalar), then loop its workgroup indices over the persistent grid
#define VJ_SUPER_CASE(OP, KA, FN)                                                                               \
    case OP: {                                                                                                  \
        ConstRef<KA> a = step_ka<KA>(st); /* fields loaded on use (scalar), not held for the whole step */       \
        for (uint32_t vb = blockIdx.x; vb < nb; vb += k.wgs) {                                                  \
            FN##_d<ConstRef<KA>>(a, vb % gx, vb / gx, gx);                                                      \
            __syncthreads(); /* LDS of this iteration is reused by the next */                                  \
        }                                                                                                       \
        break;                                                                                                  \
    }
// steps with nb <= wgs (persistent moe_b, gdn_step2): one call, no block loop state live across the body
#define VJ_SUPER_CASE1(OP, KA, FN)                                                                              \
    case OP:                                                                                                    \
        if (blockIdx.x < nb) FN##_d<ConstRef<KA>>(step_ka<KA>(st), blockIdx.x % gx, blockIdx.x / gx, gx);      \
        break;
#define VJ_SUPER_AR_CASE                                                                                        \
    case kOpTpAr:                                                                                               \
        if (blockIdx.x == 0) vj_q4x_tp_ar_d(step_ar(st, k.epoch_base), 0, 0, 1);                                \
        break;
#define VJ_SUPER_STEPS(CASES) VJ_SUPER_STEPS_P(CASES, true)
// PROF false: no stamps (super_y has no register headroom for them)
#define VJ_SUPER_STEPS_P(CASES, PROF)                                                                           \
    for (uint32_t s = 0; s < k.nsteps; ++s) {                                                                   \
        if (PROF && k.prof && blockIdx.x == 0 && threadIdx.x == 0)                                              \
            reinterpret_cast<uint64_t*>(k.prof)[s] = __builtin_amdgcn_s_memrealtime();                          \
        const SuperStep* st = reinterpret_cast<const SuperStep*>(k.steps) + s;                                  \
        const uint32_t op = st->op, gx = st->gx, nb = st->gx * st->gy;                                          \
        switch (op) { CASES default: break; }                                                                   \
        if (s + 1u < k.nsteps)                                                                                  \
            super_barrier(reinterpret_cast<unsigned long long*>(k.bar), (k.bar_base + s + 1ull) * k.wgs);       \
    }                                                                                                           \
    if (PROF && k.prof && blockIdx.x == 0 && threadIdx.x == 0)                                                  \
        reinterpret_cast<uint64_t*>(k.prof)[k.nsteps] = __builtin_amdgcn_s_memrealtime();
// Three step interpreters, each within the gates (<= 64 VGPR, 0 B spill, < 24 KiB code). The host splits a layer's
// recorded steps into maximal runs one of them supports; anything else (vj_q4x_moe_b, single steps) is dispatched as
// recorded. Op sets must match super_ops() in qwen4exp_gpu_main.cpp.
extern "C" __global__ __launch_bounds__(256, 4) void vj_q4x_super_x(SuperKA k) {
    VJ_SUPER_STEPS(
        VJ_SUPER_CASE(kOpHcRmsq, HcRmsqKA, vj_q4x_hc_rmsq)
        VJ_SUPER_CASE(kOpHcDown, HcDownKA, vj_q4x_hc_down)
        VJ_SUPER_CASE(kOpHcPost, HcPostKA, vj_q4x_hc_post)
        VJ_SUPER_CASE(kOpQuant, QuantQ8KA, vj_q4x_quant_q8)
        VJ_SUPER_CASE(kOpGemvQ8, GemvQ8KA, vj_q4x_gemv_q8)
        VJ_SUPER_CASE(kOpGdnConv, GdnConvKA, vj_q4x_gdn_conv)
        VJ_SUPER_CASE(kOpHcCombine, HcCombineKA, vj_q4x_hc_combine)
        VJ_SUPER_CASE(kOpMoeA, MoeAKA, vj_q4x_moe_a))
}
extern "C" __global__ __launch_bounds__(256, 4) void vj_q4x_super_y(SuperKA k) {
    VJ_SUPER_STEPS_P(
        VJ_SUPER_CASE1(kOpGdnStep2, GdnStepKA, vj_q4x_gdn_step2)
        VJ_SUPER_CASE(kOpQuant, QuantQ8KA, vj_q4x_quant_q8)
        VJ_SUPER_CASE(kOpGemvQ8, GemvQ8KA, vj_q4x_gemv_q8)
        VJ_SUPER_CASE(kOpHcCombine, HcCombineKA, vj_q4x_hc_combine)
        VJ_SUPER_AR_CASE, false)
}
extern "C" __global__ __launch_bounds__(256, 4) void vj_q4x_super_m(SuperKA k) {
    VJ_SUPER_STEPS(
        VJ_SUPER_CASE(kOpSwiglu, SwigluKA, vj_q4x_swiglu)
        VJ_SUPER_CASE(kOpQuant, QuantQ8KA, vj_q4x_quant_q8)
        VJ_SUPER_CASE(kOpGemvQ8, GemvQ8KA, vj_q4x_gemv_q8)
        VJ_SUPER_CASE(kOpMoeCombine, MoeCombineKA, vj_q4x_moe_combine)
        VJ_SUPER_CASE(kOpHcCombine, HcCombineKA, vj_q4x_hc_combine)
        VJ_SUPER_AR_CASE)
}

extern "C" __global__ __launch_bounds__(256) void vj_q4x_draft_embed(DraftEmbedKA k) {
    const int32_t* am = reinterpret_cast<const int32_t*>(k.amax);
    const int32_t id = am[0];
    if (threadIdx.x == 0) {
        reinterpret_cast<int32_t*>(k.picks)[2u * k.j] = id;
        reinterpret_cast<int32_t*>(k.picks)[2u * k.j + 1u] = am[1];  // the pick's value bits
    }
    if (!k.emb || id < 0 || uint32_t(id) >= k.n_rows) return;
    const uint8_t* row = reinterpret_cast<const uint8_t*>(k.table) + uint64_t(id) * (k.dim / 32u) * 34u;
    float* out = reinterpret_cast<float*>(k.out);
    for (uint32_t i = threadIdx.x; i < k.dim; i += 256u) {
        const uint8_t* b = row + (i >> 5) * 34u;
        const uint16_t dbits = uint16_t(b[0]) | uint16_t(uint16_t(b[1]) << 8);
        _Float16 dh;
        __builtin_memcpy(&dh, &dbits, 2);
        const float d = (dbits & 0x7c00u) == 0x7c00u ? 0.0f : static_cast<float>(dh);  // = host q8_scale
        out[i] = d * static_cast<float>(static_cast<int8_t>(b[2u + (i & 31u)]));
    }
}
