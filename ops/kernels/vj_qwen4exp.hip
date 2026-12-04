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

__device__ __forceinline__ float wave_sum(float v) {
    for (int d = 32; d > 0; d >>= 1) v += __shfl_xor(v, d, 64);
    return v;
}
__device__ __forceinline__ float wave_max(float v) {
    for (int d = 32; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor(v, d, 64));
    return v;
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

// y[slot][r] (+)= scale * W[row0(slot) + r] . x[slot]; one wave per row, 4 rows per 256-thread group.
// row0(slot) = ids ? ids[slot] * rows : row0. Grid (ceil(rows / 4), slots).
extern "C" __global__ __launch_bounds__(256) void vj_q4x_gemv(GemvKA k) {
    const uint32_t wave = threadIdx.x >> 6, lane = threadIdx.x & 63, slot = blockIdx.y;
    const uint32_t r = blockIdx.x * 4u + wave;
    if (r >= k.rows) return;
    const uint64_t base_row = k.ids ? uint64_t(reinterpret_cast<const int32_t*>(k.ids)[slot]) * k.rows : k.row0;
    const uint8_t* row = reinterpret_cast<const uint8_t*>(k.w) + (base_row + r) * uint64_t(k.row_bytes);
    const float* x = reinterpret_cast<const float*>(k.x) + uint64_t(slot) * k.x_stride;
    float acc = 0.0f;
    if (k.type == kTypeQ8_0) {
        const uint32_t nb = k.cols >> 5;
        for (uint32_t b = lane; b < nb; b += 64) {
            const uint16_t* blk = reinterpret_cast<const uint16_t*>(row + uint64_t(b) * 34u);
            const float d = h2f(blk[0]);
            const float4* xb = reinterpret_cast<const float4*>(x + b * 32u);
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint16_t pq = blk[1 + j];
                const float4 xv = xb[j >> 1];
                const float x0 = (j & 1) ? xv.z : xv.x, x1 = (j & 1) ? xv.w : xv.y;
                s += float(int8_t(pq & 0xff)) * x0 + float(int8_t(pq >> 8)) * x1;
            }
            acc += s * d;
        }
    } else if (k.type == kTypeBF16) {
        const uint32_t* w2 = reinterpret_cast<const uint32_t*>(row);
        for (uint32_t i = lane; i < (k.cols >> 1); i += 64) {
            const uint32_t p = w2[i];
            acc += bf2f(p & 0xffffu) * x[2 * i] + bf2f(p >> 16) * x[2 * i + 1];
        }
    } else if (k.type == kTypeF16) {
        const uint16_t* w1 = reinterpret_cast<const uint16_t*>(row);
        for (uint32_t i = lane; i < k.cols; i += 64) acc += h2f(w1[i]) * x[i];
    } else {
        const float* w1 = reinterpret_cast<const float*>(row);
        for (uint32_t i = lane; i < k.cols; i += 64) acc += w1[i] * x[i];
    }
    acc = wave_sum(acc);
    if (lane == 0) {
        float* y = reinterpret_cast<float*>(k.y) + uint64_t(slot) * k.y_stride + r;
        *y = k.accumulate ? *y + acc * k.scale : acc * k.scale;
    }
}

// y[g] = rms_norm(x[g]) * w[g] for `groups` groups of n (one 256-thread group each); w may be 0
extern "C" __global__ __launch_bounds__(256) void vj_q4x_rms_groups(RmsKA k) {
    __shared__ float red[4];
    const uint32_t g = blockIdx.x;
    const float* x = reinterpret_cast<const float*>(k.x) + uint64_t(g) * k.n;
    float* y = reinterpret_cast<float*>(k.y) + uint64_t(g) * k.n;
    const float* w = k.w ? reinterpret_cast<const float*>(k.w) + uint64_t(g) * k.w_stride : nullptr;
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
    if (i < k.n_silu) v = silu(v);
    x[i] = v;
}

// out[i] = mean_s xn[s*E + i] * sigmoid(gate[s*E + i])
extern "C" __global__ __launch_bounds__(256) void vj_q4x_hc_mix_out(HcMixOutKA k) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= k.E) return;
    const float* xn = reinterpret_cast<const float*>(k.xn);
    const float* g = reinterpret_cast<const float*>(k.gate);
    float a = 0.0f;
    for (uint32_t s = 0; s < k.hc; ++s) a += xn[s * k.E + i] * sigm(g[s * k.E + i]);
    reinterpret_cast<float*>(k.out)[i] = a / float(k.hc);
}

// res[s*E + i] += out[i] * 2 * sigmoid(inject[s])
extern "C" __global__ __launch_bounds__(256) void vj_q4x_hc_combine(HcCombineKA k) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= k.E * k.hc) return;
    const uint32_t s = i / k.E, e = i - s * k.E;
    const float w = 2.0f * sigm(reinterpret_cast<const float*>(k.inject)[s]);
    reinterpret_cast<float*>(k.res)[i] += reinterpret_cast<const float*>(k.out)[e] * w;
}

// GDN causal conv (kernel K = 4) + silu over C channels; the state keeps the last K-1 inputs, oldest first
extern "C" __global__ __launch_bounds__(256) void vj_q4x_gdn_conv(GdnConvKA k) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= k.C) return;
    float* st = reinterpret_cast<float*>(k.state);
    const float* w = reinterpret_cast<const float*>(k.w) + uint64_t(c) * 4u;
    const float xin = reinterpret_cast<const float*>(k.x)[c];
    const float s0 = st[c], s1 = st[k.C + c], s2 = st[2 * k.C + c];
    const float a = w[0] * s0 + w[1] * s1 + w[2] * s2 + w[3] * xin;
    reinterpret_cast<float*>(k.out)[c] = silu(a);
    st[c] = s1;
    st[k.C + c] = s2;
    st[2 * k.C + c] = xin;
}

// One gated-DeltaNet step per value head (grid = n_v heads, 128 threads = head dim), then RMSNorm * sigmoid(z).
// conv = [q (nk*d) | k (nk*d) | v (nv*d)] after conv+silu; ba = [beta logits (nv) | alpha logits (nv)].
// State per head d x d stored transposed as ggml does: s[j*d + i] = S[i][j]; thread j owns row j.
extern "C" __global__ __launch_bounds__(128) void vj_q4x_gdn_step(GdnStepKA k) {
    __shared__ float qs[128], ks[128], red[2];
    const uint32_t h = blockIdx.x, j = threadIdx.x, d = 128;
    const uint32_t kh = h % k.nk;  // ggml gated_delta_net: q/k head = v head % n_k_heads
    const float* conv = reinterpret_cast<const float*>(k.conv);
    float qv = conv[kh * d + j], kv = conv[k.nk * d + kh * d + j];
    const float vv = conv[2 * k.nk * d + h * d + j];
    float qq = block_sum(qv * qv, red), kk = block_sum(kv * kv, red);
    qv *= rsqrtf(qq + k.eps);
    kv *= rsqrtf(kk + k.eps);
    qs[j] = qv;
    ks[j] = kv;
    __syncthreads();
    const float* ba = reinterpret_cast<const float*>(k.ba);
    const float beta = sigm(ba[h]);
    const float al = ba[k.nv + h] + reinterpret_cast<const float*>(k.dt)[h];
    const float sp = al > 20.0f ? al : log1pf(__expf(al));
    const float decay = __expf(sp * reinterpret_cast<const float*>(k.a)[h]);
    float* s = reinterpret_cast<float*>(k.state) + (uint64_t(h) * d + j) * d;
    float dot = 0.0f;
    for (uint32_t i = 0; i < d; ++i) dot += s[i] * ks[i];
    const float delta = (vv - decay * dot) * beta;
    float o = 0.0f;
    for (uint32_t i = 0; i < d; ++i) {
        const float nsv = s[i] * decay + ks[i] * delta;
        s[i] = nsv;
        o += nsv * qs[i];
    }
    o *= rsqrtf(float(d));
    const float oo = block_sum(o * o, red);
    const float z = reinterpret_cast<const float*>(k.z)[h * d + j];
    o = o * rsqrtf(oo / float(d) + k.eps) * reinterpret_cast<const float*>(k.norm_w)[j] * sigm(z);
    reinterpret_cast<float*>(k.out)[h * d + j] = o;
}

// Full-attention prep: grid = n_head + n_head_kv groups of 256 threads (head_dim 256).
// q heads: RMSNorm(q)*q_norm, RoPE (NEOX over n_rot dims) -> q; copy gate. kv heads: RMSNorm(k)*k_norm, RoPE,
// append k and v to the f16 caches at `cell`.
extern "C" __global__ __launch_bounds__(256) void vj_q4x_attn_prep(AttnPrepKA k) {
    __shared__ float buf[256], red[4];
    const uint32_t g = blockIdx.x, i = threadIdx.x, hd = k.head_dim;
    const bool is_q = g < k.n_head;
    const uint32_t h = is_q ? g : g - k.n_head;
    const float* src = is_q ? reinterpret_cast<const float*>(k.qf) + uint64_t(h) * 2u * hd
                            : reinterpret_cast<const float*>(k.kc) + uint64_t(h) * hd;
    const float* nw = reinterpret_cast<const float*>(is_q ? k.q_norm : k.k_norm);
    const float x = i < hd ? src[i] : 0.0f;
    const float ss = block_sum(x * x, red);
    float y = x * rsqrtf(ss / float(hd) + k.eps) * (i < hd ? nw[i] : 0.0f);
    buf[i] = y;
    __syncthreads();
    const uint32_t half = k.n_rot / 2;
    if (i < k.n_rot) {
        const uint32_t p = i < half ? i : i - half;
        const float theta = float(k.pos) * powf(k.rope_base, -2.0f * float(p) / float(k.n_rot));
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float x0 = buf[p], x1 = buf[p + half];
        y = i < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    if (i >= hd) return;
    if (is_q) {
        reinterpret_cast<float*>(k.q)[h * hd + i] = y;
        reinterpret_cast<float*>(k.gate)[h * hd + i] = reinterpret_cast<const float*>(k.qf)[uint64_t(h) * 2u * hd + hd + i];
    } else {
        const uint64_t off = (uint64_t(k.cell) * k.n_head_kv + h) * hd + i;
        reinterpret_cast<uint16_t*>(k.kcache)[off] = f2h(y);
        reinterpret_cast<uint16_t*>(k.vcache)[off] = f2h(reinterpret_cast<const float*>(k.vc)[h * hd + i]);
    }
}

// Decode attention over cells [0, n_cells): grid = n_head, 256 threads; scores live in LDS (n_cells <= 8192).
// out[h] = softmax(q.k * scale) . v, times sigmoid(gate).
extern "C" __global__ __launch_bounds__(256) void vj_q4x_attn(AttnKA k) {
    __shared__ float sc[kMaxAttnCells];
    __shared__ float qs[256], red[4];
    const uint32_t h = blockIdx.x, t = threadIdx.x, hd = k.head_dim;
    const uint32_t kvh = h / (k.n_head / k.n_head_kv);
    if (t < hd) qs[t] = reinterpret_cast<const float*>(k.q)[h * hd + t];
    __syncthreads();
    const uint16_t* kc = reinterpret_cast<const uint16_t*>(k.kcache);
    const uint16_t* vc = reinterpret_cast<const uint16_t*>(k.vcache);
    float mx = -3.0e38f;
    for (uint32_t c = t; c < k.n_cells; c += 256) {
        const uint16_t* kr = kc + (uint64_t(c) * k.n_head_kv + kvh) * hd;
        float d = 0.0f;
        for (uint32_t i = 0; i < hd; ++i) d += qs[i] * h2f(kr[i]);
        d *= k.scale;
        sc[c] = d;
        mx = fmaxf(mx, d);
    }
    mx = block_max(mx, red);
    float sum = 0.0f;
    for (uint32_t c = t; c < k.n_cells; c += 256) {
        const float e = __expf(sc[c] - mx);
        sc[c] = e;
        sum += e;
    }
    sum = block_sum(sum, red);
    __syncthreads();
    if (t >= hd) return;
    float acc = 0.0f;
    for (uint32_t c = 0; c < k.n_cells; ++c) acc += sc[c] * h2f(vc[(uint64_t(c) * k.n_head_kv + kvh) * hd + t]);
    const float g = reinterpret_cast<const float*>(k.gate)[h * hd + t];
    reinterpret_cast<float*>(k.out)[h * hd + t] = acc / sum * sigm(g);
}

// MoE router: softmax over n_expert logits, top n_used (ties -> lower id), weights normalised to sum 1.
extern "C" __global__ __launch_bounds__(256) void vj_q4x_moe_router(RouterKA k) {
    __shared__ float p[256], red[4];
    __shared__ int pick;
    const uint32_t t = threadIdx.x;
    const float* lg = reinterpret_cast<const float*>(k.logits);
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
            reinterpret_cast<int32_t*>(k.ids)[j] = bi;
            reinterpret_cast<float*>(k.weights)[j] = bv;
        }
        __syncthreads();
        wsum += p[pick];
        __syncthreads();
        if (t == uint32_t(pick)) p[t] = -1.0f;
        __syncthreads();
    }
    if (t < k.n_used) reinterpret_cast<float*>(k.weights)[t] /= wsum;
}

// g[i] = silu(g[i]) * u[i]
extern "C" __global__ __launch_bounds__(256) void vj_q4x_swiglu(SwigluKA k) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= k.n) return;
    float* g = reinterpret_cast<float*>(k.g);
    g[i] = silu(g[i]) * reinterpret_cast<const float*>(k.u)[i];
}

// out[i] = sum_j w[j] * d[j*E + i] + (shared ? sd[i] * sigmoid(*sg) : 0)
extern "C" __global__ __launch_bounds__(256) void vj_q4x_moe_combine(MoeCombineKA k) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= k.E) return;
    const float* w = reinterpret_cast<const float*>(k.weights);
    const float* d = reinterpret_cast<const float*>(k.d);
    float a = 0.0f;
    for (uint32_t j = 0; j < k.n_used; ++j) a += w[j] * d[j * k.E + i];
    if (k.sd) a += reinterpret_cast<const float*>(k.sd)[i] * sigm(*reinterpret_cast<const float*>(k.sg));
    reinterpret_cast<float*>(k.out)[i] = a;
}

// PLE block after the gather and the key/value projections; grid = hc (one stream per group), 256 threads.
// gate_s = sigmoid(sgn(s)*sqrt(max(|s|,1e-6))), s = <norm(key_s), norm(res_s)>/sqrt(E); gated = value*gate_s;
// normed = norm(gated)*nconv; conv = silu(sum_k w[k,c] * normed[c, t-(K-1-k)*dil]); res_s += gated + conv.
// hist holds (K-1)*dil earlier normed rows [slot][hc*E], oldest first; updated here.
extern "C" __global__ __launch_bounds__(256) void vj_q4x_ple_post(PlePostKA k) {
    __shared__ float red[4];
    const uint32_t s = blockIdx.x, E = k.E, D = k.E * k.hc;
    const float* key = reinterpret_cast<const float*>(k.key) + s * E;
    float* res = reinterpret_cast<float*>(k.res) + s * E;
    const float* nk = reinterpret_cast<const float*>(k.nkey) + s * E;
    const float* nq = reinterpret_cast<const float*>(k.nquery) + s * E;
    const float* nc = reinterpret_cast<const float*>(k.nconv) + s * E;
    const float* val = reinterpret_cast<const float*>(k.value);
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
    float* hist = reinterpret_cast<float*>(k.hist);
    const uint16_t* cw = reinterpret_cast<const uint16_t*>(k.conv_w);
    const uint32_t K = k.K, dil = k.dil, hist_n = (K - 1) * dil;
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
        res[i] += gated + silu(acc);
    }
}
