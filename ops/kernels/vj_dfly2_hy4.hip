// vj_dfly2_hy4.hip: DFly2-B6 block drafter for Hy4-Flash (HY4DFlyDraftModel), gfx906, wave64, 256-thread WGs.
// Dense projections run on vj_vm_gemm_q8_kernel / vj_vm_quant_batch_kernel (vj_vm_gemm.hsaco); this object holds
// only the DFly2-specific pieces. Math reference: genesis-v2/opus-ab-dfly2-b6-drafter/dfly2_ref.py.
// Hard gfx906 gates: 0 B private spill, VGPR <= 64 (tiled), .text < 24,576 B.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr uint32_t kT = 256u;

__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) x += __shfl_xor(x, o, 64);
    return x;
}
__device__ __forceinline__ float wave_max(float x) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor(x, o, 64));
    return x;
}
__device__ __forceinline__ float block_sum(float x, float* red) {  // red: >= 4 floats of LDS
    x = wave_sum(x);
    const uint32_t w = threadIdx.x >> 6;
    __syncthreads();
    if ((threadIdx.x & 63u) == 0u) red[w] = x;
    __syncthreads();
    return red[0] + red[1] + red[2] + red[3];
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float f16(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ int32_t dot4(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}

}  // namespace

// v = x[r] (+ x2[r] when x2 != null); y[r] = rms(v) * w (mode 0), or y[r] += rms(v) * w (mode 1). Grid: rows WGs.
// x2 shares x's row stride. cols <= 8192.
extern "C" __global__ __launch_bounds__(kT, 4)
void vj_dfly2_rms_kernel(const float* __restrict__ x, const float* __restrict__ x2, const float* __restrict__ w,
                         float* __restrict__ y, uint32_t cols, uint32_t x_stride, uint32_t y_stride, float eps,
                         uint32_t mode) {
    __shared__ float red[4];
    const uint64_t xo = static_cast<uint64_t>(blockIdx.x) * x_stride;
    float ss = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += kT) {
        const float v = x[xo + c] + (x2 ? x2[xo + c] : 0.0f);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(cols) + eps);
    float* yr = y + static_cast<uint64_t>(blockIdx.x) * y_stride;
    for (uint32_t c = threadIdx.x; c < cols; c += kT) {
        const float v = (x[xo + c] + (x2 ? x2[xo + c] : 0.0f)) * inv * w[c];
        yr[c] = mode ? yr[c] + v : v;
    }
}

// out[b] = [rms(h[b]) * wa ; rms(e[b]) * wb] (h_first = 1) or [rms(e[b]) * wb ; rms(h[b]) * wa] (h_first = 0).
// h row b at h + b * h_stride (h_stride 0 = one broadcast row), e: [B][D]. Grid: B WGs.
// mtp_fusion: B = 1, h = target h_nextn, h_first 0.  hidden_correction: h = final draft hidden rows, h_first 1.
extern "C" __global__ __launch_bounds__(kT, 4)
void vj_dfly2_concat_norm_kernel(const float* __restrict__ h, const float* __restrict__ e,
                                 const float* __restrict__ wa, const float* __restrict__ wb, float* __restrict__ out,
                                 uint32_t D, float eps, uint32_t h_first, uint32_t h_stride) {
    __shared__ float red[4];
    const float* er = e + static_cast<uint64_t>(blockIdx.x) * D;
    h += static_cast<uint64_t>(blockIdx.x) * h_stride;
    float sh = 0.0f, se = 0.0f;
    for (uint32_t c = threadIdx.x; c < D; c += kT) {
        sh = fmaf(h[c], h[c], sh);
        se = fmaf(er[c], er[c], se);
    }
    const float ih = rsqrtf(block_sum(sh, red) / static_cast<float>(D) + eps);
    const float ie = rsqrtf(block_sum(se, red) / static_cast<float>(D) + eps);
    float* o = out + static_cast<uint64_t>(blockIdx.x) * 2u * D;
    float* oh = h_first ? o : o + D;
    float* oe = h_first ? o + D : o;
    for (uint32_t c = threadIdx.x; c < D; c += kT) {
        oh[c] = h[c] * ih * wa[c];
        oe[c] = er[c] * ie * wb[c];
    }
}

// ROPE_TYPE_NORM on 64-dim rope slices: out[row][head] = rope(in[row][head], pos0 + row), adjacent pairs,
// theta^(-2i/64). in == out is allowed. One thread per pair: grid covers rows * heads * 32 threads.
extern "C" __global__ __launch_bounds__(kT, 4)
void vj_dfly2_rope_kernel(const float* __restrict__ in, float* __restrict__ out, uint32_t rows, uint32_t heads,
                          uint32_t in_row, uint32_t in_head, uint32_t out_row, uint32_t out_head, uint32_t pos0,
                          float log2_theta) {
    const uint32_t t = blockIdx.x * kT + threadIdx.x;
    if (t >= rows * heads * 32u) return;
    const uint32_t i = t & 31u, rh = t >> 5, h = rh % heads, r = rh / heads;
    const float inv = exp2f(-log2_theta * static_cast<float>(2u * i) / 64.0f);
    float s, c;
    __sincosf(static_cast<float>(pos0 + r) * inv, &s, &c);
    const float* p = in + static_cast<uint64_t>(r) * in_row + static_cast<uint64_t>(h) * in_head + 2u * i;
    const float x0 = p[0], x1 = p[1];
    float* q = out + static_cast<uint64_t>(r) * out_row + static_cast<uint64_t>(h) * out_head + 2u * i;
    q[0] = x0 * c - x1 * s;
    q[1] = x0 * s + x1 * c;
}

// Per-head small GEMM: y[b][h][o] = sum_i x[b][h][i] * W[h][i][o] (W FP16 [H][n_in][n_out]), optionally
// y *= sigmoid(gate[b][h*n_out + o]). Absorb: W = W_kb [H][192][512]; v-up: W = W_vb^T [H][512][256].
// Grid: H * ceil(n_out / 256) WGs. B <= 8, n_in <= 512.
extern "C" __global__ __launch_bounds__(kT, 4)
void vj_dfly2_head_gemm_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                               const float* __restrict__ gate, uint32_t H, uint32_t B, uint32_t n_in, uint32_t n_out,
                               uint32_t x_b, uint32_t x_h) {
    __shared__ float xs[8 * 512];
    const uint32_t tiles = (n_out + kT - 1u) / kT;
    const uint32_t h = blockIdx.x / tiles, o = (blockIdx.x % tiles) * kT + threadIdx.x;
    for (uint32_t k = threadIdx.x; k < B * n_in; k += kT) {
        const uint32_t b = k / n_in, i = k % n_in;
        xs[k] = x[static_cast<uint64_t>(b) * x_b + static_cast<uint64_t>(h) * x_h + i];
    }
    __syncthreads();
    if (o >= n_out) return;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint16_t* wr = W + static_cast<uint64_t>(h) * n_in * n_out + o;
    for (uint32_t i = 0; i < n_in; ++i) {
        const float wv = f16(wr[static_cast<uint64_t>(i) * n_out]);
#pragma unroll
        for (uint32_t b = 0; b < 8u; ++b)
            if (b < B) acc[b] = fmaf(xs[b * n_in + i], wv, acc[b]);
    }
#pragma unroll
    for (uint32_t b = 0; b < 8u; ++b) {
        if (b >= B) break;
        const uint64_t yi = (static_cast<uint64_t>(b) * H + h) * n_out + o;
        y[yi] = gate ? acc[b] * sigm(gate[yi]) : acc[b];
    }
}

// Absorbed MLA attention of one (head, query) per WG over [ctx rows (FP16 target latent / rope caches) | block rows
// (FP32)], with a per-head sink (one virtual key without value), an optional per-head relative-position bias
// rel_bias[h][q - j] on block keys, and blk_mode 1 = block key j visible only to queries q >= j (prefix).
// Query b of the grid has block slot q = b + q_slot0 (mask / rel-bias index only).
// q_abs [B][H][512] = q_nope W_kb; q_pe at q_pe + b*pe_b + h*pe_h (64, roped); out_lat [B][H][512].
// 4 waves stream the keys round-robin with an online softmax each; lane l owns latent dims 8l..8l+7 and rope dim l.
// ctx_rot_split = 1: the target's rope-key cache is stored split-half (the engine de-interleaves the rope rows of
// attn_kv_a_mqa when the blueprint's rotary pairs are adjacent, so cache[o] = k[o < 32 ? 2o : 2(o - 32) + 1]); the
// drafter's q_pe and block keys keep the adjacent-pair (ROPE_TYPE_NORM) order of the reference, so natural dim l is
// read from cache index (l odd ? 32 + l/2 : l/2). Block keys (FP32, the drafter's own) are never permuted.
// Grid: H * B WGs.
extern "C" __global__ __launch_bounds__(kT, 4)
void vj_dfly2_mla_attn_kernel(const float* __restrict__ q_abs, const float* __restrict__ q_pe, uint32_t pe_b,
                              uint32_t pe_h, const uint16_t* __restrict__ ctx_lat, const uint16_t* __restrict__ ctx_rot,
                              uint32_t n_ctx, const float* __restrict__ blk_lat, const float* __restrict__ blk_rot,
                              uint32_t n_blk, uint32_t blk_mode, const float* __restrict__ rel_bias,
                              const float* __restrict__ sink, float scale, float* __restrict__ out_lat, uint32_t H,
                              uint32_t q_slot0, uint32_t ctx_rot_split) {
    __shared__ float part[4][512];
    __shared__ float stat[4][2];
    const uint32_t h = blockIdx.x % H, b = blockIdx.x / H;
    const uint32_t lane = threadIdx.x & 63u, wv = threadIdx.x >> 6;
    const float* qa = q_abs + (static_cast<uint64_t>(b) * H + h) * 512u + lane * 8u;
    float q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) q[k] = qa[k];
    const float qp = q_pe[static_cast<uint64_t>(b) * pe_b + static_cast<uint64_t>(h) * pe_h + lane];
    const uint32_t rot_lane = ctx_rot_split ? ((lane & 1u) ? 32u + (lane >> 1) : (lane >> 1)) : lane;
    float m = -INFINITY, l = 0.0f, acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t qs = b + q_slot0;
    const uint32_t n_vis_blk = blk_mode ? (qs + 1u < n_blk ? qs + 1u : n_blk) : n_blk;
    const uint32_t n = n_ctx + n_vis_blk;
    for (uint32_t j = wv; j < n; j += 4u) {
        float c[8], r, bias = 0.0f;
        if (j < n_ctx) {
            const uint4 u = *reinterpret_cast<const uint4*>(ctx_lat + static_cast<uint64_t>(j) * 512u + lane * 8u);
            const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                c[2 * k] = f16(static_cast<uint16_t>(uw[k] & 0xFFFFu));
                c[2 * k + 1] = f16(static_cast<uint16_t>(uw[k] >> 16));
            }
            r = f16(ctx_rot[static_cast<uint64_t>(j) * 64u + rot_lane]);
        } else {
            const uint32_t jb = j - n_ctx;
            const float* bl = blk_lat + static_cast<uint64_t>(jb) * 512u + lane * 8u;
#pragma unroll
            for (int k = 0; k < 8; ++k) c[k] = bl[k];
            r = blk_rot[static_cast<uint64_t>(jb) * 64u + lane];
            if (rel_bias) bias = rel_bias[h * 16u + ((qs >= jb ? qs - jb : 0u) & 15u)];
        }
        float s = qp * r;
#pragma unroll
        for (int k = 0; k < 8; ++k) s = fmaf(q[k], c[k], s);
        s = wave_sum(s) * scale + bias;
        const float mn = fmaxf(m, s);
        const float a = __expf(m - mn), p = __expf(s - mn);
        l = l * a + p;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = fmaf(p, c[k], acc[k] * a);
        m = mn;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) part[wv][lane * 8u + k] = acc[k];
    if (lane == 0u) {
        stat[wv][0] = m;
        stat[wv][1] = l;
    }
    __syncthreads();
    const float sk = sink[h];
    float M = sk;
#pragma unroll
    for (int w = 0; w < 4; ++w) M = fmaxf(M, stat[w][0]);
    float L = __expf(sk - M), sc[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        sc[w] = stat[w][1] > 0.0f ? __expf(stat[w][0] - M) : 0.0f;
        L = fmaf(stat[w][1], sc[w], L);
    }
    const float iL = 1.0f / L;
    float* o = out_lat + (static_cast<uint64_t>(b) * H + h) * 512u;
    for (uint32_t d = threadIdx.x; d < 512u; d += kT)
        o[d] = (part[0][d] * sc[0] + part[1][d] * sc[1] + part[2][d] * sc[2] + part[3][d] * sc[3]) * iL;
}

// Router: s = sigmoid(m[b] . gate_w[e]) (FP32 [E][D]); top-k by s + bias; w = s / sum(s) * scale (norm = 1).
// Grid: B WGs; E <= 256, k <= 8.
extern "C" __global__ __launch_bounds__(kT, 4)
void vj_dfly2_router_kernel(const float* __restrict__ m, const float* __restrict__ gate_w, const float* __restrict__ bias,
                            int32_t* __restrict__ ids, float* __restrict__ wts, uint32_t E, uint32_t D, uint32_t k,
                            float scale, uint32_t norm) {
    __shared__ float s[256];
    const uint32_t lane = threadIdx.x & 63u, wv = threadIdx.x >> 6;
    const float* mr = m + static_cast<uint64_t>(blockIdx.x) * D;
    for (uint32_t e = wv; e < E; e += 4u) {
        const float* gw = gate_w + static_cast<uint64_t>(e) * D;
        float a = 0.0f;
        for (uint32_t c = lane; c < D; c += 64u) a = fmaf(mr[c], gw[c], a);
        a = wave_sum(a);
        if (lane == 0u) s[e] = sigm(a);
    }
    __syncthreads();
    if (threadIdx.x != 0u) return;
    int32_t sel[8];
    float sw[8], tot = 0.0f;
    for (uint32_t t = 0; t < k; ++t) {
        int32_t best = -1;
        float bv = -INFINITY;
        for (uint32_t e = 0; e < E; ++e) {
            bool used = false;
            for (uint32_t u = 0; u < t; ++u) used |= sel[u] == static_cast<int32_t>(e);
            const float v = s[e] + bias[e];
            if (!used && v > bv) { bv = v; best = static_cast<int32_t>(e); }
        }
        sel[t] = best;
        sw[t] = s[best];
        tot += sw[t];
    }
    const float inv = norm ? scale / fmaxf(tot, 6.103515625e-5f) : scale;
    for (uint32_t t = 0; t < k; ++t) {
        ids[blockIdx.x * k + t] = sel[t];
        wts[blockIdx.x * k + t] = sw[t] * inv;
    }
}

// Expert-indexed Q8 GEMV: y[p][r] = W[ids[p]][r] . x[row(p)], row(p) = x_per_pair ? p : p / topk.
// W int8 [E][rows][cols] + FP16 per-32 scales [E][rows][cols/32]; x int8 [*][cols] + float scales (quant_batch).
// Grid: x = ceil(rows / 8) WGs (8 rows per WG, 32 lanes per row), y = n_pairs.
extern "C" __global__ __launch_bounds__(kT, 4)
void vj_dfly2_expert_q8_kernel(const int8_t* __restrict__ w, const uint16_t* __restrict__ wd,
                               const int8_t* __restrict__ x, const float* __restrict__ xd, float* __restrict__ y,
                               const int32_t* __restrict__ ids, uint32_t rows, uint32_t cols, uint32_t topk,
                               uint32_t x_per_pair) {
    const uint32_t sub = threadIdx.x & 31u, r = blockIdx.x * 8u + (threadIdx.x >> 5), p = blockIdx.y;
    if (r >= rows) return;
    const uint32_t nb = cols >> 5, n16 = cols >> 4;
    const uint64_t e = static_cast<uint64_t>(ids[p]);
    const int8_t* wr = w + (e * rows + r) * cols;
    const uint16_t* wdr = wd + (e * rows + r) * nb;
    const uint32_t xr = x_per_pair ? p : p / topk;
    const int8_t* xp = x + static_cast<uint64_t>(xr) * cols;
    const float* xs = xd + static_cast<uint64_t>(xr) * nb;
    float a = 0.0f;
    for (uint32_t t = sub; t < n16; t += 32u) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wr + (t << 4));
        const uint4 xv = *reinterpret_cast<const uint4*>(xp + (t << 4));
        int32_t d = dot4(wv.x, xv.x, 0);
        d = dot4(wv.y, xv.y, d);
        d = dot4(wv.z, xv.z, d);
        d = dot4(wv.w, xv.w, d);
        a = fmaf(static_cast<float>(d), f16(wdr[t >> 1]) * xs[t >> 1], a);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor(a, o, 32);
    if (sub == 0u) y[static_cast<uint64_t>(p) * rows + r] = a;
}

// SwiGLU over a fused [gate | up] row: out[r][i] = silu(min(g, lim)) * clamp(u, -lim, lim) (lim > 0), else silu(g) * u.
// g = in[r*in_stride + i], u = in[r*in_stride + u_off + i]. Grid covers rows * n threads.
extern "C" __global__ __launch_bounds__(kT, 4)
void vj_dfly2_swiglu_kernel(const float* __restrict__ in, float* __restrict__ out, uint32_t rows, uint32_t n,
                            uint32_t in_stride, uint32_t u_off, float lim) {
    const uint32_t t = blockIdx.x * kT + threadIdx.x;
    if (t >= rows * n) return;
    const uint32_t r = t / n, i = t % n;
    float g = in[static_cast<uint64_t>(r) * in_stride + i], u = in[static_cast<uint64_t>(r) * in_stride + u_off + i];
    if (lim > 0.0f) {
        g = fminf(g, lim);
        u = fminf(fmaxf(u, -lim), lim);
    }
    out[t] = silu(g) * u;
}

// out[b][i] = sum_k wts[b][k] * y[b*topk + k][i]. Grid covers B * n threads.
extern "C" __global__ __launch_bounds__(kT, 4)
void vj_dfly2_moe_combine_kernel(const float* __restrict__ y, const float* __restrict__ wts, float* __restrict__ out,
                                 uint32_t B, uint32_t topk, uint32_t n) {
    const uint32_t t = blockIdx.x * kT + threadIdx.x;
    if (t >= B * n) return;
    const uint32_t b = t / n, i = t % n;
    float a = 0.0f;
    for (uint32_t k = 0; k < topk; ++k) a = fmaf(wts[b * topk + k], y[(static_cast<uint64_t>(b) * topk + k) * n + i], a);
    out[t] = a;
}

// hidden_correction head mix: out[b][h][v] = ctx[b][h][v] + sigmoid(bg[b][h] + gate_bias[h][b + slot0]) * blk[b][h][v].
// bg: block_gate projection [B][H]; gate_bias FP32 [H][16]. Grid covers B * H * dv threads.
extern "C" __global__ __launch_bounds__(kT, 4)
void vj_dfly2_hc_mix_kernel(const float* __restrict__ ctx, const float* __restrict__ blk, const float* __restrict__ bg,
                            const float* __restrict__ gate_bias, float* __restrict__ out, uint32_t B, uint32_t H,
                            uint32_t dv, uint32_t slot0) {
    const uint32_t t = blockIdx.x * kT + threadIdx.x;
    if (t >= B * H * dv) return;
    const uint32_t bh = t / dv, h = bh % H, b = bh / H;
    out[t] = ctx[t] + sigm(bg[b * H + h] + gate_bias[h * 16u + ((b + slot0) & 15u)]) * blk[t];
}

// out[t] = a[t] + (g ? g[t % D] : 1) * b[t] + (c ? c[t] : 0); out may alias a. Grid covers n threads.
// mtp_fusion: x0 = e0 + gate * fused.  hidden correction: y_i = x_i + mlp_i + o_proj_i.
extern "C" __global__ __launch_bounds__(kT, 4)
void vj_dfly2_add3_kernel(float* out, const float* a, const float* __restrict__ b, const float* __restrict__ c,
                          const float* __restrict__ g, uint32_t n, uint32_t D) {
    const uint32_t t = blockIdx.x * kT + threadIdx.x;
    if (t >= n) return;
    const float bv = b[t];
    out[t] = a[t] + (g ? g[t % D] * bv : bv) + (c ? c[t] : 0.0f);
}

// Embedding gather from a raw ggml Q8_0 table (34-byte blocks: FP16 d, 32 x int8): out[r] = dequant(table[ids[r]]).
// ids live in device memory (drafted tokens written by vj_dfly2_argmax_kernel are consumed without a host trip).
// Grid: rows WGs; D % 32 == 0.
extern "C" __global__ __launch_bounds__(kT, 4)
void vj_dfly2_embed_q8_kernel(const uint8_t* __restrict__ table, const int32_t* __restrict__ ids,
                              float* __restrict__ out, uint32_t D) {
    const uint32_t nb = D >> 5;
    const uint8_t* row = table + static_cast<uint64_t>(static_cast<uint32_t>(ids[blockIdx.x])) * nb * 34u;
    float* o = out + static_cast<uint64_t>(blockIdx.x) * D;
    for (uint32_t c = threadIdx.x; c < D; c += kT) {
        const uint8_t* blk = row + (c >> 5) * 34u;
        const uint16_t dh = static_cast<uint16_t>(blk[0] | (static_cast<uint16_t>(blk[1]) << 8));
        o[c] = f16(dh) * static_cast<float>(static_cast<int8_t>(blk[2u + (c & 31u)]));
    }
}

// out[b] = argmax_v logits[b][v] (lowest index on ties). Grid: B WGs.
extern "C" __global__ __launch_bounds__(kT, 4)
void vj_dfly2_argmax_kernel(const float* __restrict__ logits, int32_t* __restrict__ out, uint32_t V) {
    __shared__ float bv[4];
    __shared__ int32_t bi[4];
    const float* lr = logits + static_cast<uint64_t>(blockIdx.x) * V;
    float v = -INFINITY;
    int32_t idx = 0x7fffffff;
    for (uint32_t i = threadIdx.x; i < V; i += kT)
        if (lr[i] > v) { v = lr[i]; idx = static_cast<int32_t>(i); }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
        const float ov = __shfl_xor(v, o, 64);
        const int32_t oi = __shfl_xor(idx, o, 64);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if ((threadIdx.x & 63u) == 0u) {
        bv[threadIdx.x >> 6] = v;
        bi[threadIdx.x >> 6] = idx;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        for (int w = 1; w < 4; ++w)
            if (bv[w] > v || (bv[w] == v && bi[w] < idx)) { v = bv[w]; idx = bi[w]; }
        out[blockIdx.x] = idx;
    }
}

// ABI marker (no work): this object's vj_dfly2_mla_attn_kernel takes the trailing ctx_rot_split kernarg (116 B).
// GpuDrafter::init refuses an older vj_dfly2_hy4.hsaco without it, whose attention would read the target's split-half
// rope-key cache with natural indexing and silently draft at tau ~1.5.
extern "C" __global__ __launch_bounds__(64, 1) void vj_dfly2_abi_rotsplit_v1() {
    uint32_t v = threadIdx.x;
    asm volatile("" : "+v"(v));
}
