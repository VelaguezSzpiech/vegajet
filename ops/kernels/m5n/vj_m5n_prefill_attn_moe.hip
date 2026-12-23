// SPDX-License-Identifier: AGPL-3.0-only
// Prefill-only (M >= 5) relatives of the kernels in vj_m5n_attn.hip and vj_m5n_moe.hip. They live in their own code object
// so that the decode code objects stay exactly as they are.
#include "vj_m5n_attn_body.hiph"

// LayerNorm (dim=3072) + fused Q8 quant (for sparse-attention indexer q_input_norm -> idx_q GEMM).
// Grid: M, block: 1024 (3 elements/thread; aligns 32-lane half-waves with 32-element Q8 blocks!).
extern "C" __global__ __launch_bounds__(1024)
void vj_m5n_layernorm_q8(const LayerNormArgs a, int8_t* out_q, float* out_s) {
    __shared__ float red[16];
    const uint32_t n = blockIdx.x, tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    const float* x = a.in + size_t(n) * 3072u;
    float xv[3], wv[3], bv[3];
    float s = 0.0f;
#pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        const uint32_t i = e * 1024u + tid;
        xv[e] = x[i];
        wv[e] = a.w[i];
        bv[e] = a.b[i];
        s += xv[e];
    }
    for (uint32_t o = 32; o; o >>= 1) s += __shfl_xor(s, o, 64);
    if (lane == 0u) red[wave] = s;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < 16u; ++w) sum += red[w];
    const float mean = sum * (1.0f / 3072.0f);
    __syncthreads();
    float vv = 0.0f;
#pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        const float d = xv[e] - mean;
        vv += d * d;
    }
    for (uint32_t o = 32; o; o >>= 1) vv += __shfl_xor(vv, o, 64);
    if (lane == 0u) red[wave] = vv;
    __syncthreads();
    float vsum = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < 16u; ++w) vsum += red[w];
    const float inv = rsqrtf(vsum * (1.0f / 3072.0f) + a.eps);
    const uint32_t lane32 = tid & 31u, blk_base = tid >> 5;
#pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        const uint32_t i = e * 1024u + tid;
        const float y = (xv[e] - mean) * inv * wv[e] + bv[e];
        const float amax = wave32_max(fabsf(y));
        const float sc = amax * (1.0f / 127.0f);
        const float qinv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        uint32_t w = static_cast<uint32_t>(static_cast<int>(rintf(y * qinv))) & 255u;
        w |= __shfl_xor(w << 8, 1, 64);
        w |= __shfl_xor(w << 16, 2, 64);
        if ((lane32 & 3u) == 0u) *reinterpret_cast<uint32_t*>(out_q + size_t(n) * 3072u + i) = w;
        if (lane32 == 0u) out_s[size_t(n) * 96u + e * 32u + blk_base] = sc;
    }
}

// Fused unpack + quantize from contiguous qkvik [M][nh*256 + 640]:
//   blk.x in [0, 2*nh)        : quantize Q head (blk.x>>1), half (blk.x&1) -> qrow
//   blk.x in [2*nh, 2*nh+4)   : quantize K/V half -> kv cache row (pos+t)
//   blk.x == 2*nh + 4         : LayerNorm(128) on ikf -> ikn (and quantize into ikey cache row pos+t!)
// Grid: (2*nh + 5, M), block: 64. Replaces 4 separate launches (attn_q, kv_append, layernorm, key part of idx_prep)!
extern "C" __global__ __launch_bounds__(64)
void vj_m5n_sattn_prep_qkvik(const float* qkvik, const float* kn_w, const float* kn_b,
                             uint8_t* qrow, uint8_t* kv, uint8_t* ikey,
                             uint32_t pos, uint32_t nh, uint32_t stride) {
    const uint32_t l = M5N_LANE, b = blockIdx.x, t = blockIdx.y;
    const float* row = qkvik + size_t(t) * stride;
    if (b < 2u * nh) {
        const uint32_t h = b >> 1, half = b & 1u;
        const float* src = row + h * kHeadDim + half * 128u;
        uint8_t* dst = qrow + (size_t(t) * nh + h) * kQRow;
        const float sc = quant128(src[l], src[l + 64u], dst + half * 128u);
        if (l == 0u) reinterpret_cast<float*>(dst + 256u)[half] = sc;
    } else if (b < 2u * nh + 4u) {
        const uint32_t kvb = b - 2u * nh;  // 0,1 = K halves, 2,3 = V halves
        const float* src = row + nh * kHeadDim + kvb * 128u;
        uint8_t* dst = kv + size_t(pos + t) * kKvRow;
        const float sc = quant128(src[l], src[l + 64u], dst + kvb * 128u);
        if (l == 0u) reinterpret_cast<float*>(dst + 512u)[kvb] = sc;
    } else {
        // LayerNorm(128, eps=1e-6) on ikf = row + nh*256 + 512, then quant128 directly into ikey[pos+t]!
        const float* src = row + nh * kHeadDim + 512u;
        const float v0 = src[l], v1 = src[l + 64u];
        float s = v0 + v1;
        for (uint32_t o = 32; o; o >>= 1) s += __shfl_xor(s, o, 64);
        const float mean = s * (1.0f / 128.0f);
        const float d0 = v0 - mean, d1 = v1 - mean;
        float vv = d0 * d0 + d1 * d1;
        for (uint32_t o = 32; o; o >>= 1) vv += __shfl_xor(vv, o, 64);
        const float inv = rsqrtf(vv * (1.0f / 128.0f) + 1e-6f);
        const float y0 = d0 * inv * kn_w[l] + kn_b[l];
        const float y1 = d1 * inv * kn_w[l + 64u] + kn_b[l + 64u];
        uint8_t* dst = ikey + size_t(pos + t) * kIkeyRow;
        const float sc = quant128(y0, y1, dst);
        if (l == 0u) reinterpret_cast<float*>(dst + 128u)[0] = sc;
    }
}

// Query-only idx_prep (when pos+M > 2048; ikey was already written by vj_m5n_sattn_prep_qkvik).
// Grid: M, block: 256.
extern "C" __global__ __launch_bounds__(256)
void vj_m5n_idx_prep_q(const float* q, const float* wp, uint8_t* iq, float* iw) {
    const uint32_t t = blockIdx.x, l = M5N_LANE, wave = threadIdx.x >> 6;
    const float* qs = q + (size_t(t) * kIdxHeads + wave) * kIdxDim;
    uint8_t* qr = iq + (size_t(t) * kIdxHeads + wave) * kIkeyRow;
    const float sc = quant128(qs[l], qs[l + 64u], qr);
    if (l == 0u) reinterpret_cast<float*>(qr + 128u)[0] = sc;
    if (wave == 0u && l < kIdxHeads)
        iw[t * kIdxHeads + l] = wp[t * kIdxHeads + l] * 0.044194173824159216f;
}

// Same router top-10, summing 4 deterministic Split-K partial buffers [4][M][512] produced by vj_m5n_router_gemm_*_sk4.
// Grid: M, block: 64.
extern "C" __global__ __launch_bounds__(64)
void vj_m5n_router_topk_sk4(const RouterArgs a, const uint32_t M) {
    const uint32_t l = M5N_LANE, t = blockIdx.x;
    const size_t sk_stride = size_t(M) * kExperts;
    const float* p0 = a.logits + size_t(t) * kExperts;
    const float* p1 = p0 + sk_stride;
    const float* p2 = p1 + sk_stride;
    const float* p3 = p2 + sk_stride;
    float key[8], sig[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t e = uint32_t(i) * 64u + l;
        const float lg = (p0[e] + p1[e]) + (p2[e] + p3[e]);
        sig[i] = 1.0f / (1.0f + expf(-lg));
        key[i] = sig[i] + a.bias[e];
    }
    float wsel = 0.0f;
    int idsel = 0;
    float sum = 0.0f;
#pragma clang loop unroll(disable)
    for (uint32_t k = 0; k < kTopK; ++k) {
        float rk = -3.4e38f, rs = 0.0f;
        int ri = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (key[i] > rk) { rk = key[i]; ri = int(i * 64 + l); rs = sig[i]; }
        }
        for (uint32_t o = 32; o; o >>= 1) {
            const float ok = __shfl_xor(rk, o, 64), os = __shfl_xor(rs, o, 64);
            const int oi = __shfl_xor(ri, o, 64);
            if (ok > rk || (ok == rk && oi < ri)) { rk = ok; ri = oi; rs = os; }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (int(i * 64 + l) == ri) key[i] = -3.4e38f;
        if (l == k) { idsel = ri; wsel = rs; }
        sum += rs;
    }
    if (l < kTopK) {
        a.ids[t * kTopK + l] = idsel;
        a.w[t * kTopK + l] = wsel / sum * a.scale;
    }
}
