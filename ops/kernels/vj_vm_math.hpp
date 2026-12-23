// SPDX-License-Identifier: AGPL-3.0-only
// Shared host + device math for the universal VM's model-family opcodes (24..36 in vj_vm_desc.hpp).
//
// Every function here is the exact per-element arithmetic the gfx906 kernel (ops/kernels/vj_universal_vm.hip) runs,
// compiled unchanged into the CPU tests (tests/test_vm_ops.cpp). The tests check it against independent naive
// formulations transcribed from the reference graphs on disk (llama.cpp forks: qwen4exp.cpp, hy-v4.cpp, the CPU
// ggml ops gated_delta_net / ssm_conv / l2_norm), and the IQ decoders against core/quant_repacker's DecoderRegistry,
// which is bit-identical to ggml's dequantize_row_*. A kernel-side reduction (RMS, dot products) is an input here:
// the kernel computes it with a wave reduction and passes the value in, so only the reduction order differs between
// the CPU oracle and the GPU (float rounding, not semantics).
//
// Nothing in this header has run on a GPU: device behaviour is unverified until a rig run.
#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define VJ_HD __host__ __device__ __forceinline__
#define VJ_CONST __constant__
#else
#include <cmath>
#define VJ_HD inline
#define VJ_CONST
#endif

namespace vegajet::vmmath {

// ---- scalar helpers (ggml definitions) -----------------------------------------------------------------------------
VJ_HD float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
VJ_HD float silu(float x) { return x / (1.0f + expf(-x)); }
// ggml_softplus: x > 20 ? x : log(1 + exp(x))
VJ_HD float softplus(float x) { return x > 20.0f ? x : logf(1.0f + expf(x)); }
VJ_HD float rms_inv(float sumsq, uint32_t n, float eps) { return 1.0f / sqrtf(sumsq / static_cast<float>(n) + eps); }
// build_gdn_l2_norm: rms_norm(x, eps/n) / sqrt(n) == x / sqrt(sum x^2 + eps)
VJ_HD float l2_inv(float sumsq, float eps) { return 1.0f / sqrtf(sumsq + eps); }
VJ_HD float half_to_float(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {  // subnormal: renormalise
            uint32_t mm = m, ee = 113u;
            while ((mm & 0x400u) == 0) { mm <<= 1; --ee; }
            bits = s | (ee << 23) | ((mm & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

// ---- hyper-connections ---------------------------------------------------------------------------------------------
// Two families, both with `hc` streams of width d stored [hc][d]:
//  gated (qwen4exp build_hc_mix / build_hc_combine):
//    xn[c][i]  = rms(x[c]) * gamma[c][i]                   (HcNorm, per-stream)
//    lo        = silu((W_down xn) / hc); gate = W_up lo     (GEMVs + HcActScale)
//    mixed[i]  = (1/hc) sum_c xn[c][i] * sigmoid(gate[c][i])                       -> hc_gated_mean
//    inject    = W_inject xn;  res[c][i] += out[i] * 2 * sigmoid(inject[c] / hc)   -> hc_post_weight_gated
//  independent iHC (hy_v4 build_hc_pre / build_hc_post / build_hc_head):
//    mixes     = W_fn rms(flat x)                           (HcNorm with FlatNorm, then a GEMV)
//    pre[c]    = sigmoid(mixes[c] * scale[0] + base[c]) + eps
//    mixed[i]  = sum_c x[c][i] * pre[c]       (raw x, not normalised)               -> hc_weighted_sum
//    post[c]   = magnitude * sigmoid(mixes[hc + c] * scale[1] + base[hc + c]) + eps
//    res[c][i] += out[i] * post[c]
VJ_HD float hc_gated_mean(const float* xn, const float* gate, uint32_t hc, uint32_t d, uint32_t i) {
    float s = 0.0f;
    for (uint32_t c = 0; c < hc; ++c) s += xn[c * d + i] * sigmoid(gate[c * d + i]);
    return s * (1.0f / static_cast<float>(hc));
}
VJ_HD float hc_pre_coeff(const float* mixes, const float* base, const float* scale, uint32_t c, float eps) {
    return sigmoid(mixes[c] * scale[0] + base[c]) + eps;
}
VJ_HD float hc_weighted_sum(const float* x, const float* mixes, const float* base, const float* scale, uint32_t hc,
                            uint32_t d, uint32_t i, float eps) {
    float s = 0.0f;
    for (uint32_t c = 0; c < hc; ++c) s += x[c * d + i] * hc_pre_coeff(mixes, base, scale, c, eps);
    return s;
}
VJ_HD float hc_post_weight_gated(const float* inject, uint32_t hc, uint32_t c) {
    return 2.0f * sigmoid(inject[c] * (1.0f / static_cast<float>(hc)));
}
VJ_HD float hc_post_weight_independent(const float* mixes, const float* base, const float* scale, uint32_t hc,
                                       uint32_t c, float magnitude, float eps) {
    return magnitude * sigmoid(mixes[hc + c] * scale[1] + base[hc + c]) + eps;
}
VJ_HD float hc_act_scale(float x, uint32_t hc) { return silu(x * (1.0f / static_cast<float>(hc))); }

// ---- gated delta net (qwen4exp build_layer_attn_linear; ggml gated_delta_net, scalar gate) -------------------------
// conv: out[ch] = silu(sum_{k<K-1} state[ch][k] * w[ch][k] + x[ch] * w[ch][K-1]); state is oldest first.
VJ_HD float gdn_conv_channel(const float* state, const float* w, float x_new, uint32_t K) {
    float s = 0.0f;
    for (uint32_t k = 0; k + 1 < K; ++k) s += state[k] * w[k];
    s += x_new * w[K - 1];
    return silu(s);
}
VJ_HD void gdn_conv_shift(float* state, float x_new, uint32_t K) {
    for (uint32_t k = 0; k + 2 < K; ++k) state[k] = state[k + 1];
    if (K >= 2) state[K - 2] = x_new;
}
// One value column j of v-head h. conv holds the convolved [q(nk*dk) | k(nk*dk) | v(nv*dv)] row; the k-head of
// v-head h is h % nk (ggml_repeat semantics in the reference). state is [nv][dv][dk] (row j of head h = column j of
// S, contiguous over i, as ggml stores it). alpha/beta are the raw projections; a is ssm_a (= -exp(A_log)).
// Returns the output element; updates state row j in place.
VJ_HD float gdn_column(const float* conv, const float* alpha, const float* beta_raw, const float* dt_bias,
                       const float* a, float* state, uint32_t nk, uint32_t nv, uint32_t dk, uint32_t dv, uint32_t h,
                       uint32_t j, float q_inv, float k_inv) {
    const uint32_t kh = h % nk;
    const float* q = conv + static_cast<uint64_t>(kh) * dk;
    const float* k = conv + static_cast<uint64_t>(nk) * dk + static_cast<uint64_t>(kh) * dk;
    const float v = conv[2ull * nk * dk + static_cast<uint64_t>(h) * dv + j];
    const float g = expf(softplus(alpha[h] + dt_bias[h]) * a[h]);
    const float beta = sigmoid(beta_raw[h]);
    float* s = state + (static_cast<uint64_t>(h) * dv + j) * dk;
    float pred = 0.0f;
    for (uint32_t i = 0; i < dk; ++i) {
        s[i] *= g;
        pred += s[i] * (k[i] * k_inv);
    }
    const float delta = (v - pred) * beta;
    float o = 0.0f;
    for (uint32_t i = 0; i < dk; ++i) {
        s[i] += (k[i] * k_inv) * delta;
        o += s[i] * (q[i] * q_inv);
    }
    (void)nv;
    return o * (1.0f / sqrtf(static_cast<float>(dv)));
}
// ---- Kimi delta attention (bailingmoe3 KDA layers; vj_vm_desc.hpp KdaDelta / KdaDesc) -------------------------------
// Safe gate (llama.cpp bailingmoe3.cpp): g = lower_bound * sigmoid(a_h * (f + dt_bias)), a = ssm_a = exp(A_log). The
// log-decay of key channel i of head h; the recurrence multiplies by exp(g).
VJ_HD float kda_gate(float f, float dt_bias, float a, float lower_bound) {
    return lower_bound * sigmoid(a * (f + dt_bias));
}
// One value column j of head h (ggml gated_delta_net with g [S_k, H]: every key row i of S decays by exp(g_i)).
// q / k / v are the convolved streams, head h at offset h * dk (q, k) and h * dv (v); g [nh * dk] the gates above;
// beta_raw the ssm_beta projection [nh]; state [nh][dv][dk] as gdn_column. q_inv / k_inv are the head's
// l2_inv(sum x^2, eps); the 1/sqrt(dk) query scale of build_delta_net is applied to q (ggml scales q, not o).
VJ_HD float kda_column(const float* q, const float* k, const float* v, const float* g, const float* beta_raw,
                       float* state, uint32_t dk, uint32_t dv, uint32_t h, uint32_t j, float q_inv, float k_inv) {
    const float* qh = q + static_cast<uint64_t>(h) * dk;
    const float* kh = k + static_cast<uint64_t>(h) * dk;
    const float* gh = g + static_cast<uint64_t>(h) * dk;
    const float vj = v[static_cast<uint64_t>(h) * dv + j];
    const float beta = sigmoid(beta_raw[h]);
    const float qs = q_inv * (1.0f / sqrtf(static_cast<float>(dk)));
    float* s = state + (static_cast<uint64_t>(h) * dv + j) * dk;
    float pred = 0.0f;
    for (uint32_t i = 0; i < dk; ++i) {
        s[i] *= expf(gh[i]);
        pred += s[i] * (kh[i] * k_inv);
    }
    const float delta = (vj - pred) * beta;
    float o = 0.0f;
    for (uint32_t i = 0; i < dk; ++i) {
        s[i] += (kh[i] * k_inv) * delta;
        o += s[i] * (qh[i] * qs);
    }
    return o;
}
// SiluClampPost (llama.cpp build_ffn / build_moe_ffn outside the swiglu_clamp archs): min(silu(a), L) * clamp(b, -L, L)
// for L > 1e-6, plain silu(a) * b otherwise.
VJ_HD float silu_clamp_post(float a, float b, float limit) {
    if (!(limit > 1e-6f)) return silu(a) * b;
    const float act = silu(a);
    const float up = b < -limit ? -limit : (b > limit ? limit : b);
    return (act > limit ? limit : act) * up;
}
// build_norm_gated: rms(x) * w * act(z), act = silu (ssm.gate_silu) or sigmoid (released checkpoint default).
VJ_HD float gated_norm_elem(float x, float inv, float w, float z, bool silu_gate) {
    return x * inv * w * (silu_gate ? silu(z) : sigmoid(z));
}

// ---- absorbed MLA (hy_v4 build_attention) --------------------------------------------------------------------------
// q_abs[h][r] = sum_n wk_b[h][r][n] * q[h * stride + n]   (wk_b ggml {nope, kv_lora, H})
VJ_HD float mla_absorb(const float* q, const float* wk_b32, const uint16_t* wk_b16, uint32_t h, uint32_t r,
                       uint32_t nope, uint32_t kv_lora, uint32_t stride) {
    const uint64_t row = (static_cast<uint64_t>(h) * kv_lora + r) * nope;
    float s = 0.0f;
    for (uint32_t n = 0; n < nope; ++n)
        s += (wk_b16 ? half_to_float(wk_b16[row + n]) : wk_b32[row + n]) * q[static_cast<uint64_t>(h) * stride + n];
    return s;
}
// First visible key of a sliding window of `window` tokens ending at token `tokens - 1` (0 = no window).
VJ_HD uint32_t window_start(uint32_t tokens, uint32_t window) {
    return (window == 0u || tokens <= window) ? 0u : tokens - window;
}

// ---- sparse indexers -----------------------------------------------------------------------------------------------
// score = scale * sum_h w_h * relu(q_h . k)   (w == nullptr -> w_h = 1: the qwen4exp QSA form; the DSA form folds
// 1/sqrt(dim * heads) into scale)
VJ_HD float indexer_score(const float* q, const float* key, const float* w, uint32_t heads, uint32_t dim, float scale) {
    float s = 0.0f;
    for (uint32_t h = 0; h < heads; ++h) {
        float d = 0.0f;
        for (uint32_t i = 0; i < dim; ++i) d += q[static_cast<uint64_t>(h) * dim + i] * key[i];
        s += (w ? w[h] : 1.0f) * (d > 0.0f ? d : 0.0f);
    }
    return s * scale;
}
// Total order used by the top-k selection: larger score first, then smaller index. Returned as a 64-bit key whose
// unsigned order is that order, so a selection is unique even with tied scores.
VJ_HD uint64_t topk_key(float score, uint32_t index) {
    uint32_t b;
    __builtin_memcpy(&b, &score, 4);
    b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);  // monotone float -> uint
    return (static_cast<uint64_t>(b) << 32) | static_cast<uint64_t>(0xffffffffu - index);
}

// ---- n-gram tables (qwen4exp build_ple) ----------------------------------------------------------------------------
// gate_c = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6))), s = dot(norm_k(key_c), norm_q(hidden_c)) / sqrt(d)
VJ_HD float ple_gate(float dot_normed, uint32_t d) {
    const float s = dot_normed * (1.0f / sqrtf(static_cast<float>(d)));
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    return sigmoid(s > 0.0f ? mag : (s < 0.0f ? -mag : 0.0f));
}
// Depthwise causal conv dilated by `dil`: out = sum_k w[k] * x(t - (K-1-k)*dil); hist holds the (K-1)*dil previous
// inputs of this channel, oldest first.
VJ_HD float ple_conv_channel(const float* hist, const float* w, float x_now, uint32_t K, uint32_t dil) {
    const uint32_t H = (K - 1u) * dil;
    float s = 0.0f;
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t back = (K - 1u - k) * dil;
        s += w[k] * (back == 0u ? x_now : hist[H - back]);
    }
    return s;
}
VJ_HD void ple_conv_shift(float* hist, float x_now, uint32_t K, uint32_t dil) {
    const uint32_t H = (K - 1u) * dil;
    for (uint32_t i = 0; i + 1 < H; ++i) hist[i] = hist[i + 1];
    if (H) hist[H - 1] = x_now;
}

// ---- IQ / small-block decoders over the VJ_IQ_PACKED planes --------------------------------------------------------
// VJ_IQ_PACKED (core/quant_repacker repack_to_vj_iq) splits every disk block into a scale, sign and index plane by
// fixed byte segments (iq_block_segments). IqBlocks maps a disk-block byte offset back to its plane, so the decoders
// below are written against the ggml block layout and read the planes directly.
enum IqPlaneId : uint8_t { kScale = 0, kSign = 1, kIndex = 2 };
struct IqSeg { uint16_t off, bytes; uint8_t plane; };
struct IqLayout { uint32_t block_bytes, block_elems, n_segs; IqSeg segs[18]; uint32_t plane_bytes[3]; };

VJ_HD bool iq_layout(uint32_t type, IqLayout& L) {
    L = IqLayout{};
    auto add = [&L](uint16_t off, uint16_t bytes, uint8_t plane) {
        L.segs[L.n_segs++] = IqSeg{off, bytes, plane};
        L.plane_bytes[plane] += bytes;
    };
    switch (type) {
        case 16:  // IQ2_XXS
            L.block_bytes = 66; L.block_elems = 256;
            add(0, 2, kScale);
            for (uint16_t g = 0; g < 8; ++g) { add(static_cast<uint16_t>(2 + 8 * g), 4, kIndex); add(static_cast<uint16_t>(6 + 8 * g), 4, kSign); }
            return true;
        case 22:  // IQ2_S
            L.block_bytes = 82; L.block_elems = 256;
            add(0, 2, kScale); add(2, 32, kIndex); add(34, 32, kSign); add(66, 8, kIndex); add(74, 8, kScale);
            return true;
        case 18:  // IQ3_XXS
            L.block_bytes = 98; L.block_elems = 256;
            add(0, 2, kScale); add(2, 64, kIndex); add(66, 32, kSign);
            return true;
        case 23:  // IQ4_XS
            L.block_bytes = 136; L.block_elems = 256;
            add(0, 8, kScale); add(8, 128, kIndex);
            return true;
        case 20:  // IQ4_NL
            L.block_bytes = 18; L.block_elems = 32;
            add(0, 2, kScale); add(2, 16, kIndex);
            return true;
        case 42:  // Q2_0
            L.block_bytes = 18; L.block_elems = 64;
            add(0, 2, kScale); add(2, 16, kIndex);
            return true;
        default:
            return false;
    }
}

// Block geometry and the disk-offset -> plane mapping as straight-line code (no tables), so the kernel keeps it in
// registers; iq_layout above is the same mapping as data, checked against iq_block_segments by the CPU test.
struct IqDims { uint32_t block_bytes, block_elems, plane_bytes[3]; };
VJ_HD bool iq_dims(uint32_t type, IqDims& D) {
    switch (type) {
        case 16: D = IqDims{66, 256, {2, 32, 32}}; return true;
        case 22: D = IqDims{82, 256, {10, 32, 40}}; return true;
        case 18: D = IqDims{98, 256, {2, 32, 64}}; return true;
        case 23: D = IqDims{136, 256, {8, 0, 128}}; return true;
        case 20: case 42: D = IqDims{18, type == 20 ? 32u : 64u, {2, 0, 16}}; return true;
        default: return false;
    }
}
// plane and offset inside that plane's per-block run for disk byte `off`
VJ_HD uint32_t iq_map(uint32_t type, uint32_t off, uint32_t& plane) {
    switch (type) {
        case 16:
            if (off < 2) { plane = kScale; return off; }
            off -= 2;
            if ((off & 7u) < 4u) { plane = kIndex; return (off >> 3) * 4u + (off & 7u); }
            plane = kSign; return (off >> 3) * 4u + (off & 7u) - 4u;
        case 22:
            if (off < 2) { plane = kScale; return off; }
            if (off < 34) { plane = kIndex; return off - 2; }
            if (off < 66) { plane = kSign; return off - 34; }
            if (off < 74) { plane = kIndex; return off - 66 + 32; }
            plane = kScale; return off - 74 + 2;
        case 18:
            if (off < 2) { plane = kScale; return off; }
            if (off < 66) { plane = kIndex; return off - 2; }
            plane = kSign; return off - 66;
        case 23:
            if (off < 8) { plane = kScale; return off; }
            plane = kIndex; return off - 8;
        default:  // IQ4_NL, Q2_0
            if (off < 2) { plane = kScale; return off; }
            plane = kIndex; return off - 2;
    }
}
struct IqBlocks {
    const uint8_t* plane[3];
    uint32_t type;
    IqDims D;
    VJ_HD uint8_t byte(uint64_t blk, uint32_t off) const {
        uint32_t p = 0;
        const uint32_t o = iq_map(type, off, p);
        const uint8_t* base = p == kScale ? plane[kScale] : (p == kSign ? plane[kSign] : plane[kIndex]);
        const uint32_t pb = p == kScale ? D.plane_bytes[kScale] : (p == kSign ? D.plane_bytes[kSign] : D.plane_bytes[kIndex]);
        return base[blk * pb + o];
    }
    VJ_HD uint16_t u16(uint64_t blk, uint32_t off) const {
        return static_cast<uint16_t>(byte(blk, off) | (byte(blk, off + 1) << 8));
    }
    VJ_HD uint32_t u32(uint64_t blk, uint32_t off) const {
        return static_cast<uint32_t>(u16(blk, off)) | (static_cast<uint32_t>(u16(blk, off + 2)) << 16);
    }
};

}  // namespace vegajet::vmmath

#include "ops/kernels/vj_vm_iq_tables.hpp"

namespace vegajet::vmmath {

// Weight k (0..block_elems-1) of block `blk`, exactly as ggml's dequantize_row_* computes it. The kernel calls it
// with a compile-time `type` (one instantiation per format keeps each GEMV's register use to its own decoder).
VJ_HD float iq_weight(const IqBlocks& B, uint32_t type, uint64_t blk, uint32_t k) {
    const float d = half_to_float(B.u16(blk, 0));
    switch (type) {
        case 16: {  // IQ2_XXS: qs u16[32]; per 32: aux32[0] = 4 grid bytes, aux32[1] = 4 x 7-bit signs | scale << 28
            const uint32_t ib = k / 32, l = (k % 32) / 8, j = k % 8;
            const uint32_t a1 = B.u32(blk, 2 + 8 * ib + 4);
            const uint8_t gi = B.byte(blk, 2 + 8 * ib + l);
            const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
            const uint8_t signs = iqt::ksigns_iq2xs[(a1 >> (7 * l)) & 127];
            const uint8_t g = static_cast<uint8_t>(iqt::iq2xxs_grid[gi] >> (8 * j));
            return db * static_cast<float>(g) * ((signs & iqt::kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        case 22: {  // IQ2_S: qs[32] grid low bytes, signs[32], qh[8], scales[8]
            const uint32_t ib = k / 32, l = (k % 32) / 8, j = k % 8;
            const uint8_t sc = B.byte(blk, 74 + ib);
            const float db = d * (0.5f + static_cast<float>(l < 2 ? (sc & 0xf) : (sc >> 4))) * 0.25f;
            const uint8_t qh = B.byte(blk, 66 + ib);
            const uint32_t idx = B.byte(blk, 2 + 4 * ib + l) | ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 0x300u);
            const uint8_t signs = B.byte(blk, 34 + 4 * ib + l);
            const uint8_t g = static_cast<uint8_t>(iqt::iq2s_grid[idx] >> (8 * j));
            return db * static_cast<float>(g) * ((signs & iqt::kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        case 18: {  // IQ3_XXS: qs[64] grid bytes, then u32 per 32 (4 x 7-bit signs | scale << 28)
            const uint32_t ib = k / 32, l = (k % 32) / 8, j = k % 8;
            const uint32_t aux = B.u32(blk, 66 + 4 * ib);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint8_t signs = iqt::ksigns_iq2xs[(aux >> (7 * l)) & 127];
            const uint8_t gi = B.byte(blk, 2 + 8 * ib + 2 * l + (j / 4));
            const uint8_t g = static_cast<uint8_t>(iqt::iq3xxs_grid[gi] >> (8 * (j % 4)));
            return db * static_cast<float>(g) * ((signs & iqt::kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        case 23: {  // IQ4_XS: d, scales_h u16, scales_l[4], qs[128]
            const uint32_t ib = k / 32, j = k % 32;
            const uint16_t sh = B.u16(blk, 2);
            const uint8_t sl = B.byte(blk, 4 + ib / 2);
            const int ls = ((sl >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t q = B.byte(blk, 8 + 16 * ib + (j % 16));
            return dl * static_cast<float>(iqt::kvalues_iq4nl[j < 16 ? (q & 0xf) : (q >> 4)]);
        }
        case 20: {  // IQ4_NL: d, qs[16]
            const uint8_t q = B.byte(blk, 2 + (k % 16));
            return d * static_cast<float>(iqt::kvalues_iq4nl[k < 16 ? (q & 0xf) : (q >> 4)]);
        }
        case 42: {  // Q2_0: d, qs[16]; code (qs[k/4] >> 2(k%4)) & 3 -> {-1, 0, 1, 2}
            const uint8_t q = static_cast<uint8_t>((B.byte(blk, 2 + k / 4) >> ((k % 4) * 2)) & 3);
            return static_cast<float>(static_cast<int>(q) - 1) * d;
        }
        default:
            return 0.0f;
    }
}

}  // namespace vegajet::vmmath
