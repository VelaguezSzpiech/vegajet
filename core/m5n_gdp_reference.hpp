// SPDX-License-Identifier: AGPL-3.0-only
// CPU reference of the gated DeltaProduct (GDP) mixer core, derived from the vLLM Mistral fork
// (mistral/Mistral5-NemoChonk-Preview @16916ca: mistral_large5/nvidia/gdp.py, fused_recurrent.py,
// layernorm_gated.py). Covers everything between the wq/wk/wv/wo_gate projections and wo.
//
// Per token t and head h (q[128], k[3][128], v[3][64], z[64], hidden x[D]):
//   conv   y = silu(sum_{i=0..3} w[c][i] * u_{t-3+i}[c]), per channel over q,k,v; u before position 0 is 0
//   norm   qhat = y_q / sqrt(|y_q|^2 + 1e-6) / sqrt(128),  khat_j = y_k_j / sqrt(|y_k_j|^2 + 1e-6)
//   gates  g = exp(-exp(A_log[h]) * softplus(w_decay[h].x + dt_bias[h])), beta_j = sigmoid(w_beta[3h+j].x)
//   state  S[64][128] *= g; for j=0..2: S += beta_j (y_v_j - S khat_j) khat_j^T
//   read   o = S qhat
//   output RMSNorm over the 64 values of the head of (o * silu(z)), eps 1e-5, times o_norm[h]
//
// Buffer layout for nh local heads (shared with ops/kernels/vj_m5n_gdp.hip). Order inside k, v, w_beta and
// the conv channels is update-major (all heads of Householder step j, then j+1), as in the published GGUF
// (llama.cpp conversion/nemochonk.py, _reorder_updates); the official safetensors are head-major.
//   proj [t][proj_stride] = q[nh][128] | k[3][nh][128] | v[3][nh][64] | gate[nh][64]
//   conv_w [nh*704][4] in the same channel order (q,k,v), tap 0 = oldest
//   conv_ring [kRing][nh*704]  raw conv inputs, slot = position % kRing
//   s_ring [kRing][nh][64][128] slot p % kRing = state after p tokens
//   w_decay rows [nh], w_beta rows [3][nh]; each row Q8: int8[dim] plus one f16 scale per 32 columns
//   neg_exp_a = -exp(A_log), the form the GGUF stores
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace vegajet::m5n {

inline constexpr uint32_t kQK = 128, kV = 64, kH = 3, kTaps = 4, kRing = 8;
inline constexpr uint32_t kConvPerHead = kQK + kH * kQK + kH * kV;    // 704
inline constexpr uint32_t kProjPerHead = kConvPerHead + kV;           // 768
inline constexpr uint32_t kStateElems = kV * kQK;                     // per head
inline constexpr float kL2Eps = 1e-6f, kRmsEps = 1e-5f;

inline float f16_to_f32(uint16_t h) {  // finite values only
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e ? std::ldexp(float(m | 1024), e - 25) : std::ldexp(float(m), -24);
    return (h & 0x8000) ? -v : v;
}
inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplusf(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

// global channel of per-head channel i (i < 704)
inline uint32_t conv_channel(uint32_t nh, uint32_t h, uint32_t i) {
    if (i < kQK) return h * kQK + i;
    if (i < kQK + kH * kQK) {
        const uint32_t m = i - kQK;
        return nh * kQK + (m / kQK * nh + h) * kQK + m % kQK;
    }
    const uint32_t m = i - kQK - kH * kQK;
    return nh * (kQK + kH * kQK) + (m / kV * nh + h) * kV + m % kV;
}

struct GdpWeights {
    uint32_t nh = 0, dim = 0;
    std::vector<int8_t> w_decay, w_beta;        // [nh][dim], [3][nh][dim]
    std::vector<uint16_t> w_decay_d, w_beta_d;  // f16 [nh][dim/32], [3][nh][dim/32]
    std::vector<float> dt_bias, neg_exp_a;      // [nh]
    std::vector<float> conv_w;      // [nh*704][4]
    std::vector<float> o_norm;      // [nh*64]
};

struct GdpState {
    std::vector<float> conv_ring, s_ring;
    explicit GdpState(uint32_t nh)
        : conv_ring(size_t(kRing) * nh * kConvPerHead, 0.0f), s_ring(size_t(kRing) * nh * kStateElems, 0.0f) {}
};

// Runs tokens at positions [pos, pos+m). proj: m rows of proj_stride floats, x: m rows of dim floats,
// out: m rows of nh*64 floats. Writes the state after every token into its ring slot, so any position in
// [pos, pos+m] can be resumed from (rollback) as long as m <= kRing - 3.
inline void gdp_reference(const GdpWeights& w, GdpState& st, const float* proj, uint32_t proj_stride,
                          const float* x, uint32_t pos, uint32_t m, float* out) {
    const uint32_t nh = w.nh, ch = nh * kConvPerHead;
    for (uint32_t h = 0; h < nh; ++h) {
        std::vector<float> S(kStateElems, 0.0f);
        if (pos) std::memcpy(S.data(), &st.s_ring[(size_t(pos % kRing) * nh + h) * kStateElems], kStateElems * 4);
        for (uint32_t t = 0; t < m; ++t) {
            const uint32_t p = pos + t;
            float y[kConvPerHead];
            for (uint32_t i = 0; i < kConvPerHead; ++i) {
                const uint32_t c = conv_channel(nh, h, i);
                const float u = proj[size_t(t) * proj_stride + c];
                float acc = w.conv_w[c * kTaps + 3] * u;
                for (uint32_t d = 3; d >= 1; --d) {
                    const float past = p >= d ? st.conv_ring[size_t((p - d) % kRing) * ch + c] : 0.0f;
                    acc = std::fma(w.conv_w[c * kTaps + 3 - d], past, acc);
                }
                st.conv_ring[size_t(p % kRing) * ch + c] = u;
                y[i] = acc * sigmoidf(acc);
            }
            for (uint32_t b = 0; b < 1 + kH; ++b) {
                float ss = 0.0f;
                for (uint32_t i = 0; i < kQK; ++i) ss += y[b * kQK + i] * y[b * kQK + i];
                float inv = 1.0f / std::sqrt(ss + kL2Eps);
                if (b == 0) inv /= std::sqrt(float(kQK));
                for (uint32_t i = 0; i < kQK; ++i) y[b * kQK + i] *= inv;
            }
            float ab[1 + kH] = {};
            for (uint32_t r = 0; r < 1 + kH; ++r) {
                const size_t row = r == 0 ? h : size_t(r - 1) * nh + h;
                const int8_t* q = (r == 0 ? w.w_decay : w.w_beta).data() + row * w.dim;
                const uint16_t* d = (r == 0 ? w.w_decay_d : w.w_beta_d).data() + row * (w.dim / 32);
                for (uint32_t i = 0; i < w.dim; ++i)
                    ab[r] += float(q[i]) * f16_to_f32(d[i / 32]) * x[size_t(t) * w.dim + i];
            }
            const float g = std::exp(w.neg_exp_a[h] * softplusf(ab[0] + w.dt_bias[h]));
            for (float& s : S) s *= g;
            for (uint32_t j = 0; j < kH; ++j) {
                const float beta = sigmoidf(ab[1 + j]);
                const float* k = &y[kQK + j * kQK];
                const float* v = &y[kQK * (1 + kH) + j * kV];
                for (uint32_t r = 0; r < kV; ++r) {
                    float pred = 0.0f;
                    for (uint32_t c = 0; c < kQK; ++c) pred += S[r * kQK + c] * k[c];
                    const float dv = beta * (v[r] - pred);
                    for (uint32_t c = 0; c < kQK; ++c) S[r * kQK + c] += dv * k[c];
                }
            }
            std::memcpy(&st.s_ring[(size_t((p + 1) % kRing) * nh + h) * kStateElems], S.data(), kStateElems * 4);
            float o[kV], ss = 0.0f;
            const float* z = &proj[size_t(t) * proj_stride + ch + h * kV];
            for (uint32_t r = 0; r < kV; ++r) {
                float acc = 0.0f;
                for (uint32_t c = 0; c < kQK; ++c) acc += S[r * kQK + c] * y[c];
                o[r] = acc * z[r] * sigmoidf(z[r]);
                ss += o[r] * o[r];
            }
            const float rn = 1.0f / std::sqrt(ss / float(kV) + kRmsEps);
            for (uint32_t r = 0; r < kV; ++r) out[size_t(t) * nh * kV + h * kV + r] = o[r] * rn * w.o_norm[h * kV + r];
        }
    }
}

}  // namespace vegajet::m5n
