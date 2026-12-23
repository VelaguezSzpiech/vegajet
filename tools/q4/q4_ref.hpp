// SPDX-License-Identifier: AGPL-3.0-only
// Exact CPU reference for Qwen4-35B-A3B: every block (HC, PLE n-gram + dilated conv1d,
// Linear Gated DeltaNet, Full GQA + QSA block-sparse indexer, MoE + Shared, MTP chaining)
// with exact rollback and tap capture. Uses parameterized Q8_G32 / Q4_G32 weight math.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include "ops/kernels/q4/q4_abi.hpp"
#include "tools/q4/q4_quant.hpp"

namespace vegajet::q4 {

struct RefConfig {
    uint32_t d = kD;
    uint32_t hc = kHc;
    uint32_t hc_lr = kHcLr;
    uint32_t n_layers = kLayers;
    uint32_t full_interval = kFullInterval;
    uint32_t ple_layer = kPleLayer;
    uint32_t lin_qk_heads = kLinKHeads;
    uint32_t lin_v_heads = kLinVHeads;
    uint32_t lin_head_dim = kLinHeadDim;
    uint32_t full_q_heads = kFullQHeads;
    uint32_t full_kv_heads = kFullKVHeads;
    uint32_t full_head_dim = kFullHeadDim;
    uint32_t rope_dim = kRopeDim;
    float rope_theta = kRopeTheta;
    uint32_t idx_q_heads = kIdxQHeads;
    uint32_t idx_dim = kIdxDim;
    uint32_t idx_pool = kIdxPool;
    uint32_t idx_budget = kIdxBudget;
    uint32_t n_experts = kNumExperts;
    uint32_t top_k = kTopK;
    uint32_t ff_exp = kFfExp;
    uint32_t ff_shared = kFfShared;
    uint32_t vocab = kVocab;
    uint32_t eos_token = kEosToken;
    float rms_eps = kRmsEps;
    WFormat dense_fmt = kWFmtQ8;
    WFormat exp_fmt = kWFmtQ4;
    bool has_ple = true;
    bool has_mtp = true;
    uint32_t ple_table_rows = 4096u; // synthetic default; real checkpoint is 160M rows in host RAM

    bool is_full(uint32_t il) const { return ((il + 1u) % full_interval) == 0u; }
    uint32_t hc_dim() const { return d * hc; }
};

struct HcWeights {
    std::vector<float> norm;   // [hc_dim]
    QMat down_inject;          // [hc_lr + hc, hc_dim] (or [hc_lr, hc_dim] for head mixer)
    QMat up;                   // [hc_dim, hc_lr]
    bool has_inject = true;
};

struct PleWeights {
    std::array<uint64_t, 3> mult{1000003ull, 1000033ull, 1000037ull};
    std::array<uint32_t, 16> head_offsets{};
    std::array<uint32_t, 16> head_vocabs{};
    std::vector<uint16_t> table_bf16; // [ple_table_rows, 128] BF16 (host RAM)
    QMat key_proj;                    // [hc_dim, d]
    QMat value_proj;                  // [d, d]
    std::vector<float> norm_key;      // [hc_dim]
    std::vector<float> norm_query;    // [hc_dim]
    std::vector<float> norm_conv;     // [hc_dim]
    std::vector<float> conv_w;        // [hc_dim, 4]
};

struct LayerWeights {
    bool is_full = false;
    HcWeights hc_attn;
    HcWeights hc_ffn;
    // Linear attention
    QMat lin_qkv;                     // [8192, d]
    QMat lin_z;                       // [4096, d]
    QMat lin_a;                       // [32, d]
    QMat lin_b;                       // [32, d]
    std::vector<float> lin_conv_w;    // [8192, 4]
    std::vector<float> lin_dt_bias;   // [32]
    std::vector<float> lin_ssm_a;     // [32] (-exp(A_log))
    std::vector<float> lin_norm;      // [128]
    QMat lin_out;                     // [d, 4096]
    // Full attention + QSA indexer
    QMat full_q_gate;                 // [8192, d] ([q|gate] interleaved per head)
    QMat full_k;                      // [512, d]
    QMat full_v;                      // [512, d]
    QMat full_o;                      // [d, 4096]
    std::vector<float> full_q_norm;   // [256]
    std::vector<float> full_k_norm;   // [256]
    QMat idx_qk;                      // [640, d] (512 Q | 128 K_raw)
    std::vector<float> idx_q_norm;    // [128]
    std::vector<float> idx_k_norm;    // [128]
    // MoE + Shared
    std::vector<uint16_t> router_bf16;// [n_experts, d]
    std::vector<QMat> exp_gate_up;    // [n_experts] each [2*ff_exp, d]
    std::vector<QMat> exp_down;       // [n_experts] each [d, ff_exp]
    std::vector<float> sh_gate_w;     // [d]
    QMat sh_gate_up;                  // [2*ff_shared, d]
    QMat sh_down;                     // [d, ff_shared]
};

struct MtpWeights {
    std::vector<float> enorm;         // [d]
    std::vector<float> hnorm;         // [hc_dim]
    QMat fc_embedding;                // [d, d]
    QMat fc_hidden;                   // [d, d]
    LayerWeights layer;               // full attention + MoE
    HcWeights hc_head;                // final HC mixer for MTP
};

struct RefModel {
    RefConfig cfg;
    std::vector<uint16_t> tok_embd_bf16; // [vocab, d]
    std::vector<LayerWeights> layers;
    PleWeights ple;
    HcWeights hc_head;
    QMat lm_head;                        // [vocab, d]
    MtpWeights mtp;
};

// Build a complete synthetic RefModel with exact shapes from config.
inline RefModel make_synth_model(const RefConfig& cfg, uint64_t seed = 42ull) {
    RefModel m;
    m.cfg = cfg;
    uint64_t s = seed;
    auto next_s = [&]() { return (s += 1009ull); };

    m.tok_embd_bf16 = synth_bf16(size_t(cfg.vocab) * cfg.d, next_s(), 0.05f);

    auto make_hc = [&](bool has_inj) {
        HcWeights h;
        h.has_inject = has_inj;
        h.norm = synth_f32(cfg.hc_dim(), next_s(), 0.8f, 1.2f);
        h.down_inject = synth_qmat(cfg.hc_lr + (has_inj ? cfg.hc : 0u), cfg.hc_dim(), cfg.dense_fmt, next_s(), 0.02f);
        h.up = synth_qmat(cfg.hc_dim(), cfg.hc_lr, cfg.dense_fmt, next_s(), 0.02f);
        return h;
    };

    auto make_layer = [&](bool is_full) {
        LayerWeights L;
        L.is_full = is_full;
        L.hc_attn = make_hc(true);
        L.hc_ffn = make_hc(true);
        if (!is_full) {
            const uint32_t kdim = cfg.lin_qk_heads * cfg.lin_head_dim;
            const uint32_t vdim = cfg.lin_v_heads * cfg.lin_head_dim;
            const uint32_t cdim = 2u * kdim + vdim;
            L.lin_qkv = synth_qmat(cdim, cfg.d, cfg.dense_fmt, next_s(), 0.02f);
            L.lin_z = synth_qmat(vdim, cfg.d, cfg.dense_fmt, next_s(), 0.02f);
            L.lin_a = synth_qmat(cfg.lin_v_heads, cfg.d, cfg.dense_fmt, next_s(), 0.02f);
            L.lin_b = synth_qmat(cfg.lin_v_heads, cfg.d, cfg.dense_fmt, next_s(), 0.02f);
            L.lin_conv_w = synth_f32(size_t(cdim) * 4u, next_s(), -0.3f, 0.3f);
            L.lin_dt_bias = synth_f32(cfg.lin_v_heads, next_s(), -1.0f, 1.0f);
            L.lin_ssm_a = synth_f32(cfg.lin_v_heads, next_s(), -1.5f, -0.05f); // -exp(A_log) < 0
            L.lin_norm = synth_f32(cfg.lin_head_dim, next_s(), 0.8f, 1.2f);
            L.lin_out = synth_qmat(cfg.d, vdim, cfg.dense_fmt, next_s(), 0.02f);
        } else {
            const uint32_t qdim = cfg.full_q_heads * cfg.full_head_dim;
            const uint32_t kvdim = cfg.full_kv_heads * cfg.full_head_dim;
            L.full_q_gate = synth_qmat(qdim * 2u, cfg.d, cfg.dense_fmt, next_s(), 0.02f);
            L.full_k = synth_qmat(kvdim, cfg.d, cfg.dense_fmt, next_s(), 0.02f);
            L.full_v = synth_qmat(kvdim, cfg.d, cfg.dense_fmt, next_s(), 0.02f);
            L.full_o = synth_qmat(cfg.d, qdim, cfg.dense_fmt, next_s(), 0.02f);
            L.full_q_norm = synth_f32(cfg.full_head_dim, next_s(), 0.8f, 1.2f);
            L.full_k_norm = synth_f32(cfg.full_head_dim, next_s(), 0.8f, 1.2f);
            L.idx_qk = synth_qmat((cfg.idx_q_heads + 1u) * cfg.idx_dim, cfg.d, cfg.dense_fmt, next_s(), 0.02f);
            L.idx_q_norm = synth_f32(cfg.idx_dim, next_s(), 0.8f, 1.2f);
            L.idx_k_norm = synth_f32(cfg.idx_dim, next_s(), 0.8f, 1.2f);
        }
        L.router_bf16 = synth_bf16(size_t(cfg.n_experts) * cfg.d, next_s(), 0.05f);
        L.exp_gate_up.reserve(cfg.n_experts);
        L.exp_down.reserve(cfg.n_experts);
        for (uint32_t e = 0; e < cfg.n_experts; ++e) {
            L.exp_gate_up.push_back(synth_qmat(2u * cfg.ff_exp, cfg.d, cfg.exp_fmt, next_s(), 0.02f));
            L.exp_down.push_back(synth_qmat(cfg.d, cfg.ff_exp, cfg.exp_fmt, next_s(), 0.02f));
        }
        L.sh_gate_w = synth_f32(cfg.d, next_s(), -0.05f, 0.05f);
        L.sh_gate_up = synth_qmat(2u * cfg.ff_shared, cfg.d, cfg.dense_fmt, next_s(), 0.02f);
        L.sh_down = synth_qmat(cfg.d, cfg.ff_shared, cfg.dense_fmt, next_s(), 0.02f);
        return L;
    };

    m.layers.reserve(cfg.n_layers);
    for (uint32_t il = 0; il < cfg.n_layers; ++il) {
        m.layers.push_back(make_layer(cfg.is_full(il)));
    }

    if (cfg.has_ple) {
        const uint32_t per_head = cfg.ple_table_rows / 16u;
        for (uint32_t h = 0; h < 16u; ++h) {
            m.ple.head_offsets[h] = h * per_head;
            m.ple.head_vocabs[h] = per_head;
        }
        m.ple.table_bf16 = synth_bf16(size_t(cfg.ple_table_rows) * 128u, next_s(), 0.05f);
        m.ple.key_proj = synth_qmat(cfg.hc_dim(), cfg.d, cfg.dense_fmt, next_s(), 0.02f);
        m.ple.value_proj = synth_qmat(cfg.d, cfg.d, cfg.dense_fmt, next_s(), 0.02f);
        m.ple.norm_key = synth_f32(cfg.hc_dim(), next_s(), 0.8f, 1.2f);
        m.ple.norm_query = synth_f32(cfg.hc_dim(), next_s(), 0.8f, 1.2f);
        m.ple.norm_conv = synth_f32(cfg.hc_dim(), next_s(), 0.8f, 1.2f);
        m.ple.conv_w = synth_f32(size_t(cfg.hc_dim()) * 4u, next_s(), -0.3f, 0.3f);
    }

    m.hc_head = make_hc(false);
    m.lm_head = synth_qmat(cfg.vocab, cfg.d, cfg.dense_fmt, next_s(), 0.02f);

    if (cfg.has_mtp) {
        m.mtp.enorm = synth_f32(cfg.d, next_s(), 0.8f, 1.2f);
        m.mtp.hnorm = synth_f32(cfg.hc_dim(), next_s(), 0.8f, 1.2f);
        m.mtp.fc_embedding = synth_qmat(cfg.d, cfg.d, cfg.dense_fmt, next_s(), 0.02f);
        m.mtp.fc_hidden = synth_qmat(cfg.d, cfg.d, cfg.dense_fmt, next_s(), 0.02f);
        m.mtp.layer = make_layer(true);
        m.mtp.hc_head = make_hc(false);
    }
    return m;
}

// Per-chat recurrent + KV + indexer state (with full snapshot/rollback support).
struct RefState {
    uint32_t pos = 0;
    std::vector<int32_t> tok_hist; // committed tokens (for PLE n-gram predecessor lookup)

    // Linear layers (indexed by linear layer ordinal 0..n_lin-1)
    struct LinState {
        std::vector<float> conv; // [3, conv_dim] oldest..newest
        std::vector<float> ssm;  // [v_heads, head_dim, head_dim] S[h][v][k]
    };
    std::vector<LinState> lin;

    // PLE conv history [9, hc_dim] oldest..newest
    std::vector<float> ple_conv;

    // Full attention layers (indexed by full layer ordinal 0..n_full-1) + MTP full layer
    struct FullState {
        std::vector<uint16_t> k_cache;   // [pos, kv_heads, head_dim] fp16
        std::vector<uint16_t> v_cache;   // [pos, kv_heads, head_dim] fp16
        std::vector<uint16_t> idx_raw;   // [pos, idx_dim] fp16
        std::vector<uint16_t> idx_pool;  // [pos/4, idx_dim] fp16
    };
    std::vector<FullState> full;
    FullState mtp_full;
    uint32_t mtp_pos = 0;

    static RefState create(const RefConfig& cfg) {
        RefState st;
        const uint32_t kdim = cfg.lin_qk_heads * cfg.lin_head_dim;
        const uint32_t vdim = cfg.lin_v_heads * cfg.lin_head_dim;
        const uint32_t cdim = 2u * kdim + vdim;
        for (uint32_t il = 0; il < cfg.n_layers; ++il) {
            if (!cfg.is_full(il)) {
                LinState ls;
                ls.conv.assign(3u * cdim, 0.0f);
                ls.ssm.assign(size_t(cfg.lin_v_heads) * cfg.lin_head_dim * cfg.lin_head_dim, 0.0f);
                st.lin.push_back(std::move(ls));
            } else {
                st.full.emplace_back();
            }
        }
        st.ple_conv.assign(9u * cfg.hc_dim(), 0.0f);
        return st;
    }
};

// Math helpers
inline float sigmoidf_ref(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float siluf_ref(float x) { return x * sigmoidf_ref(x); }
inline float softplusf_ref(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

inline void rms_norm_ref(const float* x, const float* w, uint32_t n, float eps, float* out) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / float(n) + eps);
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

inline void grouped_rms_norm_ref(const float* x, const float* w, uint32_t d, uint32_t hc, float eps, float* out) {
    for (uint32_t s = 0; s < hc; ++s) {
        rms_norm_ref(x + s * d, w + s * d, d, eps, out + s * d);
    }
}

inline void l2_norm_ref(float* x, uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss + eps);
    for (uint32_t i = 0; i < n; ++i) x[i] *= inv;
}

// NeoX partial RoPE on first rope_dim dimensions: pairs (i, i + rope_dim/2).
inline void apply_rope_ref(float* x, uint32_t rope_dim, uint32_t pos, float theta) {
    const uint32_t half = rope_dim / 2u;
    for (uint32_t i = 0; i < half; ++i) {
        const float freq = 1.0f / std::pow(theta, float(2u * i) / float(rope_dim));
        const float ang = float(pos) * freq;
        const float c = std::cos(ang), s = std::sin(ang);
        const float x0 = x[i], x1 = x[i + half];
        x[i]        = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

// 1. Hyper-connection pre-mix: returns mixed[d] and (if has_inject) inject_w[hc] = 2*sigmoid(raw/4).
inline void ref_hc_mix(const RefConfig& cfg, const HcWeights& W, const float* res_hc,
                       float* mixed, float* inject_w) {
    const uint32_t hc_dim = cfg.hc_dim();
    std::vector<float> xn(hc_dim);
    grouped_rms_norm_ref(res_hc, W.norm.data(), cfg.d, cfg.hc, cfg.rms_eps, xn.data());

    std::vector<float> raw(W.down_inject.rows);
    qmat_mv(W.down_inject, xn.data(), raw.data());

    const float inv_hc = 1.0f / float(cfg.hc);
    std::vector<float> lo(cfg.hc_lr);
    for (uint32_t i = 0; i < cfg.hc_lr; ++i) lo[i] = siluf_ref(raw[i] * inv_hc);
    if (W.has_inject && inject_w) {
        for (uint32_t s = 0; s < cfg.hc; ++s) {
            inject_w[s] = 2.0f * sigmoidf_ref(raw[cfg.hc_lr + s] * inv_hc);
        }
    }

    std::vector<float> gate(hc_dim);
    qmat_mv(W.up, lo.data(), gate.data());

    for (uint32_t j = 0; j < cfg.d; ++j) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < cfg.hc; ++s) {
            acc += xn[s * cfg.d + j] * sigmoidf_ref(gate[s * cfg.d + j]);
        }
        mixed[j] = acc * inv_hc;
    }
}

inline void ref_hc_combine(const RefConfig& cfg, float* res_hc, const float* block_out, const float* inject_w) {
    for (uint32_t s = 0; s < cfg.hc; ++s) {
        const float w = inject_w[s];
        for (uint32_t j = 0; j < cfg.d; ++j) res_hc[s * cfg.d + j] += block_out[j] * w;
    }
}

// 2. PLE n-gram hash + gather (host RAM)
inline void ref_ple_gather(const RefConfig& cfg, const PleWeights& W,
                           int32_t tok, const std::vector<int32_t>& prev_toks, float* emb_out) {
    const int64_t eos = int64_t(cfg.eos_token);
    int64_t ctx[3];
    ctx[0] = int64_t(tok);
    bool cut = false;
    for (int s = 1; s < 3; ++s) {
        const int64_t idx = int64_t(prev_toks.size()) - s;
        const int64_t t = (cut || idx < 0) ? -1 : int64_t(prev_toks[size_t(idx)]);
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = uint64_t(ctx[0]) * W.mult[0];
        for (int j = 1; j < n; ++j) mixed ^= uint64_t(ctx[j]) * W.mult[j];
        const uint32_t base = uint32_t(n - 2) * 8u;
        for (uint32_t g = 0; g < 8u; ++g) {
            const uint32_t hi = base + g;
            const uint32_t row = uint32_t(mixed % W.head_vocabs[hi] + W.head_offsets[hi]);
            const uint16_t* src = W.table_bf16.data() + size_t(row) * 128u;
            float* dst = emb_out + size_t(hi) * 128u;
            for (uint32_t j = 0; j < 128u; ++j) dst[j] = bf16_to_f32(src[j]);
        }
    }
}

inline void ref_ple_block(const RefConfig& cfg, const PleWeights& W,
                          const float* ple_emb, float* res_hc, std::vector<float>& ple_conv_hist) {
    const uint32_t hc_dim = cfg.hc_dim();
    std::vector<float> key(hc_dim), val(cfg.d), k_n(hc_dim), q_n(hc_dim);
    qmat_mv(W.key_proj, ple_emb, key.data());
    qmat_mv(W.value_proj, ple_emb, val.data());
    grouped_rms_norm_ref(key.data(), W.norm_key.data(), cfg.d, cfg.hc, cfg.rms_eps, k_n.data());
    grouped_rms_norm_ref(res_hc, W.norm_query.data(), cfg.d, cfg.hc, cfg.rms_eps, q_n.data());

    const float inv_sqrt_d = 1.0f / std::sqrt(float(cfg.d));
    std::vector<float> gated(hc_dim);
    for (uint32_t c = 0; c < cfg.hc; ++c) {
        float dot = 0.0f;
        for (uint32_t j = 0; j < cfg.d; ++j) dot += k_n[c * cfg.d + j] * q_n[c * cfg.d + j];
        const float s = dot * inv_sqrt_d;
        const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
        const float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
        const float gate = sigmoidf_ref(sgn * mag);
        for (uint32_t j = 0; j < cfg.d; ++j) gated[c * cfg.d + j] = val[j] * gate;
    }

    std::vector<float> normed(hc_dim);
    grouped_rms_norm_ref(gated.data(), W.norm_conv.data(), cfg.d, cfg.hc, cfg.rms_eps, normed.data());

    // Dilated depthwise causal conv1d: kernel=4, dilation=3, hist=9 (slots 0..8 oldest..newest)
    // Tap positions: t-9 -> hist[0], t-6 -> hist[3], t-3 -> hist[6], t -> normed
    std::vector<float> conv_out(hc_dim);
    for (uint32_t c = 0; c < hc_dim; ++c) {
        const float* cw = W.conv_w.data() + size_t(c) * 4u;
        const float acc = cw[0] * ple_conv_hist[0u * hc_dim + c]
                        + cw[1] * ple_conv_hist[3u * hc_dim + c]
                        + cw[2] * ple_conv_hist[6u * hc_dim + c]
                        + cw[3] * normed[c];
        conv_out[c] = siluf_ref(acc);
    }
    // Shift history left by 1 and append normed
    std::memmove(ple_conv_hist.data(), ple_conv_hist.data() + hc_dim, size_t(8u * hc_dim) * sizeof(float));
    std::memcpy(ple_conv_hist.data() + size_t(8u * hc_dim), normed.data(), size_t(hc_dim) * sizeof(float));

    for (uint32_t c = 0; c < hc_dim; ++c) res_hc[c] += gated[c] + conv_out[c];
}

// 3. Linear attention (Gated DeltaNet)
inline void ref_linear_attn(const RefConfig& cfg, const LayerWeights& L,
                            const float* x, RefState::LinState& ls, float* out) {
    const uint32_t kdim = cfg.lin_qk_heads * cfg.lin_head_dim;
    const uint32_t vdim = cfg.lin_v_heads * cfg.lin_head_dim;
    const uint32_t cdim = 2u * kdim + vdim;
    const uint32_t hd = cfg.lin_head_dim;

    std::vector<float> qkv(cdim), z(vdim), a(cfg.lin_v_heads), b(cfg.lin_v_heads);
    qmat_mv(L.lin_qkv, x, qkv.data());
    qmat_mv(L.lin_z, x, z.data());
    qmat_mv(L.lin_a, x, a.data());
    qmat_mv(L.lin_b, x, b.data());

    // Conv1d (kernel=4) + SiLU
    std::vector<float> conv_out(cdim);
    for (uint32_t c = 0; c < cdim; ++c) {
        const float* cw = L.lin_conv_w.data() + size_t(c) * 4u;
        const float acc = cw[0] * ls.conv[0u * cdim + c]
                        + cw[1] * ls.conv[1u * cdim + c]
                        + cw[2] * ls.conv[2u * cdim + c]
                        + cw[3] * qkv[c];
        conv_out[c] = siluf_ref(acc);
    }
    std::memmove(ls.conv.data(), ls.conv.data() + cdim, size_t(2u * cdim) * sizeof(float));
    std::memcpy(ls.conv.data() + size_t(2u * cdim), qkv.data(), size_t(cdim) * sizeof(float));

    // Split Q, K, V and L2-normalize Q and K per head
    float* q_ptr = conv_out.data();
    float* k_ptr = conv_out.data() + kdim;
    float* v_ptr = conv_out.data() + 2u * kdim;
    for (uint32_t h = 0; h < cfg.lin_qk_heads; ++h) {
        l2_norm_ref(q_ptr + h * hd, hd, cfg.rms_eps);
        l2_norm_ref(k_ptr + h * hd, hd, cfg.rms_eps);
    }

    // Gated DeltaNet per V head
    const float q_scale = 1.0f / std::sqrt(float(hd));
    const uint32_t v_per_k = cfg.lin_v_heads / cfg.lin_qk_heads;
    std::vector<float> attn_y(vdim);
    for (uint32_t hv = 0; hv < cfg.lin_v_heads; ++hv) {
        const uint32_t hk = hv / v_per_k;
        const float* qh = q_ptr + hk * hd;
        const float* kh = k_ptr + hk * hd;
        const float* vh = v_ptr + hv * hd;
        const float beta = sigmoidf_ref(b[hv]);
        const float g = L.lin_ssm_a[hv] * softplusf_ref(a[hv] + L.lin_dt_bias[hv]);
        const float decay = std::exp(g);
        float* S = ls.ssm.data() + size_t(hv) * hd * hd;

        std::vector<float> o_h(hd);
        for (uint32_t vi = 0; vi < hd; ++vi) {
            float* Srow = S + size_t(vi) * hd;
            float v_pred = 0.0f;
            for (uint32_t ki = 0; ki < hd; ++ki) {
                Srow[ki] *= decay;
                v_pred += Srow[ki] * kh[ki];
            }
            const float delta = (vh[vi] - v_pred) * beta;
            float ov = 0.0f;
            for (uint32_t ki = 0; ki < hd; ++ki) {
                Srow[ki] += delta * kh[ki];
                ov += Srow[ki] * qh[ki];
            }
            o_h[vi] = ov * q_scale;
        }
        // RMSNorm + SIGMOID gate
        std::vector<float> o_norm(hd);
        rms_norm_ref(o_h.data(), L.lin_norm.data(), hd, cfg.rms_eps, o_norm.data());
        for (uint32_t vi = 0; vi < hd; ++vi) {
            attn_y[hv * hd + vi] = o_norm[vi] * sigmoidf_ref(z[hv * hd + vi]);
        }
    }

    qmat_mv(L.lin_out, attn_y.data(), out);
}

// 4. Full attention + QSA block-sparse indexer
inline void ref_full_attn(const RefConfig& cfg, const LayerWeights& L,
                          const float* x, uint32_t pos, RefState::FullState& fs, float* out) {
    const uint32_t qh = cfg.full_q_heads;
    const uint32_t kvh = cfg.full_kv_heads;
    const uint32_t hd = cfg.full_head_dim;
    const uint32_t qdim = qh * hd;
    const uint32_t kvdim = kvh * hd;

    std::vector<float> q_gate(qdim * 2u), k_cur(kvdim), v_cur(kvdim), idx_qk((cfg.idx_q_heads + 1u) * cfg.idx_dim);
    qmat_mv(L.full_q_gate, x, q_gate.data());
    qmat_mv(L.full_k, x, k_cur.data());
    qmat_mv(L.full_v, x, v_cur.data());
    qmat_mv(L.idx_qk, x, idx_qk.data());

    // Q/K RMSNorm + partial RoPE
    std::vector<float> q_vec(qdim), gate_vec(qdim);
    for (uint32_t h = 0; h < qh; ++h) {
        const float* src_q = q_gate.data() + size_t(h) * 2u * hd;
        const float* src_g = src_q + hd;
        rms_norm_ref(src_q, L.full_q_norm.data(), hd, cfg.rms_eps, q_vec.data() + h * hd);
        apply_rope_ref(q_vec.data() + h * hd, cfg.rope_dim, pos, cfg.rope_theta);
        std::memcpy(gate_vec.data() + h * hd, src_g, hd * sizeof(float));
    }
    for (uint32_t h = 0; h < kvh; ++h) {
        std::vector<float> tmp(hd);
        rms_norm_ref(k_cur.data() + h * hd, L.full_k_norm.data(), hd, cfg.rms_eps, tmp.data());
        apply_rope_ref(tmp.data(), cfg.rope_dim, pos, cfg.rope_theta);
        std::memcpy(k_cur.data() + h * hd, tmp.data(), hd * sizeof(float));
    }

    // Store KV at pos (fp16)
    const size_t need_kv = size_t(pos + 1u) * kvdim;
    if (fs.k_cache.size() < need_kv) {
        fs.k_cache.resize(need_kv);
        fs.v_cache.resize(need_kv);
    }
    for (uint32_t i = 0; i < kvdim; ++i) {
        fs.k_cache[size_t(pos) * kvdim + i] = f32_to_f16(k_cur[i]);
        fs.v_cache[size_t(pos) * kvdim + i] = f32_to_f16(v_cur[i]);
    }

    // Indexer: store raw K at pos; if a block of idx_pool completes (pos % pool == pool - 1), pool + norm + rope(4*b)
    const uint32_t idim = cfg.idx_dim;
    const size_t need_iraw = size_t(pos + 1u) * idim;
    if (fs.idx_raw.size() < need_iraw) fs.idx_raw.resize(need_iraw);
    const float* k_raw = idx_qk.data() + cfg.idx_q_heads * idim;
    for (uint32_t i = 0; i < idim; ++i) fs.idx_raw[size_t(pos) * idim + i] = f32_to_f16(k_raw[i]);

    const uint32_t n_blocks = (pos + 1u) / cfg.idx_pool;
    if ((pos + 1u) % cfg.idx_pool == 0u) {
        const uint32_t b = n_blocks - 1u;
        const uint32_t p0 = b * cfg.idx_pool;
        std::vector<float> mean(idim, 0.0f), pooled(idim);
        for (uint32_t m = 0; m < cfg.idx_pool; ++m) {
            for (uint32_t i = 0; i < idim; ++i) mean[i] += f16_to_f32(fs.idx_raw[size_t(p0 + m) * idim + i]);
        }
        const float inv_p = 1.0f / float(cfg.idx_pool);
        for (uint32_t i = 0; i < idim; ++i) mean[i] *= inv_p;
        rms_norm_ref(mean.data(), L.idx_k_norm.data(), idim, cfg.rms_eps, pooled.data());
        apply_rope_ref(pooled.data(), cfg.rope_dim, p0, cfg.rope_theta);
        if (fs.idx_pool.size() < size_t(b + 1u) * idim) fs.idx_pool.resize(size_t(b + 1u) * idim);
        for (uint32_t i = 0; i < idim; ++i) fs.idx_pool[size_t(b) * idim + i] = f32_to_f16(pooled[i]);
    }

    // Build selected token indices (all tokens if n_blocks <= budget/pool, else top blocks + tail)
    const uint32_t max_blocks = cfg.idx_budget / cfg.idx_pool;
    std::vector<uint32_t> attend_pos;
    if (n_blocks <= max_blocks) {
        attend_pos.resize(pos + 1u);
        std::iota(attend_pos.begin(), attend_pos.end(), 0u);
    } else {
        // Norm + RoPE indexer Q
        std::vector<float> iq(cfg.idx_q_heads * idim);
        for (uint32_t h = 0; h < cfg.idx_q_heads; ++h) {
            rms_norm_ref(idx_qk.data() + h * idim, L.idx_q_norm.data(), idim, cfg.rms_eps, iq.data() + h * idim);
            apply_rope_ref(iq.data() + h * idim, cfg.rope_dim, pos, cfg.rope_theta);
        }
        const float iscale = 1.0f / std::sqrt(float(idim));
        std::vector<std::pair<float, uint32_t>> bscores(n_blocks);
        for (uint32_t b = 0; b < n_blocks; ++b) {
            float sc = 0.0f;
            const uint16_t* pk = fs.idx_pool.data() + size_t(b) * idim;
            for (uint32_t h = 0; h < cfg.idx_q_heads; ++h) {
                float d = 0.0f;
                for (uint32_t i = 0; i < idim; ++i) d += iq[h * idim + i] * f16_to_f32(pk[i]);
                if (d > 0.0f) sc += d;
            }
            bscores[b] = {sc * iscale, b};
        }
        std::partial_sort(bscores.begin(), bscores.begin() + max_blocks, bscores.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        attend_pos.reserve(max_blocks * cfg.idx_pool + (pos + 1u - n_blocks * cfg.idx_pool));
        for (uint32_t i = 0; i < max_blocks; ++i) {
            const uint32_t p0 = bscores[i].second * cfg.idx_pool;
            for (uint32_t m = 0; m < cfg.idx_pool; ++m) attend_pos.push_back(p0 + m);
        }
        for (uint32_t t = n_blocks * cfg.idx_pool; t <= pos; ++t) attend_pos.push_back(t);
    }

    // GQA attention over attend_pos + sigmoid(gate)
    const float kq_scale = 1.0f / std::sqrt(float(hd));
    const uint32_t q_per_kv = qh / kvh;
    std::vector<float> attn_out(qdim, 0.0f);
    std::vector<float> logits(attend_pos.size());
    for (uint32_t h = 0; h < qh; ++h) {
        const uint32_t hkv = h / q_per_kv;
        const float* qv = q_vec.data() + h * hd;
        float max_l = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < attend_pos.size(); ++i) {
            const uint16_t* kp = fs.k_cache.data() + (size_t(attend_pos[i]) * kvh + hkv) * hd;
            float dot = 0.0f;
            for (uint32_t j = 0; j < hd; ++j) dot += qv[j] * f16_to_f32(kp[j]);
            logits[i] = dot * kq_scale;
            if (logits[i] > max_l) max_l = logits[i];
        }
        float sum_e = 0.0f;
        for (size_t i = 0; i < attend_pos.size(); ++i) {
            logits[i] = std::exp(logits[i] - max_l);
            sum_e += logits[i];
        }
        const float inv_s = 1.0f / sum_e;
        float* ov = attn_out.data() + h * hd;
        for (size_t i = 0; i < attend_pos.size(); ++i) {
            const float w = logits[i] * inv_s;
            const uint16_t* vp = fs.v_cache.data() + (size_t(attend_pos[i]) * kvh + hkv) * hd;
            for (uint32_t j = 0; j < hd; ++j) ov[j] += w * f16_to_f32(vp[j]);
        }
        for (uint32_t j = 0; j < hd; ++j) ov[j] *= sigmoidf_ref(gate_vec[h * hd + j]);
    }

    qmat_mv(L.full_o, attn_out.data(), out);
}

// 5. MoE + Shared Expert
inline void ref_moe_ffn(const RefConfig& cfg, const LayerWeights& L, const float* x, float* out,
                        std::array<uint32_t, kTopK>* picked_out = nullptr) {
    // Router logits (exact BF16 weight x FP32 input)
    std::vector<float> rlog(cfg.n_experts);
    float max_l = -std::numeric_limits<float>::infinity();
    for (uint32_t e = 0; e < cfg.n_experts; ++e) {
        const uint16_t* rw = L.router_bf16.data() + size_t(e) * cfg.d;
        float dot = 0.0f;
        for (uint32_t j = 0; j < cfg.d; ++j) dot += bf16_to_f32(rw[j]) * x[j];
        rlog[e] = dot;
        if (dot > max_l) max_l = dot;
    }
    // Softmax over ALL 256 experts
    float sum_e = 0.0f;
    for (uint32_t e = 0; e < cfg.n_experts; ++e) {
        rlog[e] = std::exp(rlog[e] - max_l);
        sum_e += rlog[e];
    }
    for (uint32_t e = 0; e < cfg.n_experts; ++e) rlog[e] /= sum_e;

    // Top-K + renormalize
    std::vector<uint32_t> idx(cfg.n_experts);
    std::iota(idx.begin(), idx.end(), 0u);
    std::partial_sort(idx.begin(), idx.begin() + cfg.top_k, idx.end(),
                      [&](uint32_t a, uint32_t b) { return rlog[a] != rlog[b] ? rlog[a] > rlog[b] : a < b; });
    float sum_top = 0.0f;
    for (uint32_t k = 0; k < cfg.top_k; ++k) sum_top += rlog[idx[k]];

    std::fill(out, out + cfg.d, 0.0f);
    std::vector<float> gu(2u * cfg.ff_exp), h(cfg.ff_exp), ed(cfg.d);
    for (uint32_t k = 0; k < cfg.top_k; ++k) {
        const uint32_t e = idx[k];
        if (picked_out && k < kTopK) (*picked_out)[k] = e;
        const float w = rlog[e] / sum_top;
        qmat_mv(L.exp_gate_up[e], x, gu.data());
        for (uint32_t i = 0; i < cfg.ff_exp; ++i) h[i] = siluf_ref(gu[i]) * gu[cfg.ff_exp + i];
        qmat_mv(L.exp_down[e], h.data(), ed.data());
        for (uint32_t j = 0; j < cfg.d; ++j) out[j] += w * ed[j];
    }

    // Shared expert with scalar sigmoid gate
    float sg = 0.0f;
    for (uint32_t j = 0; j < cfg.d; ++j) sg += L.sh_gate_w[j] * x[j];
    const float sh_scale = sigmoidf_ref(sg);
    std::vector<float> sgu(2u * cfg.ff_shared), sh(cfg.ff_shared), sd(cfg.d);
    qmat_mv(L.sh_gate_up, x, sgu.data());
    for (uint32_t i = 0; i < cfg.ff_shared; ++i) sh[i] = siluf_ref(sgu[i]) * sgu[cfg.ff_shared + i];
    qmat_mv(L.sh_down, sh.data(), sd.data());
    for (uint32_t j = 0; j < cfg.d; ++j) out[j] += sh_scale * sd[j];
}

struct StepOut {
    uint32_t token = 0;
    float logit1 = 0.0f;
    float margin = 0.0f;
    std::vector<float> h_nextn; // [hc_dim] wide residual BEFORE final mixer (input to MTP)
    std::vector<float> final_norm; // [d]
    std::vector<float> logits;  // [vocab]
};

// 6. Full trunk forward step for 1 token (updates RefState).
inline StepOut ref_trunk_step(const RefModel& m, RefState& st, int32_t tok,
                              std::map<std::string, std::vector<float>>* taps = nullptr) {
    const auto& cfg = m.cfg;
    const uint32_t hc_dim = cfg.hc_dim();

    // Token embedding -> replicate across hc=4 streams
    std::vector<float> res_hc(hc_dim);
    const uint16_t* erow = m.tok_embd_bf16.data() + size_t(tok) * cfg.d;
    for (uint32_t s = 0; s < cfg.hc; ++s) {
        for (uint32_t j = 0; j < cfg.d; ++j) res_hc[s * cfg.d + j] = bf16_to_f32(erow[j]);
    }
    if (taps) (*taps)["hc_init"] = res_hc;

    // Pre-gather PLE embedding on host if enabled
    std::vector<float> ple_emb;
    if (cfg.has_ple) {
        ple_emb.resize(cfg.d);
        ref_ple_gather(cfg, m.ple, tok, st.tok_hist, ple_emb.data());
    }

    uint32_t lin_i = 0, full_i = 0;
    std::vector<float> mixed(cfg.d), inject(cfg.hc), blk_out(cfg.d);
    for (uint32_t il = 0; il < cfg.n_layers; ++il) {
        const auto& L = m.layers[il];
        if (cfg.has_ple && il == cfg.ple_layer) {
            ref_ple_block(cfg, m.ple, ple_emb.data(), res_hc.data(), st.ple_conv);
            if (taps) (*taps)["ple_out"] = res_hc;
        }
        ref_hc_mix(cfg, L.hc_attn, res_hc.data(), mixed.data(), inject.data());
        if (taps) (*taps)["l" + std::to_string(il) + ".attn_in"] = mixed;

        if (!L.is_full) {
            ref_linear_attn(cfg, L, mixed.data(), st.lin[lin_i++], blk_out.data());
        } else {
            ref_full_attn(cfg, L, mixed.data(), st.pos, st.full[full_i++], blk_out.data());
        }
        if (taps) (*taps)["l" + std::to_string(il) + ".attn_out"] = blk_out;
        ref_hc_combine(cfg, res_hc.data(), blk_out.data(), inject.data());

        ref_hc_mix(cfg, L.hc_ffn, res_hc.data(), mixed.data(), inject.data());
        ref_moe_ffn(cfg, L, mixed.data(), blk_out.data());
        if (taps) (*taps)["l" + std::to_string(il) + ".ffn_out"] = blk_out;
        ref_hc_combine(cfg, res_hc.data(), blk_out.data(), inject.data());
        if (taps) (*taps)["l" + std::to_string(il) + ".res"] = res_hc;
    }

    st.tok_hist.push_back(tok);
    st.pos += 1u;

    StepOut out;
    out.h_nextn = res_hc;
    out.final_norm.resize(cfg.d);
    ref_hc_mix(cfg, m.hc_head, res_hc.data(), out.final_norm.data(), nullptr);
    if (taps) (*taps)["final_norm"] = out.final_norm;

    out.logits.resize(cfg.vocab);
    qmat_mv(m.lm_head, out.final_norm.data(), out.logits.data());
    uint32_t best = 0;
    float v1 = -std::numeric_limits<float>::infinity(), v2 = v1;
    for (uint32_t i = 0; i < cfg.vocab; ++i) {
        const float v = out.logits[i];
        if (v > v1) { v2 = v1; v1 = v; best = i; }
        else if (v > v2) { v2 = v; }
    }
    out.token = best;
    out.logit1 = v1;
    out.margin = v1 - v2;
    return out;
}

// 7. MTP block step (chained for depth >= 1): takes token + previous 8192-wide residual h_prev.
inline StepOut ref_mtp_step(const RefModel& m, RefState& st, int32_t tok, const std::vector<float>& h_prev,
                            uint32_t mtp_pos) {
    const auto& cfg = m.cfg;
    const auto& M = m.mtp;
    const uint32_t hc_dim = cfg.hc_dim();

    // e_norm = rmsnorm(tok_embd[tok], enorm)
    std::vector<float> e_raw(cfg.d), e_norm(cfg.d), e_proj(cfg.d);
    const uint16_t* erow = m.tok_embd_bf16.data() + size_t(tok) * cfg.d;
    for (uint32_t j = 0; j < cfg.d; ++j) e_raw[j] = bf16_to_f32(erow[j]);
    rms_norm_ref(e_raw.data(), M.enorm.data(), cfg.d, cfg.rms_eps, e_norm.data());
    qmat_mv(M.fc_embedding, e_norm.data(), e_proj.data());

    // h_norm = ONE RMSNorm over the whole 8192-wide residual!
    std::vector<float> h_norm(hc_dim);
    rms_norm_ref(h_prev.data(), M.hnorm.data(), hc_dim, cfg.rms_eps, h_norm.data());

    // res_hc[s] = e_proj + fc_hidden @ h_norm[s]
    std::vector<float> res_hc(hc_dim), h_proj(cfg.d);
    for (uint32_t s = 0; s < cfg.hc; ++s) {
        qmat_mv(M.fc_hidden, h_norm.data() + s * cfg.d, h_proj.data());
        for (uint32_t j = 0; j < cfg.d; ++j) res_hc[s * cfg.d + j] = e_proj[j] + h_proj[j];
    }

    std::vector<float> mixed(cfg.d), inject(cfg.hc), blk_out(cfg.d);
    ref_hc_mix(cfg, M.layer.hc_attn, res_hc.data(), mixed.data(), inject.data());
    ref_full_attn(cfg, M.layer, mixed.data(), mtp_pos, st.mtp_full, blk_out.data());
    ref_hc_combine(cfg, res_hc.data(), blk_out.data(), inject.data());

    ref_hc_mix(cfg, M.layer.hc_ffn, res_hc.data(), mixed.data(), inject.data());
    ref_moe_ffn(cfg, M.layer, mixed.data(), blk_out.data());
    ref_hc_combine(cfg, res_hc.data(), blk_out.data(), inject.data());

    st.mtp_pos = mtp_pos + 1u;

    StepOut out;
    out.h_nextn = res_hc;
    out.final_norm.resize(cfg.d);
    ref_hc_mix(cfg, M.hc_head, res_hc.data(), out.final_norm.data(), nullptr);
    out.logits.resize(cfg.vocab);
    qmat_mv(m.lm_head, out.final_norm.data(), out.logits.data());
    uint32_t best = 0;
    float v1 = -std::numeric_limits<float>::infinity(), v2 = v1;
    for (uint32_t i = 0; i < cfg.vocab; ++i) {
        const float v = out.logits[i];
        if (v > v1) { v2 = v1; v1 = v; best = i; }
        else if (v > v2) { v2 = v; }
    }
    out.token = best;
    out.logit1 = v1;
    out.margin = v1 - v2;
    return out;
}

}  // namespace vegajet::q4
