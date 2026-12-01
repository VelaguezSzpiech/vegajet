// SPDX-License-Identifier: AGPL-3.0-only
// Deterministic synthetic Dense and MoE models for pipeline-parallel stage tests. A ModelDesc in
// the GGUF-like lowering format with F32 tensors, so lower_model() builds the real schema-2 graph
// (embedding prologue, layered attention/FFN body, norm+head epilogue) without any model file.
#pragma once

#include "ir/lower/model.hpp"

#include <cstring>
#include <random>
#include <string>
#include <utility>

namespace vegajet::pp {

struct SynthModelConfig {
    bool moe = false;
    uint32_t layers = 2, hidden = 32, intermediate = 64;
    uint32_t heads = 4, kv_heads = 2, head_dim = 8;
    uint32_t vocab = 128, experts = 4, top_k = 2;
    uint32_t seed = 1234;
};

inline universal::lower::ModelDesc synthetic_model(const SynthModelConfig& c) {
    using namespace universal::lower;
    ModelDesc model;
    auto& cfg = model.config;
    cfg.model_type = c.moe ? "qwen3_moe" : "llama";
    cfg.hidden_size = c.hidden;
    cfg.intermediate_size = c.intermediate;
    cfg.num_hidden_layers = c.layers;
    cfg.num_attention_heads = c.heads;
    cfg.num_key_value_heads = c.kv_heads;
    cfg.head_dim = c.head_dim;
    cfg.vocab_size = c.vocab;
    cfg.num_local_experts = c.moe ? c.experts : 0;
    cfg.num_experts_per_tok = c.moe ? c.top_k : 0;
    cfg.rms_norm_eps = 1e-5f;
    cfg.rope_theta = 10000.0f;
    cfg.norm_topk_prob = false;
    cfg.qk_norm = c.moe; // Qwen3-MoE requires QK RMSNorm; Llama has none
    cfg.attention_bias = false;
    cfg.tie_word_embeddings = false;

    std::mt19937 rng(c.seed);
    auto fill = [&model, &rng](const std::string& name, universal::Dims shape, float lo, float hi) {
        std::uniform_real_distribution<float> dist(lo, hi);
        size_t count = 1;
        for (uint64_t d : shape)
            count *= static_cast<size_t>(d);
        TensorSource src;
        src.shape = std::move(shape);
        src.type = 0; // GGML F32
        src.bytes.resize(count * sizeof(float));
        for (size_t i = 0; i < count; ++i) {
            const float v = dist(rng);
            std::memcpy(src.bytes.data() + i * sizeof(float), &v, sizeof(float));
        }
        model.tensors.emplace(name, std::move(src));
    };

    fill("token_embd.weight", {c.vocab, c.hidden}, -0.05f, 0.05f);
    for (uint32_t l = 0; l < c.layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        fill(p + "attn_norm.weight", {c.hidden}, 0.9f, 1.1f);
        fill(p + "attn_q.weight", {c.heads * c.head_dim, c.hidden}, -0.08f, 0.08f);
        fill(p + "attn_k.weight", {c.kv_heads * c.head_dim, c.hidden}, -0.08f, 0.08f);
        fill(p + "attn_v.weight", {c.kv_heads * c.head_dim, c.hidden}, -0.08f, 0.08f);
        if (cfg.qk_norm) {
            fill(p + "attn_q_norm.weight", {c.head_dim}, 0.9f, 1.1f);
            fill(p + "attn_k_norm.weight", {c.head_dim}, 0.9f, 1.1f);
        }
        fill(p + "attn_output.weight", {c.hidden, c.heads * c.head_dim}, -0.08f, 0.08f);
        fill(p + "ffn_norm.weight", {c.hidden}, 0.9f, 1.1f);
        if (c.moe) {
            fill(p + "ffn_gate_inp.weight", {c.experts, c.hidden}, -0.05f, 0.05f);
            fill(p + "ffn_gate_exps.weight", {c.experts, c.intermediate, c.hidden}, -0.08f, 0.08f);
            fill(p + "ffn_up_exps.weight", {c.experts, c.intermediate, c.hidden}, -0.08f, 0.08f);
            fill(p + "ffn_down_exps.weight", {c.experts, c.hidden, c.intermediate}, -0.08f, 0.08f);
        } else {
            fill(p + "ffn_gate.weight", {c.intermediate, c.hidden}, -0.08f, 0.08f);
            fill(p + "ffn_up.weight", {c.intermediate, c.hidden}, -0.08f, 0.08f);
            fill(p + "ffn_down.weight", {c.hidden, c.intermediate}, -0.08f, 0.08f);
        }
    }
    fill("output_norm.weight", {c.hidden}, 0.9f, 1.1f);
    fill("output.weight", {c.vocab, c.hidden}, -0.05f, 0.05f);
    return model;
}

} // namespace vegajet::pp
