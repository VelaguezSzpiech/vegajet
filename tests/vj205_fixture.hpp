// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// Family fixtures built with the lowering's own ModelDesc instead of a file, so
// the parity harness and its CPU test need no model weights checked in. The
// value pattern depends only on the tensor name and the shape, so every role is
// distinct and reproducible; detection signs are placed at the tensor scale.
#include "ir/lower/model.hpp"
#include <cmath>
#include <cstring>
#include <string>

namespace universal::parity {
namespace fixture {
inline uint64_t hash_text(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (const unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}
inline void put(const std::string& name, std::vector<float>& f, const std::string& scale, float value) {
    for (size_t i = 0; i < f.size(); ++i) {
        const uint64_t h = hash_text(name + "#" + std::to_string(i) + "#" + scale);
        // [-1, 1) pseudo-random, reproducible on every host.
        f[i] = (double((h >> 11) & ((1ull << 53) - 1)) / double(1ull << 53) * 2 - 1) * value;
    }
    // Detection signs: a non-linear detector sees a missing or duplicated tensor.
    if (!f.empty()) f[0] += value * 3;
    if (f.size() > 1) f[1] -= value * 2;
    if (f.size() > 2) f[2] *= 1.5f;
}
// One llama-shaped block; `moe` swaps the dense FFN for four routed experts.
// Shapes stay inside the schema-2 VM binding's documented limits (head width 8,
// intermediate width 32 = four Q8 blocks), so the GPU job and this fixture
// exercise the same descriptors.
inline lower::ModelDesc model(bool moe, uint32_t layers = 2) {
    lower::ModelDesc m;
    // `moe` selects both the routed-FFN shape table and the routing policy, since
    // Qwen3-MoE is the schema-2 family whose lowered graph routes experts.
    auto& c = m.config;
    c.model_type = moe ? "qwen3_moe" : "llama";
    c.hidden_size = 32; c.intermediate_size = 32; c.num_hidden_layers = layers;
    c.num_attention_heads = 4; c.num_key_value_heads = 2; c.head_dim = 8; c.vocab_size = 64;
    c.num_local_experts = moe ? 4 : 0; c.num_experts_per_tok = moe ? 2 : 0;
    c.norm_topk_prob = moe; c.qk_norm = moe; c.attention_bias = false; c.tie_word_embeddings = false;
    c.rms_norm_eps = 1e-5f; c.rope_theta = 10000.f; c.sliding_window = 0;
    auto add = [&](const std::string& name, std::vector<uint64_t> shape, const std::string& scale, float value) {
        uint64_t n = 1;
        for (auto d : shape) n *= d;
        std::vector<float> f(static_cast<size_t>(n));
        put(name, f, scale, value);
        lower::TensorSource t; t.type = 0; t.shape = std::move(shape); t.bytes.resize(f.size() * sizeof(float));
        std::memcpy(t.bytes.data(), f.data(), t.bytes.size());
        m.tensors.emplace(name, std::move(t));
    };
    add("token_embd.weight", {c.vocab_size, c.hidden_size}, "embed", 0.08f);
    add("output.weight", {c.vocab_size, c.hidden_size}, "head", 0.08f);
    add("output_norm.weight", {c.hidden_size}, "norm", 0.2f);
    for (uint32_t l = 0; l < layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const std::string tag = "l" + std::to_string(l) + ".";
        for (const char* role : {"attn_norm", "ffn_norm"}) add(p + role + ".weight", {c.hidden_size}, tag + role, 0.2f);
        const uint64_t q = uint64_t(c.num_attention_heads) * c.head_dim, kv = uint64_t(c.num_key_value_heads) * c.head_dim;
        add(p + "attn_q.weight", {q, c.hidden_size}, tag + "q", 0.12f);
        add(p + "attn_k.weight", {kv, c.hidden_size}, tag + "k", 0.12f);
        add(p + "attn_v.weight", {kv, c.hidden_size}, tag + "v", 0.12f);
        add(p + "attn_output.weight", {c.hidden_size, q}, tag + "o", 0.12f);
        if (moe) {
            add(p + "attn_q_norm.weight", {c.head_dim}, tag + "qnorm", 0.2f);
            add(p + "attn_k_norm.weight", {c.head_dim}, tag + "knorm", 0.2f);
            const uint64_t e = c.num_local_experts, f = c.intermediate_size;
            add(p + "ffn_gate_inp.weight", {e, c.hidden_size}, tag + "router", 0.1f);
            add(p + "ffn_gate_exps.weight", {e, f, c.hidden_size}, tag + "gate", 0.12f);
            add(p + "ffn_up_exps.weight", {e, f, c.hidden_size}, tag + "up", 0.12f);
            add(p + "ffn_down_exps.weight", {e, c.hidden_size, f}, tag + "down", 0.12f);
        } else {
            add(p + "ffn_gate.weight", {c.intermediate_size, c.hidden_size}, tag + "gate", 0.12f);
            add(p + "ffn_up.weight", {c.intermediate_size, c.hidden_size}, tag + "up", 0.12f);
            add(p + "ffn_down.weight", {c.hidden_size, c.intermediate_size}, tag + "down", 0.12f);
        }
    }
    return m;
}
} // namespace fixture
} // namespace universal::parity
