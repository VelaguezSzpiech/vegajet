// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ir/cpu.hpp"
#include <string>
#include <map>

namespace universal::lower {
// GGUF-like description: GGML per-tensor type IDs, GGUF role names, but shapes
// are explicit row-major mathematical axes (reverse GGUF ne[] at the boundary).
// Packed MXFP4 is GGML type 39: 32 elements per 17-byte block, low/high halves.
struct TensorSource {
    Dims shape;
    uint32_t type = 0;
    std::vector<uint8_t> bytes;
};
struct Config {
    std::string model_type; // llama, qwen2, qwen3_moe, mixtral, gpt_oss
    uint32_t hidden_size = 0, intermediate_size = 0, num_hidden_layers = 0;
    uint32_t num_attention_heads = 0, num_key_value_heads = 0, head_dim = 0, vocab_size = 0;
    uint32_t num_local_experts = 0, num_experts_per_tok = 0;
    float rms_norm_eps = 1e-5f, rope_theta = 10000;
    bool norm_topk_prob = true, qk_norm = false, attention_bias = false, tie_word_embeddings = false;
    uint32_t sliding_window = 0;
    // One entry per layer. Empty means full attention, except gpt_oss which
    // requires an explicit schedule. No implicit parity-based layer guessing.
    std::vector<bool> sliding_layers;
    ActivationAttrs activation;
    std::string rope_scaling = "default"; // legacy guard; use typed rope parameters below
    RopeScalingParams rope{};
};
struct ModelDesc { Config config; std::map<std::string, TensorSource> tensors; };
struct Lowered {
    Graph graph;
    CpuBindings weights; // decoded F32, no lossy repacking; immutable to interpret()
    ValueId tokens = 0, positions = 0, logits = 0;
};
// CPU reference prefill: concrete sequence length, no implicit past/cache.
// Tokens and absolute RoPE positions are U32 [sequence]. Attention is causal
// over this sequence only. Raises invalid_argument with layer/role context.
Lowered lower_model(const ModelDesc&, uint32_t sequence);
CpuTensor decode_tensor(const TensorSource&);
} // namespace universal::lower
