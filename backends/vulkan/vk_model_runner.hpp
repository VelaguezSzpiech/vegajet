// SPDX-License-Identifier: AGPL-3.0-only
// VJ-309 Vulkan model runner: lowers a model file via ir/lower/gguf_adapter into schema-2 IR
// and executes prefill + greedy KV-cached decode through backends/vulkan/vk_executor.
// Fails closed with a clear diagnostic when Vulkan is unavailable or when an op/quant/family
// is unsupported; never falls back to KFD or the CPU interpreter.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "backends/vulkan/vk_executor.hpp"
#include "ir/lower/gguf_adapter.hpp"

namespace vj::vk {

struct ModelRunOptions {
    std::string model_path;
    std::vector<uint32_t> prompt_tokens;
    // Optional absolute RoPE positions for the prompt; defaults to 0..prompt_tokens.size()-1.
    std::vector<uint32_t> prompt_positions;
    // Number of tokens to generate greedily after prefill (0 = prefill only).
    uint32_t n_predict = 0;
    // Maximum total sequence length (prompt + generated). 0 = prompt_tokens.size() + n_predict.
    uint32_t max_seq_len = 0;
    // Optional Vulkan physical device index (overrides VJ_VK_DEVICE when set).
    std::optional<int> device_index;
    // Optional VJ_VK_DEVICE-style selector string (used if device_index is unset).
    std::string device_spec;
    universal::lower::GgufLoadOptions load_options;
};

struct ModelRunStats {
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double tok_per_s = 0.0;
    uint32_t prompt_tokens = 0;
    uint32_t generated_tokens = 0;
    uint32_t vocab_size = 0;
};

struct ModelRunResult {
    bool ok = false;
    // True when Vulkan loader/ICD/device/SPIR-V is unavailable on this machine.
    bool unavailable = false;
    std::string error;
    std::string device_name;
    // Row-major F32 [prompt_tokens.size(), vocab_size] from prefill.
    std::vector<float> prefill_logits;
    // Row-major F32 [decode_steps, vocab_size] from KV-cached decode steps (n_predict > 1).
    std::vector<float> decode_logits;
    // Last step's F32 [vocab_size] logits (last prompt token if n_predict <= 1, else last decode step).
    std::vector<float> logits;
    // Generated token IDs (length == n_predict on success).
    std::vector<uint32_t> generated_tokens;
    ModelRunStats stats;
};

// Loads opts.model_path via universal::lower::load_gguf, initializes Vulkan, and runs prefill + greedy decode.
ModelRunResult run_model(const ModelRunOptions& opts);

// Initializes Vulkan and runs prefill + greedy decode on an already-loaded ModelDesc.
ModelRunResult run_model_desc(const universal::lower::ModelDesc& model, const ModelRunOptions& opts);

// Runs prefill + greedy decode on an already-initialized Vulkan Backend.
ModelRunResult run_model_with_backend(Backend& backend, const universal::lower::ModelDesc& model,
                                      const ModelRunOptions& opts);

} // namespace vj::vk
