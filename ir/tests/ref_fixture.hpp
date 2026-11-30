// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ir/lower/model.hpp"
#include <filesystem>
#include <fstream>
#include <stdexcept>
namespace universal::lower {
#define REF_CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
inline ModelDesc read_model(const std::filesystem::path& dir, uint32_t& sequence) {
    ModelDesc m; auto& c = m.config;
    std::ifstream in(dir/"model.txt"), bytes(dir/"weights.bin",std::ios::binary);
    std::string magic; unsigned version = 0;
    in >> magic >> version >> c.model_type >> c.hidden_size >> c.intermediate_size >> c.num_hidden_layers
       >> c.num_attention_heads >> c.num_key_value_heads >> c.head_dim >> c.vocab_size
       >> c.num_local_experts >> c.num_experts_per_tok >> c.rms_norm_eps >> c.rope_theta
       >> c.norm_topk_prob >> c.qk_norm >> c.attention_bias >> c.tie_word_embeddings >> c.sliding_window;
    REF_CHECK(magic == "VJIR_REF" && version == 1);
    if (c.model_type == "gpt_oss") c.sliding_layers = {true,false};
    size_t count = 0; in >> sequence >> count; REF_CHECK(in && bytes && count < 1000);
    for (size_t i = 0; i < count; ++i) {
        std::string name; TensorSource src; size_t rank = 0, length = 0;
        in >> name >> src.type >> rank; REF_CHECK(rank && rank <= 3);
        src.shape.resize(rank); for (auto& d : src.shape) in >> d;
        in >> length; REF_CHECK(in && length <= 1000000);
        src.bytes.resize(length); bytes.read(reinterpret_cast<char*>(src.bytes.data()),length); REF_CHECK(bytes);
        REF_CHECK(m.tensors.emplace(name,std::move(src)).second);
    }
    std::string extra; REF_CHECK(!(in >> extra)); REF_CHECK(bytes.peek() == std::char_traits<char>::eof()); return m;
}
#undef REF_CHECK
} // namespace universal::lower
