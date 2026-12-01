// SPDX-License-Identifier: AGPL-3.0-only
#include "backends/vulkan/vk_model_runner.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vj::vk {
namespace {

using namespace universal;

double elapsed_ms(std::chrono::steady_clock::time_point t0, std::chrono::steady_clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

uint32_t greedy_argmax(const float* row, uint32_t vocab) {
    uint32_t best = 0;
    float best_val = row[0];
    for (uint32_t i = 1; i < vocab; ++i) {
        if (row[i] > best_val) {
            best_val = row[i];
            best = i;
        }
    }
    return best;
}

using WeightMap = std::map<std::string, const CpuTensor*>;

class StepBuilder {
  public:
    explicit StepBuilder(const WeightMap& weights) : weights_(weights) {}

    ValueId input(const std::string& name, DType dtype, Dims shape) {
        return b_.value(name, dtype, std::move(shape), Storage::Input);
    }

    ValueId weight(const std::string& role, Dims shape) {
        auto it = bound_.find(role);
        if (it != bound_.end()) return it->second;
        auto w = weights_.find(role);
        if (w == weights_.end()) throw std::invalid_argument("vk_model_runner: missing decoded weight " + role);
        auto id = b_.weight(role, std::move(shape));
        bindings_.emplace(id, *w->second);
        bound_.emplace(role, id);
        return id;
    }

    ValueId op(OpKind kind, std::vector<ValueId> ins, Dims shape, const std::string& role,
               OpAttrs attrs = NoAttrs{}, int32_t layer = -1) {
        auto out = b_.value(role, DType::F32, std::move(shape));
        b_.node(kind, std::move(ins), {out}, attrs, role, layer);
        return out;
    }

    ValueId norm(ValueId x, const std::string& role, Dims shape, uint32_t width, float eps, int32_t layer) {
        return op(OpKind::RMSNorm, {x, weight(role + ".weight", {width})}, std::move(shape), role, NormAttrs{eps},
                  layer);
    }

    ValueId linear(ValueId x, const std::string& role, uint32_t n, uint32_t k, bool bias, int32_t layer) {
        auto w = weight(role + ".weight", {n, k});
        auto y = op(OpKind::Linear, {x, w}, {1, n}, role + ".linear", NoAttrs{}, layer);
        if (bias) {
            auto bv = weight(role + ".bias", {n});
            y = op(OpKind::Bias, {y, bv}, {1, n}, role + ".bias_add", NoAttrs{}, layer);
        }
        return y;
    }

    Graph finish(std::vector<ValueId> outputs) { return b_.finish(std::move(outputs)); }
    CpuBindings& bindings() { return bindings_; }

  private:
    const WeightMap& weights_;
    GraphBuilder b_;
    CpuBindings bindings_;
    std::map<std::string, ValueId> bound_;
};

std::string resolve_device_spec(const ModelRunOptions& opts, std::string& err) {
    if (opts.device_index.has_value()) {
        if (*opts.device_index < 0) {
            err = "vk_model_runner: invalid negative Vulkan device index " + std::to_string(*opts.device_index);
            return {};
        }
        return std::to_string(*opts.device_index);
    }
    return opts.device_spec;
}

} // namespace

ModelRunResult run_model_with_backend(Backend& backend, const universal::lower::ModelDesc& model,
                                      const ModelRunOptions& opts) {
    ModelRunResult out;
    if (!backend.available()) {
        out.unavailable = backend.skippable();
        out.error = backend.error().empty() ? "vk_model_runner: Vulkan backend is not initialized" : backend.error();
        return out;
    }
    out.device_name = backend.caps().device_name;

    if (opts.prompt_tokens.empty()) {
        out.error = "vk_model_runner: prompt_tokens must be non-empty";
        return out;
    }
    if (!opts.prompt_positions.empty() && opts.prompt_positions.size() != opts.prompt_tokens.size()) {
        out.error = "vk_model_runner: prompt_positions length does not match prompt_tokens";
        return out;
    }

    const uint64_t prompt_len = opts.prompt_tokens.size();
    const uint64_t total_seq = prompt_len + opts.n_predict;
    if (prompt_len > UINT32_MAX || total_seq > UINT32_MAX) {
        out.error = "vk_model_runner: sequence length overflow";
        return out;
    }
    if (opts.max_seq_len > 0 && total_seq > opts.max_seq_len) {
        out.error = "vk_model_runner: requested sequence length (" + std::to_string(total_seq) +
                    ") exceeds max_seq_len (" + std::to_string(opts.max_seq_len) + ")";
        return out;
    }
    const uint32_t kv_capacity = opts.max_seq_len > 0 ? opts.max_seq_len : static_cast<uint32_t>(total_seq);

    std::vector<uint32_t> positions = opts.prompt_positions;
    if (positions.empty()) {
        positions.resize(opts.prompt_tokens.size());
        std::iota(positions.begin(), positions.end(), 0u);
    }

    try {
        const auto& cfg = model.config;
        const auto lowered = universal::lower::lower_model(model, static_cast<uint32_t>(prompt_len));

        auto bindings = lowered.weights;
        bindings[lowered.tokens] = CpuTensor::integers({opts.prompt_tokens.size()}, opts.prompt_tokens);
        bindings[lowered.positions] = CpuTensor::integers({positions.size()}, positions);
        CpuState state;

        const auto prefill_t0 = std::chrono::steady_clock::now();
        const auto prefill_trace = execute(backend, lowered.graph, bindings, state);
        const auto prefill_t1 = std::chrono::steady_clock::now();

        const uint32_t vocab = cfg.vocab_size;
        out.prefill_logits = prefill_trace.at(lowered.logits).f32;
        if (out.prefill_logits.size() != prompt_len * vocab) {
            out.error = "vk_model_runner: unexpected prefill logits size";
            return out;
        }

        out.stats.prefill_ms = elapsed_ms(prefill_t0, prefill_t1);
        out.stats.prompt_tokens = static_cast<uint32_t>(prompt_len);
        out.stats.vocab_size = vocab;

        const size_t last_row_offset = static_cast<size_t>(prompt_len - 1) * vocab;
        out.logits.assign(out.prefill_logits.begin() + static_cast<std::ptrdiff_t>(last_row_offset),
                          out.prefill_logits.end());

        if (opts.n_predict == 0) {
            out.ok = true;
            return out;
        }

        out.generated_tokens.reserve(opts.n_predict);
        out.generated_tokens.push_back(greedy_argmax(out.logits.data(), vocab));

        if (opts.n_predict > 1) {
            // Map lowered weight role names to already-decoded F32 tensors so decode never re-decodes weights.
            WeightMap role_weights;
            for (const auto& w : lowered.graph.weights) {
                role_weights.emplace(w.tensor_name, &lowered.weights.at(w.value));
            }

            // Locate per-layer K (post-RoPE) and V tensors from the prefill trace to seed the KV caches.
            std::map<std::string, ValueId> value_by_name;
            for (const auto& v : lowered.graph.values) {
                value_by_name.emplace(v.debug_name, v.id);
            }
            std::vector<KvCache> caches(cfg.num_hidden_layers);
            for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
                const std::string prefix = "blk." + std::to_string(l) + ".";
                auto kit = value_by_name.find(prefix + "k.rope");
                auto vit = value_by_name.find(prefix + "v.heads");
                if (kit == value_by_name.end() || vit == value_by_name.end()) {
                    out.error = "vk_model_runner: prefill trace missing KV tensors for layer " + std::to_string(l);
                    return out;
                }
                caches[l].heads = cfg.num_key_value_heads;
                caches[l].width = cfg.head_dim;
                caches[l].capacity = kv_capacity;
                caches[l].keys = prefill_trace.at(kit->second).f32;
                caches[l].values = prefill_trace.at(vit->second).f32;
                if (caches[l].size() != prompt_len) {
                    out.error = "vk_model_runner: unexpected prefill KV cache length at layer " + std::to_string(l);
                    return out;
                }
            }

            const uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
            const uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;
            const uint32_t last_prompt_pos = positions.back();
            out.decode_logits.reserve(static_cast<size_t>(opts.n_predict - 1) * vocab);

            const auto decode_t0 = std::chrono::steady_clock::now();
            for (uint32_t step = 1; step < opts.n_predict; ++step) {
                const uint32_t cur_tok = out.generated_tokens.back();
                const uint32_t cur_pos = last_prompt_pos + step;
                const uint32_t cache_len = static_cast<uint32_t>(prompt_len) + step;

                // 1. Embedding for single decode token.
                CpuTensor hidden;
                {
                    StepBuilder sb(role_weights);
                    auto tok_id = sb.input("tokens", DType::U32, {1});
                    auto emb_w = sb.weight("token_embd.weight", {vocab, cfg.hidden_size});
                    auto x = sb.op(OpKind::Embed, {tok_id, emb_w}, {1, cfg.hidden_size}, "embedding");
                    auto g = sb.finish({x});
                    sb.bindings()[tok_id] = CpuTensor::integers({1}, {cur_tok});
                    CpuState s;
                    hidden = execute(backend, g, sb.bindings(), s).at(x);
                }

                // 2. Per-layer projection -> Vulkan KV append -> attention + FFN.
                for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
                    const int32_t layer_idx = static_cast<int32_t>(l);
                    const std::string p = "blk." + std::to_string(l) + ".";
                    const Dims qs{1, cfg.num_attention_heads, cfg.head_dim};
                    const Dims ks{1, cfg.num_key_value_heads, cfg.head_dim};

                    CpuTensor q_val, k_val, v_val;
                    {
                        StepBuilder sb(role_weights);
                        auto x_in = sb.input("x", DType::F32, {1, cfg.hidden_size});
                        auto pos_in = sb.input("positions", DType::U32, {1});
                        auto z = sb.norm(x_in, p + "attn_norm", {1, cfg.hidden_size}, cfg.hidden_size,
                                         cfg.rms_norm_eps, layer_idx);
                        auto q = sb.linear(z, p + "attn_q", q_dim, cfg.hidden_size, cfg.attention_bias, layer_idx);
                        auto k = sb.linear(z, p + "attn_k", kv_dim, cfg.hidden_size, cfg.attention_bias, layer_idx);
                        auto v = sb.linear(z, p + "attn_v", kv_dim, cfg.hidden_size, cfg.attention_bias, layer_idx);
                        q = sb.op(OpKind::View, {q}, qs, p + "q.heads", NoAttrs{}, layer_idx);
                        k = sb.op(OpKind::View, {k}, ks, p + "k.heads", NoAttrs{}, layer_idx);
                        v = sb.op(OpKind::View, {v}, ks, p + "v.heads", NoAttrs{}, layer_idx);
                        if (cfg.qk_norm) {
                            q = sb.norm(q, p + "attn_q_norm", qs, cfg.head_dim, cfg.rms_norm_eps, layer_idx);
                            k = sb.norm(k, p + "attn_k_norm", ks, cfg.head_dim, cfg.rms_norm_eps, layer_idx);
                        }
                        RopeAttrs rope{cfg.head_dim, cfg.rope_theta, true, cfg.rope};
                        q = sb.op(OpKind::RoPE, {q, pos_in}, qs, p + "q.rope", rope, layer_idx);
                        k = sb.op(OpKind::RoPE, {k, pos_in}, ks, p + "k.rope", rope, layer_idx);
                        auto g = sb.finish({q, k, v});
                        sb.bindings()[x_in] = hidden;
                        sb.bindings()[pos_in] = CpuTensor::integers({1}, {cur_pos});
                        CpuState s;
                        auto trace = execute(backend, g, sb.bindings(), s);
                        q_val = std::move(trace.at(q));
                        k_val = std::move(trace.at(k));
                        v_val = std::move(trace.at(v));
                    }

                    caches[l].append(backend, k_val.f32, v_val.f32);

                    {
                        StepBuilder sb(role_weights);
                        auto x_in = sb.input("x", DType::F32, {1, cfg.hidden_size});
                        auto q_in = sb.input("q", DType::F32, qs);
                        auto k_in = sb.input("k_cache", DType::F32, {cache_len, cfg.num_key_value_heads, cfg.head_dim});
                        auto v_in = sb.input("v_cache", DType::F32, {cache_len, cfg.num_key_value_heads, cfg.head_dim});
                        const uint32_t win =
                            (!cfg.sliding_layers.empty() && cfg.sliding_layers[l]) ? cfg.sliding_window : 0;
                        AttentionAttrs att_attrs{1.0f / std::sqrt(float(cfg.head_dim)), true, cache_len - 1, win,
                                                 false};
                        auto att = sb.op(OpKind::AttentionGQA, {q_in, k_in, v_in}, qs, p + "attention", att_attrs,
                                         layer_idx);
                        att = sb.op(OpKind::View, {att}, {1, q_dim}, p + "context", NoAttrs{}, layer_idx);
                        att = sb.linear(att, p + "attn_output", cfg.hidden_size, q_dim, false, layer_idx);
                        auto x = sb.op(OpKind::ResidualAdd, {x_in, att}, {1, cfg.hidden_size}, p + "attn_residual",
                                       NoAttrs{}, layer_idx);
                        auto z = sb.norm(x, p + "ffn_norm", {1, cfg.hidden_size}, cfg.hidden_size, cfg.rms_norm_eps,
                                         layer_idx);
                        auto gate = sb.linear(z, p + "ffn_gate", cfg.intermediate_size, cfg.hidden_size, false,
                                              layer_idx);
                        auto up =
                            sb.linear(z, p + "ffn_up", cfg.intermediate_size, cfg.hidden_size, false, layer_idx);
                        auto act_attrs = cfg.activation;
                        act_attrs.kind = Activation::SwiGLU;
                        auto act = sb.op(OpKind::ActMul, {gate, up}, {1, cfg.intermediate_size}, p + "activation",
                                         act_attrs, layer_idx);
                        auto ff = sb.linear(act, p + "ffn_down", cfg.hidden_size, cfg.intermediate_size, false,
                                            layer_idx);
                        x = sb.op(OpKind::ResidualAdd, {x, ff}, {1, cfg.hidden_size}, p + "ffn_residual", NoAttrs{},
                                  layer_idx);
                        auto g = sb.finish({x});
                        sb.bindings()[x_in] = hidden;
                        sb.bindings()[q_in] = std::move(q_val);
                        sb.bindings()[k_in] =
                            CpuTensor::floats({cache_len, cfg.num_key_value_heads, cfg.head_dim}, caches[l].keys);
                        sb.bindings()[v_in] =
                            CpuTensor::floats({cache_len, cfg.num_key_value_heads, cfg.head_dim}, caches[l].values);
                        CpuState s;
                        hidden = execute(backend, g, sb.bindings(), s).at(x);
                    }
                }

                // 3. Final RMSNorm + LM head.
                std::vector<float> step_logits;
                {
                    StepBuilder sb(role_weights);
                    auto x_in = sb.input("x", DType::F32, {1, cfg.hidden_size});
                    auto x = sb.norm(x_in, "output_norm", {1, cfg.hidden_size}, cfg.hidden_size, cfg.rms_norm_eps, -1);
                    const std::string head_role = cfg.tie_word_embeddings ? "token_embd.weight" : "output.weight";
                    auto head_w = sb.weight(head_role, {vocab, cfg.hidden_size});
                    auto logits_id = sb.op(OpKind::Linear, {x, head_w}, {1, vocab}, "logits");
                    auto g = sb.finish({logits_id});
                    sb.bindings()[x_in] = std::move(hidden);
                    CpuState s;
                    step_logits = execute(backend, g, sb.bindings(), s).at(logits_id).f32;
                }

                out.decode_logits.insert(out.decode_logits.end(), step_logits.begin(), step_logits.end());
                out.logits = std::move(step_logits);
                out.generated_tokens.push_back(greedy_argmax(out.logits.data(), vocab));
            }
            const auto decode_t1 = std::chrono::steady_clock::now();
            out.stats.decode_ms = elapsed_ms(decode_t0, decode_t1);
            const uint32_t decode_steps = opts.n_predict - 1;
            out.stats.tok_per_s =
                out.stats.decode_ms > 0.0 ? (static_cast<double>(decode_steps) * 1000.0 / out.stats.decode_ms) : 0.0;
        }

        out.stats.generated_tokens = static_cast<uint32_t>(out.generated_tokens.size());
        out.ok = true;
        return out;
    } catch (const std::exception& e) {
        out.ok = false;
        out.error = e.what();
        return out;
    }
}

ModelRunResult run_model_desc(const universal::lower::ModelDesc& model, const ModelRunOptions& opts) {
    ModelRunResult out;
    std::string spec_err;
    const std::string spec = resolve_device_spec(opts, spec_err);
    if (!spec_err.empty()) {
        out.error = spec_err;
        return out;
    }

    Backend backend;
    if (!backend.init(spec)) {
        out.unavailable = backend.skippable();
        out.error = backend.error();
        return out;
    }
    return run_model_with_backend(backend, model, opts);
}

ModelRunResult run_model(const ModelRunOptions& opts) {
    ModelRunResult out;
    if (opts.model_path.empty()) {
        out.error = "vk_model_runner: model_path must be non-empty";
        return out;
    }
    std::string spec_err;
    const std::string spec = resolve_device_spec(opts, spec_err);
    if (!spec_err.empty()) {
        out.error = spec_err;
        return out;
    }

    // Fail closed on Vulkan availability before spending time loading/decoding the model file.
    Backend backend;
    if (!backend.init(spec)) {
        out.unavailable = backend.skippable();
        out.error = backend.error();
        return out;
    }

    try {
        const auto model = universal::lower::load_gguf(opts.model_path, opts.load_options);
        return run_model_with_backend(backend, model, opts);
    } catch (const std::exception& e) {
        out.device_name = backend.caps().device_name;
        out.error = e.what();
        return out;
    }
}

} // namespace vj::vk
