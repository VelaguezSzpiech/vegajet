// SPDX-License-Identifier: AGPL-3.0-only
// End-to-end unit test for VJ-309 Vulkan model runner (backends/vulkan/vk_model_runner):
// constructs a tiny synthetic dense model file, executes prefill + KV-cached greedy decode
// through vk_model_runner, verifies logit parity against ir/cpu.cpp, and verifies fail-closed
// error handling for unavailable Vulkan, unsupported ops/families/quants, and invalid options.
#include "backends/vulkan/vk_model_runner.hpp"
#include "ir/cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace universal;
using namespace universal::lower;
using namespace vj::vk;

namespace {

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("test_vk_model_runner: " + msg);
}

void check_close(const std::vector<float>& cpu, const std::vector<float>& vk, const std::string& ctx) {
    require(cpu.size() == vk.size(), ctx + ": size mismatch");
    double max_abs = 0.0;
    for (size_t i = 0; i < cpu.size(); ++i) {
        require(std::isfinite(vk[i]), ctx + ": non-finite Vulkan output at " + std::to_string(i));
        const double diff = std::abs(double(cpu[i]) - double(vk[i]));
        max_abs = std::max(max_abs, diff);
        const double tol = 1e-4 + 3e-4 * std::abs(double(cpu[i]));
        if (diff > tol) {
            std::fprintf(stderr, "mismatch (%s) idx=%zu: CPU=%.9g Vulkan=%.9g diff=%.9g tol=%.9g\n", ctx.c_str(), i,
                         cpu[i], vk[i], diff, tol);
            throw std::runtime_error("logit parity failed: " + ctx);
        }
    }
    std::printf("  parity %-24s max_abs=%.3e (%zu elems)\n", ctx.c_str(), max_abs, cpu.size());
}

uint32_t cpu_argmax(const float* row, uint32_t vocab) {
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

std::vector<float> synth_weights(size_t n, uint32_t seed, float scale = 0.08f, bool norm = false) {
    std::vector<float> out(n);
    uint32_t s = seed * 2654435761u + 17u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = float(int((s >> 16) % 23u) - 11) * scale;
        out[i] = norm ? (1.0f + u * 0.1f) : u;
    }
    return out;
}

std::vector<uint8_t> f32_bytes(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 4);
    for (size_t i = 0; i < vals.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &vals[i], 4);
        out[4 * i + 0] = uint8_t(bits & 0xFFu);
        out[4 * i + 1] = uint8_t((bits >> 8) & 0xFFu);
        out[4 * i + 2] = uint8_t((bits >> 16) & 0xFFu);
        out[4 * i + 3] = uint8_t((bits >> 24) & 0xFFu);
    }
    return out;
}

// Minimal v3 binary model writer matching core/gguf_reader.cpp & ir/lower/gguf_adapter.cpp.
class BinaryModelWriter {
  public:
    struct Kv {
        std::string key;
        uint32_t type = 0;
        std::vector<uint8_t> payload;
    };
    struct Tensor {
        std::string name;
        Dims shape; // row-major mathematical axes; reversed to ne[] on write
        uint32_t type = 0;
        std::vector<uint8_t> raw;
    };

    void add_u32(const std::string& key, uint32_t v) {
        std::vector<uint8_t> p(4);
        put_u32(p, 0, v);
        kvs_.push_back({key, 4, std::move(p)});
    }
    void add_f32(const std::string& key, float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        std::vector<uint8_t> p(4);
        put_u32(p, 0, bits);
        kvs_.push_back({key, 6, std::move(p)});
    }
    void add_string(const std::string& key, const std::string& s) {
        std::vector<uint8_t> p;
        append_string(p, s);
        kvs_.push_back({key, 8, std::move(p)});
    }
    void add_string_array(const std::string& key, const std::vector<std::string>& items) {
        std::vector<uint8_t> p;
        append_u32(p, 8);
        append_u64(p, items.size());
        for (const auto& s : items) append_string(p, s);
        kvs_.push_back({key, 9, std::move(p)});
    }
    void add_tensor(const std::string& name, Dims shape, std::vector<uint8_t> raw, uint32_t type = 0) {
        tensors_.push_back({name, std::move(shape), type, std::move(raw)});
    }

    void write(const std::filesystem::path& path) const {
        std::vector<uint8_t> header;
        header.insert(header.end(), {'G', 'G', 'U', 'F'});
        append_u32(header, 3);
        append_u64(header, tensors_.size());
        append_u64(header, kvs_.size());
        for (const auto& kv : kvs_) {
            append_string(header, kv.key);
            append_u32(header, kv.type);
            header.insert(header.end(), kv.payload.begin(), kv.payload.end());
        }
        std::vector<uint8_t> payload;
        for (const auto& t : tensors_) {
            const uint64_t off = payload.size();
            append_string(header, t.name);
            append_u32(header, static_cast<uint32_t>(t.shape.size()));
            for (auto it = t.shape.rbegin(); it != t.shape.rend(); ++it) append_u64(header, *it);
            append_u32(header, t.type);
            append_u64(header, off);
            payload.insert(payload.end(), t.raw.begin(), t.raw.end());
            while (payload.size() % 32 != 0) payload.push_back(0);
        }
        while (header.size() % 32 != 0) header.push_back(0);

        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        require(os.good(), "failed to open temp model file for write");
        os.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
        os.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        os.flush();
        require(os.good(), "failed to write temp model file");
    }

  private:
    static void put_u32(std::vector<uint8_t>& buf, size_t off, uint32_t v) {
        buf[off + 0] = uint8_t(v & 0xFFu);
        buf[off + 1] = uint8_t((v >> 8) & 0xFFu);
        buf[off + 2] = uint8_t((v >> 16) & 0xFFu);
        buf[off + 3] = uint8_t((v >> 24) & 0xFFu);
    }
    static void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
        const size_t off = buf.size();
        buf.resize(off + 4);
        put_u32(buf, off, v);
    }
    static void append_u64(std::vector<uint8_t>& buf, uint64_t v) {
        for (int i = 0; i < 8; ++i) buf.push_back(uint8_t((v >> (8 * i)) & 0xFFu));
    }
    static void append_string(std::vector<uint8_t>& buf, const std::string& s) {
        append_u64(buf, s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }

    std::vector<Kv> kvs_;
    std::vector<Tensor> tensors_;
};

constexpr uint32_t kHidden = 16;
constexpr uint32_t kInter = 32;
constexpr uint32_t kLayers = 2;
constexpr uint32_t kHeads = 4;
constexpr uint32_t kKvHeads = 2;
constexpr uint32_t kHeadDim = 4;
constexpr uint32_t kVocab = 23;

void write_tiny_llama_file(const std::filesystem::path& path) {
    BinaryModelWriter w;
    w.add_string("general.architecture", "llama");
    w.add_u32("llama.embedding_length", kHidden);
    w.add_u32("llama.block_count", kLayers);
    w.add_u32("llama.attention.head_count", kHeads);
    w.add_u32("llama.attention.head_count_kv", kKvHeads);
    w.add_u32("llama.attention.key_length", kHeadDim);
    w.add_u32("llama.attention.value_length", kHeadDim);
    w.add_u32("llama.rope.dimension_count", kHeadDim);
    w.add_f32("llama.rope.freq_base", 10000.0f);
    w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
    w.add_u32("llama.feed_forward_length", kInter);
    w.add_u32("llama.vocab_size", kVocab);
    w.add_u32("llama.context_length", 128);
    std::vector<std::string> vocab;
    vocab.reserve(kVocab);
    for (uint32_t i = 0; i < kVocab; ++i) vocab.push_back("tok_" + std::to_string(i));
    w.add_string_array("tokenizer.ggml.tokens", vocab);

    uint32_t seed = 1;
    auto add_f32 = [&](const std::string& name, Dims shape, bool norm = false) {
        w.add_tensor(name, shape, f32_bytes(synth_weights(element_count(shape), seed++, 0.08f, norm)), 0);
    };

    add_f32("token_embd.weight", {kVocab, kHidden});
    for (uint32_t l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight", {kHidden}, true);
        add_f32(p + "attn_q.weight", {kHeads * kHeadDim, kHidden});
        add_f32(p + "attn_k.weight", {kKvHeads * kHeadDim, kHidden});
        add_f32(p + "attn_v.weight", {kKvHeads * kHeadDim, kHidden});
        add_f32(p + "attn_output.weight", {kHidden, kHeads * kHeadDim});
        add_f32(p + "ffn_norm.weight", {kHidden}, true);
        add_f32(p + "ffn_gate.weight", {kInter, kHidden});
        add_f32(p + "ffn_up.weight", {kInter, kHidden});
        add_f32(p + "ffn_down.weight", {kHidden, kInter});
    }
    add_f32("output_norm.weight", {kHidden}, true);
    add_f32("output.weight", {kVocab, kHidden});
    w.write(path);
}

ModelDesc build_qwen2_tied_desc() {
    ModelDesc m;
    auto& c = m.config;
    c.model_type = "qwen2";
    c.hidden_size = kHidden;
    c.intermediate_size = kInter;
    c.num_hidden_layers = 1;
    c.num_attention_heads = kHeads;
    c.num_key_value_heads = kKvHeads;
    c.head_dim = kHeadDim;
    c.vocab_size = kVocab;
    c.rms_norm_eps = 1e-5f;
    c.rope_theta = 10000.0f;
    c.attention_bias = true;
    c.tie_word_embeddings = true;

    uint32_t seed = 101;
    auto add = [&](const std::string& name, Dims shape, bool norm = false) {
        m.tensors.emplace(name, TensorSource{shape, 0, f32_bytes(synth_weights(element_count(shape), seed++, 0.07f, norm))});
    };
    add("token_embd.weight", {kVocab, kHidden});
    add("blk.0.attn_norm.weight", {kHidden}, true);
    add("blk.0.attn_q.weight", {kHeads * kHeadDim, kHidden});
    add("blk.0.attn_q.bias", {kHeads * kHeadDim});
    add("blk.0.attn_k.weight", {kKvHeads * kHeadDim, kHidden});
    add("blk.0.attn_k.bias", {kKvHeads * kHeadDim});
    add("blk.0.attn_v.weight", {kKvHeads * kHeadDim, kHidden});
    add("blk.0.attn_v.bias", {kKvHeads * kHeadDim});
    add("blk.0.attn_output.weight", {kHidden, kHeads * kHeadDim});
    add("blk.0.ffn_norm.weight", {kHidden}, true);
    add("blk.0.ffn_gate.weight", {kInter, kHidden});
    add("blk.0.ffn_up.weight", {kInter, kHidden});
    add("blk.0.ffn_down.weight", {kHidden, kInter});
    add("output_norm.weight", {kHidden}, true);
    return m;
}

std::vector<float> run_cpu_full_sequence(const ModelDesc& model, const std::vector<uint32_t>& seq) {
    const auto lowered = lower_model(model, static_cast<uint32_t>(seq.size()));
    auto bindings = lowered.weights;
    std::vector<uint32_t> pos(seq.size());
    std::iota(pos.begin(), pos.end(), 0u);
    bindings[lowered.tokens] = CpuTensor::integers({seq.size()}, seq);
    bindings[lowered.positions] = CpuTensor::integers({pos.size()}, pos);
    CpuState state;
    return interpret(lowered.graph, bindings, state).at(lowered.logits).f32;
}

void verify_full_parity(const ModelDesc& model, const std::vector<uint32_t>& prompt, const ModelRunResult& vk_res,
                        const std::string& label) {
    require(vk_res.ok, label + " failed: " + vk_res.error);
    const uint32_t vocab = model.config.vocab_size;
    const size_t prompt_len = prompt.size();
    const size_t n_predict = vk_res.generated_tokens.size();
    require(vk_res.prefill_logits.size() == prompt_len * vocab, label + " prefill logits size");
    require(vk_res.logits.size() == vocab, label + " final logits size");

    std::vector<uint32_t> full_seq = prompt;
    if (n_predict > 1) {
        full_seq.insert(full_seq.end(), vk_res.generated_tokens.begin(), vk_res.generated_tokens.end() - 1);
    }
    const auto cpu_all = run_cpu_full_sequence(model, full_seq);

    // Compare all prefill rows.
    std::vector<float> cpu_prefill(cpu_all.begin(), cpu_all.begin() + static_cast<std::ptrdiff_t>(prompt_len * vocab));
    check_close(cpu_prefill, vk_res.prefill_logits, label + " prefill");

    // Compare every KV-cached decode row and greedy token ID.
    if (n_predict > 0) {
        const uint32_t expected_first = cpu_argmax(cpu_all.data() + (prompt_len - 1) * vocab, vocab);
        require(vk_res.generated_tokens[0] == expected_first, label + " first greedy token mismatch");
    }
    if (n_predict > 1) {
        std::vector<float> cpu_decode(cpu_all.begin() + static_cast<std::ptrdiff_t>(prompt_len * vocab), cpu_all.end());
        check_close(cpu_decode, vk_res.decode_logits, label + " decode");
        for (size_t step = 1; step < n_predict; ++step) {
            const float* row = cpu_all.data() + (prompt_len + step - 1) * vocab;
            const uint32_t expected_tok = cpu_argmax(row, vocab);
            require(vk_res.generated_tokens[step] == expected_tok,
                    label + " greedy token mismatch at step " + std::to_string(step));
        }
        std::vector<float> cpu_last(cpu_all.end() - static_cast<std::ptrdiff_t>(vocab), cpu_all.end());
        check_close(cpu_last, vk_res.logits, label + " final");
    }
}

} // namespace

int main() {
    const std::filesystem::path tmp_file =
        std::filesystem::temp_directory_path() /
        ("vj_vk_model_runner_synth_" + std::to_string(static_cast<long>(::getpid())) + ".bin");
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } cleanup{tmp_file};

    try {
        write_tiny_llama_file(tmp_file);

        ModelRunOptions opts;
        opts.model_path = tmp_file.string();
        opts.prompt_tokens = {1, 4, 2};
        opts.n_predict = 4;
        opts.max_seq_len = 8;

        const auto res = run_model(opts);
        if (!res.ok && res.unavailable) {
            // Fail-closed verification when no Vulkan ICD/device/SPIR-V is available.
            require(!res.error.empty(), "unavailable run must provide a diagnostic");
            std::fprintf(stderr, "SKIP: %s\n", res.error.c_str());
            return 77;
        }
        require(res.ok, "run_model failed: " + res.error);
        require(!res.device_name.empty(), "device_name must be populated");
        require(res.stats.prompt_tokens == 3, "stats.prompt_tokens");
        require(res.stats.generated_tokens == 4, "stats.generated_tokens");
        require(res.stats.vocab_size == kVocab, "stats.vocab_size");
        require(res.stats.prefill_ms > 0.0, "stats.prefill_ms > 0");
        require(res.stats.decode_ms > 0.0, "stats.decode_ms > 0");
        require(res.stats.tok_per_s > 0.0, "stats.tok_per_s > 0");

        std::printf("device: %s (prefill=%.2f ms, decode=%.2f ms, %.1f tok/s)\n", res.device_name.c_str(),
                    res.stats.prefill_ms, res.stats.decode_ms, res.stats.tok_per_s);

        // 1. Verify full prefill + KV-cached decode logit parity against ir/cpu.cpp.
        const auto loaded = load_gguf(tmp_file.string());
        verify_full_parity(loaded, opts.prompt_tokens, res, "llama-file");

        // 2. Verify Qwen2 (attention biases + tied embeddings) prefill + decode parity.
        const auto qwen = build_qwen2_tied_desc();
        ModelRunOptions qwen_opts;
        qwen_opts.prompt_tokens = {0, 7};
        qwen_opts.n_predict = 3;
        qwen_opts.max_seq_len = 6;
        const auto qwen_res = run_model_desc(qwen, qwen_opts);
        verify_full_parity(qwen, qwen_opts.prompt_tokens, qwen_res, "qwen2-tied");

        // 3. Verify fail-closed error handling (never falls back to KFD or CPU).
        {
            auto bad_seq = opts;
            bad_seq.max_seq_len = 4; // prompt(3) + n_predict(4) = 7 > 4
            const auto r = run_model(bad_seq);
            require(!r.ok && !r.unavailable && r.error.find("max_seq_len") != std::string::npos,
                    "expected max_seq_len rejection");
        }
        {
            auto bad_dev = opts;
            bad_dev.device_index = -1;
            const auto r = run_model(bad_dev);
            require(!r.ok && !r.unavailable && !r.error.empty(), "expected negative device_index rejection");
        }
        {
            auto oob_dev = opts;
            oob_dev.device_index = 9999;
            const auto r = run_model(oob_dev);
            require(!r.ok && !r.unavailable && r.error.find("VJ_VK_DEVICE") != std::string::npos,
                    "expected out-of-range device_index rejection");
        }
        {
            auto bad_rope = qwen;
            bad_rope.config.rope.type = RopeScalingType::Yarn;
            bad_rope.config.rope.factor = 4.0f;
            bad_rope.config.rope.original_context_length = 128;
            const auto r = run_model_desc(bad_rope, qwen_opts);
            require(!r.ok && !r.unavailable && r.error.find("RoPE") != std::string::npos,
                    "expected unsupported Yarn RoPE fail-closed rejection");
        }
        {
            auto bad_quant = qwen;
            bad_quant.tensors.at("blk.0.attn_q.weight").type = 255;
            const auto r = run_model_desc(bad_quant, qwen_opts);
            require(!r.ok && !r.unavailable && !r.error.empty(),
                    "expected unsupported quantization fail-closed rejection");
        }
        {
            ModelDesc moe = qwen;
            moe.config.model_type = "mixtral";
            moe.config.num_local_experts = 2;
            moe.config.num_experts_per_tok = 1;
            moe.config.attention_bias = false;
            moe.tensors.erase("blk.0.attn_q.bias");
            moe.tensors.erase("blk.0.attn_k.bias");
            moe.tensors.erase("blk.0.attn_v.bias");
            moe.tensors.erase("blk.0.ffn_gate.weight");
            moe.tensors.erase("blk.0.ffn_up.weight");
            moe.tensors.erase("blk.0.ffn_down.weight");
            moe.tensors.emplace("blk.0.ffn_gate_inp.weight",
                                TensorSource{{2, kHidden}, 0, f32_bytes(synth_weights(2 * kHidden, 200))});
            moe.tensors.emplace("blk.0.ffn_gate_exps.weight",
                                TensorSource{{2, kInter, kHidden}, 0, f32_bytes(synth_weights(2 * kInter * kHidden, 201))});
            moe.tensors.emplace("blk.0.ffn_up_exps.weight",
                                TensorSource{{2, kInter, kHidden}, 0, f32_bytes(synth_weights(2 * kInter * kHidden, 202))});
            moe.tensors.emplace("blk.0.ffn_down_exps.weight",
                                TensorSource{{2, kHidden, kInter}, 0, f32_bytes(synth_weights(2 * kHidden * kInter, 203))});
            const auto r = run_model_desc(moe, qwen_opts);
            require(!r.ok && !r.unavailable && r.error.find("unsupported Vulkan IR op") != std::string::npos,
                    "expected MoE fail-closed rejection, got: " + r.error);
        }

        std::puts("ok: Vulkan model runner prefill + KV-cached decode parity and fail-closed tests passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
