// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/lower/gguf_adapter.hpp"
#include "ir/replay.hpp"
#if defined(VEGAJET_VULKAN) && VEGAJET_VULKAN
#include "backends/vulkan/vk_model_runner.hpp"
#endif
#include <charconv>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>

namespace {
uint64_t number(const std::string& s) {
    uint64_t n = 0;
    auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size())
        throw std::runtime_error("invalid unsigned integer: " + s);
    return n;
}
std::vector<uint32_t> ids(const std::string& s) {
    std::vector<uint32_t> out;
    size_t p = 0;
    while (p < s.size()) {
        const auto end = s.find(',', p);
        const auto n = number(s.substr(p, end == std::string::npos ? end : end - p));
        if (n > UINT32_MAX) throw std::runtime_error("token/position exceeds U32");
        out.push_back(static_cast<uint32_t>(n));
        if (end == std::string::npos) break;
        p = end + 1;
        if (p == s.size()) throw std::runtime_error("trailing comma");
    }
    if (out.empty() || out.size() > 4096)
        throw std::runtime_error("CPU reference sequence must contain 1..4096 tokens");
    return out;
}
void usage() {
    std::cout << "vj_ir_run --model model_file --tokens 1,2,3 [--positions 0,1,2] --output logits.bin\n"
                 "  [--expect reference.bin] [--backend cpu|vulkan]\n"
                 "  [--n-predict N] [--max-seq-len N] [--device SPEC]\n"
                 "  [--max-tensor-bytes N] [--max-total-bytes N]\n"
                 "CPU stateless prefill or Vulkan dense IR prefill + greedy decode; raw LE F32 [tokens,vocab] output.\n";
}
} // namespace

int main(int argc, char** argv) {
    using namespace universal;
    try {
        std::string path, tokens, positions, output, expected, device_spec;
        std::string backend = "cpu";
        uint32_t n_predict = 0;
        uint32_t max_seq_len = 0;
        lower::GgufLoadOptions options;
        std::set<std::string> seen;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--help") {
                usage();
                return 0;
            }
            if (!seen.insert(a).second) throw std::runtime_error("duplicate option: " + a);
            if (i + 1 == argc) throw std::runtime_error("missing option value: " + a);
            const std::string v = argv[++i];
            if (a == "--model")
                path = v;
            else if (a == "--tokens")
                tokens = v;
            else if (a == "--positions")
                positions = v;
            else if (a == "--output")
                output = v;
            else if (a == "--expect")
                expected = v;
            else if (a == "--backend") {
                if (v != "cpu" && v != "vulkan")
                    throw std::runtime_error("only CPU and Vulkan backends are implemented (got: " + v + ")");
                backend = v;
            } else if (a == "--n-predict") {
                const auto n = number(v);
                if (n > UINT32_MAX) throw std::runtime_error("n-predict exceeds U32");
                n_predict = static_cast<uint32_t>(n);
            } else if (a == "--max-seq-len") {
                const auto n = number(v);
                if (n > UINT32_MAX) throw std::runtime_error("max-seq-len exceeds U32");
                max_seq_len = static_cast<uint32_t>(n);
            } else if (a == "--device")
                device_spec = v;
            else if (a == "--max-tensor-bytes")
                options.max_tensor_bytes = number(v);
            else if (a == "--max-total-bytes")
                options.max_total_bytes = number(v);
            else
                throw std::runtime_error("unknown option: " + a);
        }
        if (path.empty() || tokens.empty() || output.empty()) {
            usage();
            return 2;
        }
        const auto tok = ids(tokens);
        auto pos = positions.empty() ? std::vector<uint32_t>(tok.size()) : ids(positions);
        if (positions.empty()) std::iota(pos.begin(), pos.end(), 0);
        if (pos.size() != tok.size()) throw std::runtime_error("tokens/positions length mismatch");

        if (backend == "vulkan") {
#if defined(VEGAJET_VULKAN) && VEGAJET_VULKAN
            vj::vk::ModelRunOptions vk_opts;
            vk_opts.model_path = path;
            vk_opts.prompt_tokens = tok;
            vk_opts.prompt_positions = pos;
            vk_opts.n_predict = n_predict;
            vk_opts.max_seq_len = max_seq_len;
            vk_opts.device_spec = device_spec;
            vk_opts.load_options = options;

            const auto res = vj::vk::run_model(vk_opts);
            if (!res.ok) throw std::runtime_error("vulkan: " + res.error);

            const ValueDesc desc{0, DType::F32, {tok.size(), res.stats.vocab_size}, Storage::Temporary, "logits"};
            const CpuTensor prefill_tensor = CpuTensor::floats(desc.shape, res.prefill_logits);
            if (!expected.empty()) {
                const auto c = compare_tensor(desc, prefill_tensor, load_tensor(desc, expected), {false, 1e-4, 0});
                std::cout << (c.equal ? "PASS" : "FAIL") << " independent full-logit max_abs=" << c.max_abs
                          << " <= 1e-4\n";
                if (!c.equal) return 1;
            }
            save_tensor(desc, prefill_tensor, output);
            std::cout << std::fixed << std::setprecision(2) << "Vulkan model_runner device=\"" << res.device_name
                      << "\" tokens=" << res.stats.prompt_tokens << " vocab=" << res.stats.vocab_size
                      << " logits=" << res.prefill_logits.size() << " prefill_ms=" << res.stats.prefill_ms
                      << " decode_ms=" << res.stats.decode_ms << " tok_per_s=" << res.stats.tok_per_s;
            if (!res.generated_tokens.empty()) {
                std::cout << " generated=";
                for (size_t i = 0; i < res.generated_tokens.size(); ++i) {
                    if (i) std::cout << ',';
                    std::cout << res.generated_tokens[i];
                }
            }
            std::cout << " written\n";
            return 0;
#else
            throw std::runtime_error("Vulkan backend is not built; rebuild with -DVEGAJET_VULKAN=ON");
#endif
        }

        if (n_predict > 0 || max_seq_len > 0 || !device_spec.empty()) {
            throw std::runtime_error("--n-predict/--max-seq-len/--device require --backend vulkan");
        }
        const auto model = lower::load_gguf(path, options);
        const auto lm = lower::lower_model(model, static_cast<uint32_t>(tok.size()));
        auto bindings = lm.weights;
        bindings[lm.tokens] = CpuTensor::integers({tok.size()}, tok);
        bindings[lm.positions] = CpuTensor::integers({pos.size()}, pos);
        CpuState state;
        const auto result = interpret(lm.graph, bindings, state).at(lm.logits);
        const auto& desc = lm.graph.values[lm.logits];
        if (!expected.empty()) {
            const auto c = compare_tensor(desc, result, load_tensor(desc, expected), {false, 1e-4, 0});
            std::cout << (c.equal ? "PASS" : "FAIL") << " independent full-logit max_abs=" << c.max_abs
                      << " <= 1e-4\n";
            if (!c.equal) return 1;
        }
        save_tensor(desc, result, output);
        std::cout << "CPU model prefill tokens=" << tok.size() << " vocab=" << model.config.vocab_size
                  << " logits=" << result.f32.size() << " written\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "vj_ir_run: " << e.what() << '\n';
        return 1;
    }
}
