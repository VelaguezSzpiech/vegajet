// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/lower/model.hpp"
#include "ir/replay.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>

using namespace universal;
using namespace universal::lower;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
static void rejects(const std::function<void()>& f, const std::string& part) {
    try { f(); } catch (const std::invalid_argument& e) {
        CHECK(std::string(e.what()).find(part) != std::string::npos); return;
    }
    throw std::runtime_error("expected rejection: " + part);
}
static ModelDesc read_model(const std::filesystem::path& dir, uint32_t& sequence) {
    ModelDesc m; auto& c = m.config;
    std::ifstream in(dir/"model.txt"), bytes(dir/"weights.bin",std::ios::binary);
    std::string magic; unsigned version = 0;
    in >> magic >> version >> c.model_type >> c.hidden_size >> c.intermediate_size >> c.num_hidden_layers
       >> c.num_attention_heads >> c.num_key_value_heads >> c.head_dim >> c.vocab_size
       >> c.num_local_experts >> c.num_experts_per_tok >> c.rms_norm_eps >> c.rope_theta
       >> c.norm_topk_prob >> c.qk_norm >> c.attention_bias >> c.tie_word_embeddings >> c.sliding_window;
    CHECK(magic == "VJIR_REF" && version == 1);
    if (c.model_type == "gpt_oss") c.sliding_layers = {true,false};
    size_t count = 0; in >> sequence >> count; CHECK(in && bytes && count < 1000);
    for (size_t i = 0; i < count; ++i) {
        std::string name; TensorSource src; size_t rank = 0, length = 0;
        in >> name >> src.type >> rank; CHECK(rank && rank <= 3);
        src.shape.resize(rank); for (auto& d : src.shape) in >> d;
        in >> length; CHECK(in && length <= 1000000);
        src.bytes.resize(length); bytes.read(reinterpret_cast<char*>(src.bytes.data()),length); CHECK(bytes);
        CHECK(m.tensors.emplace(name,std::move(src)).second);
    }
    std::string extra; CHECK(!(in >> extra)); CHECK(bytes.peek() == std::char_traits<char>::eof()); return m;
}
static CpuTensor run(const Lowered& l, const CpuTensor& tokens, const CpuTensor& positions, const Graph* graph = nullptr) {
    auto bindings = l.weights; bindings.emplace(l.tokens,tokens); bindings.emplace(l.positions,positions);
    CpuState state; return interpret(graph ? *graph : l.graph,bindings,state).at(l.logits);
}
static double max_error(const CpuTensor& a, const CpuTensor& b) {
    CHECK(a.shape == b.shape); double maximum = 0;
    for (size_t i = 0; i < a.f32.size(); ++i) {
        CHECK(std::isfinite(a.f32[i]) && std::isfinite(b.f32[i]));
        maximum = std::max(maximum,std::abs(double(a.f32[i])-b.f32[i]));
    } return maximum;
}
int main(int argc, char** argv) {
    try {
        CHECK(argc == 2); std::filesystem::path dir(argv[1]); uint32_t sequence = 0;
        auto model = read_model(dir,sequence); auto l = lower_model(model,sequence);
        const auto& g = l.graph;
        CHECK(g.schema_version == 2 && g.outputs == std::vector<ValueId>{l.logits});
        auto tokens = load_tensor(g.values[l.tokens],dir/"tokens.bin");
        auto positions = load_tensor(g.values[l.positions],dir/"positions.bin");
        auto expected = load_tensor(g.values[l.logits],dir/"logits.bin");
        auto actual = run(l,tokens,positions); auto error = max_error(actual,expected);
        CHECK(error <= 1e-4);
        // Prefix causality: changing a future token must leave every earlier logit bit-identical.
        auto changed = tokens; changed.u32.back() = (changed.u32.back()+1)%model.config.vocab_size;
        auto future = run(l,changed,positions);
        for (size_t i = 0; i < (sequence-1)*model.config.vocab_size; ++i) CHECK(future.f32[i] == actual.f32[i]);
        // Concrete M=1 uses exactly the same family graph semantics as prefill.
        auto single = lower_model(model,1);
        auto first = run(single,CpuTensor::integers({1},{tokens.u32[0]}),CpuTensor::integers({1},{positions.u32[0]}));
        for (size_t i = 0; i < first.f32.size(); ++i) CHECK(std::abs(first.f32[i]-expected.f32[i]) <= 1e-4f);
        auto invalid_token = tokens; invalid_token.u32[0] = model.config.vocab_size;
        rejects([&]{ run(l,invalid_token,positions); },"token out of range");
        auto malformed = model; malformed.config.num_key_value_heads = 3;
        rejects([&]{ lower_model(malformed,sequence); },"GQA geometry");
        malformed = model; malformed.config.rope_scaling = "yarn";
        rejects([&]{ lower_model(malformed,sequence); },"unsupported RoPE scaling");
        malformed = model; malformed.tensors.erase("blk.0.attn_q.weight");
        rejects([&]{ lower_model(malformed,sequence); },"blk.0.attn_q.weight");
        malformed = model; malformed.tensors.at("blk.0.attn_q.weight").shape[0]++;
        rejects([&]{ lower_model(malformed,sequence); },"tensor axes");
        malformed = model; malformed.tensors.emplace("blk.0.unsupported.weight",TensorSource{{1},0,{0,0,0,0}});
        rejects([&]{ lower_model(malformed,sequence); },"unconsumed/unsupported tensor");
        rejects([&]{ lower_model(model,0); },"zero geometry");
        if (model.config.num_local_experts) {
            malformed = model; malformed.config.num_experts_per_tok = model.config.num_local_experts+1;
            rejects([&]{ lower_model(malformed,sequence); },"top-k range");
        }
        if (model.config.model_type == "qwen3_moe") {
            auto renorm = model; renorm.config.norm_topk_prob = true;
            auto r = lower_model(renorm,sequence);
            auto golden = load_tensor(r.graph.values[r.logits],dir/"logits_renorm.bin");
            CHECK(max_error(run(r,tokens,positions),golden) <= 1e-4);
            CHECK(max_error(golden,expected) > 1e-4); // policy must not be silently ignored
        }
        if (model.config.model_type == "gpt_oss") {
            auto no_window = g;
            for (auto& node : no_window.nodes) if (node.kind == OpKind::AttentionGQA) std::get<AttentionAttrs>(node.attrs).window = 0;
            CHECK(max_error(run(l,tokens,positions,&no_window),expected) > 1e-4);
            auto no_sinks = g;
            for (auto& node : no_sinks.nodes) if (node.kind == OpKind::AttentionGQA) {
                std::get<AttentionAttrs>(node.attrs).sinks = false; node.inputs.pop_back();
            }
            CHECK(max_error(run(l,tokens,positions,&no_sinks),expected) > 1e-4);
            malformed = model; malformed.config.sliding_layers.clear();
            rejects([&]{ lower_model(malformed,sequence); },"gpt_oss requires schedule");
            auto bad_sink = g;
            for (auto& node : bad_sink.nodes) if (node.kind == OpKind::AttentionGQA) { node.inputs.pop_back(); break; }
            rejects([&]{ validate_graph(bad_sink); },"arity");
        }
        std::cout << "PASS " << model.config.model_type << " full-vocabulary logits M=7/M=1 max_abs=" << error << " <= 1e-4; causal and fail-closed checks\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
