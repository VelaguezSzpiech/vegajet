// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/tests/fixture_model.hpp"
#include <limits>
int main(int argc, char** argv) {
    try {
        CHECK(argc == 2); std::filesystem::path root(argv[1]); uint32_t seq;
        auto model = read_model(root/"dense",seq);
        const std::vector<std::pair<std::string,RopeScalingType>> cases = {
            {"none",RopeScalingType::None}, {"linear",RopeScalingType::Linear},
            {"yarn",RopeScalingType::Yarn}, {"llama3",RopeScalingType::Llama3},
            {"longrope",RopeScalingType::LongRope}, {"yarn_mscale",RopeScalingType::Yarn},
            {"yarn_attention",RopeScalingType::Yarn}, {"yarn_equal",RopeScalingType::Yarn},
            {"longrope_boundary_127",RopeScalingType::LongRope},
            {"longrope_boundary_128",RopeScalingType::LongRope}};
        for (const auto& entry : cases) {
            auto& s = model.config.rope; s = {};
            s.type = entry.second; s.factor = 4; s.original_context_length = 128;
            s.beta_fast = 4; s.beta_slow = .25;
            s.short_factor = {1,1.1f,1.2f,1.3f}; s.long_factor = {2,3,4,5};
            if (entry.first == "yarn_mscale") { s.mscale = 1.5; s.mscale_all_dim = .7; }
            if (entry.first == "yarn_attention") { s.attention_factor = 1.3; s.truncate = false; }
            if (entry.first == "yarn_equal") s.beta_fast = s.beta_slow = 1;
            auto l = lower_model(model,seq);
            auto tokens = load_tensor(l.graph.values[l.tokens],root/"dense/tokens.bin");
            auto positions = load_tensor(l.graph.values[l.positions],root/"rope"/(entry.first+"_positions.bin"));
            auto expected = load_tensor(l.graph.values[l.logits],root/"rope"/(entry.first+".bin"));
            auto error = max_error(run(l,tokens,positions),expected); CHECK(error <= 1e-4);
            if (entry.first.find("boundary") == std::string::npos)
                for (auto p : positions.u32) CHECK(p > s.original_context_length);
            auto one = lower_model(model,1);
            auto first = run(one,CpuTensor::integers({1},{tokens.u32[0]}),CpuTensor::integers({1},{positions.u32[0]}));
            // A mixed LongRoPE invocation changes ALL rows according to max(position).
            if (entry.first != "longrope_boundary_128")
                for (size_t j = 0; j < first.f32.size(); ++j) CHECK(std::abs(first.f32[j]-expected.f32[j]) <= 1e-4);
            if (entry.first == "linear" || entry.first == "yarn" || entry.first == "llama3" || entry.first == "longrope") {
                auto plain = model; plain.config.rope.type = RopeScalingType::None;
                CHECK(max_error(run(lower_model(plain,seq),tokens,positions),expected) > 1e-4);
            }
            auto bad = l.graph;
            for (auto& n : bad.nodes) if (n.kind == OpKind::RoPE) {
                auto& a = std::get<RopeAttrs>(n.attrs); a.scaling.factor = std::numeric_limits<float>::quiet_NaN(); break;
            }
            rejects([&]{ validate_graph(bad); },"rope scaling factors");
            std::cout << "PASS " << entry.first << " independent full-logit max_abs=" << error << " <= 1e-4\n";
        }
        for (auto type : {RopeScalingType::Yarn,RopeScalingType::Llama3,RopeScalingType::LongRope}) {
            model.config.rope = {}; model.config.rope.type = type;
            rejects([&]{ lower_model(model,seq); },"rope ");
        }
        model.config.rope = {}; model.config.rope.type = static_cast<RopeScalingType>(99);
        rejects([&]{ lower_model(model,seq); },"rope scaling type");
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
