// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/autocut.hpp"
#include "ir/promoter.hpp"
#include "ir/tests/ref_fixture.hpp"
#include "ir/replay.hpp"
#include "planner/autocut.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>

using namespace universal;
using namespace universal::lower;
namespace cut = vegajet::cut;
namespace tr = vegajet::transport;
using vegajet::status::Error;
using vegajet::status::ErrorCode;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
static void rejects(const std::function<void()>& f, const std::string& part) {
    try { f(); } catch (const std::invalid_argument& e) {
        CHECK(std::string(e.what()).find(part) != std::string::npos); return;
    }
    throw std::runtime_error("expected rejection: " + part);
}
// Deliberately minimal F32 contract fake, NOT the quantized VJ-208 CPU backend.
// Output is written only on terminal wait; one Pending verifies retained leases.
class Fake final : public cut::OffloadBackend {
public:
    enum class Fail { None, Acquire, Fill, Compute, Wait } fail = Fail::None;
    int phase = 0;
    bool pending = false;
    uint64_t generation = 0;
    size_t calls = 0, releases = 0;
    cut::WeightsView weights;
    cut::Compute request;
    std::vector<std::pair<uint32_t,uint32_t>> seen;
    cut::RingConfig config() const override { return {1,4096,alignof(float)}; }
    cut::Acquisition acquire_slot() override {
        if (fail == Fail::Acquire) return {{},{ErrorCode::Busy,"injected busy"}};
        CHECK(phase == 0); phase = 1; return {{0,++generation,1},{}};
    }
    void check(cut::Slot s) { CHECK(s.index == 0 && s.generation == generation && s.issuer == 1); }
    Error fill(cut::Slot s, cut::ExpertId e, const cut::WeightsView& w) override {
        check(s); CHECK(phase == 1);
        if (fail == Fail::Fill) return {ErrorCode::Unsupported,"injected format"};
        CHECK(w.gate.dtype == tr::DType::F32 && w.up.dtype == tr::DType::F32 && w.down.dtype == tr::DType::F32);
        CHECK(w.gate.rows == w.up.rows && w.gate.cols == w.up.cols && w.down.cols == w.gate.rows && w.down.rows == w.gate.cols);
        weights = w; seen.emplace_back(e.layer,e.expert); phase = 2; return {};
    }
    tr::Submission compute(cut::Slot s, const cut::Compute& r) override {
        check(s); CHECK(phase == 2);
        if (fail == Fail::Compute) return {{},{ErrorCode::InvalidInput,"injected compute"}};
        CHECK(r.inputs.address != r.outputs.address && r.hidden_elements == weights.gate.cols);
        CHECK(r.inputs.device_index == tr::host_device && r.outputs.device_index == tr::host_device);
        CHECK(r.inputs.bytes == r.hidden_elements*sizeof(float) && r.outputs.bytes == r.inputs.bytes);
        CHECK(r.inputs.dtype == tr::DType::F32 && r.outputs.dtype == tr::DType::F32);
        CHECK(r.inputs.bytes+r.outputs.bytes <= config().slot_bytes);
        request = r; phase = 3; pending = true; ++calls; return {{generation,1},{}};
    }
    tr::WaitStatus wait(tr::Ticket t, tr::Timeout timeout) override {
        CHECK(t.issuer == 1 && t.value == generation && phase == 3 && timeout == tr::Timeout::max());
        if (pending) { pending = false; return {tr::Completion::Pending,{ErrorCode::Timeout,"injected pending"}}; }
        phase = 4;
        if (fail == Fail::Wait) return {tr::Completion::Failed,{ErrorCode::ExecutionFailed,"injected failure"}};
        auto x = reinterpret_cast<const float*>(uintptr_t(request.inputs.address));
        auto y = reinterpret_cast<float*>(uintptr_t(request.outputs.address));
        auto gate = static_cast<const float*>(weights.gate.data), up = static_cast<const float*>(weights.up.data);
        auto down = static_cast<const float*>(weights.down.data);
        size_t d = weights.gate.cols, f = weights.gate.rows;
        std::vector<float> act(f);
        for (size_t r = 0; r < f; ++r) {
            float g = 0, u = 0;
            for (size_t c = 0; c < d; ++c) { g += gate[r*d+c]*x[c]; u += up[r*d+c]*x[c]; }
            act[r] = (g >= 0 ? g/(1+std::exp(-g)) : g*std::exp(g)/(1+std::exp(g))) * u;
        }
        for (size_t r = 0; r < d; ++r) {
            float sum = 0; for (size_t c = 0; c < f; ++c) sum += down[r*f+c]*act[c]; y[r] = sum;
        }
        return {tr::Completion::Complete,{}};
    }
    Error release(cut::Slot s) override {
        check(s); CHECK(phase == 1 || phase == 2 || phase == 4); phase = 0; ++releases; return {};
    }
};
static double difference(const CpuTensor& a, const CpuTensor& b) {
    CHECK(a.shape == b.shape); double max = 0;
    for (size_t i = 0; i < a.f32.size(); ++i) {
        CHECK(std::isfinite(a.f32[i]) && std::isfinite(b.f32[i]));
        max = std::max(max,std::abs(double(a.f32[i])-b.f32[i]));
    }
    return max;
}
static void capacity() {
    using namespace vegajet::planning;
    vegajet::HwProfile hw; CHECK(!inventory("mi50-16",hw));
    // Only 0.6 GB available after the existing 1.6 GB reserve.
    hw.gpus[0].vram_bytes = 2200000000ull;
    ModelBudget m{"capacity",1,.5,2,4,2,.8,0,4.5};
    vegajet::planning::Options o; o.context_tokens = 1; o.ram_bw_gbs = 10000; o.speed_floor = .01; o.runtime_headroom_mib = 0;
    AutoCutOptions policy; policy.capacity_mode = true;
    for (uint32_t l = 0; l < 2; ++l) for (uint32_t e = 0; e < 4; ++e) policy.experts.push_back({{l,e},100000000,1});
    // Fit without cutting/offloading at Q4.
    auto fit = solve_autocut(m,hw,o,policy); CHECK(!fit.error && fit.host_experts.empty());
    hw.gpus[0].vram_bytes = 2000000000ull;
    auto p = solve_autocut(m,hw,o,policy);
    CHECK(!p.error && p.prediction && p.prediction->prune == 0 && p.cut_experts.empty());
    CHECK(p.host_experts.size() == 3 && p.host_experts[0].layer == 0 && p.host_experts[0].expert == 0);
    CHECK(p.prediction->vram_used <= p.usable_vram_gb && p.prediction->offload > 0);
    CHECK(!p.placement_ready && !p.quality_measured);
    std::reverse(policy.experts.begin(),policy.experts.end());
    auto repeat = solve_autocut(m,hw,o,policy); CHECK(repeat.explain() == p.explain());
    CHECK(repeat.host_experts.size() == p.host_experts.size());
    for (size_t i = 0; i < p.host_experts.size(); ++i) CHECK(repeat.host_experts[i].layer == p.host_experts[i].layer && repeat.host_experts[i].expert == p.host_experts[i].expert);
    auto normal = solve_autocut(m,hw,o,{}); CHECK(normal.explain() == solve(m,hw,o).explain());
    o.ram_gb = 0;
    auto pruning_options = o; pruning_options.quality_floor = .95;
    auto pruning = solve(m,hw,pruning_options);
    CHECK(!pruning.error && pruning.prediction->prune > 0);
    CHECK(solve_autocut(m,hw,pruning_options,policy).error.code == ErrorCode::NoPlan);
    auto refused = solve_autocut(m,hw,o,policy);
    CHECK(refused.error.code == ErrorCode::NoPlan && refused.host_experts.empty() && refused.cut_experts.empty());
    CHECK(refused.explain().find("Capacity mode (offload, no cuts)") != std::string::npos);
    o.ram_gb = .19; // fractional overflow fits, rounded whole experts do not
    CHECK(solve_autocut(m,hw,o,policy).error.code == ErrorCode::NoPlan);
    o.ram_gb = 128; o.ram_bw_gbs = .00001; o.speed_floor = .9;
    auto slow = solve_autocut(m,hw,o,policy); CHECK(slow.error.code == ErrorCode::SpeedFloor && slow.host_experts.empty());
    o.ram_bw_gbs = 10000; hw.gpus[0].vram_bytes = 1610000000ull;
    CHECK(solve_autocut(m,hw,o,policy).error.code == ErrorCode::NoPlan); // dense remainder alone exceeds capacity
    policy.experts.pop_back(); CHECK(solve_autocut(m,hw,o,policy).error.code == ErrorCode::InvalidInput);
    std::cout << "PASS capacity: cold over cut, whole-expert RAM, speed/nonexpert refusal, deterministic IDs\n";
}
int main(int argc, char** argv) {
    try {
        CHECK(argc == 2); capacity();
        std::filesystem::path dir(argv[1]); uint32_t sequence = 0;
        auto model = read_model(dir,sequence); auto l = lower_model(model,sequence);
        CpuBindings inputs{{l.tokens,load_tensor(l.graph.values[l.tokens],dir/"tokens.bin")},
                           {l.positions,load_tensor(l.graph.values[l.positions],dir/"positions.bin")}};
        vegajet::planning::Plan plan; CpuState state;
        auto unchanged = apply_autocut(l.graph,l.weights,plan);
        auto baseline_bindings = l.weights; baseline_bindings.insert(inputs.begin(),inputs.end());
        auto baseline = interpret(l.graph,baseline_bindings,state).at(l.logits);
        CHECK(interpret(unchanged,inputs,state).at(l.logits).f32 == baseline.f32);
        plan.cut_experts = {{0,1},{1,0},{1,3}};
        auto program = apply_autocut(l.graph,l.weights,plan);
        auto expected = load_tensor(l.graph.values[l.logits],dir/"logits_cut.bin");
        auto actual = interpret(program,inputs,state).at(l.logits);
        double error = difference(actual,expected); CHECK(error < 1e-5);
        CHECK(difference(actual,baseline) > 1e-4);
        CHECK(program.original_ids.at(0) == std::vector<uint32_t>({0,2,3}));
        CHECK(program.original_ids.at(1) == std::vector<uint32_t>({1,2}));
        auto repeated = apply_autocut(l.graph,l.weights,plan);
        CHECK(interpret(repeated,inputs,state).at(l.logits).f32 == actual.f32);
        auto single = lower_model(model,1);
        auto one = apply_autocut(single.graph,single.weights,plan);
        CpuBindings one_inputs{{single.tokens,CpuTensor::integers({1},{inputs.at(l.tokens).u32[0]})},
                               {single.positions,CpuTensor::integers({1},{inputs.at(l.positions).u32[0]})}};
        auto first = interpret(one,one_inputs,state).at(single.logits);
        for (size_t i = 0; i < first.f32.size(); ++i) CHECK(std::abs(first.f32[i]-expected.f32[i]) < 1e-5f);
        if (model.config.model_type == "qwen3_moe") {
            model.config.norm_topk_prob = true;
            auto norm = lower_model(model,sequence); auto normalized = apply_autocut(norm.graph,norm.weights,plan);
            auto golden = load_tensor(norm.graph.values[norm.logits],dir/"logits_cut_renorm.bin");
            CHECK(difference(interpret(normalized,inputs,state).at(norm.logits),golden) < 1e-5);
            CHECK(difference(golden,expected) > 1e-4);
        }
        auto invalid = plan; invalid.cut_experts.push_back({1,1});
        rejects([&]{ apply_autocut(l.graph,l.weights,invalid); },"fewer than top-k");
        invalid = plan; invalid.cut_experts.push_back({0,1});
        rejects([&]{ apply_autocut(l.graph,l.weights,invalid); },"duplicate");
        invalid = plan; invalid.host_experts = {{0,1}};
        rejects([&]{ apply_autocut(l.graph,l.weights,invalid); },"both cut and cold");
        invalid = plan; invalid.host_experts = {{8,0}};
        rejects([&]{ apply_autocut(l.graph,l.weights,invalid); },"unknown layer/expert");
        rejects([&]{ apply_autocut(l.graph,l.weights,plan,true); },"capacity mode forbids cuts");
        invalid = {}; invalid.prediction = vegajet::planning::Prediction{}; invalid.prediction->prune = .1;
        rejects([&]{ apply_autocut(l.graph,l.weights,invalid); },"lacks expert IDs");
        invalid = {}; invalid.error = {ErrorCode::NoPlan,"refused"};
        rejects([&]{ apply_autocut(l.graph,l.weights,invalid); },"refused planner");
        double cold_error = 0;
        if (model.config.model_type == "gpt_oss") {
            plan.host_experts = {{0,0}};
            rejects([&]{ apply_autocut(l.graph,l.weights,plan); },"unbiased SwiGLU only");
        } else {
            // All-cold and mixed hot/cold, both unpruned and pruned. Original
            // semantic IDs must reach the backend even after graph compaction.
            for (bool masked : {false,true}) for (bool all : {false,true}) {
                auto cold_plan = masked ? plan : vegajet::planning::Plan{};
                for (uint32_t layer = 0; layer < 2; ++layer) for (uint32_t e = 0; e < 4; ++e) {
                    bool removed = masked && ((layer == 0 && e == 1) || (layer == 1 && (e == 0 || e == 3)));
                    if (!removed && (all || e == 2)) cold_plan.host_experts.push_back({layer,e});
                }
                auto cold = apply_autocut(l.graph,l.weights,cold_plan,!masked);
                Fake backend;
                auto result = interpret(cold,inputs,state,&backend).at(l.logits);
                cold_error = std::max(cold_error,difference(result,masked ? actual : baseline));
                CHECK(cold_error < 1e-5);
                CHECK(backend.calls > 0 && backend.phase == 0 && backend.calls == backend.releases);
                if (all) CHECK(backend.calls == sequence*2*2);
                for (auto id : backend.seen) CHECK(std::any_of(cold_plan.host_experts.begin(),cold_plan.host_experts.end(),[&](auto e){return e.layer == id.first && e.expert == id.second;}));
                Fake again; CHECK(interpret(cold,inputs,state,&again).at(l.logits).f32 == result.f32);
                CHECK(again.seen == backend.seen);
                vegajet::promo::Options opt;
                opt.slots_per_layer=4; opt.budget_bytes=1<<20; opt.bytes_per_step=1<<20;
                opt.window=2; opt.min_residency=2; opt.min_score=0;
                AutoCutRuntime promoter(cold,opt,"auto");
                size_t cold_calls=0;
                for (int step=0; step<12; ++step) {
                    Fake dynamic;
                    CHECK(interpret(cold,inputs,state,&dynamic,&promoter).at(l.logits).f32 == result.f32);
                    CHECK(promoter.promoter()->stage().check_invariants());
                    cold_calls=dynamic.calls;
                }
                CHECK(promoter.promoter()->stats().promotions>0);
                CHECK(cold_calls<backend.calls); // Actual cache payloads bypass the cold backend.
                AutoCutRuntime off(cold,opt,"off"); Fake disabled;
                CHECK(!off.active());
                CHECK(interpret(cold,inputs,state,&disabled,&off).at(l.logits).f32==result.f32);
                CHECK(disabled.calls==backend.calls);
                std::cout << "PASS promoter payload equality vs no promoter; cold calls " << backend.calls
                          << " -> " << cold_calls << "; M=" << sequence << "\n";
                rejects([&]{ interpret(cold,inputs,state); },"requires OffloadBackend");
                // An externally observed gate intermediate cannot be bypassed.
                auto observed = l.graph;
                for (const auto& n : observed.nodes) if (n.kind == OpKind::ExpertLinear) {
                    observed.outputs.push_back(n.outputs[0]); break;
                }
                rejects([&]{ apply_autocut(observed,l.weights,cold_plan,!masked); },"cold intermediate is a graph output");
                for (auto fail : {Fake::Fail::Acquire,Fake::Fail::Fill,Fake::Fail::Compute,Fake::Fail::Wait}) {
                    Fake bad; bad.fail = fail;
                    rejects([&]{ interpret(cold,inputs,state,&bad); },"offload");
                    CHECK(bad.phase == 0 && state.empty());
                }
            }
        }
        // Equal logits must retain ascending ORIGINAL identity after cutting.
        auto tied = l.weights;
        for (const auto& w : l.graph.weights) if (w.tensor_name.find("ffn_gate_inp") != std::string::npos)
            std::fill(tied.at(w.value).f32.begin(),tied.at(w.value).f32.end(),0);
        plan.host_experts.clear(); auto tie = apply_autocut(l.graph,tied,plan);
        auto tensors = interpret(tie,inputs,state);
        for (const auto& n : tie.graph.nodes) if (n.kind == OpKind::MoERouter) {
            const auto& ids = tensors.at(n.outputs[0]).u32;
            for (size_t t = 0; t < sequence; ++t) { CHECK(ids[t*2] == 0 && ids[t*2+1] == 1); }
        }
        std::cout << "PASS " << model.config.model_type << " cut NumPy M=7/M=1 max_abs=" << error
                  << " < 1e-5; cold_max_abs=" << cold_error
                  << " (gpt-oss cold unsupported); determinism/refusals checked\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
