// SPDX-License-Identifier: AGPL-3.0-only
// VJ-311 C311-5/C311-6: a schema-2 IR graph cut at a layer boundary runs as two (or three) stages on
// the CPU interpreter, threads connected by pp::Link over loopback and 127.0.0.1 TCP, hidden states
// shipped as Hidden frames. The last stage's logits must equal a single-graph CPU run bit for bit,
// micro-batched requests must come back in request order, and every hop must be sampled.
#include "core/pp/ir_stage.hpp"
#include "core/pp/synth_model.hpp"

#include "ir/lower/model.hpp"
#include "tests/test_common.hpp"

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace pp = vegajet::pp;
namespace st = vegajet::status;
using universal::CpuBindings;
using universal::CpuTensor;
using universal::Graph;
using universal::GraphBuilder;
using universal::OpKind;
using universal::Storage;
using universal::ValueId;

namespace {

vegajet::transport::pp::LinkModel emulated_10gbe() {
    vegajet::transport::pp::LinkModel m;
    m.latency_us = 50.0;
    m.bandwidth_gbit_s = 10.0;
    m.burst_bytes = 65536;
    return m;
}

// One request: a fixed token sequence and its absolute RoPE positions.
CpuBindings request(const universal::lower::Lowered& l, std::vector<uint32_t> tokens) {
    CpuBindings b;
    const universal::Dims shape{static_cast<uint64_t>(tokens.size())};
    std::vector<uint32_t> positions(tokens.size());
    for (size_t i = 0; i < positions.size(); ++i)
        positions[i] = static_cast<uint32_t>(i);
    b.emplace(l.tokens, CpuTensor::integers(shape, std::move(tokens)));
    b.emplace(l.positions, CpuTensor::integers(shape, std::move(positions)));
    return b;
}

// Bit-exact comparison: the pipeline must reproduce the reference bytes, not merely approximate them.
bool same_bits(const CpuTensor& a, const CpuTensor& b) {
    if (a.dtype != b.dtype || a.shape != b.shape) return false;
    if (a.dtype == universal::DType::F32)
        return a.f32.size() == b.f32.size() && std::memcmp(a.f32.data(), b.f32.data(), a.f32.size() * 4) == 0;
    return a.u32.size() == b.u32.size() && std::memcmp(a.u32.data(), b.u32.data(), a.u32.size() * 4) == 0;
}

const CpuTensor& logits_of(const universal::lower::Lowered& l, const CpuBindings& out) {
    const auto it = out.find(l.logits);
    VJ_CHECK(it != out.end());
    return it->second;
}

pp::IrStageConfig stage_config(const universal::lower::Lowered& l, std::vector<uint32_t> layers, bool tcp,
                               uint32_t slots) {
    pp::IrStageConfig cfg;
    cfg.stage_layers = std::move(layers);
    cfg.weights = l.weights;
    cfg.link = emulated_10gbe();
    cfg.tcp = tcp;
    cfg.slots = slots;
    cfg.stall_timeout_ms = 20000.0;
    return cfg;
}

// ---- split: refusals -------------------------------------------------------

void expect_split_error(const Graph& g, const std::vector<uint32_t>& layers, st::ErrorCode code,
                        const std::string& part) {
    const pp::IrStagePlan plan = pp::split_ir_graph(g, layers);
    VJ_CHECK(!plan);
    VJ_CHECK(plan.error.code == code);
    VJ_CHECK(plan.error.message.find(part) != std::string::npos);
}

Graph two_layer_chain() {
    GraphBuilder b;
    auto x = b.value("x", universal::DType::F32, {2, 4}, Storage::Input);
    auto w0 = b.weight("w0", {4, 4});
    auto w1 = b.weight("w1", {4, 4});
    auto h0 = b.value("h0", universal::DType::F32, {2, 4});
    auto y = b.value("y", universal::DType::F32, {2, 4});
    b.node(OpKind::Linear, {x, w0}, {h0}, universal::NoAttrs{}, "l0", 0);
    b.node(OpKind::Linear, {h0, w1}, {y}, universal::NoAttrs{}, "l1", 1);
    return b.finish({y});
}

void test_split_refusals() {
    const Graph chain = two_layer_chain();

    expect_split_error(chain, {2, 2}, st::ErrorCode::NoPlan, "sum to 4");
    expect_split_error(chain, {1, 0}, st::ErrorCode::NoPlan, "at least one layer");
    expect_split_error(chain, {}, st::ErrorCode::InvalidInput, "no stages requested");

    // A value produced in stage 0 and consumed in stage 2 would need a two-hop message.
    {
        GraphBuilder b;
        auto x = b.value("x", universal::DType::F32, {2, 4}, Storage::Input);
        auto w0 = b.weight("w0", {4, 4});
        auto w1 = b.weight("w1", {4, 4});
        auto w2 = b.weight("w2", {4, 4});
        auto h0 = b.value("h0", universal::DType::F32, {2, 4});
        auto h1 = b.value("h1", universal::DType::F32, {2, 4});
        auto skip = b.value("skip", universal::DType::F32, {2, 4});
        auto y = b.value("y", universal::DType::F32, {2, 4});
        b.node(OpKind::Linear, {x, w0}, {h0}, universal::NoAttrs{}, "l0", 0);
        b.node(OpKind::Linear, {h0, w1}, {h1}, universal::NoAttrs{}, "l1", 1);
        b.node(universal::OpKind::ResidualAdd, {h1, h0}, {skip}, universal::NoAttrs{}, "skip", 2);
        b.node(OpKind::Linear, {skip, w2}, {y}, universal::NoAttrs{}, "l2", 2);
        expect_split_error(b.finish({y}), {1, 1, 1}, st::ErrorCode::NoPlan, "would skip stage 1");
    }

    // A layer-less node between two layers has no stage it provably belongs to.
    {
        GraphBuilder b;
        auto x = b.value("x", universal::DType::F32, {2, 4}, Storage::Input);
        auto w0 = b.weight("w0", {4, 4});
        auto h0 = b.value("h0", universal::DType::F32, {2, 4});
        auto mid = b.value("mid", universal::DType::F32, {2, 4});
        auto y = b.value("y", universal::DType::F32, {2, 4});
        b.node(OpKind::Linear, {x, w0}, {h0}, universal::NoAttrs{}, "l0", 0);
        b.node(universal::OpKind::ResidualAdd, {h0, x}, {mid}, universal::NoAttrs{}, "floating", -1);
        b.node(OpKind::Linear, {mid, w0}, {y}, universal::NoAttrs{}, "l1", 1);
        expect_split_error(b.finish({y}), {1, 1}, st::ErrorCode::NoPlan, "sits between layers");
    }

    // A state written in one stage and read in another would need its own wire message.
    {
        GraphBuilder b;
        auto x = b.value("x", universal::DType::F32, {2, 4}, Storage::Input);
        auto w0 = b.weight("w0", {4, 4});
        auto cache = b.state("cache", {2, 4});
        auto h = b.value("h", universal::DType::F32, {2, 4});
        auto eff = b.value("eff", universal::DType::Effect, {1});
        auto read = b.value("read", universal::DType::F32, {2, 4});
        auto y = b.value("y", universal::DType::F32, {2, 4});
        b.node(OpKind::Linear, {x, w0}, {h}, universal::NoAttrs{}, "l0", 0);
        b.node(universal::OpKind::StateWrite, {h, b.graph.states[cache].initial_effect}, {eff},
               universal::StateAttrs{cache}, "write", 0);
        b.node(universal::OpKind::StateRead, {eff}, {read}, universal::StateAttrs{cache}, "read", 1);
        b.node(OpKind::Linear, {read, w0}, {y}, universal::NoAttrs{}, "l1", 1);
        expect_split_error(b.finish({y}), {1, 1}, st::ErrorCode::NoPlan, "shared across a stage boundary");
    }
}

// ---- split: shape of the two stage graphs ----------------------------------

void test_split_shape() {
    const auto model = pp::synthetic_model({});
    const uint32_t sequence = 4;
    const auto lowered = universal::lower::lower_model(model, sequence);
    const pp::IrStagePlan plan = pp::split_ir_graph(lowered.graph, std::vector<uint32_t>{1, 1});
    VJ_CHECK(plan);
    VJ_CHECK(plan.stage_count() == 2);

    const auto& s0 = plan.stages[0];
    const auto& s1 = plan.stages[1];
    // Stage 0 owns the prologue (embedding) and layer 0; stage 1 owns layer 1 plus norm and head.
    VJ_CHECK(s0.layers == 1 && s1.layers == 1);
    VJ_CHECK(s0.input_values.empty());
    VJ_CHECK(s0.output_values.size() == 1 && s1.input_values.size() == 1);
    VJ_CHECK(s0.output_sources == s1.input_sources);
    VJ_CHECK(s1.graph.values.at(s1.input_values[0]).storage == Storage::Input);
    VJ_CHECK(plan.stages[1].graph.outputs.size() == 1);
    VJ_CHECK(plan.stages[1].output_sources.size() == 1 && plan.stages[1].output_sources[0] == lowered.logits);
    // Positions are read by layer 1 too, so stage 1 binds them from the request header.
    bool positions_bound = false;
    for (const auto& [stage_id, whole_id] : s1.graph_inputs) {
        (void)stage_id;
        if (whole_id == lowered.positions) positions_bound = true;
    }
    VJ_CHECK(positions_bound);
    // Every node of every stage belongs to that stage's layer block (or the prologue/epilogue).
    for (const auto& node : s0.graph.nodes)
        VJ_CHECK(node.layer <= 0);
    for (const auto& node : s1.graph.nodes)
        VJ_CHECK(node.layer == 1 || node.layer < 0);

    // A value consumed by two nodes of the next stage crosses once.
    GraphBuilder b;
    auto x = b.value("x", universal::DType::F32, {2, 4}, Storage::Input);
    auto w0 = b.weight("w0", {4, 4});
    auto w1 = b.weight("w1", {4, 4});
    auto w2 = b.weight("w2", {4, 4});
    auto h = b.value("h", universal::DType::F32, {2, 4});
    auto a = b.value("a", universal::DType::F32, {2, 4});
    auto c = b.value("c", universal::DType::F32, {2, 4});
    auto y = b.value("y", universal::DType::F32, {2, 4});
    b.node(OpKind::Linear, {x, w0}, {h}, universal::NoAttrs{}, "l0", 0);
    b.node(OpKind::Linear, {h, w1}, {a}, universal::NoAttrs{}, "l1.a", 1);
    b.node(OpKind::Linear, {h, w2}, {c}, universal::NoAttrs{}, "l1.b", 1);
    b.node(universal::OpKind::ResidualAdd, {a, c}, {y}, universal::NoAttrs{}, "l1.add", 1);
    const pp::IrStagePlan fanout = pp::split_ir_graph(b.finish({y}), std::vector<uint32_t>{1, 1});
    VJ_CHECK(fanout);
    VJ_CHECK(fanout.stages[0].output_values.size() == 1);
    VJ_CHECK(fanout.stages[1].input_values.size() == 1);
    VJ_CHECK(fanout.stages[1].graph.inputs.size() == 1);
}

// ---- end to end: bit-exact output and hop instrumentation ------------------

struct EndToEnd {
    bool tcp = false;
    bool moe = false;
    uint32_t layers = 2;
    uint32_t slots = 4;
    size_t requests = 3;
};

void run_end_to_end(const EndToEnd& c) {
    pp::SynthModelConfig mc;
    mc.moe = c.moe;
    mc.layers = c.layers;
    mc.intermediate = c.moe ? 48 : 64;
    mc.vocab = 96;
    mc.seed = c.moe ? 2024u : 1010u;
    const uint32_t sequence = 4;
    const auto model = pp::synthetic_model(mc);
    const auto lowered = universal::lower::lower_model(model, sequence);

    std::vector<uint32_t> counts(c.layers, 1);
    // A 3-layer graph splits 1|2 only if a stage may own several layers; keep it uniform here.
    pp::IrStagePipeline pipe(lowered.graph, stage_config(lowered, counts, c.tcp, c.slots));
    VJ_CHECK(!pipe.start());
    VJ_CHECK(pipe.stage_count() == c.layers);

    std::vector<CpuBindings> batches;
    std::vector<CpuBindings> expected;
    for (size_t i = 0; i < c.requests; ++i) {
        std::vector<uint32_t> tokens(sequence);
        for (uint32_t t = 0; t < sequence; ++t)
            tokens[t] = static_cast<uint32_t>((i * 31 + t * 7 + 3) % model.config.vocab_size);
        batches.push_back(request(lowered, tokens));
        expected.push_back(pipe.reference(batches.back()));
    }

    std::vector<CpuBindings> got;
    const auto err = pipe.run(batches, got);
    VJ_CHECK(!err);
    VJ_CHECK(got.size() == batches.size());
    for (size_t i = 0; i < got.size(); ++i)
        VJ_CHECK(same_bits(logits_of(lowered, got[i]), logits_of(lowered, expected[i])));

    const auto stats = pipe.stats();
    VJ_CHECK(stats.micro_batches == batches.size());
    VJ_CHECK(stats.frames == (c.layers - 1) * (batches.size() + 1));
    VJ_CHECK(stats.stage_us.size() == c.layers);
    VJ_CHECK(stats.hop_us_p50 > 0.0);
    VJ_CHECK(stats.hop_us_p99 >= stats.hop_us_p50);
    VJ_CHECK(stats.hop_us_max >= stats.hop_us_p99);
    const std::string line = pipe.hop_line();
    VJ_CHECK(line.rfind("[pp] hop_us p50=", 0) == 0);
    VJ_CHECK(line.find("p99=") != std::string::npos);

    // A second run() on the same start() is refused instead of replaying silently.
    std::vector<CpuBindings> again;
    VJ_CHECK(pipe.run(batches, again).code == st::ErrorCode::InvalidInput);
    pipe.stop();
    std::fprintf(stderr, "[pp stage tcp=%d moe=%d layers=%u slots=%u] bit-exact, %s\n", c.tcp ? 1 : 0, c.moe ? 1 : 0,
                 c.layers, c.slots, line.c_str());
}

// ---- micro-batching: order, and identical bytes at any slot count ----------

void test_micro_batching_order() {
    pp::SynthModelConfig mc;
    mc.layers = 2;
    mc.vocab = 80;
    mc.seed = 77;
    const auto model = pp::synthetic_model(mc);
    const auto lowered = universal::lower::lower_model(model, 3);

    std::vector<CpuBindings> batches;
    for (size_t i = 0; i < 6; ++i) {
        // Distinct first tokens: a reordered result is visible in the logits.
        batches.push_back(request(lowered, {static_cast<uint32_t>(i * 5 + 1), static_cast<uint32_t>(i * 3 + 2), 7}));
    }

    std::vector<CpuBindings> wide;
    {
        pp::IrStagePipeline two(lowered.graph, stage_config(lowered, {1, 1}, false, 2));
        VJ_CHECK(!two.start());
        VJ_CHECK(!two.run(batches, wide));
        two.stop();
    }
    std::vector<CpuBindings> narrow;
    {
        pp::IrStagePipeline one(lowered.graph, stage_config(lowered, {1, 1}, false, 1));
        VJ_CHECK(!one.start());
        VJ_CHECK(!one.run(batches, narrow));
        one.stop();
    }
    VJ_CHECK(wide.size() == batches.size() && narrow.size() == batches.size());
    pp::IrStagePipeline ref(lowered.graph, stage_config(lowered, {1, 1}, false, 1));
    for (size_t i = 0; i < batches.size(); ++i) {
        const auto want = ref.reference(batches[i]);
        VJ_CHECK(same_bits(logits_of(lowered, wide[i]), logits_of(lowered, want)));
        VJ_CHECK(same_bits(logits_of(lowered, narrow[i]), logits_of(lowered, want)));
        // Two slots must not merge or swap requests.
        VJ_CHECK(same_bits(logits_of(lowered, wide[i]), logits_of(lowered, narrow[i])));
    }
    std::fprintf(stderr, "[pp stage micro-batching] %zu requests, order kept at 2 slots\n", batches.size());
}

// ---- refusals on the runner -------------------------------------------------

void test_runner_refusals() {
    const auto model = pp::synthetic_model({});
    const auto lowered = universal::lower::lower_model(model, 4);

    pp::IrStagePipeline never(lowered.graph, stage_config(lowered, {1, 1}, false, 2));
    std::vector<CpuBindings> got;
    VJ_CHECK(never.run({}, got).code == st::ErrorCode::InvalidInput); // not started

    pp::IrStagePipeline bad_split(lowered.graph, stage_config(lowered, {1, 2}, false, 2));
    VJ_CHECK(bad_split.start().code == st::ErrorCode::NoPlan);
    VJ_CHECK(bad_split.run({}, got).code == st::ErrorCode::NoPlan);

    pp::IrStagePipeline pipe(lowered.graph, stage_config(lowered, {1, 1}, false, 2));
    VJ_CHECK(!pipe.start());
    // A request without its positions binding is refused before anything is shipped.
    CpuBindings missing = request(lowered, {1, 2, 3, 4});
    missing.erase(lowered.positions);
    VJ_CHECK(pipe.run({missing}, got).code == st::ErrorCode::InvalidInput);
    // A wrongly shaped input is refused by the tensor validator.
    CpuBindings short_tokens = request(lowered, {1, 2, 3, 4});
    short_tokens[lowered.tokens] = CpuTensor::integers({3}, {1, 2, 3});
    VJ_CHECK(pipe.run({short_tokens}, got).code == st::ErrorCode::InvalidInput);
    pipe.stop();
}

void test_stats_after_stop() {
    const auto model = pp::synthetic_model({});
    const auto lowered = universal::lower::lower_model(model, 2);
    pp::IrStagePipeline pipe(lowered.graph, stage_config(lowered, {1, 1}, false, 2));
    // stats() before start() is empty, not a crash.
    VJ_CHECK(pipe.stats().frames == 0 && pipe.stats().hop_us_p50 == 0.0);
}

} // namespace

int main() {
    try {
        auto step = [](const char* name) { std::fprintf(stderr, "test_pp_stage: %s\n", name); };
        step("split refusals");
        test_split_refusals();
        step("split shape");
        test_split_shape();
        for (bool tcp : {false, true}) {
            step(tcp ? "end to end (tcp)" : "end to end (loopback)");
            run_end_to_end(EndToEnd{tcp, false, 2, 4, 3});
            run_end_to_end(EndToEnd{tcp, true, 2, 4, 3});
            run_end_to_end(EndToEnd{tcp, false, 3, 2, 2}); // three stages, two slots
        }
        step("micro-batching order");
        test_micro_batching_order();
        step("runner refusals");
        test_runner_refusals();
        step("stats before start");
        test_stats_after_stop();
        std::fprintf(stderr, "test_pp_stage: all checks passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_pp_stage: %s\n", e.what());
        return 1;
    }
}
