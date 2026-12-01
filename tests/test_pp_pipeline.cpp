// SPDX-License-Identifier: AGPL-3.0-only
// VJ-311 stage scheduler: bandwidth-proportional layer split, and a full pipeline (prefill micro-batches
// + the 1-token decode ring) driven over both links on localhost -- in-memory loopback and TCP.
#include "core/pp/pipeline.hpp"

#include "tests/test_common.hpp"

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <vector>

namespace pp = vegajet::pp;
namespace st = vegajet::status;

namespace {

pp::StagePlan plan_of(uint32_t layers, std::vector<double> throughput) {
    pp::StagePlan p = pp::plan_stages(layers, throughput);
    VJ_CHECK(p.ok);
    return p;
}

// Every stage marks its input so the last stage's output names the whole path; the composition is
// the reference a single process would produce.
std::vector<float> apply_stage(uint32_t stage, const std::vector<float>& in) {
    std::vector<float> out = in;
    for (auto& v : out) {
        if (stage == 0) v = v * 2.0f + 1.0f;
        else if (stage == 1) v = v - 3.0f;
        else v = v * 0.5f;
    }
    return out;
}

pp::StageCompute stage_fn(uint32_t stage) {
    return [stage](uint32_t, const float* in, size_t n, float* out) {
        for (size_t i = 0; i < n; ++i) out[i] = apply_stage(stage, {in[i]})[0];
    };
}

vegajet::transport::pp::LinkModel emulated_10gbe() {
    vegajet::transport::pp::LinkModel m;
    m.latency_us = 50.0; // 10GbE switch hop, CPU side
    m.bandwidth_gbit_s = 10.0;
    m.burst_bytes = 65536;
    return m;
}

pp::PipelineConfig config_for(uint32_t layers, std::vector<double> throughput, bool tcp, uint32_t ring) {
    pp::PipelineConfig cfg;
    cfg.plan = plan_of(layers, throughput);
    cfg.ring_depth = ring;
    cfg.link = emulated_10gbe();
    cfg.tcp = tcp;
    cfg.stall_timeout_ms = 20000.0;
    return cfg;
}

void run_reference_pipeline(bool tcp, uint32_t stages) {
    std::vector<double> throughput(stages, 1.0);
    auto cfg = config_for(static_cast<uint32_t>(stages) * 4, throughput, tcp, 4);
    std::vector<pp::StageCompute> fns;
    for (uint32_t s = 0; s < stages; ++s) fns.push_back(stage_fn(s));

    pp::Pipeline pipe(cfg, fns);
    VJ_CHECK(!pipe.start());
    VJ_CHECK(pipe.stage_count() == stages);

    // Distinct micro-batch shapes (prefill) plus a few single-token decode steps, in one run.
    std::vector<std::vector<float>> batches;
    std::vector<std::vector<float>> expect;
    for (int i = 0; i < 6; ++i) {
        const size_t width = (i % 3 == 0) ? 8u : (i % 3 == 1 ? 3u : 1u);
        std::vector<float> b(width);
        for (size_t k = 0; k < width; ++k) b[k] = static_cast<float>(i * 10 + static_cast<int>(k)) * 0.25f;
        batches.push_back(b);
        auto want = b;
        for (uint32_t s = 0; s < stages; ++s) want = apply_stage(s, want);
        expect.push_back(std::move(want));
    }

    std::vector<std::vector<float>> got;
    const auto err = pipe.run(batches, got);
    VJ_CHECK(!err);
    VJ_CHECK(got.size() == batches.size());
    for (size_t i = 0; i < got.size(); ++i) {
        VJ_CHECK(got[i].size() == expect[i].size());
        for (size_t k = 0; k < got[i].size(); ++k) VJ_CHECK(std::fabs(got[i][k] - expect[i][k]) < 1e-5f);
    }

    const auto s1 = pipe.stats();
    VJ_CHECK(s1.micro_batches == batches.size());
    // Every stage boundary carries one frame per micro-batch plus the end-of-stream control frame.
    VJ_CHECK(s1.frames == (stages - 1) * (batches.size() + 1));
    VJ_CHECK(s1.stage_us.size() == stages);
    VJ_CHECK(s1.wall_us > 0.0);
    VJ_CHECK(s1.hop_us_max > 0.0);

    // run() is once per start(): a second call is refused, not silently replayed.
    std::vector<std::vector<float>> again;
    VJ_CHECK(pipe.run(batches, again).code == st::ErrorCode::InvalidInput);

    pipe.stop();
    // A stopped pipeline may be started again and produces the same bytes.
    VJ_CHECK(!pipe.start());
    std::vector<std::vector<float>> got2;
    VJ_CHECK(!pipe.run(batches, got2));
    VJ_CHECK(got2.size() == got.size());
    for (size_t i = 0; i < got2.size(); ++i) {
        VJ_CHECK(got2[i].size() == got[i].size());
        for (size_t k = 0; k < got2[i].size(); ++k) VJ_CHECK(got2[i][k] == got[i][k]);
    }
    pipe.stop();
    std::fprintf(stderr, "[pipeline tcp=%d stages=%u] ok (%zu frames, wall %.1f us, hop max %.1f us)\n",
                 tcp ? 1 : 0, stages, static_cast<size_t>(s1.frames), s1.wall_us, s1.hop_us_max);
}

void test_stage_plan() {
    pp::StagePlan two = plan_of(32, {1.0, 1.0});
    VJ_CHECK(two.stage_count() == 2);
    VJ_CHECK(two.layer_count() == 32);
    VJ_CHECK(two.layers[0].begin == 0 && two.layers[1].end == 32);
    VJ_CHECK(two.layers[0].size() == 16 && two.layers[1].size() == 16);
    VJ_CHECK(std::fabs(pp::stage_imbalance(two) - 1.0) < 1e-9);

    // 2:1 throughput -> 21/11 by largest remainder; range is contiguous and complete.
    pp::StagePlan skewed = plan_of(32, {2.0, 1.0});
    VJ_CHECK(skewed.layers[0].size() == 21 && skewed.layers[1].size() == 11);
    VJ_CHECK(skewed.layers[0].end == skewed.layers[1].begin);
    VJ_CHECK(pp::stage_imbalance(skewed) > 1.0 && pp::stage_imbalance(skewed) < 1.1);

    pp::StagePlan three = plan_of(6, {1.0, 1.0, 1.0});
    VJ_CHECK(three.stage_count() == 3 && three.layer_count() == 6);
    VJ_CHECK(three.layers[0].size() == 2 && three.layers[1].size() == 2 && three.layers[2].size() == 2);

    // Refusals: no layers, no stages, more stages than layers, bad weights.
    VJ_CHECK(pp::plan_stages(0, {1.0}).error.code == st::ErrorCode::InvalidInput);
    VJ_CHECK(pp::plan_stages(4, {}).error.code == st::ErrorCode::InvalidInput);
    VJ_CHECK(pp::plan_stages(2, {1.0, 1.0, 1.0}).error.code == st::ErrorCode::NoPlan);
    VJ_CHECK(pp::plan_stages(4, {1.0, 0.0}).error.code == st::ErrorCode::InvalidInput);
    VJ_CHECK(pp::plan_stages(4, {1.0, -2.0}).error.code == st::ErrorCode::InvalidInput);
    VJ_CHECK(pp::plan_stages(4, {1.0, std::nan("")}).error.code == st::ErrorCode::InvalidInput);
    VJ_CHECK(pp::stage_imbalance(pp::StagePlan{}) == 0.0);

    std::fprintf(stderr, "[stage plan] ok\n");
}

void test_start_refusals() {
    pp::PipelineConfig cfg;
    cfg.plan = plan_of(4, {1.0, 1.0});
    std::vector<pp::StageCompute> one{stage_fn(0)};
    pp::Pipeline missing(cfg, one);
    VJ_CHECK(missing.start().code == st::ErrorCode::InvalidInput); // one callback per stage

    cfg.plan = pp::StagePlan{};
    std::vector<pp::StageCompute> two{stage_fn(0), stage_fn(1)};
    pp::Pipeline bad_plan(cfg, two);
    VJ_CHECK(bad_plan.start().code == st::ErrorCode::InvalidInput);

    auto good = config_for(4, {1.0, 1.0}, false, 0);
    pp::Pipeline bad_ring(good, two);
    VJ_CHECK(bad_ring.start().code == st::ErrorCode::InvalidInput); // ring_depth 0

    auto ok = config_for(4, {1.0, 1.0}, false, 4);
    pp::Pipeline pipe(ok, two);
    VJ_CHECK(!pipe.start());
    std::vector<std::vector<float>> out;
    VJ_CHECK(pipe.run({}, out).code == st::ErrorCode::InvalidInput); // no micro-batches
    VJ_CHECK(pipe.run({{}, {1.0f}}, out).code == st::ErrorCode::InvalidInput); // empty batch
    pipe.stop();
    std::fprintf(stderr, "[pipeline refusals] ok\n");
}

void test_stage_failure_propagates() {
    auto cfg = config_for(8, {1.0, 1.0}, false, 4);
    std::vector<pp::StageCompute> fns;
    fns.push_back(stage_fn(0));
    fns.push_back([](uint32_t, const float*, size_t, float*) { throw std::runtime_error("boom"); });
    pp::Pipeline pipe(cfg, fns);
    VJ_CHECK(!pipe.start());
    std::vector<std::vector<float>> out;
    const auto err = pipe.run({{1.0f, 2.0f}, {3.0f, 4.0f}}, out);
    VJ_CHECK(err.code == st::ErrorCode::ExecutionFailed);
    VJ_CHECK(err.message.find("boom") != std::string::npos);
    pipe.stop();
    std::fprintf(stderr, "[pipeline failure] ok\n");
}

} // namespace

int main() {
    test_stage_plan();
    test_start_refusals();
    run_reference_pipeline(false, 2);
    run_reference_pipeline(false, 3);
    run_reference_pipeline(true, 2);
    run_reference_pipeline(true, 3);
    test_stage_failure_propagates();
    std::fprintf(stderr, "test_pp_pipeline: all checks passed\n");
    return 0;
}
