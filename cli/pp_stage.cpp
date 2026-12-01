// SPDX-License-Identifier: AGPL-3.0-only
// vj_pp_stage: drive the VJ-311 C311-5/C311-6 IR pipeline on the CPU. Builds a deterministic
// synthetic Dense or MoE model, lowers it to the schema-2 graph, cuts it at layer boundaries and
// runs every stage in its own thread on ir/cpu.cpp, the stages talking over pp::Link (in-memory
// loopback or 127.0.0.1 TCP). Prints the bit-exact verdict against a single-graph run, the
// [pp] hop_us p50/p99 line, and throughput for the slot counts it was asked for.
//
// The frozen engine is never touched: a stage is the IR graph, not a GPU kernel launch. The GPU
// acceptance (two boxes / 10GbE, real kernels) stays in ops/rig_jobs/MANUAL_RUN.sh.
#include "core/pp/ir_stage.hpp"
#include "core/pp/synth_model.hpp"

#include "ir/lower/model.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace {

namespace pp = vegajet::pp;
namespace st = vegajet::status;
using universal::CpuBindings;
using universal::CpuTensor;

void usage() {
    std::fprintf(stderr, "usage: vj_pp_stage [--fixture dense|moe] [--layers N] [--stages N] [--sequence N]\n"
                         "                   [--requests N] [--transport loopback|tcp] [--slots N|--sweep] [--seed N]\n"
                         "\n"
                         "  --fixture   synthetic model family (default dense)\n"
                         "  --layers    transformer layers in the synthetic model (default 2)\n"
                         "  --stages    pipeline stages, contiguous layer blocks (default 2)\n"
                         "  --sequence  tokens per request (default 4)\n"
                         "  --requests  micro-batches in one run (default 4)\n"
                         "  --transport link under test: loopback (default) or tcp\n"
                         "  --slots     micro-batches in flight, 1..64 (default 2)\n"
                         "  --sweep     run slots 1, 2 and 4 and print throughput for each\n"
                         "  --seed      synthetic weight seed (default 1234)\n"
                         "\n"
                         "exit 0 bit-exact and every hop sampled, 1 pipeline/refusal failure, 2 usage\n");
}

std::vector<uint32_t> even_split(uint32_t layers, uint32_t stages) {
    std::vector<uint32_t> counts(stages, layers / stages);
    for (uint32_t i = 0; i < layers % stages; ++i)
        ++counts[i];
    return counts;
}

CpuBindings make_request(const universal::lower::Lowered& lowered, uint32_t sequence, uint32_t index, uint32_t vocab) {
    std::vector<uint32_t> tokens(sequence), positions(sequence);
    for (uint32_t t = 0; t < sequence; ++t) {
        tokens[t] = (index * 31 + t * 7 + 3) % vocab;
        positions[t] = t;
    }
    CpuBindings batch;
    batch.emplace(lowered.tokens, CpuTensor::integers({sequence}, std::move(tokens)));
    batch.emplace(lowered.positions, CpuTensor::integers({sequence}, std::move(positions)));
    return batch;
}

bool same_bits(const CpuTensor& a, const CpuTensor& b) {
    if (a.dtype != b.dtype || a.shape != b.shape) return false;
    if (a.dtype == universal::DType::F32)
        return a.f32.size() == b.f32.size() && std::memcmp(a.f32.data(), b.f32.data(), a.f32.size() * 4) == 0;
    return a.u32.size() == b.u32.size() && std::memcmp(a.u32.data(), b.u32.data(), a.u32.size() * 4) == 0;
}

struct RunResult {
    bool ok = false;
    bool exact = false;
    double req_per_s = 0.0;
    double wall_ms = 0.0;
    pp::PipelineStats stats;
};

RunResult run_once(const universal::lower::Lowered& lowered, const pp::IrStageConfig& base,
                   const std::vector<CpuBindings>& batches, const std::vector<CpuBindings>& expected, uint32_t slots) {
    RunResult r;
    pp::IrStageConfig cfg = base;
    cfg.slots = slots;
    pp::IrStagePipeline pipe(lowered.graph, cfg);
    if (st::Error err = pipe.start()) {
        std::fprintf(stderr, "vj_pp_stage: start failed: %s\n", err.message.c_str());
        return r;
    }
    std::vector<CpuBindings> got;
    const auto t0 = std::chrono::steady_clock::now();
    const st::Error err = pipe.run(batches, got);
    r.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (err) {
        std::fprintf(stderr, "vj_pp_stage: run failed: %s\n", err.message.c_str());
        pipe.stop();
        return r;
    }
    r.ok = true;
    r.exact = got.size() == batches.size();
    for (size_t i = 0; r.exact && i < got.size(); ++i) {
        const auto& want_batch = expected[i];
        const auto& got_batch = got[i];
        const auto want = want_batch.find(lowered.logits);
        const auto have = got_batch.find(lowered.logits);
        r.exact = want != want_batch.end() && have != got_batch.end() && same_bits(want->second, have->second);
    }
    r.req_per_s = r.wall_ms > 0.0 ? static_cast<double>(batches.size()) / (r.wall_ms / 1000.0) : 0.0;
    r.stats = pipe.stats();
    pipe.stop();
    return r;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string fixture = "dense", transport = "loopback";
        uint32_t layers = 2, stages = 2, sequence = 4, requests = 4, slots = 2, seed = 1234;
        bool sweep = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto value = [&](const char* what) -> std::string {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "vj_pp_stage: %s needs a value\n", what);
                    std::exit(2);
                }
                return argv[++i];
            };
            if (arg == "-h" || arg == "--help") {
                usage();
                return 0;
            } else if (arg == "--fixture") {
                fixture = value("--fixture");
            } else if (arg == "--transport") {
                transport = value("--transport");
            } else if (arg == "--layers") {
                layers = static_cast<uint32_t>(std::strtoul(value("--layers").c_str(), nullptr, 10));
            } else if (arg == "--stages") {
                stages = static_cast<uint32_t>(std::strtoul(value("--stages").c_str(), nullptr, 10));
            } else if (arg == "--sequence") {
                sequence = static_cast<uint32_t>(std::strtoul(value("--sequence").c_str(), nullptr, 10));
            } else if (arg == "--requests") {
                requests = static_cast<uint32_t>(std::strtoul(value("--requests").c_str(), nullptr, 10));
            } else if (arg == "--slots") {
                slots = static_cast<uint32_t>(std::strtoul(value("--slots").c_str(), nullptr, 10));
            } else if (arg == "--seed") {
                seed = static_cast<uint32_t>(std::strtoul(value("--seed").c_str(), nullptr, 10));
            } else if (arg == "--sweep") {
                sweep = true;
            } else {
                std::fprintf(stderr, "vj_pp_stage: unknown option %s\n", arg.c_str());
                usage();
                return 2;
            }
        }
        if ((fixture != "dense" && fixture != "moe") || (transport != "loopback" && transport != "tcp")) {
            usage();
            return 2;
        }
        if (layers == 0 || sequence == 0 || requests == 0 || slots == 0 || slots > 64 || stages < 2 ||
            stages > layers) {
            std::fprintf(stderr, "vj_pp_stage: layers, sequence, requests and slots must be positive; a pipeline "
                                 "needs 2 <= stages <= layers; slots <= 64\n");
            return 2;
        }

        pp::SynthModelConfig mc;
        mc.moe = fixture == "moe";
        mc.layers = layers;
        mc.seed = seed;
        mc.intermediate = mc.moe ? 48 : 64;
        mc.vocab = 96;
        const auto model = pp::synthetic_model(mc);
        const auto lowered = universal::lower::lower_model(model, sequence);

        pp::IrStageConfig base;
        base.stage_layers = even_split(layers, stages);
        base.weights = lowered.weights;
        base.link.latency_us = 50.0; // one-way 10GbE switch hop, CPU side
        base.link.bandwidth_gbit_s = 10.0;
        base.tcp = transport == "tcp";
        base.stall_timeout_ms = 60000.0;

        std::printf("vj_pp_stage: %s %s, %u layers in %u stages, %u requests x %u tokens, %s\n", fixture.c_str(),
                    model.config.model_type.c_str(), layers, stages, requests, sequence, transport.c_str());
        std::string split = "[";
        for (size_t i = 0; i < base.stage_layers.size(); ++i) {
            if (i) split += ",";
            split += std::to_string(base.stage_layers[i]);
        }
        split += "]";
        std::printf("stage layers: %s, one Hidden frame per hop per micro-batch\n", split.c_str());

        std::vector<CpuBindings> batches, expected;
        for (uint32_t i = 0; i < requests; ++i) {
            batches.push_back(make_request(lowered, sequence, i, model.config.vocab_size));
        }
        {
            pp::IrStagePipeline reference(lowered.graph, base);
            for (const auto& batch : batches)
                expected.push_back(reference.reference(batch));
        }

        std::vector<uint32_t> slot_list = sweep ? std::vector<uint32_t>{1, 2, 4} : std::vector<uint32_t>{slots};
        bool all_exact = true;
        double best = 0.0;
        for (uint32_t s : slot_list) {
            const RunResult r = run_once(lowered, base, batches, expected, s);
            if (!r.ok) return 1;
            all_exact = all_exact && r.exact;
            best = std::max(best, r.req_per_s);
            std::printf("[pp] slots=%u requests=%zu wall=%.1f ms throughput=%.1f req/s %s\n", s, batches.size(),
                        r.wall_ms, r.req_per_s, r.exact ? "bit-exact" : "MISMATCH");
            std::printf("[pp] hop_us p50=%.1f p99=%.1f max=%.1f frames=%llu micro_batches=%llu\n", r.stats.hop_us_p50,
                        r.stats.hop_us_p99, r.stats.hop_us_max, static_cast<unsigned long long>(r.stats.frames),
                        static_cast<unsigned long long>(r.stats.micro_batches));
            std::printf("[pp] stage_us");
            for (size_t i = 0; i < r.stats.stage_us.size(); ++i)
                std::printf(" %zu=%.1f", i, r.stats.stage_us[i]);
            std::printf("\n");
        }
        if (sweep) std::printf("[pp] throughput best=%.1f req/s over slots 1,2,4\n", best);
        std::printf("verdict: %s (%zu/%zu requests, %u stage boundaries)\n", all_exact ? "bit-exact" : "MISMATCH",
                    batches.size(), expected.size(), stages ? stages - 1 : 0);
        std::fflush(stdout);
        return all_exact ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vj_pp_stage: %s\n", e.what());
        return 1;
    }
}
