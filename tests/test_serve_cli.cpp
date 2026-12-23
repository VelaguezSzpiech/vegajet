// SPDX-License-Identifier: AGPL-3.0-only
// cli/serve_cmd + core/engine_factory without starting a server: `vegajet serve` argument parsing (every option,
// ranges, conflicts), the engine registry (CPU-only message, unknown architecture, a registered provider, a failing
// provider), MockBatchEngine reproducing MockEngine's reply token for token through the real request scheduler
// (with and without preemption), and run_serve's early exits: usage error -> 2, unreadable model -> 1, a valid model
// file whose architecture has no engine on a CPU-only build -> 3 (never touching /dev/kfd), bad --tp -> 2.
#include "cli/serve_cmd.hpp"
#include "core/engine_factory.hpp"
#include "core/request_scheduler.hpp"
#include "core/vm_engine.hpp"
#include "tests/test_common.hpp"

#include <cstdio>
#include <fstream>

using namespace vegajet;

namespace {

int parse(std::vector<std::string> a, cli::ServeConfig& c) {
    std::string err;
    c = cli::ServeConfig{};
    return cli::parse_serve_args(a, c, &err);
}

std::string mini_gguf() {  // tokenizer-only GGUF with an architecture that has no engine
    vjtest::GgufWriter w;
    w.kv_str("general.architecture", "qwen35moe");
    std::vector<std::string> toks;
    for (int c = 33; c < 127; ++c) toks.push_back(std::string(1, static_cast<char>(c)));
    toks.push_back("<|im_end|>");
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_arr_str("tokenizer.ggml.tokens", toks);
    w.kv_arr_str("tokenizer.ggml.merges", {});
    w.kv_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(toks.size() - 1));
    return vjtest::write_temp(w.build(), "serve_cli");
}

}  // namespace

int main() {
    // ---- argument parsing
    cli::ServeConfig c;
    // A configured generation token cap is enforced by CLI parsing.
    VJ_CHECK(parse({"m-model", "--presence-penalty", "1.5", "--presence-window", "4096"}, c) == 0);
    VJ_CHECK(c.pack_sampling.penalty == 1.5f && c.pack_sampling.window == 4096);
    VJ_CHECK(parse({"m-model", "--host-logits"}, c) == 0 && c.pack_sampling.host_logits);
    VJ_CHECK(parse({"m-model", "--presence-penalty", "nan"}, c) != 0);
    VJ_CHECK(parse({"m-model", "--presence-window", "3.5"}, c) != 0);
    VJ_CHECK(parse({"--mock", "--max-body-mib", "8"}, c) == 0 && c.max_body_mib == 8);
    for (const char* bad : {"0", "257", "1.5", "-1"}) VJ_CHECK(parse({"--mock", "--max-body-mib", bad}, c) == 2);
    VJ_CHECK(parse({"--mock", "--max-tokens-cap", "7"}, c) == 0);
    VJ_CHECK(parse({"--mock", "--max-tokens-cap", "0"}, c) != 0);
    VJ_CHECK(parse({"--mock"}, c) == 0 && c.mock && c.slots == 1 && c.port == 8080 && c.host == "127.0.0.1");
    VJ_CHECK(parse({"m-model", "--port", "0", "--host", "0.0.0.0", "--slots", "4", "--max-queue", "8", "--tp", "2", "--ctx", "4096",
                    "--chat-format", "qwen3", "--enable-thinking", "--reasoning-format", "none", "--hsaco-dir", "h", "--model-id", "x"},
                   c) == 0);
    VJ_CHECK(c.model_path == "m-model" && c.port == 0 && c.host == "0.0.0.0" && c.slots == 4 && c.max_queue == 8 && c.tp == 2 &&
             c.ctx == 4096 && c.chat_format == "qwen3" && c.enable_thinking && !c.parse_reasoning && c.hsaco_dir == "h" && c.model_id == "x");
    VJ_CHECK(parse({"--model", "m-model"}, c) == 0 && c.model_path == "m-model");
    VJ_CHECK(parse({"--mock", "--gguf", "t-tokenizer"}, c) == 0 && c.tokenizer_gguf == "t-tokenizer");
    VJ_CHECK(parse({"m-model"}, c) == 0 && !c.raw && !c.spec_explicit);
    VJ_CHECK(parse({"m-model", "--raw"}, c) == 0 && c.raw && !c.spec_explicit);
    VJ_CHECK(parse({"m-model", "--spec", "off"}, c) == 0 && c.spec == "off" && c.spec_explicit);
    {
        const char* old = std::getenv("VJ_SPEC");
        const std::string prev = old ? old : "";
        setenv("VJ_SPEC", "off", 1);
        VJ_CHECK(parse({"m-model"}, c) == 0 && c.spec == "off" && c.spec_explicit);
        if (old) setenv("VJ_SPEC", prev.c_str(), 1);
        else unsetenv("VJ_SPEC");
    }
    VJ_CHECK(parse({"--help"}, c) == 0 && c.help);
    const std::vector<std::vector<std::string>> bad = {
        {},                              // neither a model nor --mock
        {"--mock", "m-model"},            // both
        {"a-model", "b-model"},
        {"--mock", "--port", "70000"}, {"--mock", "--port"}, {"--mock", "--port", "x"},
        {"--mock", "--slots", "0"}, {"--mock", "--slots", "65"}, {"--mock", "--tp", "2"},
        {"m", "--tp", "0"}, {"m", "--ctx", "10"}, {"m", "--chat-format", "llama"}, {"m", "--reasoning-format", "raw"},
        {"m", "--max-queue", "0"}, {"m", "--bogus"}, {"m", "--host"},
    };
    for (const auto& b : bad) VJ_CHECK(parse(b, c) == 2);
    // ---- engine registry
    {
        auto& reg = serve::EngineRegistry::instance();
        serve::EngineSpec spec;
        spec.architecture = "nosuch";
        serve::EngineHandle h;
        std::string err;
        VJ_CHECK(!reg.create(spec, h, &err) && !h.engine);
#ifdef VEGAJET_CPU_ONLY
        VJ_CHECK(err.find("VEGAJET_CPU_ONLY=ON") != std::string::npos && err.find("'nosuch'") != std::string::npos);  // CPU-only build
#else
        VJ_CHECK(err.find("no streaming engine is registered") != std::string::npos && err.find("'nosuch'") != std::string::npos);  // GPU build
#endif
        reg.add("fixture-arch", [](const serve::EngineSpec& s, serve::EngineHandle& out, std::string*) {
            auto m = std::make_unique<MockEngine>("fixture");
            out.batch = std::make_unique<serve::MockBatchEngine>(*m);
            out.engine = std::move(m);
            out.description = "fixture tp=" + std::to_string(s.tp);
            return true;
        });
        reg.add("broken-arch", [](const serve::EngineSpec&, serve::EngineHandle&, std::string* e) { *e = "weights missing"; return false; });
        VJ_CHECK(reg.has("fixture-arch") && reg.architectures().size() == 2);
        spec.architecture = "fixture-arch";
        spec.tp = 2;
        VJ_CHECK(reg.create(spec, h, &err) && h.engine && h.batch && h.description == "fixture tp=2");
        spec.features = {"VJ-200", "VJ-402"};
        spec.backend_name = "cpu";
        VJ_CHECK(reg.create(spec, h, &err) && h.engine);
        spec.features = {"VJ-301"};
        serve::EngineHandle h_blocked;
        VJ_CHECK(!reg.create(spec, h_blocked, &err) && err.find("blocked_hw") != std::string::npos && !h_blocked.engine);
        spec.features.clear();
        spec.backend_name.clear();
        spec.architecture = "broken-arch";
        serve::EngineHandle h2;
        VJ_CHECK(!reg.create(spec, h2, &err) && err.find("weights missing") != std::string::npos && !h2.engine);
    }
    // ---- MockBatchEngine == MockEngine, through the scheduler (roomy pool and a pool small enough to preempt)
    {
        MockEngine ref;
        std::vector<int32_t> want;
        GenerationParams gp;
        gp.max_tokens = 64;
        ref.generate({1, 2, 3}, gp, [&](const TokenEvent& ev) {
            if (ev.token_id >= 0 && !ev.is_eos) want.push_back(ev.token_id);
            return !ev.is_eos;
        });
        VJ_CHECK(want.size() == 8);
        for (uint32_t blocks : {256u, 6u}) {
            MockEngine m;
            serve::MockBatchEngine be(m);
            sched::RequestScheduler s(sched::SchedulerConfig{4, 64, 8, blocks, 4, false, 0});
            std::map<uint64_t, std::vector<int32_t>> got;
            std::map<uint64_t, sched::EndReason> end;
            for (int r = 0; r < 6; ++r) s.submit(std::vector<int32_t>(5 + r, 7), 64, be.eos());
            for (int step = 0; !s.idle() && step < 10000; ++step) {
                std::vector<sched::Delivery> d;
                sched::StepPlan p = s.schedule(nullptr, d);
                s.commit(p, be.step(p), d);
                for (const auto& x : d) {
                    got[x.req].insert(got[x.req].end(), x.tokens.begin(), x.tokens.end());
                    if (x.end != sched::EndReason::None) end[x.req] = x.end;
                }
            }
            VJ_CHECK(s.idle() && got.size() == 6);
            for (auto& kv : got) {
                VJ_CHECK(end[kv.first] == sched::EndReason::Eos && kv.second.back() == be.eos());
                kv.second.pop_back();
                VJ_CHECK(kv.second == want);
            }
            if (blocks == 6u) std::printf("  mock batch with a 24-token KV pool: %llu preemptions, replies identical\n",
                                          (unsigned long long)s.stats().preemptions);
        }
    }
    // An injected backend bypasses the pack adapter. Refuse before binding any replica state.
    {
        auto ex = universal::make_pack_executor("synthetic", {}, {}, {}, {}, 0);
        auto backend = std::make_shared<vmengine::MockBackend>(1, 1u << 20, [](const auto&) { return 0; });
        auto plan = std::make_shared<vmplan::TokenPlan>();
        plan->launches.emplace_back().kernel = vmplan::Kernel::Ds41KvRing;
        vmengine::Options opt;
        opt.plan_override = plan;
        opt.upload_weights = false;
        opt.max_batch_slots = 2;
        opt.tokenize = [](const auto&) { return std::vector<int32_t>{1}; };
        opt.detokenize = [](int32_t) { return std::string{}; };
        std::string why;
        VJ_CHECK(!vmengine::VmEngine::create(*ex, backend, opt, &why));
        VJ_CHECK(why.find("--slots 1") != std::string::npos && !backend->arena(0).used());
    }
    // ---- run_serve early exits (no server is started on these paths)
    {
        gpusel::Selection all;
        VJ_CHECK(cli::run_serve({"--port", "x", "--mock"}, all) == 2);
        VJ_CHECK(cli::run_serve({"--mock", "--dry-run"}, all) == 0);
        VJ_CHECK(cli::run_serve({"--mock", "--slots", "2", "--dry-run"}, all) == 0);
        // A pack must refuse unsupported width even before loading the manifest or opening a backend.
        char pack[] = "serve_slot_guard_XXXXXX";
        VJ_CHECK(::mkdtemp(pack));
        std::ofstream(std::string(pack) + "/pack.json") << "{}";
        std::ofstream(std::string(pack) + "/pack.idx");
        VJ_CHECK(cli::run_serve({pack, "--slots", "2", "--dry-run"}, all) == 2);
        std::filesystem::remove_all(pack);
        VJ_CHECK(cli::run_serve({"/nonexistent/model-file"}, all) == 1);
        const std::string m = mini_gguf();
        VJ_CHECK(cli::run_serve({m, "--dry-run"}, all) == 0);
        VJ_CHECK(cli::run_serve({m, "--port", "0"}, all) == 3);  // CPU-only build: no engine, exit before any device
        gpusel::Selection two;
        std::string err;
        VJ_CHECK(gpusel::parse("0,1", two, &err));
        setenv("VJ_SYSFS_ROOT", "/nonexistent-root", 1);  // no topology: selection size decides
        VJ_CHECK(cli::run_serve({m, "--tp", "1"}, two) == 2);
        unsetenv("VJ_SYSFS_ROOT");
        std::remove(m.c_str());
    }
    std::printf("test_serve_cli: argument parsing, engine registry, MockBatchEngine == MockEngine via the scheduler, "
                "run_serve exit codes OK\nPASS\n");
    return 0;
}
