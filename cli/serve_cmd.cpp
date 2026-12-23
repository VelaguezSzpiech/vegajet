// SPDX-License-Identifier: AGPL-3.0-only
#include "cli/serve_cmd.hpp"
#include "cli/ui_api.hpp"
#include "core/auto_defaults.hpp"
#include "core/cors.hpp"
#include "core/error_catalog.hpp"
#include "core/plan_report.hpp"
#include "core/vj_error.hpp"

#include "core/bpe_tokenizer.hpp"
#include "core/engine_factory.hpp"
#include "core/evict_controller.hpp"
#include "core/hot_promoter.hpp"
#include "core/log.hpp"
#include "core/metrics.hpp"
#include "core/quant_repacker.hpp"
#include "core/request_scheduler.hpp"
#include "core/server.hpp"
#include "core/server_engine_adapter.hpp"
#include "core/slim_spec_config.hpp"
#include "core/spec_suffix_wire.hpp"
#include "core/tool_call_parser.hpp"
#include "vegajet/runtime_adapter.hpp"

#include "core/ds41_bringup.hpp"
#include "core/ds41_chat.hpp"
#include "cli/ds41_pack.hpp"
#include "core/pack_tokenizer.hpp"
#include "core/vm_engine.hpp"

#include <algorithm>
#include <condition_variable>
#include "core/quiesce.hpp"
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace vegajet::cli {

namespace {

bool parse_uint(const std::string& s, uint64_t lo, uint64_t hi, uint64_t& out) {
    if (s.empty() || s.size() > 10 || s.find_first_not_of("0123456789") != std::string::npos) return false;
    const uint64_t v = std::strtoull(s.c_str(), nullptr, 10);
    if (v < lo || v > hi) return false;
    out = v;
    return true;
}

bool chat_format_from(const std::string& name, bpe::ChatFormat& f) {
    if (name == "chatml") f = bpe::ChatFormat::ChatML;
    else if (name == "qwen25") f = bpe::ChatFormat::Qwen25;
    else if (name == "qwen3") f = bpe::ChatFormat::Qwen3;
    else if (name == "ornith") f = bpe::ChatFormat::Ornith;
    else return false;
    return true;
}

std::string base_name(const std::string& p) {
    const size_t s = p.find_last_of('/');
    std::string b = s == std::string::npos ? p : p.substr(s + 1);
    const size_t d = b.rfind('.');
    return d == std::string::npos || d == 0 ? b : b.substr(0, d);
}

runtime::LoadPlanRequest build_serve_plan_request(const ServeConfig& c, uint32_t tp) {
    runtime::LoadPlanRequest req;
    req.model_path = c.mock ? std::string() : c.model_path;
    req.backend_name = c.mock ? "cpu" : "auto";
    req.tp = std::max<uint32_t>(1, tp);
    req.requested_features.push_back("VJ-200");
    if (!c.mock && !c.model_path.empty()) {
        req.requested_features.push_back("VJ-201");
        req.requested_features.push_back("VJ-400");
    }
    if (quant::sub4_dot8_bits() != 0) {
        req.requested_features.push_back("VJ-304");
    }
    try {
        if (promo::enabled()) req.requested_features.push_back("VJ-306");
    } catch (const std::invalid_argument&) {
        req.requested_features.push_back("VJ-306");
    }
    if (c.role != "both") {
        req.requested_features.push_back("VJ-402");
    }
    return req;
}

}  // namespace

void print_serve_usage(std::FILE* f) {
    std::fprintf(f,
                 "Usage: vegajet serve <model-file|DS4.1-pack-dir> [--gpu IDX[,IDX|A-B]...|all|list] [--tp N] [--dp N] [--ctx T]\n"
                 "                     [--slots N] [--hsaco-dir DIR] [--dry-run] [common options]\n"
                 "       vegajet serve --mock [--gguf TOKENIZER-FILE] [--slots N] [common options]\n"
                 "  common: [--config FILE] [--log-level LEVEL] [--api-key KEY] [--host 127.0.0.1] [--port 8080] [--model-id NAME] [--max-queue 16] [--max-body-mib 64] [--max-tokens-cap N] [--spec off|suffix|auto|slimspec]\n"
                 "          [--raw] [--role both|prefill|decode]\n"
                 "  DS4.1: --presence-penalty [-2,2] --presence-window N (20480); --host-logits enables per-request\n"
                 "         penalties without a nonzero default. VJ_LOOP_GUARD=1 stops on loops (redraw with nonzero penalty).\n"
                 "  LAN requires explicit --host 0.0.0.0; prefer VEGAJET_API_KEY over a command-line secret.\n"
                 "          [--chat-format auto|chatml|qwen25|qwen3|ornith] [--enable-thinking] [--reasoning-format auto|none]\n"
                 "          [--request-log FILE] [--metrics-hw] [--spec-slimspec FILE] [--cors-origin ORIGIN]...\n"
                 "  --gpu       GPUs this process may use (positions in `vegajet serve --gpu list`); overrides VJ_GPU_DEVICES\n"
                 "  --dp        data-parallel replicas, 1..8. serve: --tp defaults to GPUs/dp and --tp x --dp must equal the selected GPUs;\n"
                 "              universal mode (serve with the universal-engine option): --tp defaults to 1, is not checked against --gpu, and --slots is split across replicas\n"
                 "  --slots     concurrent sequences (continuous batching; needs an engine with a batch path, e.g. --mock)\n"
                 "              DS4.1 defaults to 1; VJ_DS41_MULTI_SLOT=1 permits 2..8 greedy slots, each limited to floor(ctx/slots)\n"
                 "  --model-dir DIR  where a downloaded model lands (advisor download row; --mock writes nothing)\n"
                 "  --request-log  append one JSON line per request (timings, token counts; never prompt text)\n"
                 "  --metrics-hw   add read-only GPU sysfs telemetry (temperatures, power, RAS ECC) to GET /metrics\n"
                 "  --spec      speculative draft source: off (default), suffix (always draft), auto (governor decides),\n"
                 "              slimspec (SlimSpec draft head on the CPU interpreter; needs --spec-slimspec);\n"
                 "              VJ_SPEC overrides it, vegajet.toml key `spec`; needs --slots > 1 on the batch path\n"
                 "  --spec-slimspec FILE  SlimSpec head sidecar; resolved flag > VJ_SLIMSPEC_WEIGHTS > the\n"
                 "              `spec_slimspec_weights` config key\n"
                 "  --cors-origin ORIGIN  allow one exact browser origin (https://host:port) to call this server; repeat\n"
                 "              for more, or use VEGAJET_CORS_ORIGINS / the `cors_origins` config key. Default: no\n"
                 "              CORS at all, the embedded UI is same-origin\n"
                 "  --dry-run      print the auto-chosen tp/ctx/batch/kv/spec with one reason line each, then exit 0\n"
                 "  --raw       DS4.1 packs: do not auto-enable the promoted lossless serve stack (verify/cascade/VRAM kernargs)\n"
                 "  --role      node role in a disaggregated prefill/decode pair: both (default), prefill (hand the KV\n"
                 "              off after the first token), decode (wait for a shipped prefix, never prefill);\n"
                 "              VJ_ROLE overrides it, vegajet.toml key `role`; needs --slots > 1 on the batch path\n"
                 "  Exit codes: 0 ok, 1 model/tokenizer/request-log unreadable, 2 usage error, 3 engine unavailable or bind failure.\n");
}

int parse_serve_args(const std::vector<std::string>& args, ServeConfig& c, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = m; return 2; };
    auto remaining = args;
    try {
        static_cast<Config&>(c) = load_config(remaining);
        c.spec_explicit = !c.explicit_spec.empty();
    } catch (const Error& e) {
        return fail(std::string(error_code_name(e.code())) + ": " + e.what());
    }
    for (size_t i = 0; i < remaining.size(); ++i) {
        const std::string& a = remaining[i];
        auto value = [&](std::string& v) -> bool {
            if (i + 1 >= remaining.size()) return false;
            v = remaining[++i];
            return true;
        };
        std::string v;
        uint64_t n = 0;
        if (a == "--help" || a == "-h") { c.help = true; return 0; }
        else if (a == "--mock") c.mock = true;
        else if (a == "--enable-thinking") c.enable_thinking = true;
        else if (a == "--model-id") { if (!value(c.model_id) || c.model_id.empty()) return fail("--model-id needs a name"); }
        else if (a == "--gguf") { if (!value(c.tokenizer_gguf)) return fail("--gguf needs a file"); }
        else if (a == "--model") { if (!value(c.model_path)) return fail("--model needs a file"); }
        else if (a == "--slots") { if (!value(v) || !parse_uint(v, 1, 64, n)) return fail("--slots takes 1..64"); c.slots = static_cast<uint32_t>(n); c.slots_given = true; }
        else if (a == "--max-queue") { if (!value(v) || !parse_uint(v, 1, 4096, n)) return fail("--max-queue takes 1..4096"); c.max_queue = static_cast<uint32_t>(n); }
        else if (a == "--tp") { if (!value(v) || !parse_uint(v, 1, 8, n)) return fail("--tp takes 1..8"); c.tp = static_cast<uint32_t>(n); }
        else if (a == "--dp") { if (!value(v) || !parse_uint(v, 1, 8, n)) return fail("--dp takes 1..8"); c.dp = static_cast<uint32_t>(n); }
        else if (a == "--max-body-mib") {
            if (!value(v) || !parse_uint(v, 1, 256, n)) return fail("--max-body-mib takes 1..256");
            c.max_body_mib = static_cast<uint32_t>(n);
        }
        else if (a == "--max-tokens-cap") {
            if (!value(v) || !parse_uint(v, 1, 1u << 20, n)) return fail("--max-tokens-cap takes 1..1048576");
            c.max_tokens_cap = static_cast<uint32_t>(n);
        }
        else if (a == "--ctx") { if (!value(v) || !parse_uint(v, 256, 1u << 20, n)) return fail("--ctx takes 256..1048576"); c.ctx = static_cast<uint32_t>(n); c.ctx_given = true; }
        else if (a == "--hsaco-dir") { if (!value(c.hsaco_dir)) return fail("--hsaco-dir needs a directory"); }
        else if (a == "--request-log") { if (!value(c.request_log) || c.request_log.empty()) return fail("--request-log needs a file"); }
        else if (a == "--spec-slimspec") { if (!value(c.spec_slimspec) || c.spec_slimspec.empty()) return fail("--spec-slimspec needs a head file"); }
        else if (a == "--cors-origin") {
            if (!value(v) || v.empty()) return fail("--cors-origin needs an origin such as https://ui.example:8443");
            c.cors_origin_flags.push_back(v);
        }
        else if (a == "--model-dir") { if (!value(c.model_dir) || c.model_dir.empty()) return fail("--model-dir needs a directory"); }
        else if (a == "--metrics-hw") c.metrics_hw = true;
        else if (a == "--dry-run") c.dry_run = true;
        else if (a == "--raw") c.raw = true;
        else if (a == "--host-logits") c.pack_sampling.host_logits = true;
        else if (a == "--presence-penalty" || a == "--presence-window") {
            if (!value(v) || !c.pack_sampling.parse(a, v)) return fail("invalid value for " + a);
        }
        else if (a == "--chat-format") {
            bpe::ChatFormat f;
            if (!value(v) || (v != "auto" && !chat_format_from(v, f))) return fail("--chat-format takes auto|chatml|qwen25|qwen3|ornith");
            c.chat_format = v;
        } else if (a == "--reasoning-format") {
            if (!value(v) || (v != "auto" && v != "none")) return fail("--reasoning-format takes auto|none");
            c.parse_reasoning = v == "auto";
        } else if (!a.empty() && a[0] == '-') {
            return fail("unknown option for serve: " + a);
        } else if (c.model_path.empty()) {
            c.model_path = a;
        } else {
            return fail("unexpected argument for serve: " + a);
        }
    }
    if (c.mock && !c.model_path.empty()) return fail("--mock and a model file are mutually exclusive");
    if (!c.mock && c.model_path.empty()) return fail("serve needs a model file (or --mock)");
    if (c.mock && c.tp > 1) return fail("--tp applies to a model file, not --mock");
    return 0;
}

int extract_gpu_option(std::vector<std::string>& args, std::string& spec, bool& given, std::string* err) {
    given = false;
    std::vector<std::string> rest;
    for (size_t i = 0; i < args.size(); ++i) {
        std::string v;
        if (args[i] == "--gpu") {
            if (i + 1 >= args.size()) { if (err) *err = "--gpu needs a value (index list, range, all or list)"; return 2; }
            v = args[++i];
        } else if (args[i].rfind("--gpu=", 0) == 0) {
            v = args[i].substr(6);
        } else {
            rest.push_back(args[i]);
            continue;
        }
        if (given) { if (err) *err = "--gpu given more than once"; return 2; }
        given = true;
        spec = v;
    }
    args.swap(rest);
    return 0;
}

int apply_gpu_option(const std::string* spec, gpusel::Selection& out, bool* listed, std::string* err) {
    if (listed) *listed = false;
    if (spec && *spec == "list") {
        gpusel::Selection cur;
        std::string why;
        if (!gpusel::resolve(nullptr, std::getenv(gpusel::kEnvVar), cur, &why)) { if (err) *err = why; return 2; }
        const std::string t = gpusel::format_list(gpusel::scan_topology(gpusel::sysfs_root()), cur);
        std::fwrite(t.data(), 1, t.size(), stdout);
        if (listed) *listed = true;
        out = cur;
        return 0;
    }
    if (!gpusel::resolve(spec, std::getenv(gpusel::kEnvVar), out, err)) return 2;
    if (out.source != "default") setenv(gpusel::kEnvVar, gpusel::canonical(out).c_str(), 1);  // seen by kfd::Runtime::init
    return 0;
}

int run_serve(const std::vector<std::string>& args, const gpusel::Selection& gpus) {
    vj_install_quiesce_signals();
    ServeConfig c;
    std::string err;
    if (parse_serve_args(args, c, &err) != 0) {
        std::fprintf(stderr, "[vegajet] %s\n", err.c_str());
        print_serve_usage(stderr);
        return 2;
    }
    if (c.help) { print_serve_usage(stdout); return 0; }

    // ---- CORS allow-list (VJ-215): flag > VEGAJET_CORS_ORIGINS > vegajet.toml `cors_origins`. Empty everywhere is
    // the default and means same-origin only: no Access-Control-Allow-Origin header is ever sent.
    cors::Layers cors_layers;
    for (const auto& origin : c.cors_origin_flags)
        cors_layers.flag += (cors_layers.flag.empty() ? "" : ",") + origin;
    if (const char* from_env = std::getenv("VEGAJET_CORS_ORIGINS")) cors_layers.env = from_env;
    cors_layers.file = c.cors_origins;
    std::vector<std::string> cors_origins;
    std::string cors_source;
    if (!cors::resolve(cors_layers, cors_origins, &cors_source, &err)) {
        std::fprintf(stderr, "[vegajet] %s\n", err.c_str());
        print_serve_usage(stderr);
        return 2;
    }

    const bool pack = !c.mock && bringup::is_pack_dir(c.model_path);
    if (!pack && (c.pack_sampling.penalty || c.pack_sampling.host_logits)) {
        std::fprintf(stderr, "presence sampling needs a DS4.1 pack\n");
        return 2;
    }
    const bool host_logits = pack && c.pack_sampling.needs_host_logits();
    const bool allow_presence = pack && c.pack_sampling.allow_presence();
    bpe::Tokenizer tok;
    // Pack objects must outlive the GenerateFn, and the executor must outlive the VM engine.
    std::unique_ptr<universal::Executor> pack_executor;
    std::unique_ptr<universal::Engine> pack_engine;
    if (pack) {
        if (const char* error = ds41_slot_error(c.slots)) {
            std::fprintf(stderr, "[vegajet] %s\n", error);
            return 2;
        }
        vjpack::manifest::Manifest manifest;
        if (!manifest.load(c.model_path, &err) || manifest.arch != "deepseek_v41") {
            std::fprintf(stderr, "[vegajet] pack manifest: %s\n", err.empty() ? "serve supports DeepSeek V4.1 packs only" : err.c_str());
            return 1;
        }
        if (c.dp != 1 || c.chat_format != "auto" || (!c.spec_explicit && c.spec != "off") || c.role != "both") {
            std::fprintf(stderr, "[vegajet] DS4.1 pack serve requires --dp 1, --chat-format auto, --spec off, --role both\n");
            return 2;
        }
        Ds41PackOptions request;
        request.tp = c.tp;
        request.ctx = c.ctx_given ? c.ctx : 0;
        request.slots = c.slots;
        request.raw_engine = c.raw;
        request.explicit_spec = c.explicit_spec;
        request.host_logits = host_logits;
        Ds41PackPolicy policy;
        if (!configure_ds41_pack(c.model_path, gpus, c.dry_run, request, policy)) return 2;
        c.tp = policy.tp;
        c.ctx = policy.ctx;
        c.slots = policy.slots;
        if (c.slots > 1 && c.pack_sampling.penalty != 0) {
            std::fprintf(stderr, "DS4.1 multi-slot does not support presence penalties\n");
            return 2;
        }
        bringup::Options bo;
        bo.tp = c.tp;
        bo.probe_payload = !c.dry_run;
        bringup::Result r;
        if (!bringup::open_and_plan(c.model_path, bo, &r, &err) || !r.ok()) {
            std::fprintf(stderr, "[vegajet] pack validation failed: %s\n", err.c_str());
            for (const auto& e : r.wc.errors) std::fprintf(stderr, "  %s\n", e.c_str());
            return 1;
        }
        std::string tok_dir;
        if (!load_ds41_tokenizer(r, tok, tok_dir, err)) {
            std::fprintf(stderr, "[vegajet] pack tokenizer: %s\n", err.c_str());
            return 1;
        }
        for (const auto& warning : r.wc.warnings) std::fprintf(stderr, "[vegajet] %s\n", warning.c_str());
        if (!c.dry_run && !r.engram_sources.empty() && r.engram_tables_path.empty()) return 1;
        if (c.model_id.empty()) c.model_id = std::filesystem::path(c.model_path).lexically_normal().filename().string();
        if (c.model_id.empty()) c.model_id = std::filesystem::path(c.model_path).parent_path().filename().string();
        if (c.dry_run) {
            serve::GenerateRequest probe;
            probe.messages.push_back({"user", "Hello"});
            const auto ids = ds41chat::tokenize(tok, probe, c.enable_thinking);
            const bool mega = std::any_of(r.plan.launches.begin(), r.plan.launches.end(),
                                         [](const auto& l) { return l.attrs.count("hc_mega") != 0; });
            std::printf("== serve dry-run %s\n  architecture: %s\n  tokenizer: %s/tokenizer.json (BOS=%d EOS=%d)\n"
                        "  chat: DeepSeek-V4.1 + DSML (%zu probe tokens)\n  Engram hash tables: %s\n"
                        "  plan: shard_attn=%d hc_mega=%d fast_prefill=%d\n  would serve TP=%u ctx=%u slots=%u\n",
                        c.model_path.c_str(), r.manifest.arch.c_str(), tok_dir.c_str(), tok.bos(), tok.eos(), ids.size(),
                        r.engram_sources.empty() ? "not needed" : r.engram_tables_path.empty() ? "MISSING (live startup blocked)"
                                                                                            : r.engram_tables_path.c_str(),
                        int(r.plan.shard_attn_tp3), int(mega), int(r.plan.fast_prefill), c.tp, c.ctx, c.slots);
            return 0;
        }
        std::vector<bringup::SourceTensor> overrides;
        if (!bringup::resolve_source_overrides(r, &overrides, &err) ||
            !(pack_executor = bringup::build_executor(r, overrides, &err))) {
            std::fprintf(stderr, "[vegajet] pack executor: %s\n", err.c_str());
            return 3;
        }
        vmengine::Options opt;
        opt.tp = c.tp;
        opt.dp = 1;
        opt.ctx = c.ctx;
        opt.max_batch_slots = c.slots;
        opt.eos = tok.eos();
        opt.stop = tok.eog();
        opt.plan_override = std::make_shared<const vmplan::TokenPlan>(std::move(r.plan));
        opt.ds41_engram_sources = std::move(r.engram_sources);
        opt.ds41_engram_tables = std::move(r.engram_tables_path);
        for (auto& ov : overrides) opt.source_overrides.emplace(ov.name, std::move(ov.bytes));
        // The VM serializes calls into this mutable per-server prompt cache, not whole turns.
        opt.tokenize = [cache = ds41chat::CachedTokenizer(tok), thinking = c.enable_thinking]
                       (const serve::GenerateRequest& req) mutable { return cache.tokenize(req, thinking); };
        opt.detokenize = [&tok](int32_t id) { return tok.token_bytes(id); };
        if (c.hsaco_dir.empty()) if (const char* hs = std::getenv("VEGAJET_HSACO_DIR")) c.hsaco_dir = hs;
        pack_engine = vmengine::make_factory(std::move(opt), {}, c.hsaco_dir)(*pack_executor, &err);
        if (!pack_engine) {
            std::fprintf(stderr, "[vegajet] pack VM attach failed: %s\n", err.c_str());
            return 3;
        }
    }

    if (c.dry_run) {
        std::string why;
        const hw::Profile profile = autodef::detected_profile(&why);
        planning::ModelBudget budget;
        bool have_model = false;
        if (!c.mock && !c.model_path.empty()) {
            GgufFile f;
            if (f.open(c.model_path)) {
                try {
                    budget = planreport::model_budget(f);
                    have_model = true;
                } catch (const Error& e) {
                    std::fprintf(stderr, "[vegajet] %s\n", err::line("VJ-E0026", e.what()).c_str());
                }
            }
        }
        autodef::Explicit ex;
        if (c.ctx_given) ex.ctx = c.ctx;
        if (c.slots_given) ex.batch = c.slots;
        if (c.tp > 0) ex.tp = c.tp;
        const autodef::Decision d =
            autodef::pick(autodef::Mode::Serve, profile, autodef::host_ram_gb(), have_model ? &budget : nullptr, ex);
        if (!c.ctx_given) c.ctx = d.ctx;
        if (!c.slots_given) c.slots = d.batch;
        const auto plan_req = build_serve_plan_request(c, c.tp);
        const auto runtime_plan = runtime::RuntimeAdapter::instance().resolve_plan(plan_req);
        if (!runtime_plan.ok) {
            for (const auto& e : runtime_plan.errors) {
                std::fprintf(stderr, "[vegajet] runtime plan error: %s\n", e.c_str());
            }
            return 1;
        }
        std::printf("== serve dry-run %s\n  hardware profile: %s\n"
                    "  auto defaults (profile + RAM + GGUF metadata + planner, serve mode):\n%s\n"
                    "  would serve TP=%s ctx=%u slots=%u\n"
                    "  runtime adapter plan (backend=%s, steps=%zu):\n",
                    c.mock ? "--mock" : c.model_path.c_str(), why.c_str(), autodef::format(d).c_str(),
                    c.tp ? std::to_string(c.tp).c_str() : "one per selected GPU", c.ctx, c.slots,
                    runtime_plan.backend.name.c_str(), runtime_plan.steps.size());
        for (const auto& step : runtime_plan.steps) {
            std::printf("    - %s [%s]: %s\n", step.feature_id.c_str(), runtime::stage_name(step.stage),
                        step.description.c_str());
        }
        return 0;
    }

    if (!c.mock && !pack) {
        const char* value=std::getenv("VEGAJET_GPU_BATCH");
        if (value) {
            char* end=nullptr;
            const long width=std::strtol(value,&end,10);
            if (!*value || *end || width<1 || width>8) {
                std::fprintf(stderr,"[vegajet] VEGAJET_GPU_BATCH must be 1..8\n"); return 2;
            }
            c.slots=static_cast<uint32_t>(width);
        }
    }
    // ---- tokenizer + chat template
    bpe::ChatFormat fmt = bpe::ChatFormat::ChatML;
    bool have_tok = false;
    std::string architecture;
    const std::string tok_path = c.mock ? c.tokenizer_gguf : c.model_path;
    if (!pack && !tok_path.empty()) {
        bpe::Vocab vocab;
        if (!bpe::read_gguf_vocab(tok_path, vocab, &err) || !tok.load(vocab, &err)) {
            std::fprintf(stderr, "[vegajet] cannot read the tokenizer of %s: %s\n", tok_path.c_str(), err.c_str());
            return 1;
        }
        architecture = vocab.architecture;
        fmt = bpe::detect_chat_format(vocab.chat_template, vocab.architecture);
        have_tok = true;
    }
    if (c.chat_format != "auto") chat_format_from(c.chat_format, fmt);
    bpe::ChatOptions chat_opt;
    chat_opt.enable_thinking = c.enable_thinking;

    // ---- engine
    std::unique_ptr<MockEngine> mock;
    serve::EngineHandle handle;
    std::vector<serve::EngineHandle> dp_handles;
    IEngine* engine = nullptr;
    sched::BatchEngine* batch = nullptr;
    int32_t eos = -1;
    if (pack) {
        handle.description = "DS4.1 pack VM";
    } else if (c.mock) {
        const auto plan_req = build_serve_plan_request(c, 1);
        const auto runtime_plan = runtime::RuntimeAdapter::instance().resolve_plan(plan_req);
        if (!runtime_plan.ok) {
            for (const auto& e : runtime_plan.errors) {
                std::fprintf(stderr, "[vegajet] runtime plan error: %s\n", e.c_str());
            }
            return 1;
        }
        vegajet::log(LogLevel::Debug, "runtime plan resolved for --mock on backend=" + runtime_plan.backend.name);
        mock = std::make_unique<MockEngine>(c.model_id.empty() ? "vegajet-mock-gfx906" : c.model_id);
        engine = mock.get();
        if (c.slots > 1) handle.batch = std::make_unique<serve::MockBatchEngine>(*mock);
        batch = handle.batch.get();
        eos = mock->tokenizer().eos_id();
    } else {
        const std::vector<gpusel::Device> devs = gpusel::scan_topology(gpusel::sysfs_root());
        std::vector<size_t> picked;
        if (!devs.empty() && !gpusel::pick(gpus, devs.size(), picked, &err)) {
            std::fprintf(stderr, "[vegajet] %s\n", err.c_str());
            return 2;
        }
        const uint32_t n_sel = devs.empty() ? static_cast<uint32_t>(gpus.all ? 0 : gpus.indices.size())
                                            : static_cast<uint32_t>(picked.size());
        const uint32_t dp = std::max<uint32_t>(1u, c.dp);
        if (c.tp == 0) c.tp = std::max<uint32_t>(1u, n_sel ? (n_sel / dp) : 1u);
        if (n_sel && c.tp * dp != n_sel) {
            std::fprintf(stderr, "[vegajet] --tp %u x --dp %u does not match the %u GPU(s) selected (%s)\n",
                         c.tp, dp, n_sel, gpusel::canonical(gpus).c_str());
            return 2;
        }
        const auto plan_req = build_serve_plan_request(c, c.tp);
        const auto runtime_plan = runtime::RuntimeAdapter::instance().resolve_plan(plan_req);
        if (!runtime_plan.ok) {
            for (const auto& e : runtime_plan.errors) {
                std::fprintf(stderr, "[vegajet] runtime plan error: %s\n", e.c_str());
            }
            return 1;
        }
        vegajet::log(LogLevel::Debug, "runtime plan resolved for serve on backend=" + runtime_plan.backend.name);
        if (dp > 1u) {
            dp_handles.resize(dp);
            for (uint32_t r = 0; r < dp; ++r) {
                serve::EngineSpec spec;
                spec.model_path = c.model_path;
                spec.architecture = architecture;
                for (uint32_t j = 0; j < c.tp; ++j) {
                    const size_t idx = static_cast<size_t>(r * c.tp + j);
                    if (idx < picked.size()) spec.gpu_indices.push_back(static_cast<uint32_t>(picked[idx]));
                }
                spec.tp = c.tp;
                spec.context = c.ctx;
                spec.hsaco_dir = c.hsaco_dir;
                spec.backend_name = runtime_plan.backend.name;
                spec.features = plan_req.requested_features;
                std::printf("[vegajet] DP replica %u/%u: loading on GPU(s)", r + 1u, dp);
                for (uint32_t g : spec.gpu_indices) std::printf(" %u", g);
                std::printf("...\n");
                std::fflush(stdout);
                if (!serve::EngineRegistry::instance().create(spec, dp_handles[r], &err)) {
                    std::fprintf(stderr, "[vegajet] DP replica %u/%u failed: %s\n", r + 1u, dp, err.c_str());
                    return 3;
                }
            }
            engine = dp_handles[0].engine.get();
            batch = nullptr;
            handle.description = dp_handles[0].description + " x dp=" + std::to_string(dp);
        } else {
            serve::EngineSpec spec;
            spec.model_path = c.model_path;
            spec.architecture = architecture;
            for (size_t i : picked) spec.gpu_indices.push_back(static_cast<uint32_t>(i));
            spec.tp = c.tp;
            spec.context = c.ctx;
            spec.hsaco_dir = c.hsaco_dir;
            spec.backend_name = runtime_plan.backend.name;
            spec.features = plan_req.requested_features;
            if (!serve::EngineRegistry::instance().create(spec, handle, &err)) {
                std::fprintf(stderr, "[vegajet] %s\n", err.c_str());
                return 3;
            }
            engine = handle.engine.get();
            batch = handle.batch.get();
        }
        eos = tok.eos();
        if (c.model_id.empty()) c.model_id = base_name(c.model_path);
    }
    const bool ds41_ms = pack && ds41_multi_slot_enabled() && c.slots > 1u;
    if (c.slots > 1 && !batch && !ds41_ms) {
        std::fprintf(stderr, "[vegajet] note: this engine has no batch path; --slots %u -> 1\n", c.slots);
        c.slots = 1;
    }
    // VJ-402 role split: the role only changes how the request scheduler admits work, so it needs the batch path.
    sched::Role role = sched::Role::Both;
    if (!sched::parse_role(c.role, role)) role = sched::Role::Both;  // load_config already validated the value
    if (role != sched::Role::Both && (!batch || c.slots < 2)) {
        std::fprintf(stderr, "[vegajet] note: --role %s needs the batch path (--slots > 1); serving as both\n",
                     c.role.c_str());
        role = sched::Role::Both;
    }

    // ---- server
    metrics::Registry registry;
    serve::ServerOptions so;
    so.host = c.host;
    so.api_key = c.api_key;
    so.port = c.port;
    so.model_id = c.model_id.empty() ? "vegajet-mock-gfx906" : c.model_id;
    so.total_context = c.ctx;
    so.ctx_per_slot = ds41_ms ? (c.ctx / c.slots) : 0u;
    so.context_length = ds41_ms ? so.ctx_per_slot : c.ctx;
    so.tp_ranks = c.tp ? c.tp : 1;
    if (!c.mock) {
        auto path = std::filesystem::path(c.model_path).lexically_normal();
        if (path.filename().empty()) path = path.parent_path();
        so.pack_name = path.filename().string();
        so.status_sysfs_root = gpusel::sysfs_root() + "/sys";
    }
    so.max_queue = std::max<uint32_t>(c.max_queue, c.slots);
    if (c.max_body_mib) so.max_body_bytes = size_t(c.max_body_mib) << 20;
    so.parse_reasoning = c.parse_reasoning;
    so.ds41_chat = pack;
    so.allow_presence = !ds41_ms && allow_presence;
    so.host_logits = host_logits;
    so.presence_penalty = c.pack_sampling.penalty;
    so.presence_window = c.pack_sampling.window;
    so.ds41_thinking = c.enable_thinking;
    // Pack requests queue behind one worker unless VJ_DS41_MULTI_SLOT=1 opted into multi-slot continuous batching.
    so.workers = (pack && !ds41_ms) ? 1u : c.slots;
    // Declared before `loop`: ServeLoop holds raw pointers to both, so they must outlive it (reverse-order destroy).
    std::unique_ptr<evict::EvictController> spec_ctl;
    std::unique_ptr<spec::SuffixSpecDrafter> spec_drafter;
    std::unique_ptr<sched::ServeLoop> loop;
    serve::GenerateFn gen;
    if (pack_engine) {
        gen = [&pack_engine](const serve::GenerateRequest& r, const serve::TokenSink& sink) {
            return pack_engine->generate(r, sink);
        };
    } else if (batch && c.slots > 1) {
        sched::SchedulerConfig sc;
        sc.max_slots = c.slots;
        if (!c.mock) {
            sc.speculative=false;
            sc.prefill_chunk=1024;
            sc.step_token_budget=sc.prefill_chunk*c.slots+c.slots;
            sc.prefix_reuse=false; // hybrid state snapshots are not shared
            sc.sequence_context=c.ctx/8u;
            so.context_length=sc.sequence_context;
        }
        sc.kv_blocks = std::max<uint32_t>(64, c.ctx * c.slots / 16 + c.slots);
        sc.block_tokens = 16;
        sc.role = role;
        if (role == sched::Role::Decode) sc.speculative = false;  // decode-only: drafts come from the prompt's own tree
        // Batch-width half of the drafting policy (core/server.hpp): past kMtpOffBatch concurrent sequences the
        // verify batch already fills the CUs, so drafting is turned off for this scheduler rather than paying a
        // draft that cannot pay for itself.
        if (!serve::speculation_allowed(false, sc.max_slots)) sc.speculative = false;
        sched::ServeHooks h;
        h.eos = eos;
        // Per-request half of the same policy: a request may opt out of drafting, and the scheduler skips the
        // drafter for that id alone.
        h.spec_off = [slots = c.slots](const serve::GenerateRequest& r) {
            return !serve::speculation_allowed(r.spec_off, slots);
        };
        if (have_tok) {
            h.encode = [&tok, fmt, chat_opt](const serve::GenerateRequest& r) {
                const std::string text = r.raw_prompt ? r.prompt : serve::format_request(r, fmt, chat_opt);
                return tok.encode(text, tok.add_bos());
            };
            h.decode = [&tok](int32_t id) { return tok.is_special(id) ? std::string() : tok.token_bytes(id); };
        } else {  // mock vocabulary
            const BpeTokenizer& mt = engine->tokenizer();
            h.encode = [&mt](const serve::GenerateRequest& r) {
                const std::string text = r.raw_prompt ? r.prompt : serve::format_request(r, bpe::ChatFormat::ChatML);
                return mt.encode(text, mt.add_bos_default());
            };
            h.decode = [&mt](int32_t id) { return mt.decode_token(id, true); };
        }
        if (c.mock && have_tok) {  // the mock batch replies in the mock vocabulary
            const BpeTokenizer& mt = engine->tokenizer();
            h.decode = [&mt](int32_t id) { return mt.decode_token(id, true); };
        }
        // VJ-302: install the suffix drafter on the batch speculation seam. The target verifies every draft, so
        // the reply is identical with --spec on and off; the governor only decides how many tokens to propose.
        // VJ-303: SlimSpec draft head on the CPU interpreter. The head is loaded and validated here; attaching it
        // needs the frozen engine's draft hook (hidden states), so this path plans and reports only.
        if (c.spec == "slimspec") {
            draft::SlimSpecLayers layers;
            layers.flag.weights = c.spec_slimspec;
            if (const char* from_env = std::getenv("VJ_SLIMSPEC_WEIGHTS")) layers.env.weights = from_env;
            if (const char* mode_env = std::getenv("VJ_SLIMSPEC_MODE")) layers.env.mode = mode_env;
            layers.file.weights = c.spec_slimspec_weights;
            draft::SlimSpecConfig sel;
            std::string why;
            if (!draft::resolve_slim_spec(layers, sel, &why)) {
                std::fprintf(stderr, "[vegajet] --spec slimspec: %s\n", why.c_str());
                return 2;
            }
            try {
                const draft::SlimHead head = draft::SlimHead::load(sel.weights);
                std::printf("[vegajet] slimspec head: k=%u d=%u r=%u V=%u (%llu B F16, full head %llu B F32), "
                            "weights from %s, loop %s\n",
                            head.positions(), head.spec().hidden, head.rank(), head.spec().vocab,
                            static_cast<unsigned long long>(draft::slim_head_sidecar_bytes(head.spec())),
                            static_cast<unsigned long long>(draft::slim_head_full_bytes(head.spec())),
                            draft::slim_spec_source_name(sel.weights_source), draft::head_mode_name(sel.mode));
            } catch (const std::invalid_argument& e) {
                std::fprintf(stderr, "[vegajet] slimspec head %s: %s\n", sel.weights.c_str(), e.what());
                return 1;
            }
            if (c.mock)
                std::fprintf(stderr,
                             "[vegajet] note: --spec slimspec validated the head; the mock batch path has no "
                             "hidden-state hook, so no drafts are proposed\n");
            else
                std::fprintf(stderr,
                             "[vegajet] note: --spec slimspec needs the frozen engine's draft hook (hidden states) "
                             "plus a trained head; serving unchanged\n");
        } else if (c.spec != "off") {
            spec::SpecMode mode = spec::SpecMode::kOff;
            if (!spec::parse_spec_mode(c.spec, mode)) {
                std::fprintf(stderr, "[vegajet] --spec takes off|suffix|auto|slimspec\n");
                return 2;
            }
            if (!c.mock) {
                std::fprintf(stderr,
                             "[vegajet] note: --spec %s needs the model engine's draft/verify hook "
                             "(models/ornith/ornith_gpu.cpp, frozen oracle); serving unchanged\n",
                             c.spec.c_str());
            } else {
                spec::SuffixWireConfig wc;
                wc.mode = mode;
                wc.on_cycle = [&registry](const spec::CycleReport& rep) {
                    if (rep.drafted) registry.add_spec(rep.proposed, rep.accepted, 1);  // real verify cycles only
                    registry.set_spec_governor(rep.governor_enabled, rep.governor_k);
                };
                spec_drafter = std::make_unique<spec::SuffixSpecDrafter>(wc);
                spec::SuffixSpecDrafter* d = spec_drafter.get();
                h.drafter = [d](uint64_t req, const std::vector<int32_t>& ctx, uint32_t k) {
                    return d->propose(req, ctx, k);
                };
                h.request_finished = [d](uint64_t req) { d->finish(req); };
                spec_ctl = std::make_unique<evict::EvictController>(evict::ControllerConfig{}, evict::CostModel{});
                std::printf("[vegajet] suffix speculation: --spec %s (%s), global cap %u tokens, request cap %u\n",
                            c.spec.c_str(),
                            mode == spec::SpecMode::kAuto ? "governor decides per step" : "always draft",
                            wc.router.pool.global_token_cap, wc.router.pool.request_token_cap);
            }
        }
        loop = std::make_unique<sched::ServeLoop>(sc, *batch, h, spec_ctl.get());
        gen = loop->generate_fn();
    } else if (dp_handles.size() > 1u) {
        const uint32_t dp_n = static_cast<uint32_t>(dp_handles.size());
        so.workers = dp_n;
        so.max_queue = std::max<uint32_t>(so.max_queue, dp_n * 4u);
        struct DpPool {
            std::mutex mu;
            std::condition_variable cv;
            std::vector<bool> busy;
            std::vector<serve::GenerateFn> fns;
        };
        auto pool = std::make_shared<DpPool>();
        pool->busy.assign(dp_n, false);
        pool->fns.reserve(dp_n);
        for (uint32_t r = 0; r < dp_n; ++r) {
            pool->fns.push_back(have_tok ? serve::make_engine_generate_fn(*dp_handles[r].engine, tok, fmt, chat_opt)
                                         : serve::make_engine_generate_fn(*dp_handles[r].engine));
        }
        gen = [pool](const serve::GenerateRequest& req, const std::function<bool(std::string_view)>& cb) -> serve::GenerateResult {
            uint32_t slot = 0;
            {
                std::unique_lock<std::mutex> lk(pool->mu);
                pool->cv.wait(lk, [&] {
                    for (uint32_t i = 0; i < pool->busy.size(); ++i) {
                        if (!pool->busy[i]) { slot = i; pool->busy[i] = true; return true; }
                    }
                    return false;
                });
            }
            struct Guard {
                std::shared_ptr<DpPool> p;
                uint32_t s;
                ~Guard() {
                    { std::lock_guard<std::mutex> lk(p->mu); p->busy[s] = false; }
                    p->cv.notify_one();
                }
            } g{pool, slot};
            return pool->fns[slot](req, cb);
        };
    } else {
        so.workers = 1;
        gen = have_tok ? serve::make_engine_generate_fn(*engine, tok, fmt, chat_opt) : serve::make_engine_generate_fn(*engine);
        if (c.spec != "off")
            std::fprintf(stderr, "[vegajet] note: --spec %s needs --slots > 1 on a batch engine; no drafts\n",
                         c.spec.c_str());
    }
    // ---- observability: GET /metrics (+ read-only GPU sysfs telemetry) and the JSONL request log
    metrics::JsonlLogger request_log;
    if (!c.request_log.empty() && !request_log.open(c.request_log, &err)) {
        std::fprintf(stderr, "[vegajet] %s\n", err.c_str());
        return 1;
    }
    gen = metrics::instrument(std::move(gen), registry, request_log.is_open() ? &request_log : nullptr);
    serve::OpenAiServer* srv_ptr = nullptr;
    so.metrics_text = [&registry, &srv_ptr, hw = c.metrics_hw] {
        std::vector<metrics::GpuHw> gpus;
        if (hw) gpus = metrics::read_gpu_sysfs("/sys");
        std::string t = registry.exposition(hw ? &gpus : nullptr);
        if (srv_ptr) t += metrics::server_exposition(srv_ptr->stats());
        return t;
    };
    // VJ-215: JSON data routes for the web UI pages. The sources live in cli/ui_api so vegajet_core keeps no
    // planner/hardware dependency. --mock has no model file, so /vj/v1/plan answers 404 with that reason.
    // GET and POST /vj/v1/plan share one builder, so the two shapes cannot drift.
    so.cors_origins = cors_origins;
    so.rig_json = rig_handler(gpusel::sysfs_root(), so.model_id);
    so.plan_json = plan_handler(c.model_path, so.model_id, "mi50-32:3");
    so.plan_post = plan_post_handler(c.model_path, so.model_id, "mi50-32:3");
    // The advisor ranks the built-in catalog against the cards this process may use (a SKU estimate, not a probe).
    const size_t advisor_cards = gpus.indices.empty() ? 3 : gpus.indices.size();
    const std::string advisor_spec = "mi50-32:" + std::to_string(advisor_cards);
    // --mock has no model file, so its advisor job store simulates a pull to "served" (no network, no write).
    std::string model_dir = c.model_dir;
    if (model_dir.empty()) {
        const char* home = std::getenv("HOME");
        model_dir = home && home[0] ? std::string(home) + "/.cache/vegajet/models" : std::string("vegajet-models");
    }
    const char* catalog_env = std::getenv("VEGAJET_CATALOG_PATH");
    const std::string catalog = catalog_env && catalog_env[0] ? std::string(catalog_env) : std::string();
    so.advisor_json = advisor_handler(advisor_spec);
    so.advisor_jobs = c.mock ? advisor_jobs_handler(advisor_spec, MockAdvisorJobs{model_dir, catalog})
                             : advisor_jobs_handler(advisor_spec);
    so.max_tokens_cap = c.max_tokens_cap ? std::min(c.max_tokens_cap, so.context_length) : so.context_length;
    serve::OpenAiServer srv(so, gen);
    srv_ptr = &srv;
    if (!srv.start(&err)) {
        std::fprintf(stderr, "[vegajet] server start failed: %s\n", err.c_str());
        return 3;
    }
    std::printf("[vegajet] OpenAI server listening on http://%s:%u (model=%s, engine=%s, slots=%u, gpus=%s)\n", so.host.c_str(),
                static_cast<unsigned>(srv.port()), so.model_id.c_str(),
                c.mock ? (loop ? "mock+scheduler" : "mock") : handle.description.c_str(), static_cast<unsigned>(so.workers),
                gpusel::canonical(gpus).c_str());
    std::printf("[vegajet]   OpenAI API:    BASE_URL=http://%s:%u/v1  MODEL=%s\n"
                "[vegajet]   Auth:          %s\n"
                "[vegajet]   Anthropic API: ANTHROPIC_BASE_URL=http://%s:%u  MODEL=%s\n"
                "[vegajet]   Endpoints:     GET /health  GET /v1/models  POST /v1/chat/completions  POST /v1/completions  POST /v1/messages  GET /metrics\n"
                "[vegajet]                  Web UI:       GET /  GET /vj/v1/rig  GET|POST /vj/v1/plan  GET /vj/v1/advisor  GET|POST|DELETE /vj/v1/advisor/jobs  GET /vj/v1/logs?since=SEQ\n",
                so.host.c_str(), static_cast<unsigned>(srv.port()), so.model_id.c_str(),
                so.api_key.empty() ? "no key required" : "API key required (Authorization: Bearer)",
                so.host.c_str(), static_cast<unsigned>(srv.port()), so.model_id.c_str());
    if (cors_origins.empty())
        std::printf("[vegajet]   CORS:         same-origin only (no Access-Control-Allow-Origin)\n");
    else
        std::printf("[vegajet]   CORS:         %zu allow-listed origin(s), from %s\n", cors_origins.size(),
                    cors_source.c_str());
    std::fflush(stdout);
    srv.wait();
    return 0;
}

}  // namespace vegajet::cli
