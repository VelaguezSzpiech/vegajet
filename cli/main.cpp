// SPDX-License-Identifier: AGPL-3.0-only
#include "cli/reference_plan.hpp"
#include "cli/hardware_report.hpp"
#include <algorithm>
#include "cli/inspect.hpp"
#include "cli/plan_rig.hpp"
#include "cli/plan_audit.hpp"
#include "cli/serve_cmd.hpp"
#include "cli/universal_cmd.hpp"
#include "core/config.hpp"
#include "core/vj_error.hpp"
#include "core/error_catalog.hpp"
#include "core/doctor.hpp"
#include "core/doctor_rules.hpp"
#include "core/doctor_fix.hpp"
#include "core/hw_preflight.hpp"
#include "core/gpu_select.hpp"
#include "core/vk_ops.hpp"
#include "cli/chat_repl.hpp"
#include "cli/tui_top.hpp"
#include "models/ornith/ornith_gpu.hpp"
#include "vegajet/feature_registry.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::printf(
        "VegaJet CLI v0.1.3 — Bare-Metal gfx906 (Vega 20: MI50 / MI60) LLM Engine\n\n"
        "Usage:\n"
        "  %s inspect <model-file> [--all-keys]                Header-only GGUF metadata / tensor / footprint report\n"
        "  %s plan <model-file> [--tp N] [--ctx T] ...         Plan + graph summary only (= bench --dry-run; any build)\n"
        "  %s bench <model-file> [--tp N] [--json-out F] ...   Plan, validate code objects, run the GPU bench (GPU builds)\n"
        "  %s run <model-file> --prompt TEXT [--tp N] ...       Tokenize, plan and execute (GPU builds)\n"
        "  %s doctor [--json] [--dry-run] [--gsf12|--os] [--live-link]  Read-only CPU hardware/kernel pre-flight\n"
        "  %s qualify [--root DIR] [--out FILE]               Write CPU qualification skeleton (no GPU jobs)\n"
        "  %s soak [--seconds 60] [--gib 28.5]                 HBM2 arena pattern soak + bandwidth audit (GPU builds)\n"
        "  %s serve <model-file> | --mock [--slots N] ...      OpenAI-compatible HTTP server (tools, reasoning, batching)\n"
        "  %s top [--url URL] [--sysfs] [--once]               Live dashboard of a server's /metrics and GPU telemetry\n"
        "  %s chat [--url URL] [--system TEXT] ...             Interactive chat REPL (/stats /clear /save /load)\n"
        "  %s features [--json]                                List registered features and compute backends\n"
        "  %s vk-smoke [--op REGISTER] [--repeat N]            Vulkan backend (VJ-309): kernels vs ir/cpu.cpp, no model\n"
        "  %s --help | -h                                      Show this help message\n"
        "  %s --version | -v                                   Show version\n\n"
        "CPU reference estimates: vegajet plan <model> [--cards mi50-32:3] [--json]; vegajet autocut --explain.\n"
        "Common configuration: [--config FILE] [--log-level debug|info|warn|error|off] [--backend kfd|cpu|vulkan]\n"
        "  [--host ADDR] [--port N] [--api-key KEY] (server settings); env > CLI > vegajet.toml.\n"
        "GPU selection (plan, bench, run, doctor, soak, serve):\n"
        "  --gpu IDX[,IDX|A-B]...|all|list   GPUs this process may use; `--gpu list` prints the enumeration\n"
        "Environment: VJ_GPU_DEVICES (same syntax as --gpu), VJ_IO_URING=0 (table prefetch without io_uring),\n"
        "  VEGAJET_ENABLE_SUPER=0|1 (Ornith super-kernels off / on), VEGAJET_HSACO_DIR; see release/docs/CLI_REFERENCE.md.\n"
        "Exit codes: 0 ok, 1 check/plan/load failure, 2 usage error, 3 GPU backend or engine unavailable / execution failure.\n",
        prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog);
}

void print_plan_usage() {
    std::printf("CPU reference: vegajet plan <model> [--cards mi50-32:3] [--json] [--context N]\n"
                "VM audit: vegajet plan --model PATH --audit-json PATH [--tp N] [--ctx N] [--vram-gib N]\n"
                "AutoCut estimate: vegajet autocut --explain [<model> | --model catalog-key]\n"
                "Legacy dry-run Usage: vegajet plan <model-file> [--tp N] [--vram-gib G] [--bw-gbs B[,B...]] [--ctx T] [--reuse R]\n"
                "                    [--draft <draft-file>] [--hsaco <code-object>]... [--prompt TEXT] [--gpu SPEC]\n"
                "  Dry-run load through the model plugin, per-GPU footprint, graph summary and code-object validation.\n"
                "  Never opens /dev/kfd. Same options as `vegajet bench` (bench --dry-run).\n"
                "Rig estimator: vegajet plan <model-file> --gpus N --vram 16|32 [--ctx T] [--kv-bits 16|8] [--cu 60|64] [--matrix]\n"
                "  Header-only per-GPU VRAM breakdown, repacking decisions, context headroom and MoE offload need.\n");
}

int run_doctor(const std::vector<std::string>& args, const char* prog) {
    bool report = false;
    bool as_json = false, do_bench = false, live_link = false, gsf12 = false, os_rules = false, root_given = false;
    bool fix = false, assume_yes = false, allow_root = false;
    std::string root = "/";
    double live_seconds = 10.0;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (arg == "--report") report = true;
        else if (arg == "--json") as_json = true;
        else if (arg == "--bench") do_bench = true;
        else if (arg == "--live-link") live_link = true;
        else if (arg == "--gsf12") gsf12 = true;
        else if (arg == "--os") os_rules = true;
        else if (arg == "--fix") fix = true;
        else if (arg == "--yes") assume_yes = true;
        else if (arg == "--allow-root") allow_root = true;
        else if (arg == "--root" && i + 1 < args.size()) { root = args[++i]; root_given = true; }
        else if (arg == "--seconds" && i + 1 < args.size()) live_seconds = std::atof(args[++i].c_str());
        else if (arg == "--dry-run") {
            // doctor is strictly read-only
        } else if (arg == "--help" || arg == "-h") {
            std::printf("Usage: %s doctor [--json] [--bench] [--dry-run] [--gsf12] [--os [--root DIR]]\n"
                        "                    [--fix [--yes] [--allow-root] [--root DIR]] [--live-link [--seconds N]] [--gpu SPEC] [--report]\n"
                        "  --gsf12      run read-only G-SF-12 preflight (zero GPU jobs, guard/fan services stopped)\n"
                        "  --os         rules-only OS report (kernel >= 7.0, amdgpu cmdline VM flags, /dev/kfd access);\n"
                        "               read-only, never opens a device node; --root runs it against a fixture tree\n"
                        "  --fix        print the safe fixes for failed doctor rules with their VJ-E code; dry run by\n"
                        "               default, --yes applies only user-level fixes (config, cache dir, user unit),\n"
                        "               root-level ones are printed as 'run as root: ...'; never edits hardware state\n"
                        "  --allow-root with --fix, prompt on an interactive TTY ('Apply root fixes? [y/N]: ') before\n"
                        "               running root-level fixes; defaults to No on empty/invalid/non-TTY input unless --yes\n"
                        "  --live-link  sample the PCIe host link while a GPU kernel runs (idle downclock vs stuck 2.5 GT/s)\n", prog);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option for doctor: %s\n", arg.c_str());
            return 2;
        }
    }
    if (report && fix) {
        std::fprintf(stderr, "--fix cannot be combined with --report\n");
        return 2;
    }
    if (report) return vegajet::cli::run_hardware_report("doctor", args);
    if (fix && (os_rules || gsf12 || live_link || do_bench)) {
        std::fprintf(stderr, "--fix cannot be combined with --os / --gsf12 / --live-link / --bench\n");
        return 2;
    }
    if (assume_yes && !fix) {
        std::fprintf(stderr, "--yes is only valid with --fix\n");
        return 2;
    }
    if (allow_root && !fix) {
        std::fprintf(stderr, "--allow-root is only valid with --fix\n");
        return 2;
    }
    if (os_rules && (gsf12 || live_link)) {
        std::fprintf(stderr, "--os cannot be combined with --gsf12 / --live-link\n");
        return 2;
    }
    if (root_given && !os_rules && !fix) {
        std::fprintf(stderr, "--root is only valid with --os or --fix\n");
        return 2;
    }
    if (fix) {
        vegajet::doctor_rules::Options opt;
        opt.root = root;
        opt.mode = vegajet::doctor_rules::Mode::Normal;
        opt.power_samples = 1;  // no rolling-mean sleeps in a fix plan
        const auto rep = vegajet::doctor_rules::run(opt);
        vegajet::doctor_fix::Options fx;
        fx.root = root;
        fx.apply = assume_yes;
        fx.allow_root = allow_root;
        fx.is_tty = ::isatty(STDIN_FILENO) != 0;
        fx.prompt_in = &std::cin;
        fx.prompt_out = &std::cerr;
        auto plan = vegajet::doctor_fix::plan(rep, fx);
        if (assume_yes || allow_root) vegajet::doctor_fix::apply(plan, fx);
        const std::string out = as_json ? vegajet::doctor_fix::to_json(plan, rep)
                                        : vegajet::doctor_fix::format_text(plan, rep);
        std::fwrite(out.data(), 1, out.size(), stdout);
        return plan.ok() ? 0 : 1;
    }
    if (os_rules) {
        vegajet::doctor_rules::Options opt;
        opt.root = root;
        opt.mode = vegajet::doctor_rules::Mode::Normal;
        opt.power_samples = 1;  // no rolling-mean sleeps in a rules-only report
        const auto rep = vegajet::doctor_rules::run(opt);
        const std::string out = as_json ? vegajet::doctor_rules::to_json(rep) : vegajet::doctor_rules::format_text(rep);
        std::fwrite(out.data(), 1, out.size(), stdout);
        return rep.ok() ? 0 : 1;
    }
    if (gsf12) {
        vegajet::doctor_rules::Options opt;
        opt.root = "/";
        opt.mode = vegajet::doctor_rules::Mode::Gsf12Preflight;
        const auto rep = vegajet::doctor_rules::run(opt);
        const std::string out = as_json ? vegajet::doctor_rules::to_json(rep) : vegajet::doctor_rules::format_text(rep);
        std::fwrite(out.data(), 1, out.size(), stdout);
        return rep.ok() ? 0 : 1;
    }
    if (live_link) {
        if (!(live_seconds > 0.0) || live_seconds > 3600.0) live_seconds = 10.0;
        const auto lrep = vegajet::doctor::run_live_link(live_seconds);
        if (as_json) vegajet::doctor::print_live_link_json(lrep);
        else vegajet::doctor::print_live_link_text(lrep);
        return lrep.any_fail ? 1 : 0;
    }
    auto rep = vegajet::doctor::run_doctor();
    if (as_json) vegajet::doctor::print_report_json(rep);
    else vegajet::doctor::print_report_text(rep);
    for (const auto& w : vegajet::hw_preflight::run([&] { std::vector<std::string> b; for (const auto& g : rep.gpus) b.push_back(g.bdf); return b; }()))
        std::printf("[WARN] fabric %s %s: %s\n", w.bdf.c_str(), w.check.c_str(), w.detail.c_str());
    if (do_bench) {
        if (!vegajet::doctor::calibrate_and_save_hw_profile()) {
            std::fprintf(stderr, "[vegajet] Failed to write hw_profile.json\n");
            return 1;
        }
    }
    return (rep.fail_count == 0) ? 0 : 1;
}

bool is_features_dispatch(const std::string& sub) {
    return sub == "features" || sub == "--list-features";
}

int run_features(const std::vector<std::string>& args, const char* prog) {
    bool as_json = false;
    for (const auto& a : args) {
        if (a == "--json") {
            as_json = true;
        } else if (a == "--help" || a == "-h") {
            std::printf("Usage: %s features [--json]\n"
                        "  List registered VegaJet feature wiring status and compute backends.\n", prog);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option for features: %s\n", a.c_str());
            return 2;
        }
    }
    auto& reg = vegajet::features::FeatureRegistry::instance();
    // Vulkan availability is detected here, on the machine that runs the CLI: the VJ-309 lane may be
    // built without a loader, a device that VJ_VK_DEVICE selects, or embedded SPIR-V.
    reg.detect_vulkan();
    const std::string out = as_json ? reg.to_json() : reg.format_text();
    std::fwrite(out.data(), 1, out.size(), stdout);
    return 0;
}

// `vegajet vk-smoke [--op REGISTER] [--repeat N]`: the same path `bench --backend vulkan --op` takes.
// Exit codes: 0 all registers match ir/cpu.cpp, 1 a mismatch or dispatch failure, 2 usage error,
// 77 no Vulkan device / SPIR-V / lane in this build (a skip, like the CTest entries).
int run_vk_smoke(const std::vector<std::string>& args, const char* prog) {
    vegajet::vkcli::Options opt;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto next = [&]() -> std::string { return i + 1 < args.size() ? args[++i] : std::string(); };
        if (a == "--help" || a == "-h") {
            std::printf("Usage: %s vk-smoke [--op REGISTER] [--repeat N]\n"
                        "  Run the VJ-309 Vulkan kernels on this machine's Vulkan device, compare each with the\n"
                        "  ir/cpu.cpp reference and repeat it bitwise. Registers: %s. No model is loaded.\n"
                        "  VJ_VK_DEVICE selects the device (index | name substring | substring#N); an unmatched\n"
                        "  value is an error, never a fallback. Exit 0 matched, 1 mismatch, 2 usage, 77 skipped.\n",
                        prog, vegajet::vkcli::supported_list().c_str());
            return 0;
        }
        if (a == "--op") {
            const std::string name = next();
            const auto kernel = vegajet::vkcli::parse_kernel(name);
            if (!kernel) {
                std::fprintf(stderr, "%s\n",
                             vegajet::err::line("VJ-E0035", "vk-smoke: --op takes one of " +
                                                                vegajet::vkcli::supported_list() +
                                                                " (got \"" + name + "\")")
                                 .c_str());
                return 2;
            }
            opt.kernel = *kernel;
        } else if (a == "--repeat") {
            const long v = std::atol(next().c_str());
            if (v < 1 || v > 100000) {
                std::fprintf(stderr, "vk-smoke: --repeat takes 1..100000\n");
                return 2;
            }
            opt.repeat = static_cast<uint32_t>(v);
        } else {
            std::fprintf(stderr, "%s\n", vegajet::err::line("VJ-E0035", "vk-smoke: unknown option " + a).c_str());
            return 2;
        }
    }
    return vegajet::vkcli::cli(opt, "vk-smoke");
}

int extract_backend_option(std::vector<std::string>& args, std::string& spec, bool& given, std::string* err) {
    given = false;
    spec.clear();
    std::vector<std::string> rest;
    rest.reserve(args.size());
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--backend") {
            if (i + 1 >= args.size() || args[i + 1].empty()) {
                if (err) *err = "--backend requires a backend name (kfd|cpu|vulkan|auto)";
                return 2;
            }
            spec = args[++i];
            given = true;
        } else if (a.rfind("--backend=", 0) == 0) {
            spec = a.substr(10);
            if (spec.empty()) {
                if (err) *err = "--backend requires a backend name (kfd|cpu|vulkan|auto)";
                return 2;
            }
            given = true;
        } else {
            rest.push_back(a);
        }
    }
    args.swap(rest);
    return 0;
}

// -------------------------------------------------------------------------------------------------
// Unified executor call site.
//
// "run" and "serve" must reach the engine through one entry and must never branch on a model name:
// what an artifact admits is decided by ops/universal_support (a refusal before any allocation), and
// how it runs is decided by the executor. Both front ends therefore go through this function.
//
// The executor itself is owned by the runtime workers and is not in this tree yet, so the call below is
// compiled only when the build defines VJ_HAVE_UNIFIED_EXECUTOR. The contract it needs is exactly:
//
//   namespace vegajet::universal {
//   struct ExecutorOptions { std::string artifact; uint32_t tp = 0; uint32_t ctx = 0; bool serve = false; };
//   class Executor {
//       bool ok() const;                         // false: the support gate refused; nothing was allocated
//       const Refusal& refusal() const;          // tensor / op / shape of that refusal
//       serve::GenerateFn generate_fn();         // the one token path run and serve both consume
//   };
//   std::unique_ptr<Executor> open_executor(const ExecutorOptions&, std::string* err);
//   }
//
// and, for the front ends to hand that token path over instead of building their own:
//
//   int cli::run_serve_with(const std::vector<std::string>&, const gpusel::Selection&, serve::GenerateFn);
//   int cli::run_bench_with(const std::string& cmd, const std::vector<std::string>&, serve::GenerateFn);
//
// Without the header both commands keep their current path, so this file never guesses at an API that
// has not landed.
int run_unified_command(const std::string& cmd, std::vector<std::string>& args,
                        const vegajet::gpusel::Selection& gpus, const std::string& explicit_spec) {
#if defined(VJ_HAVE_UNIFIED_EXECUTOR)
    vegajet::universal::ExecutorOptions opt;
    for (const auto& a : args) {  // the first non-option argument is the artifact, as both commands document
        if (!a.empty() && a[0] != '-') {
            opt.artifact = a;
            break;
        }
    }
    opt.serve = cmd == "serve";
    std::string err;
    const auto exec = vegajet::universal::open_executor(opt, &err);
    if (!exec) {
        vegajet::log(vegajet::LogLevel::Error, std::string("VJ_UNIFIED: ") + err);
        return 1;
    }
    if (!exec->ok()) {  // refused before allocation: name the tensor, the op and the shape
        vegajet::log(vegajet::LogLevel::Error, exec->refusal().describe());
        return 1;
    }
    return cmd == "serve" ? vegajet::cli::run_serve_with(args, gpus, exec->generate_fn())
                          : vegajet::cli::run_bench_with(cmd, args, exec->generate_fn());
#else
    if (cmd == "serve") {
        vegajet::ornith::register_ornith_serve_engine();
        return vegajet::cli::run_serve(args, gpus);
    }
    return vegajet::cli::run_bench(cmd, args, gpus, explicit_spec);
#endif
}

} // namespace

int run_cli(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    const std::string cmd = argv[1];
    if (cmd == "--help" || cmd == "-h") {
        print_usage(argv[0]);
        return 0;
    }
    if (cmd == "--version" || cmd == "-v") {
        std::printf("vegajet 0.1.3\n");
        return 0;
    }
    std::vector<std::string> args(argv + 2, argv + argc);
    if (is_features_dispatch(cmd)) {
        return run_features(args, argv[0]);
    }
    auto common_args = args;
    const auto config = vegajet::load_config(common_args);
    vegajet::set_log_level(config.log_level);
    // Serve consumes the same common configuration into its typed options.
    if (cmd != "serve") args.swap(common_args);

    if (cmd == "plan" && (vegajet::vmaudit::output_path() ||
                          std::find(args.begin(), args.end(), "--audit-json") != args.end()))
        return vegajet::cli::run_plan_audit(args);

    if (cmd == "autocut" || (cmd == "plan" && !vegajet::cli::wants_rig_plan(args) && vegajet::cli::reference_plan_args(args)))
        return vegajet::cli::run_reference_plan(cmd, args);

    if (cmd == "inspect") {
        return vegajet::cli::run_inspect(args);
    }
    if (cmd == "top") {  // network / sysfs reads only: no GPU selection
        return vegajet::cli::run_top(args);
    }
    if (cmd == "chat") {
        return vegajet::cli::run_chat(args);
    }

    // Inventory reports bypass gfx906-only runtime selection and its environment.
    if (cmd == "qualify") return vegajet::cli::run_hardware_report(cmd, args);
    if (cmd == "doctor" && std::find(args.begin(), args.end(), "--report") != args.end())
        return run_doctor(args, argv[0]);

    // `vegajet vk-smoke`: the Vulkan backend (VJ-309) with no model, no plan and no GPU selection.
    if (cmd == "vk-smoke") return run_vk_smoke(args, argv[0]);

    const bool known = cmd == "plan" || cmd == "bench" || cmd == "run" || cmd == "soak" || cmd == "doctor" || cmd == "serve";
    if (!known) {
        std::fprintf(stderr, "%s\n", vegajet::err::line("VJ-E0035", "unknown subcommand: " + cmd).c_str());
        print_usage(argv[0]);
        return 2;
    }

    // CLI-wide backend selection and validation against the canonical FeatureRegistry.
    std::string backend_spec, berr;
    bool backend_given = false;
    if (extract_backend_option(args, backend_spec, backend_given, &berr) != 0) {
        vegajet::log(vegajet::LogLevel::Error, std::string("VJ_USAGE: ") + berr);
        return 2;
    }
    if (backend_given) {
        auto& registry = vegajet::features::FeatureRegistry::instance();
        // Explicit Vulkan asks for this machine's loader, device and SPIR-V, so probe them first;
        // `auto` keeps the compile-time descriptor and never opens the loader.
        std::string lowered = backend_spec;
        for (char& c : lowered) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (lowered == "vulkan") registry.detect_vulkan();
        const auto resolved = registry.resolve_backend(backend_spec);
        if (!resolved.ok) {
            vegajet::log(vegajet::LogLevel::Error, std::string("VJ_BACKEND: ") + resolved.error);
            return resolved.unknown_name ? 2 : 3;
        }
        vegajet::log(vegajet::LogLevel::Debug, "selected backend: " + resolved.backend.name);
        // bench/run act on the resolved name (an unavailable backend already failed above); the
        // process environment carries it past load_config, which rewrites argv.
        setenv("VEGAJET_BACKEND", resolved.backend.name.c_str(), 1);
    }

    // CLI-wide GPU selection: --gpu beats VJ_GPU_DEVICES; exported for kfd::Runtime::init.
    std::string gpu_spec, gerr;
    bool gpu_given = false, listed = false;
    vegajet::gpusel::Selection gpus;
    if (vegajet::cli::extract_gpu_option(args, gpu_spec, gpu_given, &gerr) != 0 ||
        vegajet::cli::apply_gpu_option(gpu_given ? &gpu_spec : nullptr, gpus, &listed, &gerr) != 0) {
        vegajet::log(vegajet::LogLevel::Error, std::string("VJ_USAGE: ") + gerr);
        return 2;
    }
    if (listed) return 0;

    // `--universal`: attach the universal VM engine through open_executor (cli/universal_cmd.cpp). The flag is
    // consumed here, so every other path below keeps its current front end unchanged.
    if (cmd == "run" || cmd == "serve") {
        const auto flag = std::find(args.begin(), args.end(), std::string("--universal"));
        if (flag != args.end()) {
            args.erase(flag);
            return vegajet::cli::run_universal(cmd, args);
        }
    }

    if (cmd == "plan") {
        if (vegajet::cli::wants_rig_plan(args)) return vegajet::cli::run_rig_plan(args);
        for (const auto& a : args)
            if (a == "--help" || a == "-h") { print_plan_usage(); return 0; }
        args.insert(args.begin(), "--dry-run");  // first, so a trailing value-less option cannot swallow it
        return vegajet::cli::run_bench("bench", args, gpus, config.explicit_spec);
    }

    if (cmd == "bench") {  // the bench harness drives the engine itself; it is not a front end
        return vegajet::cli::run_bench(cmd, args, gpus, config.explicit_spec);
    }
    if (cmd == "run") {
        return run_unified_command(cmd, args, gpus, config.explicit_spec);
    }

    if (cmd == "soak") {
        return vegajet::cli::run_soak(args);
    }

    if (cmd == "doctor") {
        return run_doctor(args, argv[0]);
    }

    if (cmd == "prune") {
        std::vector<std::string> py_args = {"python3", "tools/vegajet_prune.py"};
        py_args.insert(py_args.end(), args.begin(), args.end());
        std::vector<char*> cargs;
        cargs.reserve(py_args.size() + 1);
        for (auto& s : py_args) cargs.push_back(s.data());
        cargs.push_back(nullptr);
        execvp("python3", cargs.data());
        std::fprintf(stderr, "[vegajet] prune: failed to exec python3 tools/vegajet_prune.py\n");
        return 1;
    }

    return run_unified_command(cmd, args, gpus, config.explicit_spec);
}
int main(int argc, char** argv) {
    try { return run_cli(argc, argv); }
    catch (const vegajet::Error& e) {
        vegajet::log(vegajet::LogLevel::Error, std::string(vegajet::error_code_name(e.code())) + ": " + e.what());
        return e.code() == vegajet::ErrorCode::Io ? 1 : 2;
    }
}
