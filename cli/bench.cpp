// SPDX-License-Identifier: AGPL-3.0-only
// `vegajet bench` / `vegajet run`: plan a model (dry-run load through its plugin), build the step graphs,
// validate GPU code objects against them, then hand the graphs to the KFD runtime. CPU-only builds stop
// after planning and validation.
#include "cli/ds41_pack.hpp"
#include "cli/pack_sampling.hpp"
#include "core/ds41_chat.hpp"
#include "core/pack_tokenizer.hpp"
#include "cli/inspect.hpp"

#include "core/auto_defaults.hpp"
#include "core/bench_socket.hpp"
#include "core/quiesce.hpp"
#include "core/bench_strict_gate.hpp"
#include "core/ds41_bringup.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/ds41_dump_hidden.hpp"
#include "core/bench_json.hpp"
#include "core/error_catalog.hpp"
#include "core/gpu_select.hpp"
#include "core/plan_report.hpp"
#include "core/vj_error.hpp"
#include "core/grid_planner.hpp"
#include "core/kfd_runtime.hpp"
#include "core/kfd_device.hpp"
#include "core/portability.hpp"
#include "core/tokenizer.hpp"
#include "core/bpe_tokenizer.hpp"
#include "core/vm_engine.hpp"
#include "core/moe_dot8_select.hpp"
#include "core/vk_ops.hpp"
#include "vegajet/feature_registry.hpp"
#include "models/ornith/ornith_gpu.hpp"
#include "models/registry.hpp"

#include <filesystem>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "core/fr_spec.hpp"  // VEGAJET_FR_SPEC_ROWS fallback for --fr-spec

namespace vegajet::cli {

namespace {

constexpr uint64_t GiB = 1ull << 30;

// `bench/run --backend vulkan [--op REGISTER]`: the VJ-309 kernels through core/vk_ops.cpp. No model,
// no plan, no GPU selection; exit codes are vkcli::cli's (0 matched, 1 mismatch, 77 skipped).
int vk_register(vegajet::vkcli::Tested::Kernel kernel, const std::string& mode) {
    vegajet::vkcli::Options opt;
    opt.kernel = kernel;
    return vegajet::vkcli::cli(opt, mode);
}

#ifndef VEGAJET_GIT_COMMIT
#define VEGAJET_GIT_COMMIT "unknown"
#endif

void usage(const char* cmd) {
    std::printf("Usage: vegajet %s <model-file> [--tp N] [--vram-gib G] [--bw-gbs B[,B...]] [--ctx T]\n"
                "                    [--reuse R] [--draft <draft-file>] [--hsaco <code-object>]... [--hsaco-dir DIR] %s\n"
                "                    [--dry-run] [--n-predict|-n N] [--ar-wire fp16|int8] [--json-out FILE]\n"
                "  Decode flags:     [--[no-]fuse-router] [--[no-]gdn-splitv] [--[no-]fuse-back] [--back-wgs 1..240]\n"
                "                    [--gu-dot8-layers 0..48] [--spec-flash]\n"
                "  Prefill flags:    [--prefill-chunk 128|256|512|1024] [--down-grp-prefill 0|1|2|3] [--down-grp-verify 0|1|2]\n"
                "                    [--pf-fa2] [--pf-fa2-fp16] [--pf-gemm 0|64|128] [--pf-gdn 0|1|2] [--pf-gu-tiled] [--prefill-ar-int8]\n"
                "                    [--prefill-dot8] [--dot8-clip A] [--dot8-scope 0|1|2] [--dot8-fwht] [--dot8-fwht-layers N]\n"
                "                    [--no-dot8-fwht] [--gdn-splitv8|--no-gdn-splitv8] [--no-fast-prefill]\n"
                "                    [--pf-moe-iq-lds 0|1|2] [--pf-moe-iq-lds-layer 0..63] (one MoE layer at a time)\n"
                "                    [--pf-moe-iq-lds32 0|1|2] (diagnostic 32-row x 64-token tile of the same item)\n"
                "  Spec flags:       [--suffix-decode] [--suffix-max-draft 1..15] [--spec-gdn] [--zero-tax-catchup (default) | --no-zero-tax-catchup]\n"
                "                    [--fr-spec 0|32768|65536] [--mtp-k 1..6] [--gu-grp-verify] [--spec-force-reject]\n"
                "                    [--draft-model F] [--mask-embedding F] [--dflash-k 1..15] [--dflash-p-min P]\n"
                "                    [--dspark-p-min P] (VEGAJET_DSPARK_P_MIN cumulative DSpark draft survival floor)\n"
                "  Socket hot-code:  [--serve-socket PATH] [--idle-timeout SEC] [--arena-gib 4..30.2] (pack dir: load once, serve Unix-socket JSON)\n"
                "  Diagnostics:      [--profile-stages] [--pp-stages] [--ar-timeline] [--dot8-ab] [--ab-no-prepush]\n"
                "                    [--dump-hidden FILE] [--dump-logits FILE] [--dump-tokens FILE] [--gdn-state-dump FILE] [--prefill-seq]\n"
                "                    [--interactive] [--interactive-fifo PATH] [--sweep \"VAR_A ; VAR_B\"] [--pack FILE]\n"
                "  DS4.1 pack: [--presence-penalty F] [--presence-window N (20480)] [env VJ_LOOP_GUARD=1]\n"
                "              --raw means raw prompt only. Use VJ_DS41_NO_DEFAULTS=1 to skip engine defaults.\n"
                "                    VJ_PROMPT_IDS=ID[,ID...] (pack directory only): exact prompt token ids instead of --prompt\n"
                "                    [--dump-golden-layers DIR]\n"
                "                    | --bench-ar [--hsaco-dir DIR] | --bench-gemv [--hsaco-dir DIR]\n"
                "  GPU selection:    [--gpu IDX[,IDX|A-B]...|all|list] [--cards SPEC] [--hw-profile FILE] (overrides VJ_GPU_DEVICES / VEGAJET_HW_PROFILE)\n"
                "  Reports:          [--report FILE] [--compare GOLDEN CANDIDATE [--max-drop PCT] [--kld-max X] [--tmem-max C]]\n"
                "  Vulkan (VJ-309):  --backend vulkan --op gemv_f32|gemv_q8_0|gemv_q4|rmsnorm|swiglu|softmax\n"
                "                    (kernels vs ir/cpu.cpp on this machine's Vulkan device; no model, no GPU selection)\n"
                "  Dry-run load through the model plugin, per-GPU footprint, decode/prefill graph summary and\n"
                "  code-object validation (private_segment_fixed_size == 0, every graph kernel symbol exported).\n"
                "  With no --tp/--ctx/--prefill-chunk/--suffix-decode, defaults come from the GPU family profile, host RAM\n"
                "  and the GGUF metadata through the planner (VEGAJET_TP/CTX/BATCH/KV/SPEC override; --dry-run prints why).\n"
                "  --json-out FILE writes the vegajet.bench.v1 scorecard (tools/regression_gate.py, tools/scorecard.py);\n"
                "  an existing file for the same model + commit is merged (e.g. a W4A8 run and a --prefill-dot8 run).\n"
                "  --report FILE writes the same JSON plus a human summary; --compare runs only the CPU comparison of two\n"
                "  scorecards (same checks as tools/bench_compare.py) and needs no model or device.\n",
                cmd, std::string(cmd) == "run" ? "--prompt TEXT" : "[--prompt TEXT]");
}

// VJ_PROMPT_IDS="0,128803,9544": exact prompt token ids for the pack path (no tokenizer, no BOS), comma and / or blank separated, so a
// run can feed the very ids of a reference capture. Anything else than ids inside [0, vocab) is refused, never skipped.
bool parse_prompt_ids(const char* text, uint32_t vocab, std::vector<int32_t>* ids, std::string* why) {
    ids->clear();
    const std::string sep = ", \t\r\n", t = text;
    for (size_t b = t.find_first_not_of(sep); b != std::string::npos;) {
        const size_t e = std::min(t.find_first_of(sep, b), t.size());
        const std::string w = t.substr(b, e - b);
        if (w.size() > 9 || w.find_first_not_of("0123456789") != std::string::npos) { *why = "'" + w + "' is not a token id"; return false; }
        const uint32_t id = static_cast<uint32_t>(std::stoul(w));
        if (id >= vocab) { *why = "token id " + w + " is outside the vocabulary of " + std::to_string(vocab); return false; }
        ids->push_back(static_cast<int32_t>(id));
        b = t.find_first_not_of(sep, e);
    }
    if (ids->empty()) { *why = "no token ids"; return false; }
    return true;
}

void report_summary(const benchjson::Record& r, const std::string& path) {
    std::printf("== bench report %s\n", path.c_str());
    std::printf("  model=%s arch=%s TP=%u plan=%s executed=%s\n", r.model.c_str(), r.architecture.c_str(), r.tp,
                r.plan_status.empty() ? "n/a" : r.plan_status.c_str(), r.executed ? "yes" : "no");
    if (r.raw_tok_s) std::printf("  decode raw: %.2f tok/s (%.2f ms/token, %.1f GB/s effective)\n", *r.raw_tok_s,
                                 r.raw_ms_per_tok.value_or(0.0), r.eff_hbm2_gbs.value_or(0.0));
    for (const auto& [k, v] : r.prefill) std::printf("  prefill %s: %.2f tok/s\n", k.c_str(), v);
    for (const auto& s : r.spec)
        std::printf("  %-18s %.2f tok/s%s%s\n", s.label.c_str(), s.tok_s,
                    s.speedup ? (" (" + std::to_string(*s.speedup) + "x)").c_str() : "",
                    s.acceptance_pct ? (" acc " + std::to_string(static_cast<int>(*s.acceptance_pct)) + "%").c_str() : "");
    if (r.parity_total) std::printf("  parity: %u/%u exact (%s)\n", *r.parity_match, *r.parity_total, r.parity_verdict.c_str());
    if (r.dot8_kld) std::printf("  quality: dot8 prefill KLD %.5f\n", *r.dot8_kld);
    if (r.spill_bytes_max) std::printf("  spill: %llu B private segment\n", static_cast<unsigned long long>(*r.spill_bytes_max));
    if (r.tmem_max_c) std::printf("  thermal: max TMem %.1f C\n", *r.tmem_max_c);
    if (r.power_avg_w) std::printf("  power: avg %.1f W over %.0f s (%s)\n", *r.power_avg_w, r.power_window_s.value_or(0.0),
                                   r.telem_verdict.c_str());
    if (!r.error.empty()) std::printf("  error: %s\n", r.error.c_str());
}

std::string lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool is_mri_line(const std::string& line) {
    const std::string low = lower_ascii(line);
    return low.find("mri") != std::string::npos;
}

class ScopedEnvVar {
  public:
    ScopedEnvVar(const char* key, const std::string& value) : key_(key) {
        const char* cur = std::getenv(key);
        if (cur) { had_ = true; old_ = cur; }
        if (value.empty()) ::unsetenv(key);
        else ::setenv(key, value.c_str(), 1);
    }
    ~ScopedEnvVar() {
        if (had_) ::setenv(key_.c_str(), old_.c_str(), 1);
        else ::unsetenv(key_.c_str());
    }
    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

  private:
    std::string key_;
    bool had_ = false;
    std::string old_;
};

// Captures stderr lines while generation runs (for optional --mri diagnostics) and tees them to the original fd.
class StderrCapture {
  public:
    bool start(std::string* err) {
        if (active_) return true;
        int p[2];
        if (::pipe(p) != 0) {
            if (err) *err = std::string("pipe: ") + std::strerror(errno);
            return false;
        }
        std::fflush(stderr);
        saved_fd_ = ::dup(STDERR_FILENO);
        if (saved_fd_ < 0) {
            if (err) *err = std::string("dup: ") + std::strerror(errno);
            ::close(p[0]);
            ::close(p[1]);
            return false;
        }
        if (::dup2(p[1], STDERR_FILENO) < 0) {
            if (err) *err = std::string("dup2: ") + std::strerror(errno);
            ::close(saved_fd_);
            saved_fd_ = -1;
            ::close(p[0]);
            ::close(p[1]);
            return false;
        }
        ::close(p[1]);
        read_fd_ = p[0];
        const int forward_fd = saved_fd_;
        active_ = true;
        reader_ = std::thread([this, forward_fd] {
            std::string pending;
            char buf[4096];
            for (;;) {
                const ssize_t n = ::read(read_fd_, buf, sizeof buf);
                if (n > 0) {
                    size_t off = 0;
                    while (off < static_cast<size_t>(n)) {
                        const ssize_t w = ::write(forward_fd, buf + off, static_cast<size_t>(n) - off);
                        if (w > 0) off += static_cast<size_t>(w);
                        else if (errno == EINTR) continue;
                        else break;
                    }
                    pending.append(buf, static_cast<size_t>(n));
                    for (;;) {
                        const size_t nl = pending.find('\n');
                        if (nl == std::string::npos) break;
                        std::string line = pending.substr(0, nl);
                        pending.erase(0, nl + 1);
                        if (!line.empty() && line.back() == '\r') line.pop_back();
                        lines_.push_back(std::move(line));
                    }
                } else if (n < 0 && errno == EINTR) {
                    continue;
                } else {
                    break;
                }
            }
            if (!pending.empty()) lines_.push_back(std::move(pending));
        });
        return true;
    }

    std::vector<std::string> finish() {
        if (!active_) return {};
        std::fflush(stderr);
        if (saved_fd_ >= 0) {
            (void)::dup2(saved_fd_, STDERR_FILENO);
            ::close(saved_fd_);
            saved_fd_ = -1;
        }
        if (reader_.joinable()) reader_.join();
        if (read_fd_ >= 0) { ::close(read_fd_); read_fd_ = -1; }
        active_ = false;
        return std::move(lines_);
    }

    ~StderrCapture() {
        if (active_) (void)finish();
    }

  private:
    int saved_fd_ = -1;
    int read_fd_ = -1;
    bool active_ = false;
    std::thread reader_;
    std::vector<std::string> lines_;
};

// The hot-code socket session over the already-loaded pack VmEngine. Only .hsaco code objects are swapped:
// weights, KV/state and host URLs stay resident. Before swap_code() the candidate directory must pass the
// fail-closed manifest + gfx906 gate over changed files; thermal/RAS is checked by the socket loop per eval.
struct SocketEvalSession final : benchsock::Session {
    universal::Engine* engine = nullptr;
    PackSampling pack_sampling;
    std::shared_ptr<vmengine::Backend> backend;
    std::string* current_hsaco_dir = nullptr;
    std::string pack_dir;
    std::string arch_name = "deepseek_v41";
    bool is_loaded = true;
    bool is_mock = false;
    std::function<std::vector<int32_t>(const serve::GenerateRequest&)> s3_tokenize;
    bool s3_packed = false, s3_draft = false;
    int s3_ikey_mx4() const override { return s3_tokenize ? int(s3_packed) : -1; }

    bool loaded() const override { return is_loaded && engine != nullptr; }
    std::string arch() const override { return arch_name; }
    bool mock_backend() const override { return is_mock || (backend && backend->name() == "mock"); }

    benchsock::EvalResponse eval(const benchsock::EvalRequest& req) override {
        benchsock::EvalResponse out;
        if (!engine) { out.ok = false; out.error = "engine not attached"; return out; }
        if (!req.swap_one_module.empty() && !req.swap_one_path.empty()) {
            if (!backend || !current_hsaco_dir) {
                out.ok = false;
                out.error = "swap_one unavailable: no backend";
                return out;
            }
            static uint64_t swap_seq = 0;
            const std::string overlay = "/dev/shm/vj_swap_one_" + std::to_string(::getpid()) + "_" + std::to_string(++swap_seq);
            std::string why;
            if (!benchgate::stage_and_gate_swap_one(*current_hsaco_dir, req.swap_one_module,
                                                    req.swap_one_path, overlay, &why)) {
                out.ok = false;
                out.error = "strict gate refused swap_one: " + why;
                return out;
            }
            std::vector<std::string> swapped;
            if (!backend->swap_code(overlay, &swapped, &why)) {
                out.ok = false;
                out.error = "swap_one refused: " + (why.empty() ? std::string("swap failed") : why);
                return out;
            }
            out.swapped = std::move(swapped);
        } else if (!req.hsaco_dir.empty() && current_hsaco_dir &&
            !benchgate::same_dir(*current_hsaco_dir, req.hsaco_dir)) {
            std::vector<std::string> changed;
            std::string why;
            if (!benchgate::verify_and_gate_changed_hsaco(*current_hsaco_dir, req.hsaco_dir, &changed, &why)) {
                out.ok = false;
                out.error = "strict gate refused hsaco_dir: " + why;
                return out;
            }
            if (!backend) {
                out.ok = false;
                out.error = "swap_code unavailable: no backend";
                return out;
            }
            std::vector<std::string> swapped;
            if (!backend->swap_code(req.hsaco_dir, &swapped, &why)) {
                out.ok = false;
                out.error = "swap_code refused: " + (why.empty() ? std::string("swap failed") : why);
                return out;
            }
            *current_hsaco_dir = req.hsaco_dir;
            out.swapped = std::move(swapped);
        }

        serve::GenerateRequest rq;
        rq.model = pack_dir;
        pack_sampling.apply(rq.sampling);
        rq.max_tokens = std::max<int32_t>(1, req.n);
        rq.raw_prompt = req.raw_prompt;
        rq.prompt = req.prompt;
        if (req.s3 == "mtp" && !s3_draft) {
            out.ok = false;
            out.error = "no DSpark proposal in loaded plan";
            return out;
        }
        rq.spec_off = req.s3 == "m1";
        if (req.s3 == "count") {
            out.prompt_tokens = s3_tokenize(rq).size();
            return out;
        }

        std::unique_ptr<ScopedEnvVar> mri_rank, mri_verify, mri_dspark, pmin, profile, fixed_stats;
        if (req.dspark_p_min >= 0) {
            // Single-client server: restore both settings even on generation errors.
            const char* arena = std::getenv("VEGAJET_VRAM_ARENA_GIB");
            const double gib = arena ? std::atof(arena) : 30.2;
            if (!(gib >= 4 && gib <= 30.2)) {
                out.ok = false;
                out.error = "restart with VEGAJET_VRAM_ARENA_GIB=30.2 or lower for DSpark sweep";
                return out;
            }
            char value[32];
            std::snprintf(value, sizeof value, "%.17g", req.dspark_p_min);
            pmin = std::make_unique<ScopedEnvVar>("VEGAJET_DSPARK_P_MIN", value);
            profile = std::make_unique<ScopedEnvVar>("VJ_SPEC_PROF", "1");
            fixed_stats = std::make_unique<ScopedEnvVar>("VJ_DSPARK_FIXED_STATS", "1");
        }
        std::unique_ptr<StderrCapture> capture;
        if (req.mri) {
            mri_rank = std::make_unique<ScopedEnvVar>("VJ_RANK_MRI", "1");
            mri_verify = std::make_unique<ScopedEnvVar>("VJ_DS41_VERIFY_MRI", "1");
            mri_dspark = std::make_unique<ScopedEnvVar>("VJ_DS41_DSPARK_MRI", "1");
        }
        if (req.mri || profile) {
            capture = std::make_unique<StderrCapture>();
            std::string cerr;
            if (!capture->start(&cerr)) {
                std::fprintf(stderr, "[bench-socket] mri capture disabled: %s\n", cerr.c_str());
                capture.reset();
            }
        }

        bundle::Sha256 hasher;
        double total_decode = 0.0, total_prefill = 0.0, total_wall = 0.0;
        uint64_t total_comp = 0, total_bytes = 0, prompt_tokens = 0;
        for (uint32_t run = 0; run < req.sweep && !vj_quiesce_requested(); ++run) {
            if (backend) backend->mark_dispatch_epoch();
            const auto t0 = std::chrono::steady_clock::now();
            serve::GenerateResult res = engine->generate(rq, [&](std::string_view piece) {
                if (!piece.empty()) {
                    hasher.update(reinterpret_cast<const uint8_t*>(piece.data()), piece.size());
                }
                if (req.s3 == "text" || req.s3 == "m1") {
                    constexpr char hex[] = "0123456789abcdef";
                    for (unsigned char c : piece) {
                        out.output_hex += hex[c >> 4];
                        out.output_hex += hex[c & 15];
                    }
                }
                total_bytes += piece.size();
                return serve::SinkResult(true);
            });
            const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (res.finish == serve::FinishReason::Error || !res.error.empty()) {
                out.ok = false;
                out.error = res.error.empty() ? "generate failed" : "generate: " + res.error;
                return out;
            }
            total_wall += wall_ms;
            total_decode += res.decode_ms;
            total_prefill += res.prefill_ms;
            total_comp += res.completion_tokens;
            out.spec_verified += res.spec_verified;
            out.spec_accepted += res.spec_accepted;
            prompt_tokens = res.prompt_tokens;
        }
        (void)mri_rank;
        (void)mri_verify;
        (void)mri_dspark;
        if (capture) {
            const auto lines = capture->finish();
            for (const auto& line : lines) {
                if (req.mri && is_mri_line(line)) out.mri_lines.push_back(line);
                if (profile && (line.rfind("[vegajet] spec_cascade:", 0) == 0 ||
                                line.rfind("[vegajet] spec_prof:", 0) == 0 ||
                                line.rfind("[vegajet] dspark_prof:", 0) == 0 ||
                                line.rfind("[vegajet] dspark confidence schedule:", 0) == 0))
                    out.spec_lines.push_back(line);
            }
        }
        out.ok = true;
        out.decode_ms = total_decode;
        out.prefill_ms = total_prefill;
        out.wall_ms = total_wall;
        out.prompt_tokens = prompt_tokens;
        out.completion_tokens = total_comp;
        out.output_bytes = total_bytes;
        out.tok_s = total_decode > 0.0 ? static_cast<double>(total_comp) * 1000.0 / total_decode : 0.0;
        out.output_sha256 = bundle::to_hex(hasher.finish());
        return out;
    }

    void drain() override {
        if (!backend) return;
        for (uint32_t rank = 0; rank < backend->ranks(); ++rank) {
            std::string one;
            (void)backend->wait(rank, &one);
        }
    }
};

} // namespace

namespace {

}  // namespace

int run_bench(const std::string& cmd, const std::vector<std::string>& args,
              const gpusel::Selection& gpus, const std::string& explicit_spec) {
    vj_install_quiesce_signals();
    std::string model_path, draft, mask_embd, prompt, hsaco_dir, dump_hidden, dump_logits, json_out, dump_tokens;
    std::string layers_arg, tokens_arg, source_arg;  // pack bring-up: --layers LIST, --tokens N|a,b,c, --source DIR
    std::string pack_path;  // VJ-201 --pack: serve pre-packed weight planes (default: repack from the GGUF)
    std::string interactive_fifo, sweep_spec, dump_golden_layers_dir, report_path, compare_golden;
    std::string hw_profile_path, cards_arg, serve_socket_path;
    double idle_timeout_s = 300.0;
    bool interactive = false;
    std::vector<std::string> hsaco;
    uint32_t tp = 1, ctx = 32768;
    bool tp_set = false, ctx_set = false, chunk_set = false, suffix_set = false;
    double max_drop_pct = 2.0, kld_max = 0.02, tmem_max_c = 75.0;  // docs/RIG_POLICY.md HBM hard stop
    double vram_gib = 32.0, reuse = 1.0;
    bool suffix_decode = false;
    bool fr_spec_cli = false;  // --fr-spec given; otherwise VEGAJET_FR_SPEC_ROWS decides
    bool dry_only = false;
    bool bench_ar = false, bench_gemv = false, ar_int8 = false, fuse_router = true, gdn_splitv = true, gdn_splitv8 = false, fuse_back = true, profile_stages = false, force_reject = false, dot8_ab = false, ar_timeline = false, pp_stages = false, ab_no_prepush = false;
    uint32_t back_wgs = 240, gu_dot8_layers = 0, prefill_chunk = 1024, sfx_max = 11, fr_spec = 0, mtp_k = 4, dflash_k = 7, dgp = 3, dgv = 0, pf_gemm = 128, pf_gdn = 1, dot8_scope = 0, dot8_fwht_layers = 0;
    float dflash_p_min = 0.55f, dot8_clip = 1.0f;
    Ds41PackOptions pack_options;
    bool pf_fa2 = true, pf_fa2_fp16 = true, pf_gu = true, prefill_ar_int8 = true, prefill_dot8 = false, dot8_fwht = false, prefill_seq = false, spec_gdn = false, spec_flash = false, zero_tax_catchup = true, gu_grp_verify = false;
    uint32_t pf_moe_iq_lds = 0, pf_moe_iq_lds32 = 0, pf_moe_iq_lds_layer = 0xFFFFFFFFu;
    std::string gdn_dump;
    bool raw_prompt = false;
    PackSampling pack_sampling;
    vegajet::vkcli::Tested::Kernel vk_op = vegajet::vkcli::Tested::Kernel::All;
    bool vk_op_set = false;
    std::string prompt_shadow;  // --prompt under --backend vulkan: rejected, never silently ignored
    int decode_n = 32;
    std::vector<double> bws;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto next = [&]() -> std::string { return i + 1 < args.size() ? args[++i] : std::string(); };
        if (a == "--help" || a == "-h") { usage(cmd.c_str()); return 0; }
        else if (a == "--tp" || a == "--ctx") {
            uint32_t& n = a == "--tp" ? tp : ctx;
            if (!ds41_policy::number(next(), n) || !n) {
                std::fprintf(stderr, "%s needs a positive integer\n", a.c_str());
                return 2;
            }
            (a == "--tp" ? tp_set : ctx_set) = true;
        }
        else if (a == "--vram-gib") vram_gib = std::atof(next().c_str());
        else if (a == "--reuse") reuse = std::atof(next().c_str());
        else if (a == "--draft" || a == "--draft-model") draft = next();
        else if (a == "--pack") { pack_path = next(); if (pack_path.empty() || pack_path[0] == '-') { std::fprintf(stderr, "--pack needs a .vjpack file\n"); return 2; } }
        else if (a == "--mask-embedding") mask_embd = next();
        else if (a == "--dflash-k") { const int v = std::atoi(next().c_str()); if (v < 1 || v > 15) { std::fprintf(stderr, "--dflash-k takes 1..15\n"); return 2; } dflash_k = static_cast<uint32_t>(v); }
        else if (a == "--dflash-p-min") dflash_p_min = static_cast<float>(std::atof(next().c_str()));
        else if (a == "--dspark-p-min") {
            pack_options.dspark_p_min = next();
            if (!ds41_policy::probability(pack_options.dspark_p_min)) {
                std::fprintf(stderr, "--dspark-p-min takes 0..1 (0 disables)\n");
                return 2;
            }
        }
        else if (a == "--hsaco") hsaco.push_back(next());
        else if (a == "--hsaco-dir") hsaco_dir = next();
        else if (a == "--suffix-decode") { suffix_decode = true; suffix_set = true; }
        else if (a == "--dry-run") dry_only = true;
        else if (a == "--bench-ar") bench_ar = true;
        else if (a == "--bench-gemv") bench_gemv = true;
        else if (a == "--fuse-router") fuse_router = true;
        else if (a == "--gdn-splitv") gdn_splitv = true;
        else if (a == "--gdn-splitv8") gdn_splitv8 = true;
        else if (a == "--no-gdn-splitv8") gdn_splitv8 = false;
        else if (a == "--no-fuse-router") fuse_router = false;
        else if (a == "--fuse-back") fuse_back = true;
        else if (a == "--no-fuse-back") fuse_back = false;
        else if (a == "--profile-stages") profile_stages = true;
        else if (a == "--spec-force-reject") force_reject = true;
        else if (a == "--dot8-ab") dot8_ab = true;
        else if (a == "--ar-timeline") ar_timeline = true;
        else if (a == "--pp-stages") pp_stages = true;
        else if (a == "--gdn-state-dump") gdn_dump = next();
        else if (a == "--prefill-seq") prefill_seq = true;
        else if (a == "--pf-fa2") pf_fa2 = true;
        else if (a == "--pf-fa2-fp16") { pf_fa2 = true; pf_fa2_fp16 = true; }
        else if (a == "--pf-gu-tiled") pf_gu = true;
        else if (a == "--prefill-ar-int8") prefill_ar_int8 = true;
        else if (a == "--no-fast-prefill") { pack_options.no_fast_prefill = true; prefill_chunk = 128; pf_fa2 = false; pf_fa2_fp16 = false; pf_gemm = 0; pf_gdn = 0; pf_gu = false; dgp = 1; prefill_ar_int8 = false; }
        else if (a == "--ab-no-prepush") ab_no_prepush = true;
        else if (a == "--prefill-dot8") prefill_dot8 = true;
        else if (a == "--pf-moe-iq-lds") { const int v = std::atoi(next().c_str()); if (v < 0 || v > 2) { std::fprintf(stderr, "--pf-moe-iq-lds takes 0, 1 or 2\n"); return 2; } pf_moe_iq_lds = static_cast<uint32_t>(v); }
        else if (a == "--pf-moe-iq-lds32") { const int v = std::atoi(next().c_str()); if (v < 0 || v > 2) { std::fprintf(stderr, "--pf-moe-iq-lds32 takes 0, 1 or 2\n"); return 2; } pf_moe_iq_lds32 = static_cast<uint32_t>(v); }
        else if (a == "--pf-moe-iq-lds-layer") { const int v = std::atoi(next().c_str()); if (v < 0 || v > 63) { std::fprintf(stderr, "--pf-moe-iq-lds-layer takes 0..63 (omit for every MoE layer)\n"); return 2; } pf_moe_iq_lds_layer = static_cast<uint32_t>(v); }
        else if (a == "--dot8-scope") dot8_scope = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (a == "--dot8-clip") dot8_clip = static_cast<float>(std::atof(next().c_str()));
        else if (a == "--dot8-fwht") dot8_fwht = true;
        else if (a == "--no-dot8-fwht") dot8_fwht = false;
        else if (a == "--dot8-fwht-layers") dot8_fwht_layers = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (a == "--spec-gdn") spec_gdn = true;
        else if (a == "--spec-flash") spec_flash = true;
        else if (a == "--zero-tax-catchup") zero_tax_catchup = true;
        else if (a == "--no-zero-tax-catchup") zero_tax_catchup = false;
        else if (a == "--gu-grp-verify") gu_grp_verify = true;
        else if (a == "--fr-spec") { const int v = std::atoi(next().c_str()); if (v < 0 || (v != 0 && (v % 512 != 0 || v > 131072))) { std::fprintf(stderr, "--fr-spec takes 0 or a multiple of 512 up to 131072 (e.g. 32768, 65536)\n"); return 2; } fr_spec = static_cast<uint32_t>(v); fr_spec_cli = true; }
        else if (a == "--mtp-k") { const int v = std::atoi(next().c_str()); if (v < 1 || v > 6) { std::fprintf(stderr, "--mtp-k takes 1..6\n"); return 2; } mtp_k = static_cast<uint32_t>(v); }
        else if (a == "--prefill-chunk") { const int v = std::atoi(next().c_str()); if (v != 128 && v != 256 && v != 512 && v != 1024) { std::fprintf(stderr, "--prefill-chunk takes 128, 256, 512 or 1024\n"); return 2; } prefill_chunk = static_cast<uint32_t>(v); chunk_set = true; }
        else if (a == "--gu-dot8-layers") { const int v = std::atoi(next().c_str()); if (v < 0 || v > 48) { std::fprintf(stderr, "--gu-dot8-layers takes 0..48\n"); return 2; } gu_dot8_layers = static_cast<uint32_t>(v); }
        else if (a == "--pf-gemm") { const int v = std::atoi(next().c_str()); if (v != 0 && v != 64 && v != 128) { std::fprintf(stderr, "--pf-gemm takes 0, 64 or 128\n"); return 2; } pf_gemm = static_cast<uint32_t>(v); }
        else if (a == "--pf-gdn") { const int v = std::atoi(next().c_str()); if (v < 0 || v > 2) { std::fprintf(stderr, "--pf-gdn takes 0, 1 or 2\n"); return 2; } pf_gdn = static_cast<uint32_t>(v); }
        else if (a == "--down-grp-prefill" || a == "--down-grp-verify") {
            const int v = std::atoi(next().c_str());
            const int vmax = (a == "--down-grp-prefill") ? 3 : 2;
            if (v < 0 || v > vmax) { std::fprintf(stderr, "%s takes 0 (per-token), 1 (grouped exact), 2 (grouped fast)%s\n", a.c_str(), vmax == 3 ? " or 3 (LDS-tiled)" : ""); return 2; }
            (a == "--down-grp-prefill" ? dgp : dgv) = static_cast<uint32_t>(v);
        }
        else if (a == "--suffix-max-draft") { const int v = std::atoi(next().c_str()); if (v < 1 || v > 15) { std::fprintf(stderr, "--suffix-max-draft takes 1..15\n"); return 2; } sfx_max = static_cast<uint32_t>(v); }
        else if (a == "--dump-hidden") dump_hidden = next();
        else if (a == "--layers") layers_arg = next();
        else if (a == "--tokens") tokens_arg = next();
        else if (a == "--source") source_arg = next();
        else if (a == "--dump-logits") dump_logits = next();
        else if (a == "--dump-tokens") { dump_tokens = next(); if (dump_tokens.empty() || dump_tokens[0] == '-') { std::fprintf(stderr, "--dump-tokens needs a file\n"); return 2; } }
        else if (a == "--interactive") interactive = true;
        else if (a == "--interactive-fifo") { interactive = true; interactive_fifo = next(); }
        else if (a == "--sweep") sweep_spec = next();
        else if (a == "--arena-gib") {
            const std::string v = next();
            char* end = nullptr;
            const double gib = std::strtod(v.c_str(), &end);
            if (!end || *end || !(gib >= 4 && gib <= 30.2) ||
                ::setenv("VEGAJET_VRAM_ARENA_GIB", v.c_str(), 1) != 0) {
                std::fprintf(stderr, "--arena-gib requires 4..30.2 GiB per GPU\n");
                return 2;
            }
        }
        else if (a == "--serve-socket") {
            serve_socket_path = next();
            if (serve_socket_path.empty() || serve_socket_path[0] == '-') {
                std::fprintf(stderr, "--serve-socket needs a Unix socket path\n");
                return 2;
            }
        }
        else if (a == "--idle-timeout") {
            const std::string v = next();
            char* end = nullptr;
            errno = 0;
            const double d = std::strtod(v.c_str(), &end);
            if (v.empty() || errno != 0 || !end || *end != '\0' || !std::isfinite(d) || d <= 0.0) {
                std::fprintf(stderr, "--idle-timeout takes a positive number of seconds\n");
                return 2;
            }
            idle_timeout_s = d;
        }
        else if (a == "--dump-golden-layers") dump_golden_layers_dir = next();
        else if (a == "--back-wgs") { const int v = std::atoi(next().c_str()); if (v < 1 || v > 240) { std::fprintf(stderr, "--back-wgs takes 1..240\n"); return 2; } back_wgs = static_cast<uint32_t>(v); }
        else if (a == "--no-gdn-splitv") gdn_splitv = false;
        else if (a == "--gdn-splitv8") gdn_splitv8 = true;
        else if (a == "--no-gdn-splitv8") gdn_splitv8 = false;
        else if (a == "--ar-wire") { const std::string w = next(); if (w != "int8" && w != "fp16") { std::fprintf(stderr, "--ar-wire takes fp16|int8\n"); return 2; } ar_int8 = (w == "int8"); }
        else if (a == "--n-predict" || a == "-n") decode_n = std::atoi(next().c_str());
        else if (a == "--raw") raw_prompt = true;
        else if (a == "--presence-penalty" || a == "--presence-window") {
            if (!pack_sampling.parse(a, next())) { std::fprintf(stderr, "invalid value for %s\n", a.c_str()); return 2; }
        }
        else if (a == "--prompt") { prompt = next(); prompt_shadow = prompt; }
        else if (a == "--backend") next();  // resolved in cli/main.cpp and exported as VEGAJET_BACKEND
        else if (a.rfind("--backend=", 0) == 0) { /* ditto */ }
        else if (a == "--json-out") { json_out = next(); if (json_out.empty() || json_out[0] == '-') { std::fprintf(stderr, "--json-out needs a file\n"); return 2; } }
        else if (a == "--hw-profile") { hw_profile_path = next(); if (hw_profile_path.empty() || hw_profile_path[0] == '-') { std::fprintf(stderr, "--hw-profile needs a file\n"); return 2; } }
        else if (a == "--cards") { cards_arg = next(); if (cards_arg.empty() || cards_arg[0] == '-') { std::fprintf(stderr, "--cards needs a GPU selection spec\n"); return 2; } }
        else if (a == "--op") {
            const std::string name = next();
            const auto kernel = vegajet::vkcli::parse_kernel(name);
            if (!kernel) {
                std::fprintf(stderr, "%s\n",
                             err::line("VJ-E0035", cmd + ": --op takes one of " + vegajet::vkcli::supported_list() +
                                                       " (got \"" + name + "\")").c_str());
                return 2;
            }
            vk_op = *kernel;
            vk_op_set = true;
        }
        else if (a == "--report") { report_path = next(); if (report_path.empty() || report_path[0] == '-') { std::fprintf(stderr, "--report needs a file\n"); return 2; } }
        else if (a == "--compare") { compare_golden = next(); if (compare_golden.empty() || compare_golden[0] == '-') { std::fprintf(stderr, "--compare needs a GOLDEN scorecard and a CANDIDATE\n"); return 2; } }
        else if (a == "--max-drop") max_drop_pct = std::atof(next().c_str());
        else if (a == "--kld-max") kld_max = std::atof(next().c_str());
        else if (a == "--tmem-max") tmem_max_c = std::atof(next().c_str());
        else if (a == "--bw-gbs") {
            std::string s = next();
            for (size_t p = 0; p < s.size();) {
                size_t q = s.find(',', p);
                bws.push_back(std::atof(s.substr(p, q - p).c_str()));
                p = q == std::string::npos ? s.size() : q + 1;
            }
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "%s\n", err::line("VJ-E0035", cmd + ": unknown option " + a).c_str());
            return 2;
        }
        else model_path = a;
    }
    if ((!json_out.empty() || !report_path.empty()) && (interactive || !sweep_spec.empty())) {
        std::fprintf(stderr, "--json-out/--report record one configuration: not with --interactive / --interactive-fifo / --sweep "
                             "(run one bench per variant)\n");
        return 2;
    }
    if (!dump_tokens.empty() && (interactive || !sweep_spec.empty())) {
        std::fprintf(stderr, "--dump-tokens records one token sequence: not with --interactive / --interactive-fifo / --sweep "
                             "(run one bench --dump-tokens per variant)\n");
        return 2;
    }
    if (!compare_golden.empty()) {
        if (model_path.empty()) {
            std::fprintf(stderr, "%s\n",
                         err::line("VJ-E0047", "--compare needs a CANDIDATE: vegajet bench --compare GOLDEN CANDIDATE")
                             .c_str());
            return 2;
        }
        auto read_card = [](const std::string& path, benchjson::Record& r) -> std::string {
            std::ifstream in(path, std::ios::binary);
            if (!in) return "cannot open " + path;
            const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            std::string why;
            if (!benchjson::from_json(text, r, &why)) return path + ": " + why;
            return {};
        };
        benchjson::Record base, cand;
        std::string why = read_card(compare_golden, base);
        if (why.empty()) why = read_card(model_path, cand);
        if (!why.empty()) { std::fprintf(stderr, "%s\n", err::line("VJ-E0047", "--compare: " + why).c_str()); return 1; }
        benchjson::CompareLimits limits;
        limits.max_drop_pct = max_drop_pct;
        limits.kld_max = kld_max;
        limits.tmem_max_c = tmem_max_c;
        const benchjson::Comparison cmp = benchjson::compare(base, cand, limits);
        std::printf("%s", cmp.text().c_str());
        if (!report_path.empty()) {
            std::ofstream out(report_path, std::ios::binary | std::ios::trunc);
            out << cmp.to_json() << '\n';
            if (!out) { std::fprintf(stderr, "%s\n", err::line("VJ-E0047", "--report: cannot write " + report_path).c_str()); return 1; }
            std::printf("  compare json: %s\n", report_path.c_str());
        }
        return cmp.ok ? 0 : 1;
    }
    if (bench_ar) {
        if (!kfd::Runtime::compiled_with_gpu()) { std::fprintf(stderr, "%s\n", err::line("VJ-E0018", "--bench-ar").c_str()); return 3; }
        const auto before = kfd::Device::release_refusal_count();
        const int rc = ornith::run_ornith_ar_bench(hsaco_dir);
        if (kfd::Device::teardown_verified(before)) return rc;
        std::fprintf(stderr, "GPU teardown unverified; benchmark result rejected\n");
        return 3;
    }
    if (bench_gemv) {
        if (!kfd::Runtime::compiled_with_gpu()) { std::fprintf(stderr, "%s\n", err::line("VJ-E0018", "--bench-gemv").c_str()); return 3; }
        const auto before = kfd::Device::release_refusal_count();
        const int rc = ornith::run_ornith_gemv_ab_bench(hsaco_dir);
        if (kfd::Device::teardown_verified(before)) return rc;
        std::fprintf(stderr, "GPU teardown unverified; benchmark result rejected\n");
        return 3;
    }
    if (!json_out.empty() && !report_path.empty()) {
        std::fprintf(stderr, "--report already writes the scorecard: drop --json-out\n");
        return 2;
    }

    // --backend vulkan: the VJ-309 backend runs kernels on host-visible buffers, not a model. The flag
    // was resolved in cli/main.cpp against the FeatureRegistry and exported as VEGAJET_BACKEND
    // ("vulkan" only when it resolved available; anything else already failed with a VJ-E code), and the
    // loaders below stop here instead of constructing kfd::Runtime, so nothing can fall through to KFD.
    const bool vulkan_backend = [] {
        const char* env = std::getenv("VEGAJET_BACKEND");
        return env != nullptr && std::string(env) == "vulkan";
    }();
    if (vulkan_backend) {
        if (bench_ar || bench_gemv) {
            std::fprintf(stderr, "%s\n",
                         err::line("VJ-E0019", std::string(cmd) + " --backend vulkan: --bench-ar / --bench-gemv are "
                                                       "KFD micro-benchmarks; the Vulkan path takes --op <REGISTER>").c_str());
            return 2;
        }
        if (!dry_only && !prompt_shadow.empty()) {
            std::fprintf(stderr, "%s\n",
                         err::line("VJ-E0019", std::string(cmd) + " --backend vulkan: no model runner on Vulkan yet "
                                                       "(C309-6/-7), so --prompt has nothing to run; the Vulkan path "
                                                       "takes --op <REGISTER>").c_str());
            return 2;
        }
        if (!dry_only && !model_path.empty()) {
            std::fprintf(stderr, "%s\n",
                         err::line("VJ-E0019", std::string(cmd) + " --backend vulkan takes no model: the backend runs "
                                                       "VJ-309 kernels on generated fixtures only, named by --op "
                                                       "<REGISTER>").c_str());
            return 2;
        }
    }
    if (vk_op_set && !vulkan_backend && !dry_only) {
        std::fprintf(stderr, "%s\n",
                     err::line("VJ-E0035", std::string(cmd) + ": --op needs --backend vulkan").c_str());
        return 2;
    }
    if (vulkan_backend && !dry_only) return vk_register(vk_op, std::string(cmd) + " --backend vulkan");
    if ((model_path.empty() && pack_path.empty()) || tp == 0) { usage(cmd.c_str()); return 2; }

    // --cards is the bench spelling of an explicit GPU selection. Resolve it
    // before the pack early return so planning and runtime see the same set.
    auto selected = gpus;
    if (!cards_arg.empty()) {
        std::string why;
        if (!gpusel::parse(cards_arg, selected, &why)) {
            std::fprintf(stderr, "[vegajet] invalid --cards %s: %s\n", cards_arg.c_str(), why.c_str());
            return 2;
        }
        setenv(gpusel::kEnvVar, cards_arg.c_str(), 1);
    }

    // A converted pack directory (pack.json + pack.idx + payload shards): opened, planned and validated on the CPU by
    // core/ds41_bringup. `--pack <dir>` and a positional <dir> are the same thing.
    {
        const std::string pdir = !pack_path.empty() && bringup::is_pack_dir(pack_path) ? pack_path : model_path;
        if (pack_sampling.penalty && !bringup::is_pack_dir(pdir)) {
            std::fprintf(stderr, "presence sampling needs a DS4.1 pack\n");
            return 2;
        }
        if (bringup::is_pack_dir(pdir)) {
            vjpack::manifest::Manifest manifest;
            std::string manifest_error;
            if (manifest.load(pdir, &manifest_error) && manifest.arch == "deepseek_v41") {
                pack_options.tp = tp_set ? tp : 0;
                pack_options.ctx = ctx_set ? ctx : 0;
                pack_options.explicit_spec = explicit_spec;
                pack_options.host_logits = pack_sampling.needs_host_logits();
                pack_options.dump_logits = !dump_logits.empty();
                Ds41PackPolicy policy;
                if (!configure_ds41_pack(pdir, selected, dry_only, pack_options, policy)) return 2;
                tp = policy.tp;
                ctx = policy.ctx;
            }
            bringup::Options bo;
            bo.tp = tp;
            bo.source_dir = source_arg;
            bo.dump_hidden = dump_hidden;
            bo.dump_logits = dump_logits;
            if (!layers_arg.empty()) bo.layers = layers_arg;
            if (!tokens_arg.empty() && tokens_arg.find_first_not_of("0123456789") == std::string::npos) decode_n = std::atoi(tokens_arg.c_str());
            bringup::Result r;
            int prc = bringup::run_dry(pdir, bo, stdout, &r);
            if (std::string shape; prc == 0) {  // the raw plan of VJ_DS41_DUAL_PLAN_RAW=1 is lowered separately: same guard as at the start
                if (!vmengine::ds41_dual_raw_dry_run(pdir, bo.tp, &shape)) prc = 1;
                if (!shape.empty()) std::printf("  raw plan: %s: %s\n", prc ? "FAIL" : "PASS", shape.c_str());
            }
            if (prc != 0 || (dry_only && !std::getenv("VJ_PROMPT_IDS"))) return prc;
            // Real pack execution: build the universal Executor bound to the pack (canonical blk.<N>.<role> TensorSpecs,
            // Description, FormatDecision), resolve the truncated-tensor overrides, attach a KFD VmEngine carrying
            // the lowered TokenPlan as plan_override, and drive generate() for --n-predict tokens (repeated by --sweep).
            std::string perr;
            std::vector<int32_t> forced_ids;  // VJ_PROMPT_IDS wins over --prompt; checked before anything touches a device
            if (const char* env = std::getenv("VJ_PROMPT_IDS")) {
                if (!parse_prompt_ids(env, r.dims.vocab, &forced_ids, &perr)) {
                    std::fprintf(stderr, "VJ_PROMPT_IDS: %s\n", perr.c_str());
                    return 2;
                }
                std::fprintf(stderr, "[vegajet] VJ_PROMPT_IDS: %zu prompt ids, --prompt and the tokenizer's BOS are not used\n", forced_ids.size());
            }
            if (dry_only) return prc;  // the ids were validated against the checkpoint's vocabulary, nothing else to do
            std::vector<bringup::SourceTensor> overrides;
            if (!bringup::resolve_source_overrides(r, &overrides, &perr)) {
                std::fprintf(stderr, "pack source overrides: %s\n", perr.c_str());
                return 3;
            }
            auto ex = bringup::build_executor(r, overrides, &perr);
            if (!ex) {
                std::fprintf(stderr, "pack executor: %s\n", perr.c_str());
                return 3;
            }
            bpe::Tokenizer pack_tok;
            const bool is_ds41_chat = r.manifest.arch == "deepseek_v41";
            std::string tok_dir;
            const bool have_tok = is_ds41_chat ? load_ds41_tokenizer(r, pack_tok, tok_dir, perr)
                                               : bpe::load_pack_tokenizer(r.source_dir, r.manifest.arch, pack_tok, &perr);
            if (!have_tok && is_ds41_chat && forced_ids.empty()) {
                std::fprintf(stderr, "[vegajet] pack tokenizer: %s\n", perr.c_str());
                return 1;
            }
            if (!have_tok) std::fprintf(stderr, "[vegajet] pack tokenizer: %s; using byte fallback\n", perr.c_str());
            vmengine::Options vopt;
            vopt.tp = tp;
            vopt.dp = 1;
            vopt.ctx = std::max<uint32_t>(ctx, 64u);
            vopt.max_batch_slots = 1;
            vopt.eos = have_tok ? pack_tok.eos() : 1;
            if (have_tok) vopt.stop = pack_tok.eog();
            vopt.plan_override = std::make_shared<const vmplan::TokenPlan>(r.plan);
            vopt.ds41_engram_sources = r.engram_sources;
            vopt.ds41_engram_tables = r.engram_tables_path;
            vopt.dump_hidden_path = dump_hidden;
            vopt.dump_logits_path = dump_logits;
            for (const auto& ov : overrides) vopt.source_overrides[ov.name] = ov.bytes;
            vopt.tokenize = [have_tok, &pack_tok, raw_prompt, forced_ids, is_ds41_chat](const serve::GenerateRequest& rq) {
                if (!forced_ids.empty()) return forced_ids;
                if (have_tok && is_ds41_chat && !raw_prompt && !rq.raw_prompt) {
                    serve::GenerateRequest chat = rq;
                    chat.messages.push_back({"user", rq.prompt});
                    return ds41chat::tokenize(pack_tok, chat, false);
                }
                const std::string text = raw_prompt || rq.raw_prompt
                    ? rq.prompt
                    : (is_ds41_chat
                        ? std::string("<｜User｜>") + rq.prompt + "<｜Assistant｜></think>"
                        : std::string("User: ") + rq.prompt + "\nAssistant:");
                if (!have_tok) {
                    std::vector<int32_t> ids;
                    for (unsigned char c : text) ids.push_back(static_cast<int32_t>(c));
                    if (ids.empty()) ids.push_back(0);
                    return ids;
                }
                return pack_tok.encode(text, pack_tok.add_bos());
            };
            vopt.detokenize = [have_tok, &pack_tok](int32_t id) -> std::string {
                if (!have_tok) return id >= 32 && id < 127 ? std::string(1, static_cast<char>(id)) : std::string();
                return pack_tok.token_bytes(id);
            };
            std::string hs = hsaco_dir;
            if (hs.empty()) if (const char* env = std::getenv("VEGAJET_HSACO_DIR")) hs = env;
            std::shared_ptr<vmengine::Backend> pack_backend;
            if (!serve_socket_path.empty()) {
                // Load-once hot-code server: keep the backend, record load dispatches BEFORE VmEngine::create
                // loads weights, so swap_code() can gate and hot-swap .hsaco modules under resident VRAM.
                std::string be_why;
                pack_backend = vmengine::open_kfd_backend(vopt.tp * vopt.dp, hs, &be_why, vopt.plan_override.get());
                if (!pack_backend) {
                    std::fprintf(stderr, "pack backend attach failed: %s\n", be_why.c_str());
                    return 3;
                }
                pack_backend->track_load_dispatches();
            }
            std::string attach_why;
            auto engine = vmengine::make_factory(vopt, pack_backend, hs)(*ex, &attach_why);
            if (!engine) {
                std::fprintf(stderr, "pack engine attach failed: %s\n", attach_why.c_str());
                return 3;
            }
            if (!serve_socket_path.empty()) {
                std::string current_hsaco_dir = kfd::resolve_hsaco_dir(hs);
                benchsock::ServeOptions sop;
                sop.socket_path = serve_socket_path;
                sop.idle_timeout_s = idle_timeout_s;
                int src = 0;
                {
                    SocketEvalSession session;
                    session.engine = engine.get();
                    session.pack_sampling = pack_sampling;
                    if (have_tok && forced_ids.empty() && !raw_prompt && is_ds41_chat)
                        session.s3_tokenize = vopt.tokenize;
                    for (const auto& launch : r.plan.launches) {
                        session.s3_packed |= launch.attrs.count("ikey_fmt") != 0;
                        session.s3_draft |= launch.attrs.count("draft_only") != 0;
                    }
                    session.backend = pack_backend;
                    session.current_hsaco_dir = &current_hsaco_dir;
                    session.pack_dir = pdir;
                    session.arch_name = r.manifest.arch.empty() ? "deepseek_v41" : r.manifest.arch;
                    session.is_loaded = true;
                    session.is_mock = false;
                    src = benchsock::serve_unix_socket(session, sop);
                }
                // Clean lease teardown: drain (already done in serve), release engine/VRAM, then exit cleanly.
                engine.reset();
                pack_backend.reset();
                return src;
            }
            if (!dump_logits.empty()) {
                // Held-out full-vocab VJLG v1 logits for eval/kld.py (same 4 built-in prompts as the Ornith
                // --dump-logits gate when no explicit prompt / VJ_PROMPT_IDS is supplied; one dump row per prefill).
                static const char* const kHeldout[4] = {
                    "The architecture of modern high-bandwidth memory subsystems balances channel width, bank parallelism, "
                    "and row-buffer locality across multiple stacked DRAM dies. When designing a custom GPU matrix engine "
                    "for quantized transformer inference, minimizing register pressure while maintaining four resident "
                    "wavefronts per SIMD is essential for hiding global memory latency. ",
                    "def merge_sorted_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
                    "    if not intervals:\n"
                    "        return []\n"
                    "    intervals.sort(key=lambda pair: (pair[0], pair[1]))\n"
                    "    merged = [intervals[0]]\n"
                    "    for start, end in intervals[1:]:\n"
                    "        if start <= merged[-1][1]:\n"
                    "            merged[-1] = (merged[-1][0], max(merged[-1][1], end))\n"
                    "        else:\n"
                    "            merged.append((start, end))\n"
                    "    return merged\n",
                    "Theorem: Let A be a real symmetric positive-definite n x n matrix and let b be a vector in R^n. "
                    "The conjugate gradient method generates mutually A-conjugate search directions p_0, p_1, ..., p_{k-1} "
                    "and minimizes the quadratic functional f(x) = 0.5 x^T A x - b^T x over the Krylov subspace K_k(A, r_0). "
                    "Therefore, in exact arithmetic, the solution is reached in at most ",
                    "In distributed systems, consensus protocols such as Raft separate leader election, log replication, "
                    "and safety into distinct subproblems. Each server operates in one of three states: leader, follower, "
                    "or candidate. Time is divided into terms of arbitrary length, numbered with consecutive integers. "
                    "When a follower receives no heartbeat within its election timeout, it increments its current term and "};
                std::vector<serve::GenerateRequest> heldout;
                if (!forced_ids.empty() || !prompt.empty()) {
                    serve::GenerateRequest rq;
                    rq.model = pdir;
                    rq.max_tokens = 0;
                    rq.raw_prompt = raw_prompt;
                    rq.prompt = prompt;
                    heldout.push_back(std::move(rq));
                } else {
                    for (const char* text : kHeldout) {
                        serve::GenerateRequest rq;
                        rq.model = pdir;
                        rq.max_tokens = 0;
                        rq.raw_prompt = true;
                        rq.prompt = text;
                        heldout.push_back(std::move(rq));
                    }
                }
                int rc = 0;
                for (const auto& rq : heldout) {
                    if (vj_quiesce_requested()) break;
                    const serve::GenerateResult res = engine->generate(rq, [](std::string_view) {
                        return serve::SinkResult(true);
                    });
                    if (res.finish == serve::FinishReason::Error) {
                        std::fprintf(stderr, "pack dump-logits: %s\n", res.error.c_str());
                        rc = 3;
                        break;
                    }
                }
                if (rc == 0) {
                    std::string lerr;
                    auto* vm = dynamic_cast<vmengine::VmEngine*>(engine.get());
                    if (!vm) {
                        std::fprintf(stderr, "pack dump-logits: engine is not a VmEngine\n");
                        rc = 3;
                    } else if (!vm->flush_logits_dump(&lerr)) {
                        std::fprintf(stderr, "pack dump-logits: %s\n", lerr.c_str());
                        rc = 3;
                    } else {
                        std::fprintf(stderr, "[vegajet] --dump-logits -> %s (VJLG v1, %zu position(s))\n",
                                     dump_logits.c_str(), heldout.size());
                    }
                }
                engine.reset();
                pack_backend.reset();
                return rc;
            }
            uint32_t sweep_runs = 1;
            if (!sweep_spec.empty()) {
                if (sweep_spec.find_first_not_of("0123456789") == std::string::npos)
                    sweep_runs = std::max<uint32_t>(1u, static_cast<uint32_t>(std::atoi(sweep_spec.c_str())));
                else
                    std::fprintf(stderr, "[vegajet] pack --sweep: treating non-numeric spec '%s' as one run\n",
                                 sweep_spec.c_str());
            }
            if (prompt.empty()) prompt = "The capital of France is";
            serve::GenerateRequest rq;
            rq.model = pdir;
            pack_sampling.apply(rq.sampling);
            rq.max_tokens = std::max<int32_t>(1, decode_n);
            rq.raw_prompt = raw_prompt;
            rq.prompt = prompt;
            int rc = 0;
            for (uint32_t run = 0; run < sweep_runs && !vj_quiesce_requested(); ++run) {
                const auto t0 = std::chrono::steady_clock::now();
                size_t chars = 0;
                serve::GenerateResult res = engine->generate(rq, [&](std::string_view piece) {
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    chars += piece.size();
                    return serve::SinkResult(true);
                });
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::fputc('\n', stdout);
                if (res.finish == serve::FinishReason::LoopDetected)
                    std::fprintf(stderr, "[vegajet] finish_reason=loop_detected\n");
                if (res.finish == serve::FinishReason::Error) {
                    std::fprintf(stderr, "pack generate: %s\n", res.error.c_str());
                    rc = 3;
                    break;
                }
                const double tps = res.decode_ms > 0.0
                                       ? (static_cast<double>(res.completion_tokens) * 1000.0 / res.decode_ms) : 0.0;
                std::fprintf(stderr,
                             "[vegajet] pack run %u: %u prompt + %u generated, wall %.1f ms (prefill %.1f, decode %.1f, "
                             "%.2f tok/s), %zu bytes\n",
                             run, res.prompt_tokens, res.completion_tokens, ms, res.prefill_ms, res.decode_ms, tps, chars);
            }
            return rc;
        }
    }
    if (!serve_socket_path.empty()) {
        std::fprintf(stderr, "%s\n", err::line("VJ-E0035", cmd + ": --serve-socket requires a converted pack directory").c_str());
        return 2;
    }
    if (model_path.empty()) { usage(cmd.c_str()); return 2; }

    GgufFile f;
    if (!f.open(model_path)) { std::fprintf(stderr, "%s\n", err::line("VJ-E0048", f.error()).c_str()); return 1; }
    std::string err;
    auto model = ModelRegistry::instance().create_for(f, &err);
    if (!model) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    // Auto defaults: hardware profile + RAM + GGUF metadata through the planner. A flag (or VEGAJET_TP/CTX/BATCH/
    // KV/SPEC) wins; the planner only fills what the user left open, and --dry-run explains every field.
    autodef::Decision defaults;
    std::string hw_profile_source = "default";
    {
        if (!hw_profile_path.empty()) setenv(hw::kForcedProfileEnv, hw_profile_path.c_str(), 1);
        planning::ModelBudget budget;
        bool have_model = false;
        try {
            budget = planreport::model_budget(f);
            have_model = true;
        } catch (const Error& e) {
            std::fprintf(stderr, "[vegajet] auto defaults: %s (falling back to card/RAM defaults)\n", e.what());
        }
        std::string hw_why;
        bool hw_ok = true;
        const hw::Profile profile = autodef::resolve_profile(hw_profile_path, &hw_profile_source, &hw_why, &hw_ok);
        if (!hw_ok) {
            std::fprintf(stderr, "[vegajet] error: %s\n", hw_why.c_str());
            return 1;
        }
        if (dry_only) std::printf("  hardware profile (%s): %s\n", hw_profile_source.c_str(), hw_why.c_str());
        autodef::Explicit ex;
        if (tp_set) ex.tp = tp;
        if (ctx_set) ex.ctx = ctx;
        if (chunk_set) ex.batch = prefill_chunk;
        if (suffix_set) ex.spec = std::string("suffix");
        defaults = autodef::pick(autodef::Mode::Bench, profile, autodef::host_ram_gb(), have_model ? &budget : nullptr, ex);
        if (!tp_set) tp = defaults.tp;
        if (!ctx_set) ctx = defaults.ctx;
        if (!chunk_set) prefill_chunk = defaults.batch;
        if (!suffix_set && defaults.spec == "suffix") suffix_decode = true;
        if (dry_only) std::printf("  auto defaults (profile + RAM + GGUF metadata + planner):\n%s\n", autodef::format(defaults).c_str());
    }
    // The Ornith GPU engine runs tensor-parallel over every GPU the runtime can see (TP = visible count), so
    // `--tp N` alone does not limit it: on a 3-card rig `bench --tp 2` ran TP=3 and recorded tp=2. With no
    // explicit selection (--gpu / --cards / VJ_GPU_DEVICES unset or "all"), pin the selection to the first N cards;
    // an explicit selection of a different size is reported, not overridden, and recorded in actual_tp.
    uint32_t actual_tp = tp;
    std::string cards_selected = "all";
    {
        const char* env_sel = std::getenv(gpusel::kEnvVar);
        gpusel::Selection cur;
        std::string why;
        const bool have_env = (env_sel != nullptr && env_sel[0] != '\0');
        const bool parsed_ok = have_env && gpusel::parse(env_sel, cur, &why);
        if (!dry_only && tp > 0) {
            if (!have_env || (parsed_ok && cur.all)) {
                const std::string pinned = tp == 1 ? std::string("0") : "0-" + std::to_string(tp - 1);
                setenv(gpusel::kEnvVar, pinned.c_str(), 1);
                cards_selected = pinned;
                actual_tp = tp;
                std::printf("[vegajet] --tp %u: using GPUs %s (set --gpu/--cards or VJ_GPU_DEVICES to choose others)\n",
                            tp, pinned.c_str());
            } else if (parsed_ok && !cur.all) {
                cards_selected = env_sel;
                actual_tp = static_cast<uint32_t>(cur.indices.size());
                if (actual_tp != tp) {
                    std::fprintf(stderr, "[vegajet] warning: GPU selection %s has %u GPU(s) but --tp is %u; the engine runs "
                                         "on the selected GPUs (actual_tp=%u)\n",
                                 env_sel, actual_tp, tp, actual_tp);
                }
            }
        } else {
            if (parsed_ok && !cur.all) {
                cards_selected = env_sel;
                actual_tp = static_cast<uint32_t>(cur.indices.size());
            } else if (have_env) {
                cards_selected = env_sel;
            }
        }
    }
    LoadOptions opt;
    opt.gpus.assign(tp, GpuTarget{60, 800.0, 1.725, static_cast<uint64_t>(vram_gib * GiB)});
    for (size_t i = 0; i < bws.size() && i < tp; ++i) opt.gpus[i].bw_hbm_gbs = bws[i];
    opt.context_length = ctx;
    opt.batch_reuse_factor = reuse;
    opt.draft_gguf = draft;
    const LoadReport rep = model->load(f, opt);
    std::printf("== %s plan: plugin=%s arch=%s TP=%u ctx=%u reuse=%.1f -> %s\n", cmd.c_str(), model->name().c_str(),
                rep.architecture.c_str(), tp, ctx, reuse, rep.ok ? "fits" : rep.error.c_str());
    for (size_t i = 0; i < rep.weight_bytes_per_gpu.size(); ++i)
        std::printf("  gpu%zu weights %.2f GiB | KV %.2f GiB | state %.3f GiB\n", i, rep.weight_bytes_per_gpu[i] / double(GiB),
                    i < rep.kv_bytes_per_gpu.size() ? rep.kv_bytes_per_gpu[i] / double(GiB) : 0.0,
                    i < rep.state_bytes_per_gpu.size() ? rep.state_bytes_per_gpu[i] / double(GiB) : 0.0);
    for (const auto& n : rep.notes) std::printf("  note: %s\n", n.c_str());

    // --json-out: vegajet.bench.v1 scorecard (core/bench_json). Written on every exit path below.
    benchjson::Record rec;
    rec.command = dry_only ? "plan" : cmd;
    rec.commit = VEGAJET_GIT_COMMIT;
    rec.git_sha = VEGAJET_GIT_COMMIT;
    rec.model = model_path.substr(model_path.find_last_of('/') == std::string::npos ? 0 : model_path.find_last_of('/') + 1);
    rec.architecture = rep.architecture;
    rec.tp = tp;
    rec.actual_tp = actual_tp;
    rec.flags = benchjson::sanitize_flags(args);
    if (const char* sel = std::getenv(gpusel::kEnvVar)) rec.gpu_selection = sel;
    rec.cards_selected = cards_selected;
    rec.hw_profile_source = hw_profile_source;
    {
        std::string canonical = rec.model + "|" + rec.architecture + "|tp=" + std::to_string(tp) +
                                "|actual_tp=" + std::to_string(actual_tp) + "|cards=" + cards_selected +
                                "|hw=" + hw_profile_source + "|ctx=" + std::to_string(ctx) +
                                "|reuse=" + std::to_string(static_cast<int>(reuse * 100.0 + 0.5));
        for (size_t i = 0; i < opt.gpus.size(); ++i) {
            canonical += "|g" + std::to_string(i) + ":" + std::to_string(static_cast<uint64_t>(opt.gpus[i].bw_hbm_gbs * 10.0 + 0.5)) +
                         ":" + std::to_string(opt.gpus[i].vram_bytes);
        }
        for (size_t i = 0; i < rep.weight_bytes_per_gpu.size(); ++i) {
            canonical += "|w" + std::to_string(i) + "=" + std::to_string(rep.weight_bytes_per_gpu[i]);
        }
        for (size_t i = 0; i < rep.kv_bytes_per_gpu.size(); ++i) {
            canonical += "|kv" + std::to_string(i) + "=" + std::to_string(rep.kv_bytes_per_gpu[i]);
        }
        for (size_t i = 0; i < rep.state_bytes_per_gpu.size(); ++i) {
            canonical += "|st" + std::to_string(i) + "=" + std::to_string(rep.state_bytes_per_gpu[i]);
        }
        rec.split_plan_hash = benchjson::compute_split_plan_hash(canonical);
    }
    rec.prefill_path = prefill_dot8 ? "dot8" : "w4a8";
    rec.plan_status = rep.ok ? "fits" : rep.error;
    rec.timestamp_utc = benchjson::utc_now();
    const std::string card_path = report_path.empty() ? json_out : report_path;
    auto finish = [&](int code) {
        if (card_path.empty()) return code;
        std::string jerr;
        bool merged = false;
        if (!benchjson::write_file(card_path, rec, &jerr, &merged)) {
            std::fprintf(stderr, "%s\n", err::line("VJ-E0047", (report_path.empty() ? "--json-out" : "--report") + std::string(": ") + jerr).c_str());
            return code ? code : 1;
        }
        std::printf("  bench json: %s (%s)\n", card_path.c_str(), merged ? "merged" : "written");
        if (!report_path.empty()) report_summary(rec, card_path);
        return code;
    };

    std::vector<int32_t> prompt_ids;
    if (!prompt.empty()) {
        BpeTokenizer tok;
        if (!tok.load_from_gguf(model_path, &err)) { std::fprintf(stderr, "tokenizer: %s\n", err.c_str()); return finish(1); }
        prompt_ids = tok.encode(prompt, false);
        std::printf("  prompt: %zu tokens\n", prompt_ids.size());
    }
    if (prompt_ids.empty()) prompt_ids.assign(512, 0);
    const auto pf = model->prefill(prompt_ids);
    const auto dec = model->decode_step(prompt_ids.back(), 1);
    std::map<std::string, uint32_t> hist;
    std::set<std::string> symbols;
    for (const auto* g : {&pf.graph, &dec.graph})
        for (const auto& d : *g) { hist[ops::op_name(d.kind)]++; symbols.insert(ops::kernel_symbol(d.kind)); }
    std::printf("  graphs: prefill %zu ops, decode %zu ops, %zu distinct kernels\n", pf.graph.size(), dec.graph.size(), symbols.size());
    for (const auto& [k, v] : hist) std::printf("    %-20s %u\n", k.c_str(), v);

    int rc = rep.ok ? 0 : 1;
    if (!hsaco.empty()) {
        std::set<std::string> exported;
        for (const auto& path : hsaco) {
            const auto co = planner::parse_code_object_file(path);
            std::string why;
            const bool ok = planner::validate_no_scratch(co, &why);
            std::printf("  code object %s: %s, %zu kernels, %s\n", path.c_str(), co.ok ? co.target.c_str() : co.error.c_str(),
                        co.kernels.size(), ok ? "no scratch" : why.c_str());
            if (!ok) rc = 1;
            for (const auto& k : co.kernels) {
                exported.insert(k.name);
                rec.spill_bytes_max = std::max<uint64_t>(rec.spill_bytes_max.value_or(0), k.private_segment_fixed_size);
            }
        }
        for (const auto& s : symbols)
            if (!exported.count(s)) { std::printf("  MISSING kernel symbol: %s\n", s.c_str()); rc = 1; }
    } else if (kfd::Runtime::compiled_with_gpu() && !dry_only) {
        // Report the spill metric for the code objects the runtime will actually load (same directory resolution),
        // so the bench JSON's spill.private_segment_bytes_max is never null on a GPU run. The CI gpu-matrix "spill"
        // gate needs a reported 0 B; before this it was only filled with an explicit --hsaco list (rig 2026-12-01).
        std::error_code ec;
        const std::string dir = kfd::resolve_hsaco_dir();
        for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
            if (e.path().extension() != ".hsaco") continue;
            const auto co = planner::parse_code_object_file(e.path().string());
            if (!co.ok) continue;
            for (const auto& k : co.kernels)
                rec.spill_bytes_max = std::max<uint64_t>(rec.spill_bytes_max.value_or(0), k.private_segment_fixed_size);
        }
        if (rec.spill_bytes_max)
            std::printf("  spill: %llu B max private segment over %s\n",
                        static_cast<unsigned long long>(*rec.spill_bytes_max), dir.c_str());
    }

    if (kfd::Runtime::compiled_with_gpu() && !dry_only && model->name() == "ornith") {
        // Alpha portability: refuse before the runner reserves its per-GPU arenas, with what is needed vs found,
        // instead of failing late inside the N x ~30 GiB allocation on a smaller host.
        {
            portability::FitRequest fr;
            const size_t slash = model_path.find_last_of('/');
            fr.model = slash == std::string::npos ? model_path : model_path.substr(slash + 1);
            fr.gpus_required = std::max<uint32_t>(1u, tp);
            fr.arena_bytes_per_gpu = 30ULL * portability::kGiB;          // rt.init(30.5), falling back to 30.0 GiB
            if (rep.weight_bytes_per_gpu.size() == fr.gpus_required)    // the plan describes the runner's layout
                for (size_t i = 0; i < rep.weight_bytes_per_gpu.size(); ++i)
                    fr.bytes_per_gpu.push_back(rep.weight_bytes_per_gpu[i] +
                                               (i < rep.kv_bytes_per_gpu.size() ? rep.kv_bytes_per_gpu[i] : 0) +
                                               (i < rep.state_bytes_per_gpu.size() ? rep.state_bytes_per_gpu[i] : 0));
            const auto fit = portability::preflight(fr, gpusel::sysfs_root());
            if (!fit.ok) {
                std::fprintf(stderr, "[vegajet] %s\n", fit.message.c_str());
                // The refusal is a result: --json-out records it (plan_status, executed false) on this path too,
                // so gates can tell a named refusal from a crash (Gate B6 TP=1 arm, rig 2026-12-02).
                rec.plan_status = "refused: " + fit.message;
                rec.error = fit.message;
                return finish(1);
            }
        }
        if (!pack_options.dspark_p_min.empty())
            ::setenv("VEGAJET_DSPARK_P_MIN", pack_options.dspark_p_min.c_str(), 1);
        ornith::OrnithGpuOptions gopt;
        gopt.hsaco_dir       = hsaco_dir;
        gopt.draft_gguf      = draft;
        gopt.pack_path       = pack_path;
        gopt.mask_embedding_path = mask_embd;
        gopt.dflash_k        = dflash_k;
        gopt.dflash_p_min    = dflash_p_min;
        gopt.max_ctx         = std::min<uint32_t>(ctx, 8192u);
        gopt.prefill_chunk   = prefill_chunk;
        gopt.use_suffix_spec = suffix_decode;
        gopt.run_bench       = (cmd == "bench");
        gopt.run_parity      = (cmd == "bench");
        gopt.decode_tokens   = decode_n;
        gopt.ar_wire_int8    = ar_int8;
        gopt.fuse_moe_router = fuse_router;
        gopt.gdn_splitv      = gdn_splitv;
        gopt.gdn_splitv8     = gdn_splitv8;
        gopt.fuse_moe_back   = fuse_back;
        gopt.gu_dot8_layers  = gu_dot8_layers;
        gopt.profile_stages  = profile_stages;
        gopt.spec_force_reject = force_reject;
        gopt.spec_gdn        = spec_gdn;
        gopt.spec_flash      = spec_flash;
        gopt.zero_tax_catchup = zero_tax_catchup;
        if (!fr_spec_cli) {
            // 0 / unset = off; 32k / 64k presets; other sizes are rounded up to whole 256-row blocks per GPU.
            std::string note;
            fr_spec = fr_spec::rows_from_env(fr_spec::VocabSplit{131072u, 2u}, fr_spec::Balance::kEqualPerRank, &note);
            if (!note.empty()) std::fprintf(stderr, "[fr_spec] %s\n", note.c_str());
        }
        gopt.fr_spec_rows    = fr_spec;
        gopt.mtp_k           = mtp_k;
        gopt.gu_grp_verify   = gu_grp_verify;
        gopt.dot8_ab = dot8_ab;
        gopt.ar_timeline = ar_timeline;
        gopt.pp_stages = pp_stages;
        gopt.gdn_state_dump = gdn_dump;
        gopt.prefill_seq = prefill_seq;
        gopt.pf_fa2 = pf_fa2;
        gopt.pf_fa2_fp16 = pf_fa2_fp16;
        gopt.pf_gemm = pf_gemm;
        gopt.pf_gdn = pf_gdn;
        gopt.pf_gu_tiled = pf_gu;
        gopt.pf_moe_iq_lds = pf_moe_iq_lds;
        gopt.pf_moe_iq_lds32 = pf_moe_iq_lds32;
        gopt.pf_moe_iq_lds_layer = pf_moe_iq_lds_layer;
        gopt.prefill_ar_int8 = prefill_ar_int8;
        gopt.ab_no_prepush   = ab_no_prepush;
        gopt.prefill_dot8 = prefill_dot8;
        gopt.dot8_scope = dot8_scope;
        gopt.dot8_clip_alpha = dot8_clip;
        gopt.dot8_fwht = dot8_fwht;
        gopt.dot8_fwht_layers = dot8_fwht_layers;
        gopt.dump_logits_path = dump_logits;
        gopt.dump_tokens_path = dump_tokens;
        gopt.down_grp_prefill = dgp;
        gopt.down_grp_verify = dgv;
        gopt.suffix_max_draft = sfx_max;
        gopt.dump_hidden_path = dump_hidden;
        gopt.interactive = interactive;
        gopt.interactive_fifo = interactive_fifo;
        gopt.sweep_spec = sweep_spec;
        gopt.dump_golden_layers_dir = dump_golden_layers_dir;
        if (!prompt.empty()) gopt.dump_prompt_ids = prompt_ids;
        gopt.moe_back_wgs    = back_wgs;
        benchjson::StdoutTee tee;
        if (!json_out.empty()) {
            rec.gpus_before = benchjson::snapshot("/");  // read-only sysfs: TMem, power cap, 6-block RAS
            tee.begin();
        }
        const auto before = kfd::Device::release_refusal_count();
        auto m = ornith::run_ornith_gpu(model_path, prompt, gopt);
        if (!kfd::Device::teardown_verified(before)) {
            m.ok = false;
            m.error = "GPU teardown unverified; benchmark result rejected";
        }
        if (!json_out.empty()) {
            benchjson::parse_log(tee.end(), rec);
            rec.gpus_after = benchjson::snapshot("/");
            rec.executed = m.ok;
            rec.error = m.error;
            if (!rec.raw_tok_s && m.tg128_raw_tps > 0) rec.raw_tok_s = m.tg128_raw_tps;
            const std::string path = prefill_dot8 ? "dot8" : "w4a8";
            if (!rec.prefill.count("pp512_" + path) && m.pp512_tps > 0) rec.prefill["pp512_" + path] = m.pp512_tps;
            if (!rec.prefill.count("pp2048_" + path) && m.pp2048_tps > 0) rec.prefill["pp2048_" + path] = m.pp2048_tps;
        }
        if (!m.ok) {
            std::fprintf(stderr, "[ornith::gpu] ERROR: %s\n", m.error.c_str());
            return finish(3);
        }
        return finish(0);
    }

    // --dry-run (and `vegajet plan`) stops after planning and validation: never open /dev/kfd.
    if (dry_only) return finish(rc);

    // Only the Ornith runner executes on gfx906 in this alpha. Without this guard a GPU build opened the runtime for
    // any other plugin, "executed" the graph through symbol-name checks that dispatch nothing, and exited 0.
    if (kfd::Runtime::compiled_with_gpu()) {
        std::fprintf(stderr, "%s\n",
                     err::line("VJ-E0019", "no GPU executor for plugin \"" + model->name() +
                                               "\": this alpha runs only the Ornith-122B GPU runner")
                         .c_str());
        return finish(3);
    }

    kfd::Runtime rt;
    if (!rt.open(&err)) {
        std::printf("  execution: %s\n", err.c_str());
        return finish(kfd::Runtime::compiled_with_gpu() ? 3 : rc);
    }
    for (const auto& path : hsaco)
        if (!rt.load_code_object(path, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return finish(3); }
    if (!rt.execute(pf.graph, &err) || !rt.execute(dec.graph, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return finish(3); }
    rec.executed = true;
    return finish(rc);
}

} // namespace vegajet::cli
