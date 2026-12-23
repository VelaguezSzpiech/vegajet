// SPDX-License-Identifier: AGPL-3.0-only
// `vegajet run --universal` / `vegajet serve --universal`: the one-command entry that attaches the universal
// VM engine behind universal::open_executor.
//
// open_executor is called with ExecutorOptions::engine_factory = vmengine::make_factory(opts, {}, hsaco_dir):
//   * opts.tp from --tp (default 1), opts.dp from --dp (default 1; one engine per replica, --tp GPUs each), opts.eos from
//     the GGUF vocabulary, so the token loop stops on the file's own end-of-sequence token;
//   * tokenize renders the request with the existing template path (serve::format_request, the same chat
//     rendering `vegajet serve` uses) and encodes it with the file's byte-level BPE vocabulary;
//   * detokenize returns the token's raw bytes, so the pieces the engine sinks are the model's text.
// --hsaco-dir (or VEGAJET_HSACO_DIR when the flag is absent) names the code objects the KFD backend loads.
//
// The support gate runs before any device setup, so a refused artifact never reaches the engine, and the KFD
// backend itself refuses unless the build carries the GPU runtime and VJ_ALLOW_GPU=1 is exported. Both reach
// the caller as an exit code instead of a token path that cannot work.
//
// Exit codes: 0 ok / clean shutdown, 1 the artifact or its tokenizer cannot be read or the support gate
// refused it, 2 usage error, 3 the engine could not attach or generation failed.
#include "cli/universal_cmd.hpp"

#include "cli/serve_cmd.hpp"
#include "core/bpe_tokenizer.hpp"
#include "core/error_catalog.hpp"
#include "core/server.hpp"
#include "core/server_engine_adapter.hpp"
#include "core/universal_executor.hpp"
#include "core/vm_engine.hpp"
#include "core/warm_checkpoint.hpp"

#include <algorithm>
#include <chrono>
#include "core/quiesce.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace vegajet::cli {

namespace {

constexpr const char* kHsacoEnv = "VEGAJET_HSACO_DIR";  // read below by literal name (CLI_REFERENCE drift check)
[[maybe_unused]] constexpr const char* kHsacoEnvName = kHsacoEnv;

std::string base_name(const std::string& p) {
    const size_t s = p.find_last_of('/');
    std::string b = s == std::string::npos ? p : p.substr(s + 1);
    const size_t d = b.rfind('.');
    return d == std::string::npos || d == 0 ? b : b.substr(0, d);
}

bool parse_uint(const std::string& s, uint64_t lo, uint64_t hi, uint64_t& out) {
    if (s.empty() || s.size() > 10 || s.find_first_not_of("0123456789") != std::string::npos) return false;
    const uint64_t v = std::strtoull(s.c_str(), nullptr, 10);
    if (v < lo || v > hi) return false;
    out = v;
    return true;
}

void print_run_usage(std::FILE* f) {
    std::fprintf(f,
                 "Usage: vegajet run --universal -m MODEL.GGUF -p PROMPT [--n-predict N] [--tp N] [--dp N] [--ctx T]\n"
                 "                          [--draft FILE] [--hsaco-dir DIR] [--sweep N] [--attach-only] [--raw] [--strict-f32]\n"
                 "  --universal  attach the universal VM engine through open_executor instead of the\n"
                 "               per-architecture engine registry; the artifact decides the model\n"
                 "  -m, --model FILE   GGUF to run (also accepted as the first positional argument)\n"
                 "  -p, --prompt TEXT  prompt; rendered with the file's own chat template\n"
                 "  -n, --n-predict N  tokens to decode (default 16)\n"
                 "  --tp N             tensor-parallel ranks per replica (default 1)\n"
                 "  --dp N             data-parallel replicas (zero-AR swarm, default 1)\n"
                 "  --batch N          concurrent continuous-batch streams per replica (1..11, default 1)\n"
                 "  --ctx T            context length to plan for (0 = the artifact's own default)\n"
                 "  --hsaco-dir DIR    code-object directory (default: VEGAJET_HSACO_DIR)\n"
                 "  --sweep N          N runs of the prompt in one process (weights loaded once, sequence state\n"
                 "                     re-zeroed per run); per-run stage times and token identity vs run 0\n"
                 "  --sweep-token-ids  emit exact IDs from each timed single-stream sweep sample\n"
                 "  --sweep-cooldown-ms MS  idle MS between sweep runs (0..60000), outside every timer: bounded load\n"
                 "                     bursts instead of one continuous soak\n"
                 "  --warm-arms D1,D2,..  judge A/B in one load: before each arm, swap the device code to the code\n"
                 "                     objects in Di (host code must be identical), then run the whole --sweep;\n"
                 "                     exit 5 when a swap is refused (cold reload needed)\n"
                 "  --warm-arm-cooldown-ms MS  idle MS before every arm after the first (0..60000)\n"
                 "  --attach-only      bind, upload and allocate state, then exit without dispatching a token\n"
                 "  --raw              tokenize the prompt as given (no chat template), for completion-style parity\n"
                 "  --strict-f32       disable fast DP4A/DOT8 kernel & tier promotion (bit-exact float debug path)\n"
                 "  Exit codes: 0 ok, 1 artifact / tokenizer unreadable or refused, 2 usage error,\n"
                 "              3 the VM engine could not attach or generation failed, 5 warm code swap refused.\n");
}

// ---- the tokenizer, chat template and executor a universal command needs -------------------------------------
struct Session {
    bpe::Tokenizer tok;
    bpe::ChatFormat fmt = bpe::ChatFormat::ChatML;
    bpe::ChatOptions chat;
    int32_t eos = -1;
    std::vector<int32_t>* sweep_ids = nullptr;  // filled by the normal decode callback, never by profiler kernels
    std::unique_ptr<universal::Executor> exec;
    std::shared_ptr<vmengine::Backend> backend;  // kept only for --warm-arms (code swap between judge arms)
};

// 0 when the executor is open and the engine attached; otherwise the exit code to return, already reported.
int open(const std::string& cmd, const std::string& artifact, uint32_t tp, uint32_t dp, uint32_t ctx,
         const std::string& draft_path, const std::string& hsaco, Session& s, uint32_t max_batch_slots = 1u,
         bool capture_sweep_ids = false, bool keep_backend = false) {
    std::string err;
    bpe::Vocab vocab;
    if (!bpe::read_gguf_vocab(artifact, vocab, &err) || !s.tok.load(vocab, &err)) {
        std::fprintf(stderr, "[vegajet] cannot read the tokenizer of %s: %s\n", artifact.c_str(), err.c_str());
        return 1;
    }
    s.fmt = bpe::detect_chat_format(vocab.chat_template, vocab.architecture);
    s.eos = s.tok.eos();

    vmengine::Options hooks;
    hooks.tp = tp;
    hooks.dp = std::max(dp, 1u);
    hooks.max_batch_slots = std::max(max_batch_slots, 1u);
    hooks.draft_path = draft_path;
    hooks.eos = s.eos;
    hooks.stop = s.tok.eog();
    hooks.tokenize = [&s](const serve::GenerateRequest& r) {
        const std::string text = r.raw_prompt ? r.prompt : serve::format_request(r, s.fmt, s.chat);
        return s.tok.encode(text, s.tok.add_bos());
    };
    hooks.detokenize = [&s](int32_t id) { return s.tok.is_special(id) ? std::string() : s.tok.token_bytes(id); };
    if (capture_sweep_ids) {
        hooks.detokenize = [&s](int32_t id) {
            if (s.sweep_ids) s.sweep_ids->push_back(id);
            return s.tok.is_special(id) ? std::string() : s.tok.token_bytes(id);
        };
    }

    std::string dir = hsaco;
    if (dir.empty()) {
        if (const char* from_env = std::getenv("VEGAJET_HSACO_DIR")) dir = from_env;
    }

    universal::ExecutorOptions opt;
    opt.artifact = artifact;
    opt.tp = tp;
    opt.ctx = ctx;
    opt.serve = cmd == "serve";
    // The factory is the only thing that can fail below the support gate, so its failure is reported as the
    // engine being unavailable (3) rather than as an unreadable artifact (1).
    bool attach_failed = false;
    std::shared_ptr<vmengine::Backend>* keep = keep_backend ? &s.backend : nullptr;
    opt.engine_factory = [hooks, dir, draft_path, keep, &attach_failed](const universal::Executor& ex, std::string* why) {
        vmengine::Options h = hooks;
        GgufFile gf;
        if (gf.open(ex.artifact())) h.spec_plan = spec::discover_speculation(gf, ex.description(), draft_path);
        std::shared_ptr<vmengine::Backend> be;
        if (keep) {
            be = vmengine::open_kfd_backend(h.tp * h.dp, dir, why);
            if (!be) {
                attach_failed = true;
                return std::unique_ptr<universal::Engine>();
            }
            be->track_load_dispatches();
            *keep = be;
        }
        auto engine = vmengine::make_factory(h, be, dir)(ex, why);
        if (!engine) attach_failed = true;
        return engine;
    };
    s.exec = universal::open_executor(opt, &err);
    if (!s.exec) {
        std::fprintf(stderr, "[vegajet] universal: %s\n", err.c_str());
        return attach_failed ? 3 : 1;
    }
    if (!s.exec->ok()) {  // refused before allocation: name the tensor, the op and the shape
        std::fprintf(stderr, "[vegajet] universal: %s: %s\n", artifact.c_str(), s.exec->refusal().describe().c_str());
        return 1;
    }
    return 0;
}

// ---- run ----------------------------------------------------------------------------------------------------
int run_universal_run(const std::vector<std::string>& args) {
    std::string artifact, prompt, hsaco, draft_path;
    uint32_t tp = 1, dp = 1, batch = 1, ctx = 0, n_predict = 16, sweep = 0, sweep_cooldown_ms = 0, arm_cooldown_ms = 0;
    std::vector<std::string> warm_arms;
    bool attach_only = false, raw = false, strict_f32 = false, sweep_token_ids = false;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto next = [&]() -> std::string { return i + 1 < args.size() ? args[++i] : std::string(); };
        std::string v;
        uint64_t n = 0;
        if (a == "--help" || a == "-h") {
            print_run_usage(stdout);
            return 0;
        } else if (a == "-m" || a == "--model") {
            artifact = next();
            if (artifact.empty()) {
                std::fprintf(stderr, "%s\n", vegajet::err::line("VJ-E0035", "run --universal: " + a + " needs a GGUF file").c_str());
                return 2;
            }
        } else if (a == "-p" || a == "--prompt") {
            prompt = next();
        } else if (a == "-n" || a == "--n-predict") {
            v = next();
            if (!parse_uint(v, 1, 4096, n)) {
                std::fprintf(stderr, "%s\n", vegajet::err::line("VJ-E0035", "run --universal: --n-predict takes 1..4096").c_str());
                return 2;
            }
            n_predict = static_cast<uint32_t>(n);
        } else if (a == "--tp") {
            v = next();
            if (!parse_uint(v, 1, 8, n)) {
                std::fprintf(stderr, "%s\n", vegajet::err::line("VJ-E0035", "run --universal: --tp takes 1..8").c_str());
                return 2;
            }
            tp = static_cast<uint32_t>(n);
        } else if (a == "--dp") {
            v = next();
            if (!parse_uint(v, 1, 8, n)) {
                std::fprintf(stderr, "%s\n", vegajet::err::line("VJ-E0035", "run --universal: --dp takes 1..8").c_str());
                return 2;
            }
            dp = static_cast<uint32_t>(n);
        } else if (a == "--batch") {
            v = next();
            if (!parse_uint(v, 1, 11, n)) {
                std::fprintf(stderr, "%s\n", vegajet::err::line("VJ-E0035", "run --universal: --batch takes 1..11").c_str());
                return 2;
            }
            batch = static_cast<uint32_t>(n);
        } else if (a == "--ctx") {
            v = next();
            if (!parse_uint(v, 256, 1u << 20, n)) {
                std::fprintf(stderr, "%s\n", vegajet::err::line("VJ-E0035", "run --universal: --ctx takes 256..1048576").c_str());
                return 2;
            }
            ctx = static_cast<uint32_t>(n);
        } else if (a == "--sweep") {
            v = next();
            if (!parse_uint(v, 1, 64, n)) {
                std::fprintf(stderr, "%s\n", vegajet::err::line("VJ-E0035", "run --universal: --sweep takes 1..64").c_str());
                return 2;
            }
            sweep = static_cast<uint32_t>(n);
        } else if (a == "--sweep-token-ids") {
            sweep_token_ids = true;
        } else if (a == "--sweep-cooldown-ms") {
            v = next();
            if (!parse_uint(v, 0, 60000, n)) {
                std::fprintf(stderr, "[vegajet] run --universal: --sweep-cooldown-ms takes 0..60000\n");
                return 2;
            }
            sweep_cooldown_ms = static_cast<uint32_t>(n);
        } else if (a == "--warm-arms") {
            v = next();
            for (size_t p = 0; p <= v.size();) {
                const size_t q = std::min(v.find(',', p), v.size());
                if (q > p) warm_arms.push_back(v.substr(p, q - p));
                p = q + 1;
            }
            if (warm_arms.empty()) {
                std::fprintf(stderr, "[vegajet] run --universal: --warm-arms needs DIR[,DIR...]\n");
                return 2;
            }
        } else if (a == "--warm-arm-cooldown-ms") {
            v = next();
            if (!parse_uint(v, 0, 60000, n)) {
                std::fprintf(stderr, "[vegajet] run --universal: --warm-arm-cooldown-ms takes 0..60000\n");
                return 2;
            }
            arm_cooldown_ms = static_cast<uint32_t>(n);
        } else if (a == "--raw") {  // the prompt verbatim, no chat template
            raw = true;
        } else if (a == "--strict-f32") {  // opt-in strict bit-exact float path (disables fast DOT8/DP4A)
            strict_f32 = true;
        } else if (a == "--attach-only") {  // open, bind, upload, allocate state; dispatch nothing
            attach_only = true;
        } else if (a == "--draft") {
            draft_path = next();
            if (draft_path.empty()) {
                std::fprintf(stderr, "%s\n", vegajet::err::line("VJ-E0035", "run --universal: --draft needs a GGUF file").c_str());
                return 2;
            }
        } else if (a == "--hsaco-dir") {
            hsaco = next();
            if (hsaco.empty()) {
                std::fprintf(stderr, "%s\n", vegajet::err::line("VJ-E0035", "run --universal: --hsaco-dir needs a directory").c_str());
                return 2;
            }
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "%s\n", vegajet::err::line("VJ-E0035", "run --universal: unknown option " + a).c_str());
            print_run_usage(stderr);
            return 2;
        } else if (artifact.empty()) {
            artifact = a;
        } else {
            std::fprintf(stderr, "%s\n", vegajet::err::line("VJ-E0035", "run --universal: unexpected argument " + a).c_str());
            return 2;
        }
    }
    if (artifact.empty()) {
        std::fprintf(stderr, "%s\n", vegajet::err::line("VJ-E0035", "run --universal needs a model file (-m MODEL.GGUF)").c_str());
        print_run_usage(stderr);
        return 2;
    }
    if (prompt.empty()) {
        std::fprintf(stderr, "%s\n", vegajet::err::line("VJ-E0035", "run --universal needs a prompt (-p TEXT)").c_str());
        print_run_usage(stderr);
        return 2;
    }

    if (strict_f32) {
        ::setenv("VEGAJET_FAST_DOT8", "0", 1);
    } else {
        // Zero-config fast DP4A/DOT8 default unless user explicitly exported VEGAJET_FAST_DOT8=0.
        ::setenv("VEGAJET_FAST_DOT8", "1", 0);
    }
    if (sweep_token_ids && (!sweep || dp != 1 || batch != 1 || attach_only)) {
        std::fprintf(stderr, "[vegajet] --sweep-token-ids requires a single-stream --sweep\n");
        return 2;
    }
    if (!warm_arms.empty() && (!sweep || attach_only)) {
        std::fprintf(stderr, "[vegajet] --warm-arms requires --sweep\n");
        return 2;
    }
    Session s;
    const auto t_open = std::chrono::steady_clock::now();
    const int rc = open("run", artifact, tp, dp, ctx, draft_path, hsaco, s, batch, sweep_token_ids, !warm_arms.empty());
    if (rc != 0) return rc;
    const double open_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_open).count();
    if (attach_only) {
        std::fprintf(stderr, "[vegajet] attach-only: %s attached at TP=%u DP=%u in %.1f ms (weights bound and uploaded, state allocated, "
                     "no token dispatched)\n", base_name(artifact).c_str(), tp, dp, open_ms);
        return 0;
    }

    serve::GenerateRequest rq;
    rq.model = base_name(artifact);
    rq.max_tokens = static_cast<int32_t>(n_predict);
    rq.raw_prompt = raw;
    if (raw) rq.prompt = prompt;
    serve::ChatTurn turn;
    turn.role = "user";
    turn.content = prompt;
    rq.messages.push_back(std::move(turn));

    // warm sweep: one load, N runs, coarse stage times, token identity vs run 0
    const auto run_sweep = [&]() -> int {
        std::string first;
        std::vector<std::string> first_pieces;
        uint32_t same = 0;
        // Resolve the generate callable once, outside every timer: it only wraps the attached engine.
        const serve::GenerateFn gen = s.exec->generate_fn();
        for (uint32_t run = 0; run < sweep; ++run) {
            if (run && sweep_cooldown_ms)  // idle between bursts; before t0, so no timer includes it
                std::this_thread::sleep_for(std::chrono::milliseconds(sweep_cooldown_ms));
            if (s.backend) s.backend->mark_dispatch_epoch();  // warm A/B: one dispatch epoch per run
            std::string text;
            text.reserve(static_cast<size_t>(n_predict) * 6u);  // no reallocation inside the timed sink
            std::vector<std::string> pieces;   // one entry per sink call, so a divergence can name its position
            pieces.reserve(n_predict);
            std::vector<int32_t> ids;
            if (sweep_token_ids) {
                ids.reserve(n_predict);
                s.sweep_ids = &ids;
            }
            const auto t0 = std::chrono::steady_clock::now();
            const serve::GenerateResult r = gen(rq, [&text, &pieces](std::string_view piece) {
                pieces.emplace_back(piece.data(), piece.size());
                text.append(piece.data(), piece.size());
                return true;
            });
            const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            s.sweep_ids = nullptr;
            if (!r.error.empty()) {
                std::fprintf(stderr, "[vegajet] sweep run %u: %s\n", run, r.error.c_str());
                return 3;
            }
            if (run == 0) {
                first = text;
                first_pieces = pieces;
            }
            const bool ident = text == first;
            if (!ident) {
                std::fprintf(stderr, "[vegajet] sweep mismatch run %u:\n  run0: [%s]\n  run%u: [%s]\n",
                             run, first.c_str(), run, text.c_str());
                // Name the position of the first divergence: a mismatch at the very first token is a different bug
                // from one at the last, and only the index tells them apart.
                size_t k = 0;
                while (k < pieces.size() && k < first_pieces.size() && pieces[k] == first_pieces[k]) ++k;
                std::fprintf(stderr,
                             "[vegajet] sweep first divergence: run %u at token %zu (%zu vs %zu tokens): run0=[%s] "
                             "run%u=[%s]\n",
                             run, k, first_pieces.size(), pieces.size(),
                             k < first_pieces.size() ? first_pieces[k].c_str() : "<end>",
                             run, k < pieces.size() ? pieces[k].c_str() : "<end>");
            }
            same += ident;
            const double tps = (r.completion_tokens && r.decode_ms > 0.0)
                                   ? (static_cast<double>(r.completion_tokens) * 1000.0 / r.decode_ms)
                                   : 0.0;
            std::fprintf(stderr,
                         "[vegajet] sweep run %u: %u prompt + %u generated, wall %.1f ms (prefill %.1f, decode %.1f, "
                         "%.2f ms/token, %.1f tok/s, spec=%llu/%llu mean_accept=%.2f), tokens %s run 0\n",
                         run, r.prompt_tokens, r.completion_tokens, wall, r.prefill_ms, r.decode_ms,
                         r.completion_tokens ? r.decode_ms / r.completion_tokens : 0.0, tps,
                         static_cast<unsigned long long>(r.spec_accepted),
                         static_cast<unsigned long long>(r.spec_verified), r.mean_accept(), ident ? "==" : "!=");
            // File/log work is outside both decode_ms and the per-sample wall timer.
            if (sweep_token_ids) {
                if (ids.size() != r.completion_tokens) {
                    std::fprintf(stderr, "[vegajet] sweep token ID count does not match emitted tokens\n");
                    return 3;
                }
                std::fprintf(stderr, "[vegajet] sweep token IDs %u:", run);
                for (int32_t id : ids) std::fprintf(stderr, " %d", id);
                std::fputc('\n', stderr);
            }
        }
        std::fprintf(stderr, "[vegajet] sweep: %u/%u runs token-identical to run 0\n", same, sweep);
        if (const char* spp = std::getenv("VEGAJET_SWEEP_PP"); spp && std::atoi(spp) > 0) {
            const int target_pp = std::atoi(spp);
            std::string pp_text;
            pp_text.reserve(static_cast<size_t>(target_pp) * 6u);
            for (int i = 0; i < target_pp; ++i) pp_text += " token";
            serve::GenerateRequest prq;
            prq.model = base_name(artifact);
            prq.max_tokens = 1;
            prq.raw_prompt = true;
            prq.prompt = pp_text;
            const serve::GenerateResult pr = s.exec->generate_fn()(prq, [](std::string_view) { return true; });
            if (pr.error.empty() && pr.prefill_ms > 0.0) {
                const double pp_tps = static_cast<double>(pr.prompt_tokens) * 1000.0 / pr.prefill_ms;
                std::fprintf(stderr, "[vegajet] sweep prefill pp%u: %u prompt tokens in %.1f ms (%.1f tok/s)\n",
                             pr.prompt_tokens, pr.prompt_tokens, pr.prefill_ms, pp_tps);
            }
        }
        return same == sweep ? 0 : 3;
    };
    if (sweep > 0) {
        std::fprintf(stderr, "[vegajet] sweep: load + upload %.1f ms (once)\n", open_ms);
        if (warm_arms.empty()) return run_sweep();
        const auto* vm = dynamic_cast<const vmengine::VmEngine*>(s.exec->engine());
        vmengine::WarmCheckpoint checkpoint;
        std::string capture_error;
        if (!s.backend || !vm || vm->replicas().size() != 1 || batch != 1 || !raw ||
            !checkpoint.capture(*s.backend, *vm->replicas().front(), &capture_error)) {
            std::fprintf(stderr, "[vegajet] warm swap refused: cannot checkpoint single-replica raw state: %s\n",
                         capture_error.c_str());
            return 5;
        }
        for (size_t arm = 0; arm < warm_arms.size(); ++arm) {
            if (arm && arm_cooldown_ms)  // idle between arms, outside every timer
                std::this_thread::sleep_for(std::chrono::milliseconds(arm_cooldown_ms));
            std::vector<std::string> swapped;
            std::string why;
            const auto t_swap = std::chrono::steady_clock::now();
            if (arm && !checkpoint.restore(*s.backend, *vm->replicas().front(), &why)) {
                std::fprintf(stderr, "[vegajet] warm swap refused: state restore failed: %s\n", why.c_str());
                return 5;
            }
            if (!s.backend->swap_code(warm_arms[arm], &swapped, &why)) {
                std::fprintf(stderr, "[vegajet] warm swap refused: %s\n", why.c_str());
                return 5;
            }
            std::string names;
            for (const auto& m : swapped) names += (names.empty() ? "" : ",") + m;
            std::fprintf(stderr, "[vegajet] warm arm %zu: code from %s (%zu modules swapped%s%s, %.1f ms)\n", arm,
                         warm_arms[arm].c_str(), swapped.size(), names.empty() ? "" : ": ", names.c_str(),
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_swap).count());
            if (const int arc = run_sweep(); arc != 0) return arc;
        }
        return 0;
    }

    if (dp > 1 || batch > 1) {  // DP=N x B=M continuous-batching swarm
        const uint32_t total_streams = dp * batch;
        std::vector<serve::GenerateResult> results(total_streams);
        std::vector<std::string> texts(total_streams);
        std::vector<std::thread> workers;
        workers.reserve(total_streams);
        const auto t_swarm0 = std::chrono::steady_clock::now();
        for (uint32_t d = 0; d < total_streams; ++d) {
            workers.emplace_back([&, d]() {
                results[d] = s.exec->generate_fn()(rq, [&texts, d](std::string_view piece) {
                    texts[d].append(piece.data(), piece.size());
                    return true;
                });
            });
        }
        for (auto& w : workers) w.join();
        const double wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_swarm0).count();
        uint64_t total_tok = 0;
        double max_decode_ms = 0.0, max_prefill_ms = 0.0;
        bool ident = true;
        for (uint32_t d = 0; d < total_streams; ++d) {
            if (!results[d].error.empty()) {
                std::fprintf(stderr, "[vegajet] DP=%u B=%u stream %u failed: %s\n", dp, batch, d, results[d].error.c_str());
                return 3;
            }
            total_tok += results[d].completion_tokens;
            if (results[d].decode_ms > max_decode_ms) max_decode_ms = results[d].decode_ms;
            if (results[d].prefill_ms > max_prefill_ms) max_prefill_ms = results[d].prefill_ms;
            if (d > 0 && texts[d] != texts[0]) {
                ident = false;
                std::fprintf(stderr, "\n[vegajet] stream %u DIFF (first 160 B): %.160s\n", d, texts[d].c_str());
            }
        }
        std::fwrite(texts[0].data(), 1, texts[0].size(), stdout);
        std::fflush(stdout);
        const double agg_tps = max_decode_ms > 0.0 ? (static_cast<double>(total_tok) * 1000.0 / max_decode_ms) : 0.0;
        std::fprintf(stderr,
                     "\n[vegajet] universal DP=%u TP=%u B=%u (%u streams): %llu total tokens, prefill %.1f ms, "
                     "max_decode %.1f ms (%.1f agg tok/s), wall %.1f ms, streams %s\n",
                     dp, tp, batch, total_streams, static_cast<unsigned long long>(total_tok), max_prefill_ms,
                     max_decode_ms, agg_tps, wall_ms, ident ? "IDENTICAL" : "DIFF");
        return ident ? 0 : 3;
    }

    uint64_t printed = 0;
    const serve::GenerateResult res = s.exec->generate_fn()(rq, [&printed](std::string_view piece) {
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        printed += piece.size();
        return true;
    });
    std::fflush(stdout);
    if (!res.error.empty()) {
        std::fprintf(stderr, "\n[vegajet] universal: %s\n", res.error.c_str());
        return 3;
    }
    std::fprintf(stderr, "\n[vegajet] universal: %u prompt tokens, %u generated (%llu bytes), %.1f ms decode\n",
                 res.prompt_tokens, res.completion_tokens, static_cast<unsigned long long>(printed), res.decode_ms);
    return 0;
}

// ---- serve --------------------------------------------------------------------------------------------------
int run_universal_serve(const std::vector<std::string>& args) {
    ServeConfig c;
    std::string err;
    if (parse_serve_args(args, c, &err) != 0) {
        std::fprintf(stderr, "[vegajet] %s\n", err.c_str());
        print_serve_usage(stderr);
        return 2;
    }
    if (c.help) {
        print_serve_usage(stdout);
        return 0;
    }
    if (c.mock) {
        std::fprintf(stderr, "%s\n", vegajet::err::line("VJ-E0035", "serve --universal takes a model file, not --mock").c_str());
        return 2;
    }
    const uint32_t tp = c.tp ? c.tp : 1u;
    const uint32_t dp = c.dp ? c.dp : 1u;
    const uint32_t req_slots = c.slots ? c.slots : dp;
    const uint32_t slots_per_rep = std::max(1u, std::min<uint32_t>(11u, (req_slots + dp - 1u) / dp));
    const uint32_t total_slots = dp * slots_per_rep;

    // Zero-config fast DP4A/DOT8 default for serve --universal unless user explicitly exported VEGAJET_FAST_DOT8=0.
    ::setenv("VEGAJET_FAST_DOT8", "1", 0);
    Session s;
    const int rc = open("serve", c.model_path, tp, dp, c.ctx_given ? c.ctx : 0, {}, c.hsaco_dir, s, slots_per_rep);
    if (rc != 0) return rc;

    serve::ServerOptions so;
    so.host = c.host;
    so.api_key = c.api_key;
    so.port = c.port;
    so.model_id = c.model_id.empty() ? base_name(c.model_path) : c.model_id;
    so.context_length = s.exec->context_reserve().ctx;
    so.tp_ranks = tp;
    so.pack_name = base_name(c.model_path);
    so.status_sysfs_root = "/sys";
    so.max_tokens_cap = c.max_tokens_cap ? std::min(c.max_tokens_cap, so.context_length) : so.context_length;
    so.max_queue = c.max_queue;
    so.parse_reasoning = c.parse_reasoning;
    so.workers = total_slots;
    serve::OpenAiServer srv(so, s.exec->generate_fn());
    if (!srv.start(&err)) {
        std::fprintf(stderr, "[vegajet] universal: cannot serve on %s:%u: %s\n", so.host.c_str(),
                     static_cast<unsigned>(so.port), err.c_str());
        return 3;
    }
    std::printf("[vegajet] universal server on http://%s:%u/v1 (model %s, tp=%u, dp=%u, slots=%u [%u/replica])\n",
                so.host.c_str(), static_cast<unsigned>(srv.port()), so.model_id.c_str(), tp, dp, total_slots,
                slots_per_rep);
    std::fflush(stdout);
    srv.wait();
    srv.stop();
    return 0;
}

}  // namespace

int run_universal(const std::string& cmd, const std::vector<std::string>& args) {
    vj_install_quiesce_signals();
    if (cmd == "serve") return run_universal_serve(args);
    return run_universal_run(args);
}

}  // namespace vegajet::cli
