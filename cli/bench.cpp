// SPDX-License-Identifier: AGPL-3.0-only
// `vegajet bench` / `vegajet run`: plan a model (dry-run load through its plugin), build the step graphs,
// validate GPU code objects against them, then hand the graphs to the KFD runtime. CPU-only builds stop
// after planning and validation.
#include "cli/inspect.hpp"

#include "core/auto_defaults.hpp"
#include "core/bench_json.hpp"
#include "core/error_catalog.hpp"
#include "core/gpu_select.hpp"
#include "core/plan_report.hpp"
#include "core/vj_error.hpp"
#include "core/grid_planner.hpp"
#include "core/kfd_runtime.hpp"
#include "core/portability.hpp"
#include "core/tokenizer.hpp"
#include "core/vk_ops.hpp"
#include "vegajet/feature_registry.hpp"
#include "models/ornith/ornith_gpu.hpp"
#include "models/registry.hpp"

#include <filesystem>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>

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
                "  Diagnostics:      [--profile-stages] [--pp-stages] [--ar-timeline] [--dot8-ab] [--ab-no-prepush]\n"
                "                    [--dump-hidden FILE] [--dump-logits FILE] [--dump-tokens FILE] [--gdn-state-dump FILE] [--prefill-seq]\n"
                "                    [--interactive] [--interactive-fifo PATH] [--sweep \"VAR_A ; VAR_B\"] [--pack FILE]\n"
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

} // namespace

int run_bench(const std::string& cmd, const std::vector<std::string>& args) {
    std::string model_path, draft, mask_embd, prompt, hsaco_dir, dump_hidden, dump_logits, json_out, dump_tokens;
    std::string pack_path;  // VJ-201 --pack: serve pre-packed weight planes (default: repack from the GGUF)
    std::string interactive_fifo, sweep_spec, dump_golden_layers_dir, report_path, compare_golden;
    std::string hw_profile_path, cards_arg;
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
    bool pf_fa2 = true, pf_fa2_fp16 = true, pf_gu = true, prefill_ar_int8 = true, prefill_dot8 = false, dot8_fwht = false, prefill_seq = false, spec_gdn = false, spec_flash = false, zero_tax_catchup = true, gu_grp_verify = false;
    uint32_t pf_moe_iq_lds = 0, pf_moe_iq_lds32 = 0, pf_moe_iq_lds_layer = 0xFFFFFFFFu;
    std::string gdn_dump;
    vegajet::vkcli::Tested::Kernel vk_op = vegajet::vkcli::Tested::Kernel::All;
    bool vk_op_set = false;
    std::string prompt_shadow;  // --prompt under --backend vulkan: rejected, never silently ignored
    int decode_n = 32;
    std::vector<double> bws;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto next = [&]() -> std::string { return i + 1 < args.size() ? args[++i] : std::string(); };
        if (a == "--help" || a == "-h") { usage(cmd.c_str()); return 0; }
        else if (a == "--tp") { tp = static_cast<uint32_t>(std::atoi(next().c_str())); tp_set = true; }
        else if (a == "--vram-gib") vram_gib = std::atof(next().c_str());
        else if (a == "--ctx") { ctx = static_cast<uint32_t>(std::atoi(next().c_str())); ctx_set = true; }
        else if (a == "--reuse") reuse = std::atof(next().c_str());
        else if (a == "--draft" || a == "--draft-model") draft = next();
        else if (a == "--pack") { pack_path = next(); if (pack_path.empty() || pack_path[0] == '-') { std::fprintf(stderr, "--pack needs a .vjpack file\n"); return 2; } }
        else if (a == "--mask-embedding") mask_embd = next();
        else if (a == "--dflash-k") { const int v = std::atoi(next().c_str()); if (v < 1 || v > 15) { std::fprintf(stderr, "--dflash-k takes 1..15\n"); return 2; } dflash_k = static_cast<uint32_t>(v); }
        else if (a == "--dflash-p-min") dflash_p_min = static_cast<float>(std::atof(next().c_str()));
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
        else if (a == "--no-fast-prefill") { prefill_chunk = 128; pf_fa2 = false; pf_fa2_fp16 = false; pf_gemm = 0; pf_gdn = 0; pf_gu = false; dgp = 1; prefill_ar_int8 = false; }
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
        else if (a == "--dump-logits") dump_logits = next();
        else if (a == "--dump-tokens") { dump_tokens = next(); if (dump_tokens.empty() || dump_tokens[0] == '-') { std::fprintf(stderr, "--dump-tokens needs a file\n"); return 2; } }
        else if (a == "--interactive") interactive = true;
        else if (a == "--interactive-fifo") { interactive = true; interactive_fifo = next(); }
        else if (a == "--sweep") sweep_spec = next();
        else if (a == "--dump-golden-layers") dump_golden_layers_dir = next();
        else if (a == "--back-wgs") { const int v = std::atoi(next().c_str()); if (v < 1 || v > 240) { std::fprintf(stderr, "--back-wgs takes 1..240\n"); return 2; } back_wgs = static_cast<uint32_t>(v); }
        else if (a == "--no-gdn-splitv") gdn_splitv = false;
        else if (a == "--gdn-splitv8") gdn_splitv8 = true;
        else if (a == "--no-gdn-splitv8") gdn_splitv8 = false;
        else if (a == "--ar-wire") { const std::string w = next(); if (w != "int8" && w != "fp16") { std::fprintf(stderr, "--ar-wire takes fp16|int8\n"); return 2; } ar_int8 = (w == "int8"); }
        else if (a == "--n-predict" || a == "-n") decode_n = std::atoi(next().c_str());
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
        return ornith::run_ornith_ar_bench(hsaco_dir);
    }
    if (bench_gemv) {
        if (!kfd::Runtime::compiled_with_gpu()) { std::fprintf(stderr, "%s\n", err::line("VJ-E0018", "--bench-gemv").c_str()); return 3; }
        return ornith::run_ornith_gemv_ab_bench(hsaco_dir);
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
    if (model_path.empty() || tp == 0) { usage(cmd.c_str()); return 2; }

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
    if (!cards_arg.empty()) {
        gpusel::Selection parsed;
        std::string why;
        if (!gpusel::parse(cards_arg, parsed, &why)) {
            std::fprintf(stderr, "[vegajet] invalid --cards %s: %s\n", cards_arg.c_str(), why.c_str());
            return 2;
        }
        setenv(gpusel::kEnvVar, cards_arg.c_str(), 1);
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
        auto m = ornith::run_ornith_gpu(model_path, prompt, gopt);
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
