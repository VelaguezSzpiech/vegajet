// SPDX-License-Identifier: AGPL-3.0-only
#include "cli/plan_rig.hpp"

#include "cli/model_source.hpp"
#include "core/vm_lower_ds41.hpp"
#include "core/model_desc_from_source.hpp"
#include "core/rig_planner.hpp"
#include "core/safetensors_reader.hpp"
#include "core/vjpack_manifest.hpp"
#include "ops/layer_plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace vegajet::cli {

namespace {

bool parse_u64(const std::string& s, uint64_t& out) {
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos || s.size() > 12) return false;
    out = std::strtoull(s.c_str(), nullptr, 10);
    return true;
}

void print_rig_usage() {
    std::printf("Usage: vegajet plan <model-file> --gpus N --vram 16|32 [--ctx T] [--kv-bits 16|8] [--cu 60|64] [--matrix]\n"
                "  Rig estimator (header only, any build; safetensors shard sets and converted packs included): per-GPU VRAM breakdown for TP=N, repacking decisions\n"
                "  (crossover law bw_new/bw_old > bpw_new/bpw_old), KV/context headroom, host-RAM MoE offload need.\n"
                "  --gpus N      GPUs, 1..8 (default 1)\n"
                "  --vram G      GiB per GPU, 16 or 32 (default 32)\n"
                "  --ctx T       context to size the KV cache for (default 8192)\n"
                "  --kv-bits B   KV cache precision, 16 or 8 (default 16)\n"
                "  --cu C        compute units per GPU, 60 (MI50) or 64 (MI60) (default 60)\n"
                "  --matrix      one line per standard rig: 1x16, 2x16, 2x32, 3x32, 4x32, 8x32 GiB\n"
                "  --step-plan   print the per-step op plan a forward pass would launch\n");
}

} // namespace

bool wants_rig_plan(const std::vector<std::string>& args) {
    for (const auto& a : args)
        if (a == "--gpus" || a == "--vram" || a == "--matrix" || a == "--plan-only") return true;
    return false;
}

int run_rig_plan(const std::vector<std::string>& args) {
    for (const auto& a : args)
        if (a == "--plan-only") return vmplan::ds41_plan_cli(args);  // the lowered VM token plan (core/vm_lower_ds41)
    rig::RigSpec spec;
    std::string model;
    bool matrix = false;
    bool step_plan = false;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        uint64_t v = 0;
        auto value = [&](const char* flag) -> bool {
            if (i + 1 >= args.size() || !parse_u64(args[i + 1], v)) {
                std::fprintf(stderr, "plan: %s needs a number\n", flag);
                return false;
            }
            ++i;
            return true;
        };
        if (a == "--help" || a == "-h") { print_rig_usage(); return 0; }
        if (a == "--matrix") { matrix = true; continue; }
        if (a == "--step-plan") { step_plan = true; continue; }
        if (a == "--gpus") {
            if (!value("--gpus")) return 2;
            if (v < 1 || v > 8) { std::fprintf(stderr, "plan: --gpus must be 1..8\n"); return 2; }
            spec.gpus = static_cast<uint32_t>(v);
        } else if (a == "--vram") {
            if (!value("--vram")) return 2;
            if (v != 16 && v != 32) { std::fprintf(stderr, "plan: --vram must be 16 or 32\n"); return 2; }
            spec.vram_gib = static_cast<uint32_t>(v);
        } else if (a == "--ctx") {
            if (!value("--ctx")) return 2;
            if (v < 1 || v > (1u << 24)) { std::fprintf(stderr, "plan: --ctx must be 1..16777216\n"); return 2; }
            spec.ctx = v;
        } else if (a == "--kv-bits") {
            if (!value("--kv-bits")) return 2;
            if (v != 16 && v != 8) { std::fprintf(stderr, "plan: --kv-bits must be 16 or 8\n"); return 2; }
            spec.kv_bits = static_cast<uint32_t>(v);
        } else if (a == "--cu") {
            if (!value("--cu")) return 2;
            if (v != 60 && v != 64) { std::fprintf(stderr, "plan: --cu must be 60 or 64\n"); return 2; }
            spec.n_cu = static_cast<uint32_t>(v);
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "plan: unknown rig option %s (rig mode takes --gpus, --vram, --ctx, --kv-bits, --cu, --matrix)\n", a.c_str());
            return 2;
        } else if (model.empty()) {
            model = a;
        } else {
            std::fprintf(stderr, "plan: more than one model file given\n");
            return 2;
        }
    }
    if (model.empty()) { print_rig_usage(); return 2; }
    if (step_plan) {
        // The step plan is the graph the executor would launch: it is built from the container's own
        // structure, so a pack and the checkpoint it came from must produce the same vocabulary.
        ops::ModelDesc d;
        std::string derr;
        bool ok = false;
        if (sniff_model(model) == ModelKind::Pack) {
            vjpack::manifest::Manifest man;
            ok = man.load(model, &derr) && desc::from_manifest(man, d, &derr);
        } else if (sniff_model(model) == ModelKind::Safetensors) {
            SafetensorsSet set;
            ok = set.open(model) && desc::from_safetensors(set, d, &derr);
        } else {
            derr = "step plans are built for safetensors checkpoints and converted packs";
        }
        if (!ok) { std::fprintf(stderr, "plan: %s\n", derr.c_str()); return 1; }
        ops::TpDesc tp;
        for (uint32_t g = 0; g < std::max<uint32_t>(1, spec.gpus); ++g) {
            tp.bw_gbs.push_back(rig::effective_bw_gbs(0.0, spec) > 0 ? spec.bw_gbs : spec.bw_gbs);
            tp.n_cu.push_back(spec.n_cu);
        }
        ops::StepDesc step;
        step.m = 1;
        step.prefill = false;
        step.ctx_tokens = spec.ctx;
        ops::StepPlan plan;
        if (!ops::build_step_plan(d, tp, step, plan, &derr)) { std::fprintf(stderr, "plan: %s\n", derr.c_str()); return 1; }
        std::printf("Step plan: %s, %u layer(s), M=%u decode, ctx %llu, TP=%u\n", d.arch.c_str(), d.n_layers(),
                    step.m, static_cast<unsigned long long>(step.ctx_tokens), tp.n_gpus());
        std::printf("  launches: %zu total, %.2f per layer (budget %.1f)\n", plan.ops.size(),
                    d.n_layers() ? static_cast<double>(plan.ops.size()) / d.n_layers() : 0.0, 2.5 * d.n_layers());
        std::printf("\n  %-22s %8s\n", "op", "count");
        for (uint32_t k = 0; k < static_cast<uint32_t>(ops::OpKind::Count); ++k) {
            const uint32_t c = plan.count(static_cast<ops::OpKind>(k));
            if (c) std::printf("  %-22s %8u\n", ops::op_name(static_cast<ops::OpKind>(k)), c);
        }
        std::printf("\n  dims: d_model %u, vocab %u, heads %u/%u, head_dim %u, rope %u, kv_lora %u", d.d_model,
                    d.vocab, d.attn.n_q_heads, d.attn.n_kv_heads, d.attn.head_dim, d.attn.qk_rope, d.attn.kv_lora);
        std::printf("\n        experts %u top-%u ff %u shared %u latent %u, dense_ff %u, hc streams %u iters %u, multimax %u\n",
                    d.moe.n_experts, d.moe.top_k, d.moe.expert_ff, d.moe.shared_ff, d.moe.latent, d.dense_ff,
                    d.hc.streams, d.hc.iters, d.multimax_parts);
        std::printf("  ffn:  ");
        for (uint32_t L = 0; L < d.n_layers() && L < 8; ++L) std::printf(" %d", static_cast<int>(d.ffn[L]));
        std::printf(" (first 8)\n");
        std::printf("  mixers:");
        for (uint32_t L = 0; L < d.n_layers() && L < 8; ++L)
            std::printf(" %d", static_cast<int>(d.mixer[L]));
        std::printf(" (first 8 of %u)\n", d.n_layers());
        return 0;
    }

    rig::ModelSummary m;
    std::string err;
    if (!summarize_model(model, m, &err)) {
        std::fprintf(stderr, "plan: cannot read %s: %s\n", model.c_str(), err.c_str());
        return 1;
    }
    if (matrix) {
        const std::string out = rig::format_rig_matrix(m, rig::standard_rigs(spec));
        std::fwrite(out.data(), 1, out.size(), stdout);
        return 0;
    }
    const rig::RigPlan p = rig::plan_rig(m, spec);
    const std::string out = rig::format_rig_plan(m, spec, p);
    std::fwrite(out.data(), 1, out.size(), stdout);
    return p.fits ? 0 : 1;
}

} // namespace vegajet::cli
