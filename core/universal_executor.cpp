// SPDX-License-Identifier: AGPL-3.0-only
#include "core/universal_executor.hpp"

#include "core/bpe_tokenizer.hpp"
#include "core/gguf_reader.hpp"
#include "core/hw_profile.hpp"
#include "models/model_blueprints.hpp"

#include <algorithm>
#include <string>

namespace vegajet::universal {

namespace {

bool has(const std::string& n, const char* needle) { return n.find(needle) != std::string::npos; }

// Total VRAM the plan may use, from the cached hardware profile. 0 when no profile is available, which the
// caller turns into "the format decision cannot be settled here" rather than a guessed budget.
uint64_t profile_vram_bytes(uint32_t tp, uint64_t* per_gpu) {
    hw::Profile prof;
    const std::string forced = hw::forced_profile_path();
    const std::string path = forced.empty() ? hw::default_path() : forced;
    std::string why;
    if (!hw::load(path, prof, &why) || prof.gpus.empty() || prof.min_vram_bytes() == 0) {
        // No profile, or one without per-GPU VRAM (older doctor output): read the cards' VRAM from sysfs, keeping
        // 2 GiB per card for workspace, programs and queues.
        const uint64_t v = hw::sysfs_vram_bytes(2ull << 30);
        if (per_gpu) *per_gpu = v;
        return v;
    }
    const uint32_t width = tp == 0 ? static_cast<uint32_t>(std::min<size_t>(3, prof.gpus.size())) : tp;
    if (width == 0) return 0;
    // The per-GPU budget is the smallest GPU's VRAM, because every rank must fit its share of the plan.
    const uint64_t smallest = prof.min_vram_bytes();
    if (per_gpu) *per_gpu = smallest;
    return smallest;
}

} // namespace

quant::TensorRole classify_tensor(const std::string& name) {
    // Order matters: the draft heads and shared experts must be recognised before the generic project
    // families, and a routed expert before the plain FFN it is a member of.
    if (has(name, "mtp") || has(name, "nextn") || has(name, "draft")) return quant::TensorRole::MtpDraft;
    if (has(name, "_exps.") || has(name, ".experts.") || has(name, "expert_weight")) return quant::TensorRole::RoutedMoE;
    if (has(name, "shared_expert") || has(name, "shexp")) return quant::TensorRole::SharedExpert;
    // Host-resident hash tables (PLE / Engram n-gram embeddings) are fetched by row from the mapped file and never
    // take a VRAM projection format; their names contain "token_embd", so they are recognised first.
    if (has(name, "per_layer_token_embd") || has(name, "engram_embd")) return quant::TensorRole::Other;
    if (name == "token_embd.weight" || name == "output.weight" || name == "output.bias" ||
        has(name, "token_embd") || has(name, "lm_head"))
        return quant::TensorRole::VocabHead;
    // Norms and biases are vectors even when they carry a projection family in their name
    // (blk.1.attn_norm.weight, blk.1.attn_q.bias), so this test must come before the projection families or
    // they would be handed a projection format they cannot have. Depthwise convolutions ([kernel, channels],
    // 4 values per channel) are small F32 filters, not projections.
    if (has(name, "norm") || has(name, ".bias") || has(name, "conv1d")) return quant::TensorRole::Other;
    // ssm_a is one decay scalar per head; bailingmoe3 (llama.cpp SSM_A_NOSCAN) stores it 2-D as [1, n_head], which
    // must not be mistaken for a projection. Exact suffix: ".ssm_alpha.weight" is a real projection.
    if (name.size() > 6 && name.compare(name.size() - 6, 6, ".ssm_a") == 0) return quant::TensorRole::Other;
    if (has(name, ".attn_") || has(name, ".ffn_") || has(name, ".wq") || has(name, ".wk") || has(name, ".wv") ||
        has(name, ".wo") || has(name, "linear_attn") || has(name, "ssm_") || has(name, "hc_") ||
        has(name, ".indexer") || has(name, ".ple_") || has(name, ".engram_"))
        return quant::TensorRole::DenseProj;
    return quant::TensorRole::Other;
}

serve::GenerateFn Executor::generate_fn() {
    if (engine_) {
        std::shared_ptr<Engine> e = engine_;
        return [e](const serve::GenerateRequest& r, const serve::TokenSink& sink) { return e->generate(r, sink); };
    }
    return [](const serve::GenerateRequest&, const serve::TokenSink&) {
        serve::GenerateResult res;
        res.finish = serve::FinishReason::Error;
        res.error =
            "universal executor: the artifact was validated but no engine is attached to this build, so there "
            "is no token path. Attach the KFD runtime or the CPU interpreter behind Executor::generate_fn().";
        return res;
    };
}

std::unique_ptr<Executor> open_executor(const ExecutorOptions& opt, std::string* err) {
    const auto fail = [err](const std::string& why) {
        if (err) *err = why;
        return std::unique_ptr<Executor>();
    };

    if (opt.artifact.empty()) return fail("universal executor: no artifact path given");

    // A split model is opened from its first shard; every sibling's tensor infos join it so the gate sees the
    // whole artifact. A path to any other shard is refused with the shard it should have been.
    GgufFile file;
    std::string why;
    if (!open_split_set(opt.artifact, file, &why))
        return fail("universal executor: cannot read " + opt.artifact + ": " + why);

    // Files that are not runnable models get a refusal that says what they are.
    if (file.architecture().empty()) {
        blueprint::HostTableShard t;
        if (blueprint::describe_table_shard(file, t, nullptr))
            return fail("universal executor: " + opt.artifact + " holds only the host n-gram table " + t.tensor + " (" +
                        std::to_string(t.bytes) + " B, shard " + std::to_string(t.split_no + 1) + " of " +
                        std::to_string(t.split_count) + "); it is mapped beside its base model, not run on its own");
    }
    blueprint::Description desc;
    if (!blueprint::describe(file, desc, &why))
        return fail("universal executor: " + opt.artifact + " does not describe a supported architecture: " + why);

    // Every tensor in the file must be one the blueprint lowers, at the shape it lowers it at. An extra tensor is
    // a refusal too: it is a weight with no verified lowering path, not something to skip.
    const blueprint::TensorCheck tc = blueprint::check_tensors(file, desc);
    if (!tc.ok() || tc.unexpected != 0) {
        std::string examples;
        for (const auto& problem : tc.problems) examples += (examples.empty() ? "" : "; ") + problem;
        return fail("universal executor: " + opt.artifact + " does not match the " + desc.blueprint + " tensor map (" +
                    std::to_string(tc.missing_required) + " missing, " + std::to_string(tc.bad_shape) + " misshapen, " +
                    std::to_string(tc.unexpected) + " unexpected): " + examples);
    }

    // The pre-tokenizer is chosen from tokenizer.ggml.pre; a value with no verified split rule is refused rather
    // than tokenized with a neighbour's regex.
    std::string tok_model;
    file.get_str("tokenizer.ggml.model", tok_model);
    if (!desc.tokenizer_pre.empty() && !bpe::pretok_known(desc.tokenizer_pre, tok_model))
        return fail("universal executor: " + opt.artifact + ": tokenizer.ggml.pre '" + desc.tokenizer_pre +
                    "' has no verified pre-tokenizer");

    auto exec = std::unique_ptr<Executor>(new Executor());
    exec->artifact_ = opt.artifact;
    exec->blueprint_ = desc.blueprint;
    exec->desc_ = desc;
    exec->pretok_ = bpe::pretok_name(bpe::pretok_from_gguf(desc.tokenizer_pre, tok_model));
    std::vector<std::string> notes;
    if (!blueprint::lower(desc, exec->model_, notes, &why))
        return fail("universal executor: cannot lower " + opt.artifact + ": " + why);

    // One TensorSpec per weight of two or more dims; everything else is a vector and carries no projection
    // format. A 3-D routed-expert tensor [width, ff, n_experts] holds n_experts matrices: its dimensions past
    // the first are folded into the row count, so the gate prices every expert. Taking ne[0] x ne[1] alone
    // priced one expert per tensor and under-counted the routed set by a factor of n_experts.
    std::vector<TensorSpec> tensors;
    tensors.reserve(file.tensors().size());
    for (const auto& t : file.tensors()) {
        TensorSpec s;
        s.name = t.name;
        s.disk_type = t.type;
        s.present = true;
        if (t.n_dims >= 2) {
            s.role = classify_tensor(t.name);
            uint64_t rows = 1;
            for (uint32_t d = 1; d < t.n_dims; ++d) {
                if (t.ne[d] != 0 && rows > UINT64_MAX / t.ne[d])
                    return fail("universal executor: " + t.name + " has a row count that overflows 64 bits");
                rows *= t.ne[d];
            }
            s.shape.push_back(t.ne[0]);
            s.shape.push_back(rows);
        } else {
            s.role = quant::TensorRole::Other;  // norm / bias vectors
            s.shape.assign(t.ne, t.ne + t.n_dims);
        }
        tensors.push_back(std::move(s));
    }

    uint64_t budget = opt.vram_budget_bytes;
    if (budget == 0) {
        budget = profile_vram_bytes(opt.tp, nullptr);
        if (budget == 0)
            return fail("universal executor: no hardware profile, so the per-GPU weight budget is unknown; pass "
                        "vram_budget_bytes or calibrate one with `vegajet doctor`");
    }
    // Context headroom (core/vram_headroom.hpp): the per-sequence state and scratch of the requested context come off
    // the weight budget first, under the three-card HBM footprint cap, so a context the cards cannot hold is refused
    // here, never discovered as a failed allocation or as experts spilled over PCIe. An explicit
    // ExecutorOptions::vram_budget_bytes is the caller's weight budget as given (tests, probes); a budget read from
    // the hardware (the CLI's run / serve) is the card, and the reserve comes off it.
    const uint32_t ranks = std::max(opt.tp, 1u);
    const bool from_hw = opt.vram_budget_bytes == 0;
    const uint64_t cap = from_hw ? std::min<uint64_t>(budget, headroom::kTotalHbmCapBytes / ranks) : budget;
    const uint32_t want_ctx = opt.ctx ? opt.ctx : 4096;
    exec->reserve_ = headroom::context_reserve(exec->desc_, want_ctx, ranks);
    if (!from_hw) exec->reserve_.scratch = 0, exec->reserve_.kv_bytes = 0, exec->reserve_.fixed_state = 0;
    if (from_hw && exec->reserve_.total() >= cap)
        return fail("universal executor: a " + std::to_string(want_ctx) + "-token context needs " +
                    std::to_string(exec->reserve_.total() >> 20) + " MiB of per-sequence state and scratch per GPU, more "
                    "than the " + std::to_string(cap >> 20) + " MiB per-GPU cap; the largest context with any room for "
                    "weights is " + std::to_string(headroom::max_context(exec->desc_, ranks, cap, 0)) + " tokens");
    budget = cap - exec->reserve_.total();
    exec->budget_ = budget;

    // Crossover-law inputs come from the same calibrated profile as the budget, unless the caller set them.
    FormatPolicy policy = opt.policy;
    if (policy.i_star == 0.0 || policy.hbm_gbs == 0.0 || policy.format_bw_gbs.empty()) {
        hw::Profile prof;
        const std::string forced = hw::forced_profile_path();
        if (hw::load(forced.empty() ? hw::default_path() : forced, prof, nullptr) && !prof.gpus.empty() &&
            opt.vram_budget_bytes == 0) {
            double istar = 1e9, bw = 1e9;
            for (const auto& g : prof.gpus) {
                quant::GpuRooflineInfo r;
                r.n_cu = g.cu ? g.cu : r.n_cu;
                r.sclk_ghz = g.sclk_ghz > 0.0 ? g.sclk_ghz : r.sclk_ghz;
                r.bw_hbm_gbs = g.bw_gbs > 0.0 ? g.bw_gbs : r.bw_hbm_gbs;
                r.eta = g.eta > 0.0 ? g.eta : r.eta;
                istar = std::min(istar, r.i_star());
                bw = std::min(bw, r.bw_hbm_gbs);
            }
            if (policy.i_star == 0.0) policy.i_star = istar;
            if (policy.hbm_gbs == 0.0) policy.hbm_gbs = bw;
            if (policy.format_bw_gbs.empty()) policy.format_bw_gbs = prof.format_bw_gbs;
        }
    }
    // The KDA + MLA hybrid (bailingmoe3, core/vm_lower_bailingmoe3.hpp is_kda_mla_family: a KDA layer, every mixer
    // KDA or MLA, plain residual) streams K-quant / Q8_0 / Q4_0 routed experts in place (vj_ling_kq_*): never let
    // the format gate repack them lossily. Decided from metadata here because vegajet_models does not link the
    // vmplan lowering.
    {
        const auto& mx = exec->desc_.mixer;
        const bool kda = std::any_of(mx.begin(), mx.end(), [](blueprint::Mixer x) { return x == blueprint::Mixer::Kda; });
        const bool kda_mla = std::all_of(mx.begin(), mx.end(), [](blueprint::Mixer x) {
            return x == blueprint::Mixer::Kda || x == blueprint::Mixer::Mla;
        });
        if (kda && kda_mla && exec->desc_.dims.hc_streams <= 1 && !mx.empty()) policy.native_kquant_experts = true;
    }
    const double share = opt.tp == 0 ? 1.0 : 1.0 / static_cast<double>(opt.tp);
    exec->ok_ = choose_formats(exec->model_, tensors, budget, share, policy, &exec->formats_, &exec->refusal_);
    if (!exec->ok_)
        exec->refusal_.reason += " (weight budget " + std::to_string(budget >> 20) + " MiB per GPU after reserving " +
                                 std::to_string(exec->reserve_.total() >> 20) + " MiB for a " +
                                 std::to_string(exec->reserve_.ctx) + "-token context and scratch, under the " +
                                 std::to_string(cap >> 20) + " MiB per-GPU share of the " +
                                 std::to_string(headroom::kTotalHbmCapBytes >> 30) + " GiB footprint cap)";
    if (exec->ok_) {  // one whole copy at the settled formats, for placement
        for (const auto& t : tensors) {
            if (t.role == quant::TensorRole::Other) continue;
            const auto fmt = t.role == quant::TensorRole::RoutedMoE ? exec->formats_.expert : exec->formats_.dense;
            exec->model_bytes_ += tensor_bytes(fmt, t.disk_type, t.shape[1], t.shape[0]);
        }
    }
    exec->tensors_ = tensors;
    if (exec->ok_ && opt.engine_factory) {  // device setup only for an admitted artifact
        std::string why;
        std::unique_ptr<Engine> e = opt.engine_factory(*exec, &why);
        if (!e) return fail("universal executor: engine attachment failed: " + (why.empty() ? std::string("unknown") : why));
        exec->engine_ = std::move(e);
    }
    if (err) err->clear();
    return exec;
}

std::unique_ptr<Executor> make_pack_executor(const std::string& artifact, blueprint::Description desc,
                                             const ops::ModelDesc& model, std::vector<TensorSpec> tensors,
                                             const FormatDecision& formats, uint64_t budget) {
    if (artifact.empty()) return nullptr;
    auto exec = std::unique_ptr<Executor>(new Executor());
    exec->ok_ = true;
    exec->artifact_ = artifact;
    exec->blueprint_ = desc.blueprint;
    exec->desc_ = std::move(desc);
    exec->model_ = model;
    exec->formats_ = formats;
    exec->tensors_ = std::move(tensors);
    exec->budget_ = budget;
    exec->model_bytes_ = formats.total_bytes;
    return exec;
}

} // namespace vegajet::universal
