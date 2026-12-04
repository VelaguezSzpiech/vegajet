// SPDX-License-Identifier: AGPL-3.0-only
#include "core/universal_executor.hpp"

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
    if (!hw::load(path, prof, &why) || prof.gpus.empty()) return 0;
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
    if (name == "token_embd.weight" || name == "output.weight" || name == "output.bias" ||
        has(name, "token_embd") || has(name, "lm_head"))
        return quant::TensorRole::VocabHead;
    // Norms and biases are vectors even when they carry a projection family in their name
    // (blk.1.attn_norm.weight, blk.1.attn_q.bias), so this test must come before the projection families or
    // they would be handed a projection format they cannot have.
    if (has(name, "norm") || has(name, ".bias")) return quant::TensorRole::Other;
    if (has(name, ".attn_") || has(name, ".ffn_") || has(name, ".wq") || has(name, ".wk") || has(name, ".wv") ||
        has(name, ".wo") || has(name, "linear_attn") || has(name, "ssm_") || has(name, "conv1d"))
        return quant::TensorRole::DenseProj;
    return quant::TensorRole::Other;
}

serve::GenerateFn Executor::generate_fn() {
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

    GgufFile file;
    if (!file.open(opt.artifact))
        return fail("universal executor: cannot read " + opt.artifact + ": " + file.error());

    blueprint::Description desc;
    std::string why;
    if (!blueprint::describe(file, desc, &why))
        return fail("universal executor: " + opt.artifact + " does not describe a supported architecture: " + why);

    auto exec = std::unique_ptr<Executor>(new Executor());
    exec->artifact_ = opt.artifact;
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
    exec->budget_ = budget;

    const double share = opt.tp == 0 ? 1.0 : 1.0 / static_cast<double>(opt.tp);
    exec->ok_ = choose_formats(exec->model_, tensors, budget, share, opt.policy, &exec->formats_, &exec->refusal_);
    if (err) err->clear();
    return exec;
}

} // namespace vegajet::universal
