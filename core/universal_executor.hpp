// SPDX-License-Identifier: AGPL-3.0-only
// The unified executor: the single entry `vegajet run` and `vegajet serve` both use, with no model-name
// branch anywhere on the path.
//
// What open_executor() does, in this order, and nothing else:
//   1. parse the artifact's GGUF metadata (core/gguf_reader) -- an unreadable or malformed file is an error
//      and no Executor is returned;
//   2. lower it to a blueprint Description and then to HEAD's ops::ModelDesc, so every dimension comes from
//      the file rather than from a table of known models;
//   3. classify each projection tensor by ROLE from its name (the same vocabulary core/autopack/placement
//      uses), so a tensor's format is decided by what it is, not by which model it belongs to;
//   4. settle every format and the per-GPU budget through ops/universal_support::choose_formats -- a refusal
//      there happens BEFORE any allocation and is reported with the tensor, the op and the shape.
//
// It is deliberately usable from a CPU-only build: step 4 is pure host arithmetic and this file opens no
// device node, so a test can validate an artifact's admissibility without a GPU present.
//
// Token generation goes through an attached Engine. open_executor() calls ExecutorOptions::engine_factory (the
// KFD runtime in a GPU build, a mock in ctest) only AFTER the support gate admitted the artifact, so a refused
// artifact never reaches device setup. With no engine attached, generate_fn() reports exactly that in
// GenerateResult::error rather than inventing output.
#pragma once

#include "core/quant_repacker.hpp"
#include "core/server.hpp"
#include "core/vram_headroom.hpp"
#include "models/model_blueprints.hpp"
#include "ops/layer_plan.hpp"
#include "ops/universal_support.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vegajet::universal {

class Executor;

// The token path behind an Executor. Implementations own their device state; generate() is called from the
// front end's worker thread(s).
class Engine {
public:
    virtual ~Engine() = default;
    virtual serve::GenerateResult generate(const serve::GenerateRequest& req, const serve::TokenSink& sink) = 0;
    virtual std::string name() const = 0;
};

// Builds the engine for an admitted executor (formats settled, budget known). nullptr + *err = attachment failed;
// open_executor then fails with that error instead of returning an executor without a token path.
using EngineFactory = std::function<std::unique_ptr<Engine>(const Executor&, std::string* err)>;

struct ExecutorOptions {
    std::string artifact;                     // path to the model file
    uint32_t tp = 0;                          // tensor-parallel width; 0 = decide from the hardware profile
    uint32_t ctx = 0;                         // context tokens; 0 = the artifact's own default
    bool serve = false;                       // true for `vegajet serve`, false for `run`
    // Per-GPU weight budget the format decision is checked against. 0 = split the profile's total VRAM
    // across the planned GPUs. It is an explicit field so a test can pin the budget it wants to exercise
    // instead of depending on whichever machine it runs on.
    uint64_t vram_budget_bytes = 0;
    // Format policy handed to choose_formats; default is lossless-first with the sub-4-bit tiers admitted.
    FormatPolicy policy{};
    EngineFactory engine_factory;             // empty = validate only (no token path)
};

// Role of one tensor, from its name alone. Model-agnostic: the routed-expert marker, the token embedding
// and output projection, MTP/NextN draft heads, shared experts and the dense projection families. Anything
// unrecognised is Other (norms, gates, small vectors), which carries no projection format.
quant::TensorRole classify_tensor(const std::string& name);

class Executor {
public:
    // False when the support gate refused the artifact: nothing was sized and nothing was allocated.
    bool ok() const { return ok_; }
    const Refusal& refusal() const { return refusal_; }

    // The one token path both front ends consume. In this tree it reports that no engine is attached.
    serve::GenerateFn generate_fn();
    const Engine* engine() const { return engine_.get(); }

    // The lowered descriptor and the settled format decision, for the planner and for diagnostics.
    const ops::ModelDesc& model() const { return model_; }
    const FormatDecision& formats() const { return formats_; }
    const std::string& artifact() const { return artifact_; }
    uint64_t vram_budget_bytes() const { return budget_; }  // the weight budget, after the context reserve
    const headroom::Reserve& context_reserve() const { return reserve_; }
    uint64_t total_vram_bytes() const { return formats_.total_bytes; }
    uint32_t tensor_count() const { return formats_.n_tensors; }
    const std::string& blueprint() const { return blueprint_; }
    // One whole copy of the device weights at the settled formats (all ranks together); 0 when refused.
    uint64_t model_bytes() const { return model_bytes_; }
    // Pre-tokenizer family selected from tokenizer.ggml.pre (bpe::pretok_name).
    const std::string& pretokenizer() const { return pretok_; }
    // The blueprint description the model was lowered from, and every weight with its role / disk type / shape
    // (for the engine's token plan, placement and hot-tensor clustering).
    const blueprint::Description& description() const { return desc_; }
    const std::vector<TensorSpec>& tensors() const { return tensors_; }

private:
    friend std::unique_ptr<Executor> open_executor(const ExecutorOptions&, std::string*);
    friend std::unique_ptr<Executor> make_pack_executor(const std::string&, blueprint::Description, const ops::ModelDesc&,
                                                        std::vector<TensorSpec>, const FormatDecision&, uint64_t);

    bool ok_ = false;
    Refusal refusal_;
    ops::ModelDesc model_;
    FormatDecision formats_;
    std::string artifact_, blueprint_, pretok_;
    uint64_t budget_ = 0, model_bytes_ = 0;
    headroom::Reserve reserve_;  // per-GPU state + scratch held back from the weight budget
    std::shared_ptr<Engine> engine_;
    blueprint::Description desc_;
    std::vector<TensorSpec> tensors_;
};

// Returns nullptr (and sets *err) when the artifact cannot be read or lowered. Returns an Executor whose
// ok() is false when it lowers cleanly but the support gate refuses it, so the caller can print the
// refusal verbatim instead of a parse error.
std::unique_ptr<Executor> open_executor(const ExecutorOptions& opt, std::string* err);

// Builds an Executor from a converted pack's already-derived description/format metadata (no GGUF header exists
// for a pack directory). The artifact path is the pack directory; WeightStreamer::open enters pack mode on it.
std::unique_ptr<Executor> make_pack_executor(const std::string& artifact, blueprint::Description desc,
                                             const ops::ModelDesc& model, std::vector<TensorSpec> tensors,
                                             const FormatDecision& formats, uint64_t budget);

} // namespace vegajet::universal
