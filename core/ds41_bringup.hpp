// SPDX-License-Identifier: AGPL-3.0-only
// Offline bring-up of a converted pack directory (pack.json + pack.idx + payload shards) for the DS41 token plan.
//
// Opens the pack through the same seam the engine uses (WeightStreamer::open_pack), reads the model constants from the
// checkpoint config the pack names (headers only; a pack carries no per-layer structure of its own), builds blueprint::Dims and
// the lowered TokenPlan, then validates -- on the CPU, no device -- that every tensor the plan binds is in the pack with the
// geometry and settled format the lowering assumes. Nothing in here names a model: shapes, roles and formats drive every check.
#pragma once

#include "core/vjpack_manifest.hpp"
#include "core/vm_ds41_engram_host.hpp"
#include "core/universal_executor.hpp"
#include "core/vm_lower_ds41.hpp"
#include "models/model_blueprints.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace vegajet::bringup {

struct Options {
    uint32_t tp = 3;
    std::string source_dir;           // checkpoint dir for config + tensor headers; default: manifest source dir, then <pack>/../source
    std::string layers = "all", mtp = "all";
    std::string dump_hidden;          // --dump-hidden FILE.npz (checked writable; captured by the engine when it runs)
    std::string dump_logits;          // --dump-logits FILE.vjlg (VJLG v1 full-vocab logits; checked writable)
    bool probe_payload = true;        // read a few wo_a rows from the payload and dequantise them to bf16
    // Offline VRAM-sizing only: skip payload probe reads/overrides validation (the DSpark MTP banks are now remapped
    // and loadable without a pack rebuild; this flag only keeps the sizing path allocation-only).
    bool sizing_only = false;
};

// Source checkpoint expert ids stored in a pack bank for one block, sorted ascending. A pruned bank's dense
// stored index k maps to ids[k] (e.g. Recipe D mtp.0 keeps 44 of 128 with original ids); a full bank is 0..n-1.
// Empty when the pack carries no routed experts for the block.
std::vector<uint32_t> pack_expert_ids(const vjpack::manifest::Index& idx, bool mtp, int layer);

struct WeightCheck {
    uint64_t expected = 0, mapped = 0, missing = 0, mismatched = 0;
    uint64_t routed_checked = 0, scales_checked = 0, w4_checked = 0, wo_a_layers = 0;
    uint64_t wo_a_bf16_bytes_per_layer = 0;
    uint64_t routers_pruned = 0;          // router rows / biases cut to the kept experts (expected)
    uint64_t recovered = 0;               // tensors the pack carries truncated by the prune rule (see Result::source_overrides)
    std::vector<std::string> warnings;   // pack defects that do not affect the backbone run (DSpark blocks)
    std::vector<std::string> errors;     // first 32
    uint64_t error_count = 0;
    void fail(const std::string& m) { ++error_count; if (errors.size() < 32) errors.push_back(m); }
};

struct Result {
    vjpack::manifest::Manifest manifest;
    vjpack::manifest::Index index;
    std::string pack_dir, source_dir;
    vmplan::Ds41Recipe recipe = vmplan::Ds41Recipe::BTrunkW4;
    vmplan::Ds41Spec spec;
    // DSpark mtp.K kept expert ids in packed storage order (sorted ascending); empty when the block is not pruned/selected.
    std::map<int, std::vector<uint32_t>> mtp_experts;
    blueprint::Dims dims;
    vmplan::TokenPlan plan;
    vmplan::Ds41Report report;
    WeightCheck wc;
    std::string moe_object;
    bool wo_a_accepted_bf16 = false;
    uint32_t sub4_activation_ops = 0;
    bool sizing_only = false;
    // Tensors whose pack payload is a truncated prefix of the checkpoint tensor (the converter's expert-prune rule sliced a
    // tensor that is not expert-indexed because its leading extent equals the layer's expert count). The pack bytes are
    // a strict prefix of the real ones, so the executor must read these from the checkpoint shard instead.
    struct SourceOverride { std::string name; uint64_t pack_bytes = 0, source_bytes = 0; };
    std::vector<SourceOverride> source_overrides;
    // External two-region Engram tables (pack.json `external`) and the hash-table image the host reader needs (empty = not found).
    std::vector<vmds41::EngramSource> engram_sources;
    std::string engram_tables_path;
    std::string legacy_text, engram_text, shortlist_text, wo_a_probe_text, dump_text, logits_dump_text, io_text, override_text;
    bool ok() const { return wc.error_count == 0 && plan.missing.empty() && report.lowered_all() && wo_a_accepted_bf16; }
};

// One checkpoint tensor the executor serves instead of the pack's truncated copy (Result::source_overrides).
struct SourceTensor {
    std::string name;
    std::vector<uint8_t> bytes;   // the whole checkpoint tensor, exactly as stored
};

// Reads every Result::source_overrides tensor in full from the checkpoint (Result::source_dir) and proves each pack payload is a
// strict byte prefix of it (so the override can only ADD the cut-off tail, never disagree with what the pack holds). The
// engine's weight binder reads these buffers instead of the pack range. False + *err on the first disagreement.
bool resolve_source_overrides(const Result& r, std::vector<SourceTensor>* out, std::string* err);

// A directory that holds a pack manifest and index.
bool is_pack_dir(const std::string& path);

// Fills `r` (false + *err when the pack cannot be opened at all; weight problems land in r.wc / r.plan instead).
bool open_and_plan(const std::string& pack_dir, const Options& o, Result* r, std::string* err);

// `vegajet bench <pack> --dry-run`: open_and_plan + a printed report. 0 on a clean pass, 1 on validation errors, 2 on usage/open errors.
int run_dry(const std::string& pack_dir, const Options& o, std::FILE* out, Result* planned = nullptr);

// Builds the universal::Executor a VmEngine binds from a converted pack: TensorSpecs under blk.<N>.<role> canonical
// names (global roles token_embd/output/output_norm), a blueprint::Description from the manifest/config Dims, a
// FormatDecision from the pack manifest, and the per-tensor FP8-block / routed-expert metadata. `overrides` are the
// whole-checkpoint tensors from resolve_source_overrides; their full byte extents size those TensorSpecs.
std::unique_ptr<universal::Executor> build_executor(const Result& r, const std::vector<SourceTensor>& overrides,
                                                    std::string* err);

}  // namespace vegajet::bringup
