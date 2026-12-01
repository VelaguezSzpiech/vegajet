// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hw_profile.hpp"
#include "core/sharder.hpp"
#include "core/gguf_reader.hpp"
#include "vegajet/error.hpp"
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
namespace vegajet {
using HwProfile = hw::Profile;
// Optional probe facts absent from hw::Gpu; indexed in Profile::gpus order.
// Zero means unknown. Do not infer qualification from a SKU name.
struct CardCapabilities {
    std::string sku, isa;
    uint64_t bar0_bytes = 0;
    uint32_t pcie_gen = 0, pcie_width = 0;
    bool ecc_supported = false;
};
namespace planning {
struct ModelBudget {
    std::string name;
    double total_billion = 0, active_billion = 0;
    uint32_t layers = 0, experts = 0, topk = 0;
    double expert_fraction = 0, kv_kib_per_token = 0, source_max_bpw = 99;
    // Recurrent (SSM/GDN) state per sequence in KiB: conv ring + state matrix, allocated once per
    // sequence and independent of the token count. Zero for plain-attention and latent-attention
    // (MLA) models, whose per-token KV is fully described by kv_kib_per_token. It is not scaled by
    // context and not by the KV tier, so it is reported and budgeted separately.
    double fixed_state_kib = 0;
};
// Default per-GPU runtime overhead safety margin (MiB) reserved on top of the
// 1.6 GB base driver/allocator reserve to absorb engine arenas, scratch buffers,
// and runtime metadata so borderline models (~30 MB below raw capacity) never
// slip past the planner as "fits".
// Override via VEGAJET_PLANNER_HEADROOM_MIB (integer MiB, 0 disables) or Options::runtime_headroom_mib.
inline constexpr uint64_t kDefaultRuntimeHeadroomMiB = 256;
// Per-shard HBM2 arena / tensor alignment rounding slack (2 MiB per GPU shard).
inline constexpr uint64_t kShardAlignmentBytes = 2ull << 20;

// Decimal GB and GB/s (_gbs), not GiB or gigabits/s. See CONTRACTS for KV exception.
struct Options {
    double ram_gb = 128, ram_bw_gbs = 40;
    uint32_t context_tokens = 32768;
    double quality_floor = .98, speed_floor = .90;
    // Optional per-GPU runtime headroom override in MiB.
    // Unset: reads VEGAJET_PLANNER_HEADROOM_MIB if set, else kDefaultRuntimeHeadroomMiB.
    // Set to 0: disables extra runtime headroom and per-shard alignment slack.
    std::optional<uint64_t> runtime_headroom_mib;
};
// Legacy size/vram_used/offload fields are decimal GB; prune/miss/quality/speed are ratios.
struct Prediction {
    std::string quant;
    double bpw = 0, prune = 0, quality = 0, size = 0, vram_used = 0;
    double offload = 0, miss = 0, tok_s = 0, speed = 0, kv_gb = 0;
};
struct TensorPlacement {
    GgufTensorInfo source;
    std::string format;
    std::vector<shard::Range> rank_rows;
};
struct ExpertId { uint32_t layer = 0, expert = 0; };
struct Plan {
    status::Error error;
    std::optional<Prediction> prediction; // may exist on SpeedFloor refusal
    double usable_vram_gb = 0, aggregate_bw_gbs = 0;
    // Total runtime overhead + per-shard alignment safety margin reserved across all GPUs (bytes).
    uint64_t runtime_headroom_bytes = 0;
    std::vector<double> rank_share;
    // VJ-201/209 materialize these from tensor metadata and measured scores.
    bool placement_ready = false;
    std::vector<TensorPlacement> tensors;
    std::vector<ExpertId> host_experts, cut_experts;
    bool quality_measured = false; // reference solver never sets true
    bool meets_estimated_targets() const { return !error && prediction.has_value(); }
    std::string explain() const;
};
// CPU-only, deterministic reference estimates; no probing, allocation or file I/O.
Plan solve(const ModelBudget&, const HwProfile&, const Options& = {});
// Resolve effective per-GPU runtime headroom in MiB (Options > VEGAJET_PLANNER_HEADROOM_MIB > default).
uint64_t resolve_runtime_headroom_mib(const Options& = {});
// Compute total runtime overhead + per-shard alignment safety margin (bytes) across hw.gpus.
uint64_t compute_runtime_headroom_bytes(const HwProfile&, const Options& = {});
std::optional<ModelBudget> catalog_model(const std::string& key);
// Reference inventory is estimated, not hardware qualification. No mixed ISA TP.
status::Error inventory(const std::string& spec, HwProfile& out);
// Reuses the 32-row Hamilton sharder; invalid profile or rows > 2^53 throws invalid_argument.
std::vector<shard::Range> shard_rows(uint64_t rows, const HwProfile&);
} // namespace planning
using Plan = planning::Plan;
} // namespace vegajet
