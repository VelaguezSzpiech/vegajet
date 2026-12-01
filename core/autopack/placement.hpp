// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vegajet/planner.hpp"
#include "core/kv_cache.hpp"
#include "core/quant_repacker.hpp"

namespace vegajet::pack {
// Internal metadata placement, not a serving ABI or a repacker.
struct PlacementOptions {
    uint32_t context = 32768, batch = 1;
    kv::KvTier kv_type = kv::KvTier::F16;
    uint64_t reserve = 512ull << 20, workspace = 256ull << 20;
};
struct TensorSlice {
    GgufTensorInfo source;
    std::string role;
    uint32_t layer = UINT32_MAX, expert = UINT32_MAX;
    int rank = -1; // -1: RAM; cut payloads are retained, never silently discarded.
    bool cut = false;
    shard::Range rows;
    uint64_t source_offset = 0, bytes = 0;
};
struct CardCapacity {
    uint64_t capacity = 0, weights = 0, kv = 0, activations = 0, workspace = 0, reserve = 0, total = 0;
};
struct Sub4Plan;
struct Placement {
    bool fits = false;
    std::string error;
    std::vector<TensorSlice> slices;
    std::vector<CardCapacity> cards;
    uint64_t ram_bytes = 0;
    PlacementOptions options;
    // Optional applied fallback: source extents stay unchanged; card weights and
    // planned_bytes describe the packed slices (one guard per slice).
    std::string to_json(const Sub4Plan* = nullptr) const;
    std::string table() const;
};
// Passthrough source bytes; quant prediction is advisory until a repacker exists.
// Host/cut expert identities must be explicit; fractions alone are refused.
Placement place(const GgufFile&, const HwProfile&, const planning::Plan&, const PlacementOptions& = {});

// ---------------------------------------------------------------------------------------------------
// Sub-4-bit fallback (VJ-304). Metadata only: no weight is read. When the source-byte placement does
// not fit, routed experts (`role == "experts"`, on-card slices) can be packed to VJQ3_DOT8, or to
// VJQ2_DOT8 in capacity mode. Every other tensor class keeps its source bytes, host/cut experts keep
// the disk format, and an unpacksable class is a refusal -- never a silent passthrough.
// ---------------------------------------------------------------------------------------------------
enum class Sub4Mode { Off, Q3, Q2Capacity };
const char* sub4_mode_name(Sub4Mode);
struct Sub4Choice {
    std::string tensor, role, format; // role "experts"; format "VJ_Q3_DOT8" / "VJ_Q2_DOT8"
    uint32_t bits = 0, group = 0;
    uint64_t source_bytes = 0, planned_bytes = 0;
};
struct Sub4Plan {
    Sub4Mode mode = Sub4Mode::Off;
    bool tight = false;   // the source-byte placement does not fit
    bool fits = false;    // every card fits with the planned weights
    bool applied = false; // choices produced, every card fits
    bool capacity_mode = false;
    std::string error;
    std::vector<Sub4Choice> choices;
    std::vector<CardCapacity> cards; // same KV/activation/workspace/reserve, planned weights/total
    uint64_t saved_bytes = 0;
    std::string table() const;
    std::string to_json() const;
};
// Refuses (error set, no choices) when the placement failed for a non-capacity reason, when no routed
// expert slice exists, or when a class has no packable geometry/decoder.
Sub4Plan plan_sub4(const Placement&, Sub4Mode = Sub4Mode::Q3);
// Measured bandwidths must be for the same role/shape/M bucket. No environment
// reads or estimated bandwidth defaults: Q3 only, routed experts only, opt-in.
bool promote_sub4_q3(double q3_bw, double q4_bw, double kld, double kld_budget, bool routed_expert,
                     bool enabled = false);
} // namespace vegajet::pack
