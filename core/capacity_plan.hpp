// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "planner/autocut.hpp"
#include <string>

namespace vegajet::planning {
// Internal CPU planning API, not a change to the frozen SDK. Exact serialized
// bytes, not a quantizer/quality claim. Dense weights are TP-sharded, never cut.
enum class Residency { Vram, Ddr, Disk };
struct CapacityExpert {
    ExpertId id;
    uint64_t bytes = 0;
    double traffic = 0; // measured expected touches/token (zero is cold)
};
struct CapacityInput {
    uint64_t model_bytes = 0, dense_bytes = 0;
    std::vector<CapacityExpert> experts;
    // Per-rank KV + scratch + runtime reserve, explicit and already in bytes.
    std::vector<uint64_t> reserved_vram;
    uint64_t host_ram_bytes = 0, host_reserved_bytes = 0;
    uint64_t stream_window_bytes = 64ull << 20, stream_row_bytes = 4ull << 20;
    bool allow_disk = true;
    double ram_gbs = 0, disk_gbs = 0; // measured, mandatory for used tiers
};
struct CapacityPlacement {
    ExpertId id;
    Residency tier = Residency::Disk;
    uint64_t bytes = 0;
    std::vector<uint64_t> rank_bytes; // nonempty only for VRAM TP rows
};
struct CapacityPlan {
    bool capacity_fits = false; // byte feasibility, separate from bandwidth gate
    std::vector<std::string> refuse;
    std::vector<CapacityPlacement> experts;
    std::vector<uint64_t> rank_weight_bytes, rank_usable_bytes;
    uint64_t vram_bytes = 0, ddr_bytes = 0, disk_bytes = 0, host_used_bytes = 0;
    double cold_fraction = 0, cold_fraction_cap = 0, predicted_tok_s = 0;
    bool accepted() const { return capacity_fits && refuse.empty(); }
    std::string explain() const;
};
CapacityPlan capacity_plan(const HwProfile&, const CapacityInput&);
// Exact rational bpw accounting, rounded UP to a byte; throws on overflow.
uint64_t capacity_weight_bytes(uint64_t parameters, uint64_t bpw_num, uint64_t bpw_den);
} // namespace vegajet::planning
