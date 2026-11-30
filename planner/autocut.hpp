// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vegajet/planner.hpp"

namespace vegajet::planning {
// Internal CPU estimate policy; public Options/Plan have no capacity-mode flag.
// Complete per-layer expert inventory, sourced from tensor dimensions; traffic
// scores rank cold choices (lower first), never certify measured quality/speed.
struct ExpertCandidate {
    ExpertId id;
    uint64_t parameters = 0;
    double traffic = 0;
};
struct AutoCutOptions {
    bool capacity_mode = false; // explicit opt-in: no pruning; offload whole experts
    std::vector<ExpertCandidate> experts;
};
// Same quant/cost solver as solve(). Capacity mode preserves the requested floors
// and refuses rather than silently cutting or relaxing them. No serving readiness.
Plan solve_autocut(const ModelBudget&, const HwProfile&, const Options&, const AutoCutOptions&);
} // namespace vegajet::planning
