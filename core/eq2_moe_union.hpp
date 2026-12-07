// SPDX-License-Identifier: AGPL-3.0-only
// Runtime opt-in for the Equation 2 MoE expert-union path.
//
// A/B inside ONE warm process: VEGAJET_EQ2_MOE_UNION=1 turns the union path on, anything else (unset, empty, "0",
// or any other value) leaves the existing per-slot routed-MoE path in place. Nothing else about a graph, a model or
// a weight upload changes, so a benchmark can flip the variable and re-run without reloading weights.
//
// The decision is resolved once per process: a decode loop must not call getenv() per token, and a toggle that
// could change under the runtime's feet would make the two arms of an A/B unmeasurable.
#pragma once

#include "ops/kernels/vj_moe_eq2_desc.hpp"

#include <cstdint>

namespace vegajet::eq2 {

// True when the union path is enabled for this process. Reads VEGAJET_EQ2_MOE_UNION on the first call only.
bool moe_union_enabled();

// Test seam: 0 / 1 pin the decision, -1 re-reads the environment on the next query. Never used by the runtime.
void moe_union_set_enabled_for_test(int value);

// Geometry of one MoE layer that the union kernels must serve. Validated at bind time when the toggle is on, so a
// graph that cannot be served fails closed with a reason instead of silently falling back to the per-slot path.
struct UnionGeometry {
    uint32_t experts = 0;    // routed experts per layer
    uint32_t ff_local = 0;   // expert intermediate width on this rank
    uint32_t d_model = 0;    // model width
    uint32_t top_k = 0;      // experts per token
    uint32_t tp_world = 1;   // 1 or 3
};

// nullptr when the geometry is serviceable; otherwise a static reason string.
const char* union_geometry_violation(const UnionGeometry& g);

// The parallel slots a full batch of `M` tokens needs (M * top_k), and whether it fits the frozen plan bounds.
bool union_slots_fit(uint32_t M, uint32_t top_k);

} // namespace vegajet::eq2
