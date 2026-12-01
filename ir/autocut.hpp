// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ir/cpu.hpp"
#include "vegajet/planner.hpp"
#include "vegajet/offload.hpp"

namespace universal {
class AutoCutRuntime;
// Internal CPU execution specialization, not a serialized Graph/schema extension.
struct ColdFfn {
    NodeId gate, up, down;
    ValueId hidden, ids, gate_weight, up_weight, down_weight;
    uint32_t layer;
    // Compact routing index -> original semantic ID. Cuts never become cold IDs.
    std::vector<uint32_t> original_ids, cold_ids;
    ValueId gate_bias = UINT32_MAX, up_bias = UINT32_MAX, down_bias = UINT32_MAX;
    NodeId down_bias_node = UINT32_MAX;
    vegajet::cut::ActivationDesc activation{};
};
struct AutoCutGraph {
    Graph graph;
    CpuBindings weights;
    std::vector<ColdFfn> cold;
    std::map<uint32_t, std::vector<uint32_t>> original_ids;
    bool capacity_mode = false;
};
// Pure, transactional specialization of a lowered model. Cut rows are physically
// removed from routing and expert banks; ascending original IDs preserve tie order.
// RouterAttrs::renormalize is preserved. No new op/attribute/schema is introduced.
AutoCutGraph apply_autocut(const Graph&, const CpuBindings& weights,
                          const vegajet::planning::Plan&, bool capacity_mode = false);
// Executes a specialization through the ordinary CPU interpreter. Cold work is
// synchronous acquire/fill/compute/terminal-wait/release; combine order unchanged.
CpuBindings interpret(const AutoCutGraph&, const CpuBindings& inputs, CpuState&,
                      vegajet::cut::OffloadBackend* backend = nullptr, AutoCutRuntime* runtime = nullptr);
namespace detail {
CpuBindings interpret_cold(const Graph&, const CpuBindings&, CpuState&,
                          const std::vector<ColdFfn>&, vegajet::cut::OffloadBackend*, AutoCutRuntime* = nullptr);
void offload_ffn(vegajet::cut::OffloadBackend&, const ColdFfn&, uint32_t expert,
                 const CpuBindings&, const float* input, float* output);
}
} // namespace universal
