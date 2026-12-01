// SPDX-License-Identifier: AGPL-3.0-only
// Schema-2 IR graph surgery for pipeline parallelism (VJ-311 C311-5).
//
// A whole-model graph is cut at a layer boundary into one graph per stage. Values produced in stage s
// and consumed in stage s+1 become that stage's inputs/outputs -- exactly the hidden states a
// pp::Link frame carries. Everything else travels with the value: its descriptor, the weights that
// only this stage reads, and the states only this stage touches. Node/Value/State/Weight IDs are
// renumbered per stage because the IR requires ID == table index.
//
// Not modelled here: a state written in one stage and read in another, or a value consumed more than
// one stage downstream. Both are refused instead of silently miscompiled.
#pragma once

#include "core/pp/pipeline.hpp"
#include "ir/graph.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace vegajet::pp {

struct IrStageGraph {
    universal::Graph graph;
    uint32_t layers = 0;
    // Boundary values in wire order, as IDs in `graph`: `input_values` arrive from the previous
    // stage, `output_values` leave for the next one. `*_sources` are the same values' whole-graph
    // IDs, so a driver can correlate a payload with the model graph.
    std::vector<universal::ValueId> input_values, output_values;
    std::vector<universal::ValueId> input_sources, output_sources;
    // (stage value id, whole-graph value id) for the graph inputs this stage reads and the weights it
    // owns; the engine binds per-request inputs by the whole-graph id.
    std::vector<std::pair<universal::ValueId, universal::ValueId>> graph_inputs, weight_values;
    // (stage state id, whole-graph state id) for the states this stage reads or writes.
    std::vector<std::pair<universal::StateId, universal::StateId>> states;
};

struct IrStagePlan {
    status::Error error;
    std::vector<IrStageGraph> stages;
    explicit operator bool() const { return !error; }
    uint32_t stage_count() const { return static_cast<uint32_t>(stages.size()); }
};

// Cuts `graph` into `stage_layers.size()` contiguous layer blocks; `stage_layers` gives the layer
// count of each stage and must sum to the graph's highest layer + 1. Nodes with layer < 0 are the
// prologue (before the first layer, e.g. embedding) or the epilogue (after the last layer, e.g. the
// output norm and head). Refuses an empty stage, a gap between the layer count and the graph, and
// any value or state that would have to skip a stage.
IrStagePlan split_ir_graph(const universal::Graph& graph, const std::vector<uint32_t>& stage_layers);

// Convenience: the layer counts of a scheduler plan (`plan.layers[i].size()`).
IrStagePlan split_ir_graph(const universal::Graph& graph, const StagePlan& plan);

} // namespace vegajet::pp
