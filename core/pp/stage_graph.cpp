// SPDX-License-Identifier: AGPL-3.0-only
#include "core/pp/stage_graph.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

namespace vegajet::pp {

namespace {

using namespace universal;
using status::ErrorCode;

bool contains(const std::vector<ValueId>& ids, ValueId id) {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}

} // namespace

IrStagePlan split_ir_graph(const Graph& g, const std::vector<uint32_t>& stage_layers) {
    IrStagePlan out;
    const auto reject = [&out](ErrorCode code, const std::string& msg) {
        out.error = {code, "stage split: " + msg};
        out.stages.clear();
        return out;
    };
    try {
        validate_graph(g);
    } catch (const std::invalid_argument& e) {
        return reject(ErrorCode::InvalidInput, e.what());
    }
    const uint32_t stages = static_cast<uint32_t>(stage_layers.size());
    if (stages == 0) return reject(ErrorCode::InvalidInput, "no stages requested");

    // Layer range and the layer-less prologue/epilogue around it.
    int32_t max_layer = -1;
    size_t first_layered = g.nodes.size(), last_layered = 0;
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        if (g.nodes[i].layer < 0) continue;
        max_layer = std::max(max_layer, g.nodes[i].layer);
        if (first_layered == g.nodes.size()) first_layered = i;
        last_layered = i;
    }
    if (max_layer < 0) return reject(ErrorCode::InvalidInput, "graph has no layered nodes");
    const uint64_t layers = static_cast<uint64_t>(max_layer) + 1;
    uint64_t total = 0;
    for (uint32_t count : stage_layers) {
        if (count == 0) return reject(ErrorCode::NoPlan, "every stage needs at least one layer");
        total += count;
    }
    if (total != layers)
        return reject(ErrorCode::NoPlan, "stage layer counts sum to " + std::to_string(total) + " but the graph has " +
                                             std::to_string(layers));
    std::vector<uint32_t> stage_of_layer(layers);
    {
        uint32_t stage = 0;
        uint64_t pos = 0;
        for (uint32_t count : stage_layers) {
            for (uint32_t k = 0; k < count; ++k)
                stage_of_layer[pos++] = stage;
            ++stage;
        }
    }

    std::vector<uint32_t> node_stage(g.nodes.size());
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        const int32_t layer = g.nodes[i].layer;
        if (layer >= 0) {
            if (static_cast<uint64_t>(layer) >= layers)
                return reject(ErrorCode::InvalidInput, "node '" + g.nodes[i].role + "' has an out-of-range layer");
            node_stage[i] = stage_of_layer[static_cast<size_t>(layer)];
        } else if (i < first_layered) {
            node_stage[i] = 0; // prologue: embedding lives with the first stage
        } else if (i > last_layered) {
            node_stage[i] = stages - 1; // epilogue: final norm and head close the last stage
        } else {
            return reject(ErrorCode::NoPlan, "layer-less node '" + g.nodes[i].role + "' sits between layers");
        }
    }

    std::map<ValueId, size_t> producer;
    for (size_t i = 0; i < g.nodes.size(); ++i)
        for (ValueId id : g.nodes[i].outputs)
            producer[id] = i;

    // Values crossing a cut: one hop only, in wire order (first consumer order, deduplicated).
    std::vector<std::vector<ValueId>> boundary_in(stages), boundary_out(stages);
    std::vector<std::set<ValueId>> seen_out(stages);
    std::set<ValueId> seen_in; // a value has one first-consumer stage, so one set covers every cut
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        for (ValueId id : g.nodes[i].inputs) {
            auto it = producer.find(id);
            if (it == producer.end()) continue;
            const uint32_t from = node_stage[it->second], to = node_stage[i];
            if (to <= from) continue;
            if (to != from + 1)
                return reject(ErrorCode::NoPlan,
                              "value '" + g.values[id].debug_name + "' would skip stage " + std::to_string(from + 1));
            if (seen_in.insert(id).second) boundary_in[to].push_back(id);
            if (seen_out[from].insert(id).second) boundary_out[from].push_back(id);
        }
    }
    for (ValueId id : g.outputs) {
        auto it = producer.find(id);
        if (it == producer.end() || node_stage[it->second] != stages - 1)
            return reject(ErrorCode::NoPlan,
                          "graph output '" + g.values[id].debug_name + "' is not produced by the last stage");
    }
    // A state written in one stage and read in another would need its own wire message.
    std::vector<std::set<uint32_t>> state_stages(g.states.size());
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        const auto* sa = std::get_if<StateAttrs>(&g.nodes[i].attrs);
        if (sa) state_stages[sa->state].insert(node_stage[i]);
    }
    for (size_t s = 0; s < g.states.size(); ++s)
        if (state_stages[s].size() > 1)
            return reject(ErrorCode::NoPlan,
                          "state '" + g.states[s].debug_name + "' is shared across a stage boundary");

    out.stages.resize(stages);
    for (uint32_t s = 0; s < stages; ++s) {
        IrStageGraph& sg = out.stages[s];
        sg.layers = stage_layers[s];
        std::vector<bool> need(g.values.size(), false), use_state(g.states.size(), false),
            use_weight(g.weights.size(), false);
        for (size_t i = 0; i < g.nodes.size(); ++i) {
            if (node_stage[i] != s) continue;
            for (ValueId id : g.nodes[i].inputs)
                need[id] = true;
            for (ValueId id : g.nodes[i].outputs)
                need[id] = true;
            const auto* sa = std::get_if<StateAttrs>(&g.nodes[i].attrs);
            if (sa) {
                use_state[sa->state] = true;
                need[g.states[sa->state].initial_effect] = true;
            }
        }
        for (size_t w = 0; w < g.weights.size(); ++w)
            if (need[g.weights[w].value]) use_weight[w] = true;

        std::vector<ValueId> order;
        for (ValueId id = 0; id < g.values.size(); ++id)
            if (need[id]) order.push_back(id);
        std::map<ValueId, ValueId> remap;
        for (size_t i = 0; i < order.size(); ++i)
            remap[order[i]] = static_cast<ValueId>(i);
        for (ValueId id : order) {
            ValueDesc v = g.values[id];
            v.id = remap[id];
            if (contains(boundary_in[s], id)) v.storage = Storage::Input;
            sg.graph.values.push_back(std::move(v));
        }
        sg.graph.schema_version = g.schema_version;
        sg.graph.family = g.family;

        std::set<ValueId> claimed;
        for (ValueId id : g.inputs)
            if (need[id]) {
                sg.graph.inputs.push_back(remap[id]);
                sg.graph_inputs.emplace_back(remap[id], id);
                claimed.insert(id);
            }
        for (ValueId id : boundary_in[s]) {
            if (claimed.insert(id).second) sg.graph.inputs.push_back(remap[id]);
            sg.input_values.push_back(remap[id]);
            sg.input_sources.push_back(id);
        }
        for (size_t w = 0; w < g.weights.size(); ++w) {
            if (!use_weight[w]) continue;
            WeightRef ref = g.weights[w];
            ref.id = static_cast<WeightId>(sg.graph.weights.size());
            ref.value = remap[ref.value];
            sg.weight_values.emplace_back(ref.value, g.weights[w].value);
            sg.graph.weights.push_back(std::move(ref));
        }
        std::map<StateId, StateId> state_map;
        for (size_t i = 0; i < g.states.size(); ++i) {
            if (!use_state[i]) continue;
            StateDesc desc = g.states[i];
            desc.id = static_cast<StateId>(sg.graph.states.size());
            desc.initial_effect = remap[desc.initial_effect];
            state_map[static_cast<StateId>(i)] = desc.id;
            sg.states.emplace_back(desc.id, static_cast<StateId>(i));
            sg.graph.states.push_back(std::move(desc));
        }
        for (size_t i = 0; i < g.nodes.size(); ++i) {
            if (node_stage[i] != s) continue;
            Node n = g.nodes[i];
            n.id = static_cast<NodeId>(sg.graph.nodes.size());
            for (ValueId& id : n.inputs)
                id = remap.at(id);
            for (ValueId& id : n.outputs)
                id = remap.at(id);
            if (const auto* sa = std::get_if<StateAttrs>(&n.attrs)) n.attrs = StateAttrs{state_map.at(sa->state)};
            sg.graph.nodes.push_back(std::move(n));
        }
        if (s + 1 == stages) {
            for (ValueId id : g.outputs) {
                sg.graph.outputs.push_back(remap.at(id));
                sg.output_sources.push_back(id);
            }
        } else {
            if (boundary_out[s].empty())
                return reject(ErrorCode::NoPlan, "stage " + std::to_string(s) + " produces no value for stage " +
                                                     std::to_string(s + 1) + "; the cut has nothing to ship");
            for (ValueId id : boundary_out[s]) {
                sg.output_values.push_back(remap.at(id));
                sg.output_sources.push_back(id);
            }
            sg.graph.outputs = sg.output_values;
        }
        try {
            validate_graph(sg.graph);
        } catch (const std::invalid_argument& e) {
            return reject(ErrorCode::InvalidInput, "stage " + std::to_string(s) + " graph: " + e.what());
        }
    }
    return out;
}

IrStagePlan split_ir_graph(const Graph& g, const StagePlan& plan) {
    if (!plan.ok) {
        IrStagePlan out;
        out.error = plan.error ? plan.error : status::Error{ErrorCode::NoPlan, "invalid stage plan"};
        return out;
    }
    std::vector<uint32_t> counts;
    counts.reserve(plan.layers.size());
    for (const auto& range : plan.layers)
        counts.push_back(static_cast<uint32_t>(range.size()));
    return split_ir_graph(g, counts);
}

} // namespace vegajet::pp
