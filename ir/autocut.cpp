// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/autocut.hpp"
#include "ir/promoter.hpp"
#include <algorithm>
#include <numeric>
#include <set>
#include <stdexcept>

namespace universal {
namespace {
void require(bool ok, const std::string& why) {
    if (!ok) throw std::invalid_argument("autocut: " + why);
}
using Id = std::pair<uint32_t, uint32_t>;
const Node& producer(const Graph& g, ValueId id) {
    for (const auto& n : g.nodes)
        if (std::find(n.outputs.begin(), n.outputs.end(), id) != n.outputs.end()) return n;
    throw std::invalid_argument("autocut: missing FFN producer");
}
void compact_bank(AutoCutGraph& out, ValueId id, const std::vector<uint32_t>& keep) {
    auto& desc = out.graph.values.at(id);
    require(desc.storage == Storage::Weight, "expert bank must be an immutable weight");
    const auto old = out.weights.at(id);
    auto stride = element_count(old.shape) / old.shape[0];
    auto shape = old.shape; shape[0] = keep.size();
    std::vector<float> data;
    for (auto e : keep) data.insert(data.end(), old.f32.begin()+e*stride, old.f32.begin()+(e+1)*stride);
    desc.shape = shape;
    out.weights.at(id) = CpuTensor::floats(shape, std::move(data));
    for (auto& w : out.graph.weights) if (w.value == id) {
        w.source_offset = 0; w.source_bytes = w.payload_extent = byte_count(desc);
    }
}
} // namespace
AutoCutGraph apply_autocut(const Graph& graph, const CpuBindings& weights,
                          const vegajet::planning::Plan& plan, bool capacity_mode) {
    validate_graph(graph);
    require(!plan.error, "refused planner decision: " + plan.error.message);
    require(!capacity_mode || plan.cut_experts.empty(), "capacity mode forbids cuts");
    if (plan.prediction) {
        require(!(plan.prediction->prune > 0 && plan.cut_experts.empty()), "prune fraction lacks expert IDs");
        require(!(plan.prediction->offload > 0 && plan.host_experts.empty()), "offload fraction lacks expert IDs");
    }
    require(weights.size() == graph.weights.size(), "missing or extra weight bindings");
    for (const auto& w : graph.weights) {
        require(weights.count(w.value), "missing weight binding");
        validate_tensor(graph.values[w.value], weights.at(w.value));
    }
    std::map<uint32_t, const Node*> routers;
    for (const auto& n : graph.nodes) if (n.kind == OpKind::MoERouter) {
        require(n.layer >= 0 && routers.emplace(uint32_t(n.layer), &n).second, "ambiguous layer router");
    }
    std::set<Id> cut, cold;
    auto collect = [&](const std::vector<vegajet::planning::ExpertId>& source, std::set<Id>& dest) {
        for (auto id : source) {
            auto r = routers.find(id.layer);
            require(r != routers.end() && id.expert < graph.values[r->second->inputs[0]].shape[1], "unknown layer/expert ID");
            require(dest.emplace(id.layer,id.expert).second, "duplicate expert ID");
        }
    };
    collect(plan.cut_experts, cut); collect(plan.host_experts, cold);
    for (auto id : cut) require(!cold.count(id), "expert cannot be both cut and cold");
    AutoCutGraph out{graph, weights, {}, {}, capacity_mode};
    std::map<NodeId, Node> selectors;
    std::set<ValueId> changed;
    for (const auto& entry : routers) {
        const auto layer = entry.first; const auto& router = *entry.second;
        auto count = graph.values[router.inputs[0]].shape[1];
        auto& keep = out.original_ids[layer];
        for (uint32_t e = 0; e < count; ++e) if (!cut.count({layer,e})) keep.push_back(e);
        require(keep.size() >= std::get<RouterAttrs>(router.attrs).top_k, "cut leaves fewer than top-k experts");
        if (keep.size() == count) continue;
        // A one-hot projection removes router logits BEFORE softmax/top-k. It
        // avoids -inf bindings and finite sentinel collisions at extreme logits.
        const auto prefix = "autocut.layer." + std::to_string(layer) + ".";
        ValueId selector = static_cast<ValueId>(out.graph.values.size());
        out.graph.values.push_back({selector,DType::F32,{keep.size(),count},Storage::Weight,prefix+"selector"});
        auto bytes = byte_count(out.graph.values.back());
        out.graph.weights.push_back({static_cast<WeightId>(out.graph.weights.size()),selector,prefix+"selector",0,bytes,bytes});
        std::vector<float> matrix(keep.size()*count);
        for (size_t i = 0; i < keep.size(); ++i) matrix[i*count+keep[i]] = 1;
        out.weights.emplace(selector,CpuTensor::floats({keep.size(),count},std::move(matrix)));
        ValueId scores = static_cast<ValueId>(out.graph.values.size());
        out.graph.values.push_back({scores,DType::F32,{graph.values[router.inputs[0]].shape[0],keep.size()},Storage::Temporary,prefix+"scores"});
        selectors.emplace(router.id,Node{0,router.layer,OpKind::Linear,{router.inputs[0],selector},{scores},NoAttrs{},prefix+"select"});
        out.graph.nodes[router.id].inputs[0] = scores;
        for (const auto& n : graph.nodes) {
            ValueId bank = UINT32_MAX;
            if (n.kind == OpKind::ExpertLinear && n.inputs[1] == router.outputs[0]) bank = n.inputs[2];
            if (n.kind == OpKind::Bias && n.inputs.size() == 3 && n.inputs[2] == router.outputs[0]) bank = n.inputs[1];
            if (bank == UINT32_MAX) continue;
            require(graph.values[bank].shape[0] == count, "expert bank/router size mismatch");
            // Shared banks across routers need a reviewed identity adapter.
            for (const auto& consumer : graph.nodes) if (std::find(consumer.inputs.begin(),consumer.inputs.end(),bank) != consumer.inputs.end())
                require((consumer.kind == OpKind::ExpertLinear && consumer.inputs[1] == router.outputs[0]) ||
                        (consumer.kind == OpKind::Bias && consumer.inputs.size() == 3 && consumer.inputs[2] == router.outputs[0]), "shared expert bank across routers");
            if (changed.insert(bank).second) compact_bank(out,bank,keep);
        }
    }
    std::vector<Node> nodes;
    for (auto n : out.graph.nodes) {
        auto it = selectors.find(n.id);
        if (it != selectors.end()) { auto s = it->second; s.id = nodes.size(); nodes.push_back(std::move(s)); }
        n.id = nodes.size(); nodes.push_back(std::move(n));
    }
    out.graph.nodes = std::move(nodes);
    validate_graph(out.graph);
    for (const auto& entry : routers) {
        const auto layer = entry.first;
        std::vector<uint32_t> selected;
        const auto& keep = out.original_ids.at(layer);
        for (size_t i = 0; i < keep.size(); ++i) if (cold.count({layer,keep[i]})) selected.push_back(i);
        if (selected.empty()) continue;
        const Node* combine = nullptr;
        for (const auto& n : out.graph.nodes) if (n.kind == OpKind::ExpertCombine && n.inputs[1] == entry.second->outputs[1]) {
            require(!combine, "ambiguous expert combine"); combine = &n;
        }
        require(combine, "missing expert combine");
        const auto ids = entry.second->outputs[0];
        std::vector<std::pair<ValueId, NodeId>> edges;
        // Peel only routed immutable biases. A dense/shared bias is not an expert bank.
        auto projection = [&](ValueId value, NodeId consumer, ValueId& bias, NodeId& bias_node) -> const Node& {
            const Node* node = &producer(out.graph, value);
            if (node->kind == OpKind::Bias) {
                require(node->inputs.size() == 3 && node->inputs[2] == ids &&
                            out.graph.values[node->inputs[1]].storage == Storage::Weight,
                        "cold bias must be a routed immutable bank");
                bias = node->inputs[1];
                bias_node = node->id;
                edges.emplace_back(node->outputs[0], consumer);
                consumer = node->id;
                node = &producer(out.graph, node->inputs[0]);
            }
            require(node->kind == OpKind::ExpertLinear, "cold FFN requires expert projections");
            edges.emplace_back(node->outputs[0], consumer);
            return *node;
        };
        ValueId gate_bias = UINT32_MAX, up_bias = UINT32_MAX, down_bias = UINT32_MAX;
        NodeId gate_bias_node = UINT32_MAX, up_bias_node = UINT32_MAX, down_bias_node = UINT32_MAX;
        const auto& down = projection(combine->inputs[0], combine->id, down_bias, down_bias_node);
        const auto& act = producer(out.graph,down.inputs[0]);
        const auto* attrs = std::get_if<ActivationAttrs>(&act.attrs);
        require(act.kind == OpKind::ActMul &&
                    (!attrs || attrs->kind == Activation::SwiGLU || attrs->kind == Activation::GptOss),
                "cold FFN activation unsupported");
        const auto& gate = projection(act.inputs[0], act.id, gate_bias, gate_bias_node);
        const auto& up = projection(act.inputs[1], act.id, up_bias, up_bias_node);
        require(gate.kind == OpKind::ExpertLinear && up.kind == OpKind::ExpertLinear &&
                    gate.inputs[0] == up.inputs[0] && gate.inputs[1] == ids && up.inputs[1] == ids &&
                    down.inputs[1] == ids,
                "cold FFN routing mismatch");
        require(out.graph.values[gate.inputs[0]].shape.size() == 2 &&
                out.graph.values[down.inputs[2]].shape[1] == out.graph.values[gate.inputs[0]].shape[1], "cold hidden shape");
        // Bypassing these intermediates is legal only for this closed FFN chain.
        edges.emplace_back(act.outputs[0], down.id);
        // The final FFN value is valid to observe; only internal values change
        // when dispatch replaces the chain (including the pre-bias down value).
        edges.erase(edges.begin());
        for (auto edge : edges) {
            require(std::find(out.graph.outputs.begin(),out.graph.outputs.end(),edge.first) == out.graph.outputs.end(), "cold intermediate is a graph output");
            for (const auto& n : out.graph.nodes)
                if (std::find(n.inputs.begin(),n.inputs.end(),edge.first) != n.inputs.end())
                    require(n.id == edge.second, "cold intermediate has another consumer");
        }
        ColdFfn f{gate.id,      up.id,          down.id, gate.inputs[0], ids,     gate.inputs[2],
                  up.inputs[2], down.inputs[2], layer,   keep,           selected};
        f.gate_bias = gate_bias;
        f.up_bias = up_bias;
        f.down_bias = down_bias;
        f.down_bias_node = down_bias_node;
        if (attrs && attrs->kind == Activation::GptOss)
            f.activation = {vegajet::cut::ActivationKind::GptOss, attrs->alpha, attrs->limit};
        out.cold.push_back(std::move(f));
    }
    return out;
}
CpuBindings interpret(const AutoCutGraph& program, const CpuBindings& inputs, CpuState& state,
                      vegajet::cut::OffloadBackend* backend, AutoCutRuntime* runtime) {
    auto bindings = program.weights;
    for (const auto& input : inputs) require(bindings.emplace(input).second, "input replaces a weight");
    require(program.cold.empty() || backend, "cold execution requires OffloadBackend");
    if (runtime) runtime->check_program(program);
    return detail::interpret_cold(program.graph,bindings,state,program.cold,backend,runtime);
}
namespace detail {
void offload_ffn(vegajet::cut::OffloadBackend& backend, const ColdFfn& f, uint32_t expert,
                 const CpuBindings& values, const float* input, float* output) {
    using namespace vegajet;
    auto matrix = [&](ValueId id) {
        const auto& w = values.at(id); auto rows = w.shape[1], cols = w.shape[2];
        return cut::MatrixView{w.f32.data()+expert*rows*cols,rows*cols*sizeof(float),rows,cols,transport::DType::F32};
    };
    auto bias = [&](ValueId id) -> cut::BiasView {
        if (id == UINT32_MAX) return {};
        const auto& b = values.at(id);
        auto width = b.shape[1];
        return {b.f32.data() + expert * width, width * sizeof(float), width, transport::DType::F32};
    };
    cut::WeightsView weights{matrix(f.gate_weight), matrix(f.up_weight), matrix(f.down_weight), bias(f.gate_bias),
                             bias(f.up_bias),       bias(f.down_bias),   f.activation};
    auto d = weights.gate.cols;
    auto buffer = [d](const float* p) { return transport::DeviceBuffer{transport::host_device,
        reinterpret_cast<uintptr_t>(p),d*sizeof(float),transport::DType::F32,alignof(float),transport::AddressKind::VirtualAddress}; };
    auto acquired = backend.acquire_slot();
    require(!acquired.error, "offload acquire: " + acquired.error.message);
    auto release = [&] { auto e = backend.release(acquired.slot); require(!e,"offload release: " + e.message); };
    auto error = backend.fill(acquired.slot,{f.layer,f.original_ids.at(expert)},weights);
    if (error) { release(); throw std::invalid_argument("autocut: offload fill: " + error.message); }
    auto submission = backend.compute(acquired.slot,{buffer(input),buffer(output),d});
    if (submission.error) { release(); throw std::invalid_argument("autocut: offload compute: " + submission.error.message); }
    // Timeout is not cancellation. Retain all borrowed buffers/weights and the
    // lease until terminal completion, even if a backend returns Pending to max.
    transport::WaitStatus done;
    do { done = backend.wait(submission.ticket,transport::Timeout::max()); }
    while (done.completion == transport::Completion::Pending);
    release();
    require(done.completion == transport::Completion::Complete && !done.error,"offload wait: " + done.error.message);
}
} // namespace detail
} // namespace universal
