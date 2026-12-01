// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/graph.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace universal {
namespace {
void require(bool ok, const std::string& msg) { if (!ok) throw std::invalid_argument(msg); }
template<class T> const T& attr(const Node& n) {
    const auto* a = std::get_if<T>(&n.attrs);
    require(a != nullptr, "incorrect attribute type");
    return *a;
}
void check_node(const Graph& g, const Node& n) {
    auto arity = [&](size_t i, size_t o) {
        require(n.inputs.size() == i && n.outputs.size() == o, "arity");
    };
    auto in = [&](size_t i) -> const ValueDesc& { return g.values.at(n.inputs.at(i)); };
    auto out = [&](size_t i) -> const ValueDesc& { return g.values.at(n.outputs.at(i)); };
    auto typed = [&](const ValueDesc& v, DType t, size_t rank) {
        require(v.dtype == t && v.shape.size() == rank, "dtype/rank");
    };
    auto same = [&](const ValueDesc& a, const ValueDesc& b) {
        require(a.dtype == b.dtype && a.shape == b.shape, "shape/dtype mismatch");
    };
    switch (n.kind) {
    case OpKind::Linear:
        arity(2, 1); attr<NoAttrs>(n);
        typed(in(0), DType::F32, 2); typed(in(1), DType::F32, 2); typed(out(0), DType::F32, 2);
        require(in(0).shape[1] == in(1).shape[1] && out(0).shape == Dims{in(0).shape[0], in(1).shape[0]}, "linear axes [M,K] x [N,K]");
        break;
    case OpKind::Embed:
        arity(2, 1); attr<NoAttrs>(n);
        typed(in(0), DType::U32, 1); typed(in(1), DType::F32, 2); typed(out(0), DType::F32, 2);
        require(out(0).shape == Dims{in(0).shape[0], in(1).shape[1]}, "embedding axes"); break;
    case OpKind::View:
        arity(1, 1); attr<NoAttrs>(n);
        require(in(0).dtype != DType::Effect && in(0).dtype == out(0).dtype && element_count(in(0).shape) == element_count(out(0).shape), "view element count/dtype"); break;
    case OpKind::Bias:
        require(n.inputs.size() == 2 || n.inputs.size() == 3, "bias arity");
        arity(n.inputs.size(), 1); attr<NoAttrs>(n); same(in(0), out(0));
        require(in(0).dtype == DType::F32 && in(1).dtype == DType::F32 && in(0).shape.back() == in(1).shape.back(), "bias width/dtype");
        if (n.inputs.size() == 2) typed(in(1), DType::F32, 1);
        else {
            typed(in(0), DType::F32, 3); typed(in(1), DType::F32, 2); typed(in(2), DType::U32, 2);
            require(in(2).shape == Dims{in(0).shape[0], in(0).shape[1]}, "expert bias slots");
        }
        break;
    case OpKind::RMSNorm:
        arity(2, 1); require(in(0).dtype == DType::F32, "norm dtype"); typed(in(1), DType::F32, 1); same(in(0), out(0));
        require(in(0).shape.back() == in(1).shape[0], "norm scale width");
        require(std::isfinite(attr<NormAttrs>(n).epsilon) && attr<NormAttrs>(n).epsilon > 0, "norm epsilon");
        break;
    case OpKind::RoPE: {
        arity(2, 1); typed(in(0), DType::F32, 3); typed(in(1), DType::U32, 1); same(in(0), out(0));
        const auto& a = attr<RopeAttrs>(n);
        require(in(1).shape[0] == in(0).shape[0] && a.rotary_dim > 0 && a.rotary_dim % 2 == 0 && a.rotary_dim <= in(0).shape[2], "rope dimensions");
        require(std::isfinite(a.base) && a.base > 0, "rope base");
        const auto& s = a.scaling;
        auto positive = [](float f) { return std::isfinite(f) && f > 0; };
        require(positive(s.factor) && s.factor >= 1 && std::isfinite(s.attention_factor) &&
                s.attention_factor >= 0 && std::isfinite(s.mscale) && s.mscale >= 0 &&
                std::isfinite(s.mscale_all_dim) && s.mscale_all_dim >= 0, "rope scaling factors");
        switch (s.type) {
        case RopeScalingType::None: case RopeScalingType::Linear: break;
        case RopeScalingType::Yarn:
            require(a.base > 1 && s.original_context_length && positive(s.beta_fast) &&
                    positive(s.beta_slow) && s.beta_fast >= s.beta_slow, "rope yarn parameters"); break;
        case RopeScalingType::Llama3:
            require(s.original_context_length && positive(s.low_freq_factor) &&
                    positive(s.high_freq_factor) && s.high_freq_factor > s.low_freq_factor, "rope llama3 parameters"); break;
        case RopeScalingType::LongRope:
            require(s.original_context_length > 1 && s.short_factor.size() == a.rotary_dim/2 &&
                    s.long_factor.size() == a.rotary_dim/2, "rope longrope dimensions/context");
            for (float f : s.short_factor) require(positive(f), "rope short factor");
            for (float f : s.long_factor) require(positive(f), "rope long factor");
            break;
        default: throw std::invalid_argument("rope scaling type");
        }
        break;
    }
    case OpKind::Softmax:
    case OpKind::SiLU:
        arity(1, 1); attr<NoAttrs>(n); require(in(0).dtype == DType::F32, "float input"); same(in(0), out(0)); break;
    case OpKind::ActMul:
        arity(2, 1); require(in(0).dtype == DType::F32, "float input"); same(in(0), in(1)); same(in(0), out(0));
        if (!std::holds_alternative<NoAttrs>(n.attrs)) {
            const auto& a = attr<ActivationAttrs>(n);
            require(a.kind == Activation::SwiGLU || a.kind == Activation::GptOss, "activation kind");
            require(std::isfinite(a.alpha) && a.alpha > 0 && std::isfinite(a.limit) && a.limit > 0, "activation alpha/limit");
        }
        break;
    case OpKind::ResidualAdd:
        arity(2, 1); attr<NoAttrs>(n); require(in(0).dtype == DType::F32, "float input"); same(in(0), in(1)); same(in(0), out(0)); break;
    case OpKind::MoERouter: {
        arity(1, 2); typed(in(0), DType::F32, 2); typed(out(0), DType::U32, 2); typed(out(1), DType::F32, 2);
        auto k = attr<RouterAttrs>(n).top_k;
        require(k && k <= in(0).shape[1] && in(0).shape[1] <= UINT32_MAX, "top-k range");
        require(out(0).shape == Dims{in(0).shape[0], k} && out(1).shape == out(0).shape, "route tuple shape"); break;
    }
    case OpKind::ExpertLinear:
        arity(3, 1); attr<NoAttrs>(n); typed(in(1), DType::U32, 2); typed(in(2), DType::F32, 3); typed(out(0), DType::F32, 3);
        require(in(0).dtype == DType::F32 && (in(0).shape.size() == 2 || in(0).shape.size() == 3), "expert input rank");
        require(in(0).shape[0] == in(1).shape[0] && in(0).shape.back() == in(2).shape[2], "expert axes");
        require(in(0).shape.size() == 2 || in(0).shape[1] == in(1).shape[1], "route slots");
        require(in(2).shape[0] <= UINT32_MAX && out(0).shape == Dims{in(1).shape[0], in(1).shape[1], in(2).shape[1]}, "expert output axes"); break;
    case OpKind::ExpertCombine:
        arity(2, 1); attr<NoAttrs>(n); typed(in(0), DType::F32, 3); typed(in(1), DType::F32, 2); typed(out(0), DType::F32, 2);
        require(in(1).shape == Dims{in(0).shape[0], in(0).shape[1]} && out(0).shape == Dims{in(0).shape[0], in(0).shape[2]}, "combine axes"); break;
    case OpKind::AttentionGQA: {
        const auto& a = attr<AttentionAttrs>(n);
        arity(a.sinks ? 4 : 3, 1); typed(in(0), DType::F32, 3); typed(in(1), DType::F32, 3); same(in(1), in(2)); same(in(0), out(0));
        require(!a.window || a.causal, "window requires causal attention");
        if (a.sinks) {
            typed(in(3), DType::F32, 1);
            require(in(3).shape[0] == in(0).shape[1], "attention sink heads");
        }
        require(in(0).shape[1] % in(1).shape[1] == 0 && in(0).shape[2] == in(1).shape[2], "GQA heads/dim");
        require(std::isfinite(a.scale) && a.scale > 0, "attention scale");
        require(a.position_offset <= in(1).shape[0] && in(0).shape[0] <= in(1).shape[0] - a.position_offset, "attention positions"); break;
    }
    case OpKind::StateRead:
    case OpKind::StateWrite: {
        bool write = n.kind == OpKind::StateWrite; arity(write ? 2 : 1, 1);
        const auto s = attr<StateAttrs>(n).state; require(s < g.states.size(), "state ID");
        typed(in(write ? 1 : 0), DType::Effect, 1);
        const auto& data = write ? in(0) : out(0);
        require(data.shape == g.states[s].shape && data.dtype == g.states[s].dtype, "state data shape/dtype");
        if (write) typed(out(0), DType::Effect, 1);
        break;
    }
    default: throw std::invalid_argument("unsupported semantic operation");
    }
}
} // namespace
uint64_t element_count(const Dims& shape) {
    require(!shape.empty(), "empty shape"); uint64_t n = 1;
    for (auto d : shape) { require(d && n <= std::numeric_limits<uint64_t>::max() / d, "zero/overflow shape"); n *= d; }
    return n;
}
uint64_t byte_count(const ValueDesc& v) {
    require(v.dtype == DType::F32 || v.dtype == DType::U32 || v.dtype == DType::Effect, "unsupported dtype");
    const auto n = element_count(v.shape);
    require(v.dtype != DType::Effect || v.shape == Dims{1}, "effect shape must be [1]");
    require(n <= std::numeric_limits<size_t>::max() / 4, "byte count overflow"); return n * 4;
}
void validate_graph(const Graph& g) {
    require(g.schema_version == 2, "unsupported graph schema");
    require(!g.nodes.empty() && !g.outputs.empty(), "empty graph or outputs");
    require(g.values.size() <= UINT32_MAX && g.nodes.size() <= UINT32_MAX && g.states.size() <= UINT32_MAX && g.weights.size() <= UINT32_MAX, "ID table overflow");
    std::vector<bool> defined(g.values.size(), false), bound(g.values.size(), false);
    std::set<std::string> names;
    for (size_t i = 0; i < g.values.size(); ++i) {
        const auto& v = g.values[i]; require(v.id == i, "value ID/table mismatch"); byte_count(v);
        require(!v.debug_name.empty() && names.insert(v.debug_name).second, "duplicate/empty value name");
        require(v.storage == Storage::Input || v.storage == Storage::Weight || v.storage == Storage::Temporary, "storage kind");
    }
    for (auto id : g.inputs) {
        require(id < g.values.size() && !defined[id], "invalid/duplicate graph input");
        require(g.values[id].storage == Storage::Input, "input storage"); defined[id] = true;
    }
    for (size_t i = 0; i < g.weights.size(); ++i) {
        const auto& w = g.weights[i]; require(w.id == i && w.value < g.values.size() && !defined[w.value], "weight ID/binding");
        const auto& v = g.values[w.value];
        require(v.storage == Storage::Weight && v.dtype == DType::F32 && !w.tensor_name.empty(), "weight storage/dtype/name");
        require(w.source_bytes == byte_count(v) && w.source_offset <= w.payload_extent && w.source_bytes <= w.payload_extent - w.source_offset, "weight payload extent");
        defined[w.value] = bound[w.value] = true;
    }
    std::vector<ValueId> versions; std::set<ValueId> effect_owners;
    for (size_t i = 0; i < g.states.size(); ++i) {
        const auto& s = g.states[i]; require(s.id == i && s.dtype == DType::F32, "state ID/dtype");
        byte_count({0, s.dtype, s.shape, Storage::Input, s.debug_name});
        require(s.initial_effect < g.values.size() && defined[s.initial_effect] && g.values[s.initial_effect].dtype == DType::Effect && effect_owners.insert(s.initial_effect).second, "state initial effect");
        versions.push_back(s.initial_effect);
    }
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        const auto& n = g.nodes[i];
        try {
            require(n.id == i, "node ID/table mismatch");
            for (auto id : n.inputs) require(id < g.values.size() && defined[id], "missing producer/use before definition");
            std::set<ValueId> outputs;
            for (auto id : n.outputs) require(id < g.values.size() && !defined[id] && g.values[id].storage == Storage::Temporary && outputs.insert(id).second, "duplicate producer/output");
            check_node(g, n);
            if (n.kind == OpKind::StateRead || n.kind == OpKind::StateWrite) {
                auto s = std::get<StateAttrs>(n.attrs).state;
                require(n.inputs.back() == versions[s], "stale or foreign state effect");
                if (n.kind == OpKind::StateWrite) versions[s] = n.outputs[0];
            }
            for (auto id : n.outputs) defined[id] = true;
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument("node " + std::to_string(i) + " (" + n.role + "): " + e.what());
        }
    }
    for (size_t i = 0; i < g.values.size(); ++i) {
        require(defined[i], "undeclared input or missing producer: " + g.values[i].debug_name);
        require(g.values[i].storage != Storage::Weight || bound[i], "unbound weight");
    }
    std::set<ValueId> outputs;
    for (auto id : g.outputs) require(id < defined.size() && defined[id] && outputs.insert(id).second, "invalid/duplicate graph output");
}
ValueId GraphBuilder::value(std::string name, DType type, Dims shape, Storage storage) {
    require(graph.values.size() < UINT32_MAX, "value ID overflow");
    auto id = static_cast<ValueId>(graph.values.size());
    ValueDesc v{id, type, std::move(shape), storage, std::move(name)}; byte_count(v);
    graph.values.push_back(std::move(v)); if (storage == Storage::Input) graph.inputs.push_back(id); return id;
}
ValueId GraphBuilder::weight(std::string name, Dims shape) {
    auto id = value(name, DType::F32, std::move(shape), Storage::Weight);
    auto bytes = byte_count(graph.values[id]);
    graph.weights.push_back({static_cast<WeightId>(graph.weights.size()), id, std::move(name), 0, bytes, bytes}); return id;
}
StateId GraphBuilder::state(std::string name, Dims shape) {
    auto effect = value(name + ".initial", DType::Effect, {1}, Storage::Input);
    auto id = static_cast<StateId>(graph.states.size());
    graph.states.push_back({id, DType::F32, std::move(shape), effect, std::move(name)}); return id;
}
void GraphBuilder::node(OpKind op, std::vector<ValueId> inputs, std::vector<ValueId> outputs, OpAttrs attrs, std::string role, int32_t layer) {
    graph.nodes.push_back({static_cast<NodeId>(graph.nodes.size()), layer, op, std::move(inputs), std::move(outputs), std::move(attrs), std::move(role)});
}
Graph GraphBuilder::finish(std::vector<ValueId> outputs) {
    graph.outputs = std::move(outputs); validate_graph(graph); return graph;
}
} // namespace universal
