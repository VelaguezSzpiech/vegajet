// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "universal_draft/core/universal_ir.hpp"
#include <variant>

namespace universal {
// Additive semantic schema; legacy Model/Op layouts and first fifteen op ordinals are unchanged.
using ValueId = uint32_t;
using StateId = uint32_t;
using WeightId = uint32_t;
using NodeId = uint32_t;
using Dims = std::vector<uint64_t>;
enum class DType { F32, U32, Effect };
enum class Storage { Input, Weight, Temporary };
struct ValueDesc {
    ValueId id;
    DType dtype;
    Dims shape; // Contiguous row-major only; no implicit broadcasting or views.
    Storage storage;
    std::string debug_name;
};
struct WeightRef {
    WeightId id;
    ValueId value;
    std::string tensor_name;
    // F32 mathematical axes; packed/disk layout adaptation is not implemented.
    uint64_t source_offset, source_bytes, payload_extent;
};
struct StateDesc {
    StateId id;
    DType dtype;
    Dims shape;
    ValueId initial_effect;
    std::string debug_name;
};
struct NoAttrs {};
struct NormAttrs { float epsilon = 1e-6f; };
// HF transformers v4.57.1 modeling_rope_utils initialization semantics.
enum class RopeScalingType { None, Linear, Yarn, Llama3, LongRope };
struct RopeScalingParams {
    RopeScalingType type = RopeScalingType::None;
    float factor = 1;
    uint32_t original_context_length = 0;
    float beta_fast = 32, beta_slow = 1;
    float attention_factor = 0; // zero means infer from factor (YaRN/LongRoPE)
    float mscale = 0, mscale_all_dim = 0; // both nonzero enables YaRN ratio
    float low_freq_factor = 1, high_freq_factor = 4;
    std::vector<float> short_factor, long_factor;
    bool truncate = true;
};
struct RopeAttrs {
    uint32_t rotary_dim; float base = 10000; bool split_half = false;
    RopeScalingParams scaling{};
};
struct RouterAttrs { uint32_t top_k; bool renormalize = true; };
// Window is a token count including the current position; zero means full attention.
// An optional fourth F32 [query_heads] input holds sink logits (zero-valued extra key).
struct AttentionAttrs {
    float scale; bool causal = true; uint32_t position_offset = 0;
    uint32_t window = 0; bool sinks = false;
};
enum class Activation { SwiGLU, GptOss };
struct ActivationAttrs { Activation kind = Activation::SwiGLU; float alpha = 1.702f, limit = 7.f; };
struct StateAttrs { StateId state; };
using OpAttrs = std::variant<NoAttrs, NormAttrs, RopeAttrs, RouterAttrs, AttentionAttrs, StateAttrs, ActivationAttrs>;
struct Node {
    NodeId id;
    int32_t layer;
    OpKind kind;
    std::vector<ValueId> inputs, outputs;
    OpAttrs attrs;
    std::string role;
};
struct Graph {
    uint32_t schema_version = 2;
    Family family = Family::DenseGQA;
    std::vector<ValueDesc> values;
    std::vector<WeightRef> weights;
    std::vector<StateDesc> states;
    std::vector<Node> nodes;
    std::vector<ValueId> inputs, outputs;
};
// Invalid graph/binding/dump errors throw std::invalid_argument with node/value context.
// Allocation failures retain the standard C++ exception behavior.
uint64_t element_count(const Dims&);
uint64_t byte_count(const ValueDesc&);
void validate_graph(const Graph&);
class GraphBuilder {
public:
    Graph graph;
    ValueId value(std::string name, DType, Dims, Storage = Storage::Temporary);
    ValueId weight(std::string name, Dims);
    StateId state(std::string name, Dims);
    void node(OpKind, std::vector<ValueId> inputs, std::vector<ValueId> outputs,
              OpAttrs = NoAttrs{}, std::string role = {}, int32_t layer = 0);
    Graph finish(std::vector<ValueId> outputs);
};
} // namespace universal
