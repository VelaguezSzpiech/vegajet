// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ir/graph.hpp"
#include "vegajet/error.hpp"
namespace vegajet::ir {
// Single source of truth: typed SSA, weights, effects and routing in ir/graph.hpp.
// Graph::schema_version defaults to 2. Reject unknown versions; semantic/layout
// changes require a schema bump. OpKind is append-only: never reorder/reuse IDs.
using Graph = ::universal::Graph;
using GraphBuilder = ::universal::GraphBuilder;
using Node = ::universal::Node;
using OpKind = ::universal::OpKind;
using ValueId = ::universal::ValueId;
using ValueDesc = ::universal::ValueDesc;
using DType = ::universal::DType;
using WeightRef = ::universal::WeightRef;
using StateDesc = ::universal::StateDesc;
using OpAttrs = ::universal::OpAttrs;
using ::universal::validate_graph;
// Legacy source aliases ONLY, not the executable IR contract. New code uses Graph.
using ModelGraph = ::universal::Model;
using Op = ::universal::Op;
using Options = ::universal::Options;
// Draft later-phase lowering boundary, not a VM/plugin ABI. No implementation here.
using Lowering = status::Error (*)(const Node&, Graph&);
class Registry {
public:
    virtual ~Registry() = default;
    // Reject duplicate kinds and null callbacks; register before compilation.
    virtual status::Error register_lowering(OpKind kind, Lowering lower) = 0;
};
} // namespace vegajet::ir
