// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "universal_draft/core/universal_ir.hpp"
#include "vegajet/error.hpp"
namespace vegajet::ir {
// Reuse the current 15-op draft; no parallel graph/type hierarchy.
using ModelGraph = ::universal::Model;
using Op = ::universal::Op;
using OpKind = ::universal::OpKind;
using Options = ::universal::Options;
// Later-phase lowering registration boundary, not a VM/plugin ABI.
using Lowering = status::Error (*)(const Op&, ModelGraph&);
class Registry {
public:
    virtual ~Registry() = default;
    // Duplicate kinds are rejected; registration must finish before compilation.
    virtual status::Error register_lowering(OpKind kind, Lowering lower) = 0;
};
} // namespace vegajet::ir
