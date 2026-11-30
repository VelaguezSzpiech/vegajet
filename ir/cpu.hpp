// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ir/graph.hpp"
#include <map>

namespace universal {
struct CpuTensor {
    DType dtype = DType::F32;
    Dims shape;
    std::vector<float> f32;
    std::vector<uint32_t> u32;
    static CpuTensor floats(Dims, std::vector<float>);
    static CpuTensor integers(Dims, std::vector<uint32_t>);
};
using CpuBindings = std::map<ValueId, CpuTensor>;
using CpuState = std::map<StateId, CpuTensor>;
// Returns all SSA tensors (including intermediates) for trace/replay. State is
// committed only after the entire graph succeeds. Input bindings are immutable.
CpuBindings interpret(const Graph&, const CpuBindings&, CpuState&);
void validate_tensor(const ValueDesc&, const CpuTensor&);
} // namespace universal
