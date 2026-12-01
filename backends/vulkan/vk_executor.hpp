// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "backends/vulkan/vk_backend.hpp"
#include "core/quant_repacker.hpp"
#include "ir/cpu.hpp"

namespace vj::vk {
// Transfer layout, NOT a new disk format. Adapters preserve native planner codes/scales.
struct Q4Matrix {
    uint32_t rows, cols, format;
    std::vector<uint8_t> blocks;
};
Q4Matrix upload_q4_0(const std::vector<uint8_t>&, uint32_t rows, uint32_t cols);
Q4Matrix upload_q4_dot8(const vegajet::quant::PackedVjQ4Dot8&);
Q4Matrix upload_q4_a8(const vegajet::quant::PackedVjQ4A8&);
using PackedWeights = std::map<universal::ValueId, Q4Matrix>;
// Executes validated dense semantic IR. Host tensors are a synchronous transfer/trace boundary;
// arithmetic is Vulkan, with no CPU interpreter fallback. State commits only after success.
// Supports default/linear RoPE; other scaling and MoE fail closed.
universal::CpuBindings execute(Backend&, const universal::Graph&, const universal::CpuBindings&, universal::CpuState&,
                               const PackedWeights& = {});

// The frozen IR has no cache-append op. Decode uses projection IR, explicit append,
// then attention/FFN IR with cache inputs, rather than silently changing AttentionGQA semantics.
struct KvCache {
    uint32_t heads, width, capacity;
    std::vector<float> keys, values;
    uint32_t size() const;
    void append(Backend&, const std::vector<float>& k, const std::vector<float>& v);
};
} // namespace vj::vk
