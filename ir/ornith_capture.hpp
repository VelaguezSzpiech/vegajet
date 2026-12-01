// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ir/replay.hpp"
#include <map>

namespace universal::ornith {
// This is the frozen --dump-golden-layers ABI, not the generic replay directory.
// Rank-zero, captured-stage diagnostics only: not a full layer/TP parity gate.
struct Capture {
    std::filesystem::path directory;
    std::map<std::string, std::string> manifest;
    uint32_t integer(const std::string& key) const;
    float real(const std::string& key) const;
    std::vector<uint32_t> batches() const;
};
Capture open_capture(const std::filesystem::path& directory);
struct Subgraph {
    Graph graph;
    CpuBindings bindings;
    ValueId output = 0;
};
// Build real semantic IR nodes; host adapters handle split planes, quantization
// barriers and gating which are not semantic ops in the current IR contract.
Subgraph linear_subgraph(const CpuTensor& x, const CpuTensor& weight,
                         int32_t layer, const std::string& role);
CpuTensor run(const Subgraph& graph);
CpuTensor q4_weight(const Capture&, const std::string& file, const std::string& dimensions);
CpuTensor iq2_weight(const Capture&, uint32_t expert, bool up);
CpuTensor dot8_weight(const Capture&, uint32_t expert);
struct Result {
    bool supported = true;
    ReplayResult replay;
    std::string diagnostic;
};
// stage: attention (L3), moe (L0), ffn (unsupported L3), gdn (unsupported).
// Every comparison names the actual captured boundary. Internal values without
// oracle files are never counted as compared or presented as exact evidence.
Result replay_capture(const Capture&, const std::string& stage, uint32_t m,
                      CompareOptions options = {});
} // namespace universal::ornith
