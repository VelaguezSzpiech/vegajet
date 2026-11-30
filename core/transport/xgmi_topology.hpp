// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hw_profile.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::transport::xgmi {
struct Node {
    uint32_t node_id = 0, gpu_id = 0, isa = 0;
    uint64_t hive_id = 0;
};
struct Peer {
    hw::P2pLink link; // Inventory only: gbs stays unknown, not sysfs peak bandwidth.
    uint64_t weight = 0, min_bandwidth = 0, max_bandwidth = 0;
};
struct Topology {
    std::vector<Node> nodes; // Numeric KFD node order; positions are local device ordinals.
    std::vector<std::vector<Peer>> peers; // Directional; no inferred reverse edges.
    std::vector<std::string> warnings;
    std::vector<std::vector<size_t>> hives() const; // Zero/unknown hive IDs excluded.
    std::vector<size_t> ring(hw::LinkKind kind) const; // Empty if no homogeneous-ISA cycle.
};
Topology detect(const std::string& root = "/");
// Explicit policy choice, NOT a transport's implicit execution fallback.
hw::LinkKind preferred_link(const Topology& topology);
} // namespace vegajet::transport::xgmi
