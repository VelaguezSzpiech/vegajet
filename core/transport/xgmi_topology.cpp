// SPDX-License-Identifier: AGPL-3.0-only
#include "core/transport/xgmi_topology.hpp"
#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <set>

namespace vegajet::transport::xgmi {
namespace {
namespace fs = std::filesystem;
using Properties = std::map<std::string, uint64_t>;
bool number(const std::string& s, uint64_t& n) {
    auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    return !s.empty() && r.ec == std::errc{} && r.ptr == s.data() + s.size();
}
Properties properties(const fs::path& path) {
    std::ifstream in(path);
    Properties out;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string key, value, extra;
        uint64_t n = 0;
        if (!(row >> key >> value) || (row >> extra) || !number(value, n) || out.count(key)) return {};
        out.emplace(key, n);
    }
    return out;
}
std::vector<std::pair<uint32_t, fs::path>> entries(const fs::path& path) {
    std::vector<std::pair<uint32_t, fs::path>> out;
    std::error_code ec;
    fs::directory_iterator it(path, ec), end;
    if (ec) {
        if (fs::exists(path)) throw fs::filesystem_error("Cannot read topology", path, ec);
        return out;
    }
    for (; it != end; it.increment(ec)) {
        if (ec) throw fs::filesystem_error("Cannot enumerate topology", path, ec);
        uint64_t n = 0;
        if (number(it->path().filename().string(), n) && n <= UINT32_MAX)
            out.emplace_back(static_cast<uint32_t>(n), it->path());
    }
    if (ec) throw fs::filesystem_error("Cannot enumerate topology", path, ec);
    std::sort(out.begin(), out.end());
    return out;
}
} // namespace
Topology detect(const std::string& root) {
    Topology out;
    const auto paths = entries(fs::path(root) / "sys/class/kfd/kfd/topology/nodes");
    for (const auto& entry : paths) {
        const auto p = properties(entry.second / "properties");
        std::ifstream id(entry.second / "gpu_id");
        std::string text, extra;
        uint64_t gpu = 0;
        if (!(id >> text) || (id >> extra) || !number(text, gpu) || gpu > UINT32_MAX) {
            out.warnings.emplace_back("Missing or invalid GPU ID"); continue;
        }
        if (!gpu) continue;
        auto isa = p.find("gfx_target_version");
        if (isa == p.end() || isa->second == 0 || isa->second > UINT32_MAX) {
            out.warnings.emplace_back("Missing or invalid GPU ISA"); continue;
        }
        if (std::any_of(out.nodes.begin(), out.nodes.end(), [&](const Node& n) { return n.gpu_id == gpu; }))
            throw std::invalid_argument("Duplicate KFD GPU ID");
        auto hive = p.find("hive_id");
        out.nodes.push_back({entry.first, static_cast<uint32_t>(gpu), static_cast<uint32_t>(isa->second),
                             hive == p.end() ? 0 : hive->second});
    }
    out.peers.resize(out.nodes.size(), std::vector<Peer>(out.nodes.size()));
    std::set<std::pair<size_t, size_t>> seen;
    for (size_t i = 0; i < out.nodes.size(); ++i) {
        const auto node_path = fs::path(root) / "sys/class/kfd/kfd/topology/nodes" / std::to_string(out.nodes[i].node_id);
        bool malformed = false;
        for (const auto& entry : entries(node_path / "io_links")) {
            auto p = properties(entry.second / "properties");
            bool valid = true;
            for (const auto* key : {"type", "node_from", "node_to", "weight", "min_bandwidth", "max_bandwidth", "flags"})
                valid = valid && p.count(key);
            if (!valid || p["node_from"] != out.nodes[i].node_id || p["min_bandwidth"] > p["max_bandwidth"]) {
                malformed = true;
                out.warnings.emplace_back("Malformed I/O link ignored"); continue;
            }
            const auto target = std::find_if(out.nodes.begin(), out.nodes.end(), [&](const Node& n) { return n.node_id == p["node_to"]; });
            if (target == out.nodes.end() || target->node_id == out.nodes[i].node_id) continue;
            const size_t j = static_cast<size_t>(target - out.nodes.begin());
            auto& peer = out.peers[i][j];
            if (!seen.emplace(i, j).second) {
                // Disabled and unsupported duplicates also invalidate an earlier edge.
                peer = {}; out.warnings.emplace_back("Duplicate I/O link ignored"); continue;
            }
            // Linux include/uapi/linux/kfd_sysfs.h: XGMI=11, PCIEXPRESS=2;
            // ENABLED=1, NO_PEER_TO_PEER_DMA=16. Neither SKU nor hive implies a link.
            if (!(p["flags"] & 1) || (p["flags"] & 16)) continue;
            hw::LinkKind kind = hw::LinkKind::Unknown;
            if (p["type"] == 2) kind = hw::LinkKind::Pcie;
            if (p["type"] == 11 && out.nodes[i].hive_id && out.nodes[i].hive_id == target->hive_id)
                kind = hw::LinkKind::Xgmi;
            peer = {{kind, 0, 0}, p["weight"], p["min_bandwidth"], p["max_bandwidth"]};
        }
        // A malformed entry can hide a conflicting edge: do not retain this source.
        if (malformed) std::fill(out.peers[i].begin(), out.peers[i].end(), Peer{});
    }
    return out;
}
std::vector<std::vector<size_t>> Topology::hives() const {
    std::map<uint64_t, std::vector<size_t>> groups;
    for (size_t i = 0; i < nodes.size(); ++i) if (nodes[i].hive_id) groups[nodes[i].hive_id].push_back(i);
    std::vector<std::vector<size_t>> out;
    for (const auto& g : groups) out.push_back(g.second);
    return out;
}
std::vector<size_t> Topology::ring(hw::LinkKind kind) const {
    if (nodes.size() < 2 || nodes.size() > 8 || peers.size() != nodes.size() ||
        (kind != hw::LinkKind::Xgmi && kind != hw::LinkKind::Pcie)) return {};
    for (const auto& n : nodes) if (!n.isa || n.isa != nodes.front().isa) return {};
    for (const auto& row : peers) if (row.size() != nodes.size()) return {};
    std::vector<size_t> order, best;
    for (size_t i = 0; i < nodes.size(); ++i) order.push_back(i);
    uint64_t best_bw = 0, best_weight = UINT64_MAX;
    do {
        uint64_t bw = UINT64_MAX, weight = 0;
        bool usable = true;
        for (size_t i = 0; i < order.size(); ++i) {
            const auto& p = peers[order[i]][order[(i + 1) % order.size()]];
            if (p.link.kind != kind) { usable = false; break; }
            bw = std::min(bw, p.min_bandwidth);
            if (p.weight > UINT64_MAX - weight) { usable = false; break; }
            weight += p.weight;
        }
        if (usable && (best.empty() || bw > best_bw || (bw == best_bw && weight < best_weight))) {
            best = order; best_bw = bw; best_weight = weight;
        }
    } while (std::next_permutation(order.begin() + 1, order.end()));
    return best;
}
hw::LinkKind preferred_link(const Topology& topology) {
    if (!topology.ring(hw::LinkKind::Xgmi).empty()) return hw::LinkKind::Xgmi;
    if (!topology.ring(hw::LinkKind::Pcie).empty()) return hw::LinkKind::Pcie;
    return hw::LinkKind::Unknown;
}
} // namespace vegajet::transport::xgmi
