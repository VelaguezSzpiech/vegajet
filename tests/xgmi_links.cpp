// SPDX-License-Identifier: AGPL-3.0-only
#include "core/transport/xgmi_topology.hpp"
#include <charconv>
#include <iostream>
#include <cstdlib>
#include <set>
int main(int argc, char** argv) {
    try {
        if (argc != 3) { std::cerr << "usage: vj_xgmi_links ROOT EXPECTED_GPU_COUNT\n"; return 2; }
        unsigned expected = 0;
        const std::string text = argv[2];
        const auto n = std::from_chars(text.data(), text.data() + text.size(), expected);
        if (n.ec != std::errc{} || n.ptr != text.data() + text.size() || expected < 2 || expected > 8) return 2;
        auto topology = vegajet::transport::xgmi::detect(argv[1]);
        if (const char* mask = std::getenv("VEGAJET_CARD_MASK")) {
            // rig_queue uses a comma-separated ordinal list, never a card count.
            std::vector<size_t> selected;
            std::set<size_t> seen;
            const std::string value(mask);
            size_t begin = 0;
            do {
                const auto comma = value.find(',', begin);
                const auto end = comma == std::string::npos ? value.size() : comma;
                size_t ordinal = 0;
                const auto parsed = std::from_chars(value.data() + begin, value.data() + end, ordinal);
                if (parsed.ec != std::errc{} || parsed.ptr != value.data() + end ||
                    ordinal >= topology.nodes.size() || !seen.insert(ordinal).second) {
                    std::cerr << "Invalid card mask\n"; return 2;
                }
                selected.push_back(ordinal);
                if (comma == std::string::npos) break;
                begin = comma + 1;
            } while (true);
            auto filtered = topology;
            filtered.nodes.clear(); filtered.peers.clear();
            for (const auto i : selected) {
                filtered.nodes.push_back(topology.nodes[i]);
                std::vector<vegajet::transport::xgmi::Peer> row;
                for (const auto j : selected) row.push_back(topology.peers[i][j]);
                filtered.peers.push_back(std::move(row));
            }
            topology = std::move(filtered);
        }
        const auto ring = topology.ring(vegajet::hw::LinkKind::Xgmi);
        std::cout << "inventory_only=true gpus=" << topology.nodes.size() << " hives=" << topology.hives().size()
                  << " xgmi_ring=" << (!ring.empty() ? "yes" : "no") << " warnings=" << topology.warnings.size() << '\n';
        if (ring.empty()) { std::cout << "SKIP: XGMI bridge/link not detected; qualification pending\n"; return 77; }
        if (topology.nodes.size() != expected || !topology.warnings.empty()) return 1;
        std::cout << "XGMI_LINK_DETECTION_PASS (not peer mapping or hardware qualification)\n";
        return 0;
    } catch (const std::exception&) { std::cerr << "Topology read failed\n"; return 1; }
}
