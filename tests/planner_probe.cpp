// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/planner.hpp"
#include <iomanip>
#include <iostream>
// Test-only adapter: Python owns JSON decoding; the library needs no JSON dependency.
int main(int argc, char** argv) {
    if (argc != 8) return 2;
    try {
        const auto model = vegajet::planning::catalog_model(argv[1]);
        vegajet::HwProfile hw;
        if (!model || vegajet::planning::inventory(argv[2], hw)) return 2;
        vegajet::planning::Options options;
        options.ram_gb = std::stod(argv[3]);
        options.ram_bw_gbs = std::stod(argv[4]);
        options.context_tokens = static_cast<uint32_t>(std::stoul(argv[5]));
        options.quality_floor = std::stod(argv[6]);
        options.speed_floor = std::stod(argv[7]);
        const auto plan = vegajet::planning::solve(*model, hw, options);
        std::cout << std::setprecision(17) << "{\"rig\":[" << plan.usable_vram_gb << ','
                  << plan.aggregate_bw_gbs << ',' << hw.size() << "],\"accepted\":"
                  << (plan.meets_estimated_targets() ? "true" : "false") << ",\"shares\":[";
        for (size_t i = 0; i < plan.rank_share.size(); ++i)
            std::cout << (i ? "," : "") << plan.rank_share[i];
        std::cout << "],\"prediction\":";
        if (!plan.prediction) std::cout << "null";
        else {
            const auto& c = *plan.prediction;
            std::cout << "{\"quant\":\"" << c.quant << "\"";
#define FIELD(name) std::cout << ",\"" #name "\":" << c.name
            FIELD(bpw); FIELD(prune); FIELD(quality); FIELD(size); FIELD(vram_used);
            FIELD(offload); FIELD(miss); FIELD(tok_s); FIELD(speed); FIELD(kv_gb);
#undef FIELD
            std::cout << '}';
        }
        std::cout << "}\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 2; }
}
