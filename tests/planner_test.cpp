// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/autocut.hpp"
#include "vegajet/autopack.hpp"
#include "vegajet/ir.hpp"
#include "vegajet/transport.hpp"
#include "core/topology_planner.hpp"
#include "core/grid_planner.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message); // stays active in Release
}
}
int main() {
    try {
        using namespace vegajet;
        using namespace vegajet::planning;
        using status::ErrorCode;
        static_assert(std::is_same<HwProfile, hw::Profile>::value, "reuse hardware type");
        static_assert(std::is_same<ir::ModelGraph, universal::Model>::value, "reuse IR");
        HwProfile hw;
        require(!inventory("mi50-32:3", hw), "inventory");
        const auto model = *catalog_model("ornith-122b");
        auto p = solve(model, hw);
        require(p.meets_estimated_targets(), "Ornith feasible");
        // gfx906 decode efficiency is measured (0.508, tools/vegajet_plan.py BW_EFF_ISA): Q5_K no longer meets the 90 % speed
        // floor on 3x MI50, the 4.5-bpw dot8 quant does.
        require(p.prediction->quant == "VJ_Q4_DOT8", "reference quant");
        require(!p.placement_ready && !p.quality_measured && p.tensors.empty(), "estimate not execution");
        require(p.explain().find("placeholder") != std::string::npos, "quality disclaimer");
        const auto miss = cut::estimate(*catalog_model("qwen3-235b-a22b"), hw);
        require(miss.error.code == ErrorCode::SpeedFloor && miss.prediction, "speed refusal retains best");
        require(miss.explain().find("Cannot meet") != std::string::npos, "refusal explanation");
        Options fast_ram;
        fast_ram.ram_gb = 256; fast_ram.ram_bw_gbs = 150;
        require(cut::estimate(*catalog_model("qwen3-235b-a22b"), hw, fast_ram).meets_estimated_targets(), "RAM speed matters");
        require(solve(*catalog_model("deepseek-v3-671b"), hw).error.code == ErrorCode::NoPlan, "RAM capacity refusal");
        Options high_quality; high_quality.quality_floor = .99;
        require(solve(*catalog_model("gpt-oss-120b"), hw, high_quality).error.code == ErrorCode::NoPlan, "source ceiling");
        require(!inventory("mi50-16", hw), "small card");
        require(solve(*catalog_model("llama-3.3-70b"), hw).error.code == ErrorCode::NoPlan, "dense no offload");
        Options huge_context; huge_context.context_tokens = 0xffffffffu;
        require(solve(model, hw, huge_context).error.code == ErrorCode::NoPlan, "KV does not fit");
        for (const auto* spec : {"", "mi50-32:0", "mi50-32:-1", "mi50-32:9", "mi50-32:99999999999999", "unknown", "mi50-32,", "mi50-32:2:1"}) {
            require(bool(inventory(spec, hw)), "invalid inventory rejected");
            require(hw.size() == 1, "inventory failure transactional");
        }
        require(inventory("mi50-32,mi100", hw).code == ErrorCode::Unsupported, "mixed ISA refused");
        require(!catalog_model("unknown"), "unknown model");
        HwProfile empty;
        require(solve(model, empty).error.code == ErrorCode::InvalidInput, "empty cards");
        for (double bw : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
            Options bad; bad.ram_bw_gbs = bw;
            require(solve(model, hw, bad).error.code == ErrorCode::InvalidInput, "invalid RAM BW");
            auto broken = hw; broken.gpus[0].bw_gbs = bw;
            require(solve(model, broken).error.code == ErrorCode::InvalidInput, "invalid GPU BW");
        }
        auto overflow_model = model; overflow_model.total_billion = std::numeric_limits<double>::max();
        require(solve(overflow_model, hw).error.code == ErrorCode::InvalidInput, "model arithmetic overflow");
        auto overflow_hw = hw;
        overflow_hw.gpus.push_back(hw.gpus[0]);
        for (auto& gpu : overflow_hw.gpus) gpu.bw_gbs = std::numeric_limits<double>::max();
        require(solve(model, overflow_hw).error.code == ErrorCode::InvalidInput, "aggregate BW overflow");
        auto bad_model = model; bad_model.active_billion = model.total_billion + 1;
        require(solve(bad_model, hw).error.code == ErrorCode::InvalidInput, "bad model budget");
        Options bad; bad.context_tokens = 0;
        require(solve(model, hw, bad).error.code == ErrorCode::InvalidInput, "zero context");
        require(!inventory("mi50-32,mi60", hw), "mixed cards same ISA");
        const auto mixed = solve(model, hw);
        require(std::abs(mixed.rank_share[0] - 790.0 / 1600) < 1e-14, "measured BW shares");
        for (uint64_t rows : {0ull, 1ull, 31ull, 32ull, 33ull, 65ull, 8192ull}) {
            auto ranges = shard_rows(rows, hw);
            require(ranges.size() == hw.size(), "one range per rank");
            uint64_t end = 0;
            for (const auto& range : ranges) {
                require(range.begin == end && range.end >= range.begin, "contiguous range");
                require(range.end == rows || range.end % shard::kRowUnit == 0, "quant block alignment");
                end = range.end;
            }
            require(end == rows, "exact coverage");
        }
        bool threw = false;
        try { (void)shard_rows(std::numeric_limits<uint64_t>::max(), hw); }
        catch (const std::invalid_argument&) { threw = true; }
        require(threw, "row count overflow rejected");
        threw = false;
        try { (void)shard_rows(32, empty); }
        catch (const std::invalid_argument&) { threw = true; }
        require(threw, "empty sharder rejected");
        auto ranges = shard_rows(3200, hw);
        require(ranges[0].size() == 1568 && ranges[1].size() == 1632, "Hamilton BW apportionment");
        hw.gpus[1].bw_gbs = hw.gpus[0].bw_gbs;
        require(shard_rows(32, hw)[0].size() == 32, "Hamilton stable tie");
        std::cout << "PASS: planner contracts, refusal, validation and BW sharding\n";
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}
