// SPDX-License-Identifier: AGPL-3.0-only
#include "core/capacity_plan.hpp"
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
using namespace vegajet;
using namespace vegajet::planning;
namespace {
void check(bool yes, const char* why) { if (!yes) throw std::runtime_error(why); }
HwProfile cards(uint32_t count, uint64_t bytes = 32ull << 30) {
    HwProfile hw;
    for (uint32_t i = 0; i < count; ++i) {
        hw::Gpu g; g.index = i; g.vram_bytes = bytes; g.bw_gbs = 850;
        hw.gpus.push_back(g);
    }
    return hw;
}
CapacityInput model(uint32_t count, uint64_t bytes = 224250000000ull) {
    CapacityInput in;
    in.model_bytes = bytes; in.dense_bytes = bytes % 1000000000ull + 4000000000ull;
    const uint64_t experts = (bytes - in.dense_bytes) / 1000000000ull;
    for (uint64_t i = 0; i < experts; ++i) in.experts.push_back({{uint32_t(i / 10), uint32_t(i % 10)}, 1000000000ull, 1});
    in.reserved_vram.assign(count, 2ull << 30);
    in.host_ram_bytes = 256000000000ull;
    in.host_reserved_bytes = 16000000000ull;
    in.ram_gbs = 40; in.disk_gbs = 3;
    return in;
}
void bounds(const CapacityInput& in, const CapacityPlan& p) {
    if (!p.capacity_fits) return;
    check(p.vram_bytes + p.ddr_bytes + p.disk_bytes == in.model_bytes, "model accounting not conserved");
    check(p.host_used_bytes <= in.host_ram_bytes, "host bytes exceed RAM");
    check(p.host_used_bytes == in.host_reserved_bytes + in.stream_window_bytes + p.ddr_bytes, "staging budget omitted");
    check(std::accumulate(p.rank_weight_bytes.begin(), p.rank_weight_bytes.end(), uint64_t(0)) == p.vram_bytes, "rank total mismatch");
    for (size_t i = 0; i < p.rank_weight_bytes.size(); ++i)
        check(p.rank_weight_bytes[i] <= p.rank_usable_bytes[i], "rank exceeds VRAM");
    for (const auto& e : p.experts) {
        if (e.tier == Residency::Vram)
            check(std::accumulate(e.rank_bytes.begin(), e.rank_bytes.end(), uint64_t(0)) == e.bytes, "expert shard bytes mismatch");
        else check(e.rank_bytes.empty(), "host expert has device shards");
    }
    if (!p.refuse.empty()) check(p.predicted_tok_s == 0, "refused plan promises speed");
}
}
int main() {
    try {
        const auto weights = capacity_weight_bytes(552000000000ull, 13, 4);
        check(weights == 224250000000ull, "552B rational byte arithmetic");
        check(capacity_weight_bytes(1, 13, 4) == 1, "byte rounding must be up");
        check(std::abs(double(weights) / 8 / double(1ull << 30) - 26.10613592) < 1e-7, "26.11 GiB per 8 cards");
        check(std::abs(32000000000.0 - double(weights) / 8 - 3968750000.0) < .5, "decimal 32 GB doc headroom");
        auto input = model(3);
        const auto three = capacity_plan(cards(3), input);
        bounds(input, three);
        check(three.capacity_fits && three.vram_bytes == 96250000000ull && three.ddr_bytes == 128000000000ull && !three.disk_bytes,
              "3 MI50-32 + 256 GB RAM byte placement");
        check(!three.accepted() && !three.refuse.empty() && three.predicted_tok_s == 0, "3-card DDR bandwidth must refuse");
        std::cout << "552B @3.25bpw=" << weights << " bytes (224.25 GB), /8=26.11 GiB/card\n";
        std::cout << "3x MI50-32 +256 GB RAM: " << three.explain() << '\n';
        // Eight decimal 32 GB cards reproduce the document, not a GiB alias.
        input = model(8); input.reserved_vram.assign(8, 1600000000ull);
        auto p = capacity_plan(cards(8, 32000000000ull), input);
        bounds(input, p);
        check(p.accepted() && p.cold_fraction == 0 && p.ddr_bytes == 0, "8-card 3.25bpw should fit");
        input = model(8, capacity_weight_bytes(552000000000ull, 4, 1));
        input.reserved_vram.assign(8, 1600000000ull); input.ram_gbs = 1000;
        p = capacity_plan(cards(8, 32000000000ull), input);
        bounds(input, p);
        check(p.accepted() && p.ddr_bytes > 0 && p.predicted_tok_s > 0, "4bpw needs DDR and measured BW");
        // 40 deterministic inventories: card count x host RAM sizes. Disk and
        // DDR are independent tiers; refusal is allowed, over-allocation isn't.
        uint32_t cases = 0, disks = 0, refusals = 0;
        for (uint32_t n = 1; n <= 8; ++n) {
            for (uint64_t host : {1ull, 16ull, 64ull, 128ull, 256ull}) {
                input = model(n); input.host_ram_bytes = host * 1000000000ull;
                input.host_reserved_bytes = 0;
                p = capacity_plan(cards(n), input); bounds(input, p);
                check(p.capacity_fits, "valid streaming fixture refused byte capacity");
                cases++; disks += p.disk_bytes != 0; refusals += !p.accepted();
            }
        }
        check(cases == 40 && disks && refusals, "fixture coverage");
        input = model(3); input.host_ram_bytes = 1000000000; input.host_reserved_bytes = 0; input.allow_disk = false;
        p = capacity_plan(cards(3), input);
        check(!p.capacity_fits && !p.refuse.empty(), "disk disabled not refused");
        input.allow_disk = true; input.disk_gbs = 0;
        p = capacity_plan(cards(3), input);
        check(p.capacity_fits && !p.accepted(), "unmeasured disk BW not refused");
        input = model(3); input.dense_bytes = input.model_bytes; input.experts.clear();
        p = capacity_plan(cards(3), input);
        check(!p.capacity_fits && p.explain().find("dense") != std::string::npos, "dense overflow refusal");
        input = model(3); input.experts[1].id = input.experts[0].id;
        check(!capacity_plan(cards(3), input).capacity_fits, "duplicate expert accepted");
        input = model(3); input.experts[0].bytes++;
        check(!capacity_plan(cards(3), input).capacity_fits, "inconsistent model accepted");
        input = model(3); input.reserved_vram[0] = 32ull << 30;
        check(!capacity_plan(cards(3), input).capacity_fits, "KV exhaustion accepted");
        input = model(3); input.ram_gbs = NAN;
        check(!capacity_plan(cards(3), input).capacity_fits, "NaN BW accepted");
        // Saturation reuses Hamilton while respecting a small slow rank.
        input = model(3); auto uneven = cards(3); uneven.gpus[0].vram_bytes = 4ull << 30;
        uneven.gpus[0].bw_gbs = 1000; input.ram_gbs = 2000;
        p = capacity_plan(uneven, input); bounds(input, p);
        check(p.accepted(), "heterogeneous rank saturation");
        std::cout << "40 capacity fixtures + arithmetic/refusal/saturation checks PASS\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}
