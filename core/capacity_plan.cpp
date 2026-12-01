// SPDX-License-Identifier: AGPL-3.0-only
#include "core/capacity_plan.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>

namespace vegajet::planning {
uint64_t capacity_weight_bytes(uint64_t parameters, uint64_t num, uint64_t den) {
    // Reduce first to support large real model counts without wider extensions.
    if (!parameters || !num || !den || den > UINT64_MAX / 8)
        throw std::invalid_argument("capacity: invalid rational bpw");
    den *= 8;
    auto g = std::gcd(num, den); num /= g; den /= g;
    g = std::gcd(parameters, den); parameters /= g; den /= g;
    if (parameters > UINT64_MAX / num) throw std::overflow_error("capacity: weight bytes overflow");
    const uint64_t n = parameters * num;
    return n / den + (n % den != 0);
}
namespace {
// Reuse the planner's Hamilton apportioner, with saturation for unequal rank
// budgets. Every pass consumes bytes or saturates a card; never over-allocate.
std::vector<uint64_t> distribute(uint64_t bytes, std::vector<uint64_t>& free,
                                 const std::vector<double>& bandwidth) {
    std::vector<uint64_t> out(free.size());
    while (bytes) {
        double scale = 0;
        for (size_t i = 0; i < free.size(); ++i)
            if (free[i]) scale = std::max(scale, bandwidth[i]);
        std::vector<double> weights(free.size());
        for (size_t i = 0; i < free.size(); ++i) weights[i] = free[i] ? bandwidth[i] / scale : 0;
        const auto parts = shard::apportion(bytes, weights);
        uint64_t consumed = 0;
        for (size_t i = 0; i < free.size(); ++i) {
            // Guard against a floating Hamilton rounding excess near 2^53.
            const uint64_t n = std::min({parts[i], free[i], bytes - consumed});
            free[i] -= n; out[i] += n; consumed += n;
        }
        if (!consumed) throw std::logic_error("capacity: exhausted VRAM distribution");
        bytes -= consumed;
    }
    return out;
}
}
CapacityPlan capacity_plan(const HwProfile& hw, const CapacityInput& in) {
    CapacityPlan out;
    auto refuse = [&](const std::string& reason) { out.refuse.push_back(reason); };
    // The existing planner validates card count, minimum usable memory and BW.
    try { (void)shard_rows(0, hw); }
    catch (const std::invalid_argument&) { refuse("Invalid planner hardware inventory."); return out; }
    if (!in.model_bytes || in.model_bytes > (1ull << 53) || in.reserved_vram.size() != hw.size() ||
        in.host_reserved_bytes > in.host_ram_bytes || in.stream_window_bytes > in.host_ram_bytes - in.host_reserved_bytes ||
        !in.stream_row_bytes || in.stream_row_bytes > in.stream_window_bytes ||
        !std::isfinite(in.ram_gbs) || in.ram_gbs < 0 || !std::isfinite(in.disk_gbs) || in.disk_gbs < 0) {
        refuse("Invalid byte budget, stream window, bandwidth or per-card reserves."); return out;
    }
    uint64_t total = in.dense_bytes;
    std::set<std::pair<uint32_t,uint32_t>> ids;
    long double traffic = 0;
    for (const auto& e : in.experts) {
        if (!e.bytes || e.bytes > in.model_bytes || total > in.model_bytes - e.bytes ||
            !std::isfinite(e.traffic) || e.traffic < 0 || !ids.emplace(e.id.layer, e.id.expert).second) {
            refuse("Invalid/duplicate expert inventory or byte overflow."); return out;
        }
        total += e.bytes;
        traffic += static_cast<long double>(e.bytes) * e.traffic;
    }
    if (total != in.model_bytes || !std::isfinite(traffic)) {
        refuse("Dense plus expert bytes must equal model bytes exactly."); return out;
    }
    std::vector<uint64_t> free;
    std::vector<double> bandwidth;
    uint64_t available = 0;
    double aggregate_bw = 0;
    for (size_t i = 0; i < hw.size(); ++i) {
        const auto& g = hw.gpus[i];
        if (in.reserved_vram[i] >= g.vram_bytes || g.vram_bytes - in.reserved_vram[i] > (1ull << 53) ||
            available > (1ull << 53) - (g.vram_bytes - in.reserved_vram[i])) {
            refuse("KV/scratch reserve exhausts a card or exceeds exact planner range."); return out;
        }
        free.push_back(g.vram_bytes - in.reserved_vram[i]);
        bandwidth.push_back(g.bw_gbs); aggregate_bw += g.bw_gbs;
        available += free.back();
    }
    out.rank_usable_bytes = free;
    if (in.dense_bytes > available) {
        refuse("Non-routed dense weights do not fit VRAM; dense disk/DDR execution is unsupported."); return out;
    }
    out.rank_weight_bytes = distribute(in.dense_bytes, free, bandwidth);
    out.vram_bytes = in.dense_bytes;
    available -= in.dense_bytes;
    uint64_t host_free = in.host_ram_bytes - in.host_reserved_bytes - in.stream_window_bytes;
    auto experts = in.experts;
    // Same cold ranking as solve_autocut, reversed to place hottest first.
    std::sort(experts.begin(), experts.end(), [](const auto& a, const auto& b) { return colder_expert(b, a); });
    long double cold_traffic = 0, ddr_traffic = 0, disk_traffic = 0;
    for (const auto& e : experts) {
        CapacityPlacement p;
        p.id = e.id; p.bytes = e.bytes;
        const long double touched = static_cast<long double>(e.bytes) * e.traffic;
        if (e.bytes <= available) {
            p.tier = Residency::Vram;
            p.rank_bytes = distribute(e.bytes, free, bandwidth);
            for (size_t i = 0; i < free.size(); ++i) out.rank_weight_bytes[i] += p.rank_bytes[i];
            available -= e.bytes; out.vram_bytes += e.bytes;
        } else if (e.bytes <= host_free) {
            p.tier = Residency::Ddr;
            host_free -= e.bytes; out.ddr_bytes += e.bytes;
            cold_traffic += touched; ddr_traffic += touched;
        } else {
            p.tier = Residency::Disk;
            out.disk_bytes += e.bytes; cold_traffic += touched; disk_traffic += touched;
        }
        out.experts.push_back(std::move(p));
    }
    out.host_used_bytes = in.host_reserved_bytes + in.stream_window_bytes + out.ddr_bytes;
    if (out.disk_bytes && !in.allow_disk) refuse("Experts exceed VRAM + DDR budget and disk streaming is disabled.");
    out.capacity_fits = out.refuse.empty();
    out.cold_fraction = traffic ? double(cold_traffic / traffic) : 0;
    out.cold_fraction_cap = std::min(1.0, in.ram_gbs / (aggregate_bw * .85));
    if (out.ddr_bytes && !in.ram_gbs) refuse("DDR residency requires measured host RAM GB/s.");
    if (out.disk_bytes && !in.disk_gbs) refuse("Disk residency requires measured disk GB/s.");
    if (out.cold_fraction > out.cold_fraction_cap + 1e-12)
        refuse("Cold expert traffic exceeds RAM_BW/(aggregate GPU_BW * 0.85); add cards or faster host memory.");
    if (out.accepted()) {
        const long double hot = static_cast<long double>(in.dense_bytes) + traffic - cold_traffic;
        const long double seconds = std::max({hot / (aggregate_bw * .85 * 1e9L),
            ddr_traffic ? ddr_traffic / (in.ram_gbs * 1e9L) : 0,
            disk_traffic ? disk_traffic / (in.disk_gbs * 1e9L) : 0});
        // Optimistic bandwidth roofline, not a measured serving speed claim.
        out.predicted_tok_s = seconds > 0 ? double(1 / seconds) : 0;
    }
    return out;
}
std::string CapacityPlan::explain() const {
    std::ostringstream s;
    s << "Exact-byte capacity " << (capacity_fits ? "fits" : "refused") << "; VRAM=" << vram_bytes
      << " DDR=" << ddr_bytes << " disk=" << disk_bytes << "; cold=" << cold_fraction
      << " cap=" << cold_fraction_cap << "; bandwidth-roofline tok/s=" << predicted_tok_s;
    for (const auto& reason : refuse) s << "; refusal: " << reason;
    s << "; CPU estimate only, no measured quality or serving qualification.";
    return s.str();
}
} // namespace vegajet::planning
