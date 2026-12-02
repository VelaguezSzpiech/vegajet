// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/planner.hpp"
#include "planner/autocut.hpp"
#include <set>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace vegajet::planning {
using status::ErrorCode;
namespace {
struct Quant {
    const char* name;
    double bpw, quality;
};
constexpr Quant quants[] = {{"VJ_Q8_DP4A", 8.5, .999}, {"Q6_K", 6.56, .997},        {"Q5_K", 5.5, .994},
                            {"VJ_Q4_DOT8", 4.5, .985}, {"VJ_IQ_PACKED", 3.5, .965}, {"VJQ3_DOT8", 3.25, .955},
                            {"VJQ2_DOT8", 2.35, .900}};
bool positive(double v) {
    return std::isfinite(v) && v > 0;
}
bool fraction(double v) {
    return std::isfinite(v) && v >= 0 && v <= 1;
}
bool valid_cards(const HwProfile& hw) {
    if (hw.gpus.empty() || hw.gpus.size() > hw::kMaxGpus) return false;
    double total_bw = 0;
    for (const auto& g : hw.gpus) {
        if (g.vram_bytes <= 1600000000ull || !positive(g.bw_gbs)) return false;
        total_bw += g.bw_gbs;
    }
    return positive(total_bw);
}
// Mirrors tools/vegajet_plan.py BW_EFF / BW_EFF_ISA: the measured decode efficiency per ISA (gfx906 fitted on the
// rig's Ornith-122B TP=2 bench, validated held-out at TP=3), 0.85 for ISAs without a measurement.
double bw_efficiency(const std::string& isa) { return isa == "gfx906" ? .508 : .85; }
// eff_bw: the aggregate bandwidth with each card's efficiency already applied.
double decode_ms(double active, uint32_t layers, size_t n, double eff_bw) {
    constexpr double ar[] = {28, 0, 7.72, 11.78, 15.5, 19, 22, 25, 28};
    return active / eff_bw * 1000 + 2.0 * layers * ar[n] / 1000 + layers * .037;
}
bool parse_u64_decimal(const char* s, uint64_t& out) {
    if (!s || !*s) return false;
    uint64_t v = 0;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
        if (*p < '0' || *p > '9') return false;
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10) return false;
        v = v * 10 + d;
    }
    out = v;
    return true;
}
} // namespace

uint64_t resolve_runtime_headroom_mib(const Options& o) {
    if (o.runtime_headroom_mib.has_value()) {
        return *o.runtime_headroom_mib;
    }
    if (const char* env = std::getenv("VEGAJET_PLANNER_HEADROOM_MIB")) {
        uint64_t parsed = 0;
        if (parse_u64_decimal(env, parsed)) return parsed;
    }
    return kDefaultRuntimeHeadroomMiB;
}

uint64_t compute_runtime_headroom_bytes(const HwProfile& hw, const Options& o) {
    if (hw.gpus.empty()) return 0;
    const uint64_t mib = resolve_runtime_headroom_mib(o);
    if (mib == 0) return 0;
    // Cap at 1 TiB per card to guarantee overflow-free byte arithmetic.
    const uint64_t capped_mib = std::min<uint64_t>(mib, 1ull << 20);
    const uint64_t base_bytes = capped_mib * (1024ull * 1024ull);
    const uint64_t aligned = ((base_bytes + kShardAlignmentBytes - 1) / kShardAlignmentBytes) * kShardAlignmentBytes;
    // Add one shard-alignment rounding quantum per GPU to absorb per-shard tensor padding.
    const uint64_t per_shard = aligned + kShardAlignmentBytes;
    return per_shard * static_cast<uint64_t>(hw.gpus.size());
}

Plan solve(const ModelBudget& m, const HwProfile& hw, const Options& o) {
    return solve_autocut(m, hw, o, {});
}
Plan solve_autocut(const ModelBudget& m, const HwProfile& hw, const Options& o, const AutoCutOptions& policy) {
    Plan out;
    if (!valid_cards(hw) || !positive(m.total_billion) || !positive(m.active_billion) ||
        m.active_billion > m.total_billion || !m.layers || !fraction(m.expert_fraction) ||
        !std::isfinite(m.kv_kib_per_token) || m.kv_kib_per_token < 0 || !std::isfinite(m.fixed_state_kib) ||
        m.fixed_state_kib < 0 || !positive(m.source_max_bpw) || (m.experts == 0 && (m.topk || m.expert_fraction != 0)) ||
        (m.experts && (!m.topk || m.topk > m.experts || m.expert_fraction == 0)) || !std::isfinite(o.ram_gb) ||
        o.ram_gb < 0 || !positive(o.ram_bw_gbs) || !o.context_tokens || !fraction(o.quality_floor) ||
        !positive(o.speed_floor) || o.speed_floor > 1) {
        out.error = {ErrorCode::InvalidInput, "Invalid model, card inventory, context, RAM or target."};
        return out;
    }
    if (policy.measured_quality) {
        out.error = validate_quality_curve(*policy.measured_quality);
        if (out.error) return out;
    }
    auto experts = policy.experts;
    if (policy.capacity_mode) {
        std::set<std::pair<uint32_t, uint32_t>> ids;
        double parameters = 0;
        bool valid = m.experts && experts.size() == uint64_t(m.layers) * m.experts;
        for (const auto& e : experts) {
            valid = valid && e.id.layer < m.layers && e.id.expert < m.experts && e.parameters &&
                    std::isfinite(e.traffic) && e.traffic >= 0 && ids.emplace(e.id.layer, e.id.expert).second;
            parameters += double(e.parameters);
        }
        double expected = m.total_billion * 1e9 * m.expert_fraction;
        if (!valid || !std::isfinite(parameters) || std::abs(parameters - expected) > std::max(1.0, expected) * 1e-8) {
            out.error = {
                ErrorCode::InvalidInput,
                "Capacity mode needs a complete, unique expert parameter/traffic inventory matching the model budget."};
            return out;
        }
        std::sort(experts.begin(), experts.end(), colder_expert<ExpertCandidate>);
    }
    double eff_bw = 0;
    for (const auto& g : hw.gpus) {
        out.usable_vram_gb += static_cast<double>(g.vram_bytes) / 1e9 - 1.6;
        out.aggregate_bw_gbs += g.bw_gbs;
        eff_bw += g.bw_gbs * bw_efficiency(hw.arch);   // one ISA per rig: inventory() refuses a mix
    }
    // Unify planner VRAM fit with engine runtime overhead + per-shard alignment slack
    // so borderline models (~30 MB under raw capacity) never slip past as "fits".
    out.runtime_headroom_bytes = compute_runtime_headroom_bytes(hw, o);
    const double headroom_gb = static_cast<double>(out.runtime_headroom_bytes) / 1e9;
    out.usable_vram_gb = std::max(0.0, out.usable_vram_gb - headroom_gb);
    if (!positive(out.aggregate_bw_gbs) || !positive(m.total_billion * quants[0].bpw)) {
        out.error = {ErrorCode::InvalidInput, "Numeric overflow in model or bandwidth budget."};
        return out;
    }
    for (const auto& g : hw.gpus)
        out.rank_share.push_back(g.bw_gbs / out.aggregate_bw_gbs);
    const double kv = m.kv_kib_per_token * o.context_tokens / 1024 / 1024 * .53;
    // Per-sequence recurrent (SSM/GDN) state: allocated once per planned sequence on the ranks that
    // hold its layers, so it is charged once here, against every rank's share of free VRAM (the
    // solver places one sequence and does not size a batch). Zero for plain-attention and MLA models.
    const double fixed_state_gb = m.fixed_state_kib / 1024 / 1024;
    const double budget = out.usable_vram_gb - kv - fixed_state_gb;
    // Deliberate safety boundary outside the prototype's valid capacity domain.
    if (out.usable_vram_gb <= 0.0 || budget < 0) {
        out.error = {ErrorCode::NoPlan, "KV, recurrent state and runtime headroom exceed usable VRAM; reduce context or add cards."};
        return out;
    }
    const double baseline_retention = policy.measured_quality ? policy.measured_quality->points.front().q : 1.0;
    double ref_bpw = std::numeric_limits<double>::infinity();
    const double reference_floor = policy.reference_quality_floor.value_or(o.quality_floor);
    for (const auto& q : quants)
        if (q.bpw <= m.source_max_bpw + .3 && q.quality * baseline_retention >= reference_floor)
            ref_bpw = std::min(ref_bpw, q.bpw);
    // If even p=0 cannot meet the original quality floor, the speed-first
    // counterfactual still needs a source-compatible decode reference.
    if (!std::isfinite(ref_bpw) && policy.goal == SearchGoal::SpeedFirst)
        for (const auto& q : quants)
            if (q.bpw <= m.source_max_bpw + .3) ref_bpw = std::min(ref_bpw, q.bpw);
    if (!std::isfinite(ref_bpw)) {
        out.error = {ErrorCode::NoPlan,
                     "Source precision cannot meet quality floor; use a higher-precision source or lower the target."};
        return out;
    }
    const double base = decode_ms(m.active_billion * ref_bpw / 8, m.layers, hw.gpus.size(), eff_bw);
    if (!positive(base)) {
        out.error = {ErrorCode::InvalidInput, "Numeric overflow in reference decode time."};
        return out;
    }
    std::tuple<bool, double, double> best;
    for (const auto& quant : quants) {
        if (quant.bpw > m.source_max_bpw + .3 || quant.quality * baseline_retention < o.quality_floor) continue;
        const double size = m.total_billion * quant.bpw / 8;
        const double act = m.active_billion * quant.bpw / 8;
        for (int step = 0; step <= (m.experts && !policy.capacity_mode ? 60 : 0); step += 5) {
            const double prune = step / 100.0;
            const auto retention = policy.measured_quality ? measured_retention(*policy.measured_quality, step)
                                                           : std::optional<double>(1 - .24 * prune * prune);
            if (!retention) break; // no measured coverage; never extrapolate/fallback
            const double quality = quant.quality * *retention;
            if (!std::isfinite(quality)) {
                out.error = {ErrorCode::InvalidInput, "Numeric overflow in measured quality."};
                out.prediction.reset();
                return out;
            }
            if (quality < o.quality_floor) break;
            const double kept = size * (1 - m.expert_fraction * prune);
            double overflow = std::max(0.0, kept - budget);
            std::vector<ExpertId> host;
            if (policy.capacity_mode && overflow > 0) {
                // Non-routed weights cannot be made cold. Round overflow UP to
                // whole experts and use that actual estimate in RAM/cost checks.
                if (size * (1 - m.expert_fraction) > budget) continue;
                double moved = 0;
                for (const auto& e : experts) {
                    if (moved >= overflow) break;
                    moved += double(e.parameters) * quant.bpw / 8 / 1e9;
                    host.push_back(e.id);
                }
                if (moved < overflow) continue;
                overflow = moved;
            }
            if (!m.experts && overflow > 0) break;
            if (overflow > o.ram_gb * .85) continue;
            const double expert_gb = m.experts ? kept * m.expert_fraction : kept;
            const double cold = expert_gb ? std::min(1.0, overflow / expert_gb) : 0;
            const double miss = std::pow(cold, 2.2);
            const double cpu = miss ? miss * (act * m.expert_fraction) / o.ram_bw_gbs * 1000 : 0;
            const double layer_miss = miss ? 1 - std::pow(1 - miss, std::max(m.topk, 1u)) : 0;
            const double sync = m.layers * layer_miss * .015;
            const double time = std::max(decode_ms(act, m.layers, hw.gpus.size(), eff_bw), cpu) + sync;
            const double speed = base / time;
            const bool ok = speed >= o.speed_floor;
            auto score = std::make_tuple(ok, ok ? quality : speed, -prune);
            switch (policy.goal) {
            case SearchGoal::Reference:
                break;
            case SearchGoal::QualityFirst:
                score = std::make_tuple(true, quality, speed);
                break;
            case SearchGoal::SpeedFirst:
                score = std::make_tuple(ok, speed, quality);
                break;
            }
            if (!out.prediction || score > best) {
                best = score;
                out.host_experts = std::move(host);
                out.prediction = Prediction{
                    quant.name, quant.bpw, prune,
                    quality,    kept,      (policy.capacity_mode ? kept - overflow : std::min(kept, budget)) + kv,
                    overflow,   miss,      1000 / time,
                    speed,      kv};
            }
            if (ok && policy.goal == SearchGoal::Reference) break;
        }
    }
    if (!out.prediction)
        out.error = {
            ErrorCode::NoPlan,
            "No plan meets quality and memory limits. Add cards/RAM or lower quality; dense offload is unsupported."};
    else if (out.prediction->speed < o.speed_floor)
        out.error = {ErrorCode::SpeedFloor,
                     "Cannot meet speed floor at the requested quality. Add cards or increase host RAM bandwidth."};
    if (policy.capacity_mode && out.error) {
        out.host_experts.clear();
        out.error.message = "Capacity mode (offload, no cuts): " + out.error.message;
    }
    return out;
}

std::string Plan::explain() const {
    std::ostringstream s;
    s << (error ? error.message : "Estimated targets met.");
    if (prediction) {
        const auto& c = *prediction;
        s << " " << c.quant << ", prune " << c.prune * 100 << "% of routed experts, " << c.offload << " GB in RAM, "
          << c.tok_s << " tok/s, speed " << c.speed << ", quality " << c.quality << ".";
    }
    s << " Quality is a placeholder until measured by vj-eval; not an executable placement.";
    return s.str();
}

std::vector<shard::Range> shard_rows(uint64_t rows, const HwProfile& hw) {
    // Hamilton uses doubles; keep integer units exact and avoid weight-product overflow.
    if (!valid_cards(hw) || rows > (1ull << 53)) throw std::invalid_argument("Invalid sharding inventory or row count");
    double total = 0;
    for (const auto& g : hw.gpus)
        total += g.bw_gbs;
    std::vector<double> bw;
    for (const auto& g : hw.gpus)
        bw.push_back(g.bw_gbs / total);
    return shard::split_rows(rows, bw);
}
} // namespace vegajet::planning
