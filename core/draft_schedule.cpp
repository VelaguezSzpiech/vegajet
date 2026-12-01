// SPDX-License-Identifier: AGPL-3.0-only
#include "core/draft_schedule.hpp"

#include <algorithm>
#include <cmath>

namespace vegajet::draft {
namespace {

double clamp01(double v) {
    return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
}

uint32_t upos(double v) {
    return v <= 0.0 ? 0u : static_cast<uint32_t>(v > 4294967295.0 ? 4294967295.0 : v + 0.5);
}

} // namespace

double acceptance_rate(const Acceptance& st) {
    if (st.cycles == 0 || !(st.proposed > 0.0)) return 0.0;
    return clamp01(st.accepted / st.proposed);
}

double expected_tokens(double alpha, uint32_t drafted) {
    const double a = clamp01(alpha);
    double sum = 0.0, p = 1.0;
    for (uint32_t i = 0; i < drafted; ++i) {
        p *= a;
        sum += p;
    }
    return sum;
}

double cycle_rate(double alpha, const Schedule& s, const CycleCost& cost) {
    const uint32_t drafted = s.depth();
    const double ms = static_cast<double>(s.loops) * std::max(0.0, cost.draft_ms) + std::max(0.0, cost.verify_ms) +
                      std::max(0.0, cost.verify_per_token_ms) * static_cast<double>(drafted);
    if (!(ms > 0.0)) return 0.0;
    return expected_tokens(alpha, drafted) / ms;
}

Schedule default_schedule(const ScheduleCfg& cfg) {
    Schedule s;
    s.p_min = cfg.p_min;
    s.n_par = std::min(cfg.n_par_max, cfg.k_max);
    s.n_seq = 0;
    s.loops = 1;
    return s;
}

Schedule plan_schedule(const Acceptance& st, const ScheduleCfg& cfg, const CycleCost& cost) {
    if (cfg.k_max == 0 || cfg.n_par_max == 0) { // no draft: exactly the plain cycle
        Schedule none;
        none.p_min = cfg.p_min;
        return none;
    }
    const double a = acceptance_rate(st);
    uint32_t width = 0;
    if (st.cycles < cfg.min_samples) {
        width = std::min(cfg.n_par_max, cfg.k_max); // warm start: no rate to trust yet
    } else {
        width = upos(a * static_cast<double>(cfg.n_par_max));
        width = std::max(1u, std::min(width, cfg.n_par_max));
        width = std::min(width, cfg.k_max);
    }
    Schedule s;
    s.p_min = cfg.p_min;
    s.n_par = width;
    s.n_seq = 0;
    if (a < static_cast<double>(cfg.seq_below) && width < cfg.k_max)
        s.n_seq = std::min(cfg.n_seq_max, cfg.k_max - width);
    s.loops = 1;
    double best = cycle_rate(a, s, cost);
    for (uint32_t l = 2; l <= cfg.loops_max; ++l) {
        Schedule t = s;
        t.loops = l;
        const double r = cycle_rate(a, t, cost);
        if (r > best * cfg.min_loop_gain) {
            best = r;
            s.loops = l;
        }
    }
    return s;
}

std::vector<uint8_t> plan_cycle(const float* confidence, uint32_t rows, const Schedule& s) {
    std::vector<uint8_t> keep(rows, 0);
    for (uint32_t i = 0; i < rows; ++i) {
        if (s.stop_on_confidence && !(confidence[i] >= s.p_min)) break; // NaN also stops
        keep[i] = 1;
    }
    return keep;
}

} // namespace vegajet::draft
