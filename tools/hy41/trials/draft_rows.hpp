// SPDX-License-Identifier: AGPL-3.0-only
// D04: fixed target rows 1, 2, 4, 8 against confidence-limited 4-row policy.
//
// CPU policy model: expected committed tokens per round = 1 + sum_i prod_{j<=i} conf[j].
// Verify cost model is explicit base + row*rows + draft; no device timing is claimed.
#pragma once
#include "common.hpp"
#include "trial_config.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace vegajet::hy41::trials {

struct DraftCostModel {
    double base = 1.0;   // fixed anchor/base round cost
    double row = 0.25;   // per target row verify cost
    double draft = 0.40; // draft step cost (when at least one proposal)
};

inline double clamp_conf(float x) {
    if (!std::isfinite(x)) return 0.0;
    if (x <= 0.0f) return 0.0;
    if (x >= 1.0f) return 1.0;
    return double(x);
}

inline double expected_commits(const float* conf, uint32_t proposals) {
    double p = 1.0, tok = 1.0; // bonus anchor token is always committed
    for (uint32_t i = 0; i < proposals; ++i) {
        p *= clamp_conf(conf[i]);
        tok += p;
    }
    return tok;
}

inline double round_wall_model(uint32_t proposals, const DraftCostModel& c) {
    const uint32_t rows = proposals + 1u;
    return c.base + c.row * double(rows) + (proposals ? c.draft : 0.0);
}

struct DrafterLayout {
    std::array<uint32_t, 5> target_layers{25u, 29u, 33u, 37u, 41u};
    uint32_t layer_count = 5;
    uint32_t total_layers = kLayers;
    uint32_t max_proposals = kMaxDrafts;
    uint32_t block_rows = kDraftBlock;
    uint32_t width_capacity = 4; // native verify rows; 8 requires an explicit hypothetical wider verifier
    bool fused_projection_ok = true;
    bool valid_flag = true;

    bool valid() const {
        if (!valid_flag || !fused_projection_ok) return false;
        if (layer_count != 5 || block_rows != 8 || max_proposals != 7 || (width_capacity != 4 && width_capacity != 8) ||
            total_layers != kLayers || target_layers != std::array<uint32_t, 5>{25,29,33,37,41}) return false;
        std::array<uint32_t, 5> sorted = target_layers;
        std::sort(sorted.begin(), sorted.end());
        for (uint32_t i = 0; i < 5u; ++i) {
            if (sorted[i] != target_layers[i]) return false;
            if (sorted[i] >= total_layers) return false;
            if (i && sorted[i] == sorted[i - 1u]) return false;
        }
        return true;
    }
    bool supports(uint32_t proposals) const {
        return valid() && proposals <= max_proposals && proposals + 1u <= block_rows && proposals + 1u <= width_capacity;
    }
};

inline bool valid_inputs(const DraftCostModel& c, const float* conf, uint32_t n) {
    if (!(c.base > 0 && c.row >= 0 && c.draft >= 0 && std::isfinite(c.base + 8*c.row + c.draft)) || (n && !conf)) return false;
    for (uint32_t i=0; i<n; ++i) if (!(conf[i]>=0 && conf[i]<=1)) return false;
    return true;
}

// Native rows_for: float product, including the equality boundary.
inline uint32_t confidence_rows(const float* conf, uint32_t proposals, float threshold) {
    float p = 1;
    uint32_t n = 0;
    while (n < proposals && (p *= conf[n]) >= threshold) ++n;
    return n + 1;
}

enum class RowPolicy { ConfidenceLimited, FixedRows };

struct RowDecision {
    bool valid = false;
    uint32_t proposals = 0;
    uint32_t rows = 1;
    double expected_commits = 1.0;
    double wall = 1.0;
    double expected_rate = 1.0;
    const char* reason = "";
};

inline RowDecision decide_conf_limited(const float* conf, uint32_t nconf, const DraftCostModel& cost,
                                       const DrafterLayout& layout, uint32_t max_rows = 4, float threshold = 0.80f) {
    RowDecision d;
    if (!layout.valid()) { d.reason = "invalid drafter layout"; return d; }
    if (!max_rows || max_rows > layout.width_capacity || !(threshold >= 0 && threshold <= 1) ||
        !valid_inputs(cost, conf, std::min(nconf, max_rows-1))) { d.reason = "invalid policy input"; return d; }
    const auto best_l = confidence_rows(conf, std::min(nconf, max_rows-1), threshold) - 1;
    d.valid = true;
    d.proposals = best_l;
    d.rows = best_l + 1u;
    d.expected_commits = expected_commits(conf, best_l);
    d.wall = round_wall_model(best_l, cost);
    if (!best_l && nconf && max_rows > 1) d.wall += cost.draft; // confidence is not free
    d.expected_rate = d.expected_commits / d.wall;
    d.reason = "confidence-limited";
    return d;
}

inline RowDecision decide_fixed_rows(const float* conf, uint32_t nconf, uint32_t fixed_rows,
                                     const DraftCostModel& cost, const DrafterLayout& layout) {
    RowDecision d;
    if (!fixed_rows || fixed_rows > 8u || (fixed_rows & (fixed_rows-1))) { d.reason = "fixed rows must be 1,2,4,8 (max 8 = 7 proposals + anchor)"; return d; }
    const uint32_t proposals = fixed_rows - 1u;
    if (!layout.supports(proposals)) { d.reason = "drafter layout does not support this row width"; return d; }
    if (proposals > nconf) { d.reason = "not enough confidence values for fixed width"; return d; }
    if (!valid_inputs(cost, conf, proposals)) { d.reason = "invalid cost or confidence"; return d; }
    d.valid = true;
    d.proposals = proposals;
    d.rows = fixed_rows;
    d.expected_commits = expected_commits(conf, proposals);
    d.wall = round_wall_model(proposals, cost);
    d.expected_rate = d.wall > 0.0 ? d.expected_commits / d.wall : 0.0;
    d.reason = "fixed-rows";
    return d;
}

// High-level selector: default-off contract. With flags.d04 == false the
// confidence-limited 4-row baseline is always returned.
inline RowDecision choose_rows(const TrialFlags& flags, RowPolicy policy, uint32_t fixed_rows,
                               const float* conf, uint32_t nconf, const DraftCostModel& cost,
                               const DrafterLayout& layout, uint32_t baseline_max_rows = 4,
                               float threshold = 0.80f) {
    if (!flags.d04 || policy == RowPolicy::ConfidenceLimited)
        return decide_conf_limited(conf, nconf, cost, layout, baseline_max_rows, threshold);
    return decide_fixed_rows(conf, nconf, fixed_rows, cost, layout);
}

}  // namespace vegajet::hy41::trials
