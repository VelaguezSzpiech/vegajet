// SPDX-License-Identifier: AGPL-3.0-only
#include "core/tp_shares.hpp"

#include "core/hw_profile.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace vegajet::tpshare {
namespace {

// Largest remainder, but first give every rank one unit so a light card is never skipped while units remain.
std::vector<uint64_t> apportion_min_one(uint64_t units, const std::vector<double>& w) {
    const size_t n = w.size();
    std::vector<uint64_t> out(n, 0);
    if (n == 0) return out;
    if (units < n) return shard::apportion(units, w);
    for (size_t i = 0; i < n; ++i) out[i] = 1;
    const auto rest = shard::apportion(units - n, w);
    for (size_t i = 0; i < n; ++i) out[i] += rest[i];
    return out;
}

std::vector<shard::Range> ranges_of(const std::vector<uint64_t>& sizes, uint64_t scale, uint64_t limit) {
    std::vector<shard::Range> r(sizes.size());
    uint64_t pos = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
        r[i].begin = std::min(pos, limit);
        pos += sizes[i] * scale;
        r[i].end = std::min(pos, limit);
    }
    return r;
}

uint64_t min_range(const std::vector<shard::Range>& r) {
    if (r.empty()) return 0;
    uint64_t m = std::numeric_limits<uint64_t>::max();
    for (const auto& x : r) m = std::min(m, x.size());
    return m;
}

}  // namespace

std::vector<double> bandwidth_weights(const hw::Profile& profile, const std::vector<uint32_t>& gpus,
                                      std::string* why) {
    if (why) why->clear();
    const size_t n = gpus.size();
    if (n == 0) {
        if (why) *why = "no ranks requested";
        return {};
    }
    std::vector<double> w;
    w.reserve(n);
    std::string missing;
    for (uint32_t id : gpus) {
        const hw::Gpu* g = profile.find(id);
        if (!g) {
            if (missing.empty()) missing = "gpu " + std::to_string(id) + " is not in the profile";
            continue;
        }
        if (!(g->bw_gbs > 0.0) || !std::isfinite(g->bw_gbs)) {
            if (missing.empty()) missing = "gpu " + std::to_string(id) + " has no measured bw_gbs";
            continue;
        }
        w.push_back(g->bw_gbs);
    }
    std::vector<double> equal(n, 1.0 / static_cast<double>(n));
    if (!missing.empty()) {
        if (why) *why = missing + "; falling back to equal weights";
        return equal;
    }
    double total = 0.0;
    for (double b : w) total += b;
    if (!(total > 0.0) || !std::isfinite(total)) {
        if (why) *why = "measured bandwidth sums to zero; falling back to equal weights";
        return equal;
    }
    for (double& b : w) b /= total;
    return w;
}

RowPlan plan_rows(uint64_t rows, uint64_t cols, const std::vector<double>& w, uint32_t unit,
                  uint32_t min_rows_per_rank) {
    RowPlan plan;
    const size_t n = w.size();
    const uint64_t u = unit ? static_cast<uint64_t>(unit) : static_cast<uint64_t>(shard::kRowUnit);
    if (n == 0) return plan;
    const auto row_ranges = ranges_of(apportion_min_one((rows + u - 1) / u, w), u, rows);
    plan.ranges = row_ranges;
    plan.split_k = false;
    plan.k_parts = 1;
    if (rows == 0) return plan;
    if (min_range(row_ranges) >= static_cast<uint64_t>(min_rows_per_rank)) return plan;
    // Too few output rows to keep 60 CUs x 4 workgroups busy on every rank: split the reduction instead, but
    // only if every rank can own a whole column unit.
    const uint64_t k_units = (cols + u - 1) / u;
    if (n > 1 && k_units >= n) {
        plan.ranges = ranges_of(apportion_min_one(k_units, w), u, cols);
        plan.split_k = true;
        plan.k_parts = static_cast<uint32_t>(n);
    }
    return plan;
}

std::vector<uint32_t> split_heads_weighted(uint32_t heads, const std::vector<double>& w) {
    std::vector<uint32_t> out(w.size(), 0);
    if (w.empty() || heads == 0) return out;
    const auto units = apportion_min_one(heads, w);
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<uint32_t>(units[i]);
    return out;
}

bool split_q_kv(uint32_t q_heads, uint32_t kv_heads, const std::vector<double>& w, QkvSplit* out,
                std::string* why) {
    if (why) why->clear();
    const auto fail = [why](std::string msg) {
        if (why) *why = std::move(msg);
        return false;
    };
    if (!out) return fail("split_q_kv: null output");
    const size_t n = w.size();
    if (n == 0) return fail("split_q_kv: no ranks requested");
    if (kv_heads == 0) return fail("split_q_kv: geometry has no kv heads");
    if (q_heads == 0 || q_heads % kv_heads != 0) {
        return fail("split_q_kv: " + std::to_string(q_heads) + " q heads are not a whole multiple of " +
                    std::to_string(kv_heads) + " kv heads, so no integral q/kv group exists");
    }
    if (kv_heads < n) {
        return fail("split_q_kv: " + std::to_string(kv_heads) + " kv heads cannot cover " + std::to_string(n) +
                    " ranks without replicating KV cache; use fewer ranks or shard::plan_attention");
    }
    QkvSplit s;
    s.group = q_heads / kv_heads;
    const auto kv = apportion_min_one(kv_heads, w);
    s.kv.resize(n);
    s.q.resize(n);
    for (size_t i = 0; i < n; ++i) {
        s.kv[i] = static_cast<uint32_t>(kv[i]);
        s.q[i] = s.kv[i] * s.group;
    }
    *out = std::move(s);
    return true;
}

}  // namespace vegajet::tpshare
