// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/spine/bar0_exchange.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace vegajet::spine {

Int8RowPacket quantize_row_int8(std::span<const float> row) {
    Int8RowPacket pkt;
    pkt.values.resize(row.size(), 0);
    float max_abs = 0.0f;
    for (float v : row) {
        const float a = std::fabs(v);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs == 0.0f) {
        pkt.scale = 0.0f;
        return pkt;
    }
    pkt.scale = max_abs / 127.0f;
    const float inv_scale = 127.0f / max_abs;
    for (size_t i = 0; i < row.size(); ++i) {
        int q = static_cast<int>(std::lrintf(row[i] * inv_scale));
        q = std::clamp(q, -127, 127);
        pkt.values[i] = static_cast<int8_t>(q);
    }
    return pkt;
}

void allreduce_tp3_int8(
    const Int8RowPacket& r0,
    const Int8RowPacket& r1,
    const Int8RowPacket& r2,
    std::span<float> out) {
    const size_t n = out.size();
    if (r0.values.size() != n || r1.values.size() != n || r2.values.size() != n) {
        throw std::invalid_argument("allreduce_tp3_int8: packet length mismatch");
    }
    const float s0 = r0.scale;
    const float s1 = r1.scale;
    const float s2 = r2.scale;
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<float>(r0.values[i]) * s0 +
                 static_cast<float>(r1.values[i]) * s1 +
                 static_cast<float>(r2.values[i]) * s2;
    }
}

double bar0_relative_l2_error(
    std::span<const float> ref_sum,
    std::span<const float> approx_sum) {
    if (ref_sum.size() != approx_sum.size() || ref_sum.empty()) {
        throw std::invalid_argument("bar0_relative_l2_error: invalid spans");
    }
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < ref_sum.size(); ++i) {
        const double d = static_cast<double>(approx_sum[i]) - static_cast<double>(ref_sum[i]);
        const double r = static_cast<double>(ref_sum[i]);
        diff_sq += d * d;
        ref_sq += r * r;
    }
    if (ref_sq == 0.0) return diff_sq == 0.0 ? 0.0 : 1.0;
    return std::sqrt(diff_sq / ref_sq);
}

std::vector<int> select_accept_moe_experts(
    std::span<const float> router_probs,
    const AcceptMoEConfig& cfg) {
    std::vector<int> idx(router_probs.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        if (router_probs[a] != router_probs[b]) return router_probs[a] > router_probs[b];
        return a < b;
    });

    const int limit = std::min<int>(cfg.max_k, static_cast<int>(idx.size()));
    const int floor_k = std::min<int>(cfg.min_k, limit);
    std::vector<int> chosen;
    chosen.reserve(static_cast<size_t>(limit));
    if (limit == 0) return chosen;

    const float top_prob = router_probs[idx[0]];
    float cum = 0.0f;
    for (int i = 0; i < limit; ++i) {
        const int e = idx[i];
        const float p = router_probs[e];
        if (i >= floor_k) {
            if (cum >= cfg.cumulative_prob_mass) break;
            if (top_prob > 0.0f && p < top_prob * cfg.tail_ratio_cutoff) break;
        }
        chosen.push_back(e);
        cum += p;
    }
    return chosen;
}

}  // namespace vegajet::spine
