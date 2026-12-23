// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ops/kernels/vj_router_r3k6.h"

#include <algorithm>
#include <array>

namespace vj_r3k6::host {
struct Wave {
    using Value = std::array<uint64_t, VJ_ROUTER_WAVE>;

    template <unsigned Distance, unsigned AscendingBit>
    static Value exchange(const Value& in) {
        Value out{};
        for (unsigned l = 0; l < out.size(); ++l) {
            const auto a = in[l], b = in[l ^ Distance];
            out[l] = take_high<Distance, AscendingBit>(l) ? std::max(a, b) : std::min(a, b);
        }
        return out;
    }

    template <unsigned Distance>
    static Value peer_max(const Value& in) {
        Value out{};
        for (unsigned l = 0; l < out.size(); ++l) out[l] = std::max(in[l], in[l ^ Distance]);
        return out;
    }
};

// vj_r3k6_select's three score waves and final shortlist merge, on one
// physical logits row. The 192 thread capacity does not limit row stride.
inline void select(const float* logits, const float* bias, int n, int cap, float temp,
                   int (&ids)[kTopK], float (&scores)[kTopK]) {
    float raw[kThreads]{};
    Wave::Value lists{};
    for (int w = 0; w < 3; ++w) {
        Wave::Value packed{};
        for (int lane = 0; lane < VJ_ROUTER_WAVE; ++lane) {
            const int id = w * VJ_ROUTER_WAVE + lane;
            if (id < n) {
                raw[id] = vj_sqrtsoftplus(logits[id] / temp);
                packed[lane] = key(raw[id] + bias[id], id);
            }
        }
        const auto best = shortlist<Wave>(packed);
        std::copy_n(best.begin(), kKeep, lists.begin() + w * kKeep);
    }
    const auto picked = finish<Wave>(lists);
    for (int j = 0; j < kTopK; ++j) {
        const uint32_t id = expert(picked[j]);
        const bool emit = j < cap && id < static_cast<uint32_t>(n);
        ids[j] = emit ? static_cast<int>(id) : -1;
        scores[j] = emit ? raw[id] : 0.0f;
    }
}
}  // namespace vj_r3k6::host
