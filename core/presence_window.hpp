// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace vegajet::sampling {

inline constexpr uint32_t kPresenceWindow = 20480;
inline constexpr uint32_t kMaxPresenceWindow = 1u << 20;

// Request-local. A duplicate stays present until its *last* occurrence expires.
// Storage depends on the window, not the largest (possibly invalid) accepted id.
class PresenceWindow {
public:
    explicit PresenceWindow(uint32_t width) : ring_(width) { counts_.reserve(width); }
    void reset() { counts_.clear(); cursor_ = used_ = 0; }
    void accept(int32_t id) {
        if (ring_.empty()) return;
        if (used_ == ring_.size()) {
            auto it = counts_.find(ring_[cursor_]);
            if (--it->second == 0) counts_.erase(it);
        } else ++used_;
        ring_[cursor_] = id;
        if (++cursor_ == ring_.size()) cursor_ = 0;
        ++counts_[id];
    }
    bool contains(int32_t id) const { return counts_.find(id) != counts_.end(); }
    const auto& counts() const { return counts_; }

    // A positive penalty cannot promote a raw loser above an unseen winner.
    // Otherwise an exact redraw needs access to more than the argmax pair.
    bool needs_row(int32_t winner, float penalty) const {
        return penalty < 0 || (penalty > 0 && contains(winner));
    }
    int32_t greedy(const float* row, size_t n, float penalty, int32_t banned = -1) const {
        int32_t best = -1;
        float high = -INFINITY;
        for (size_t i = 0; i < n; ++i) {
            const int32_t id = static_cast<int32_t>(i);
            float score = row[i];
            if (id == banned || std::isnan(score)) continue;
            if (best >= 0 && score - std::min(penalty, 0.0f) <= high) continue;
            if (penalty && contains(id)) score -= penalty;
            if (best < 0 || score > high) { best = id; high = score; }
        }
        return best;
    }
private:
    std::vector<int32_t> ring_;
    std::unordered_map<int32_t, uint32_t> counts_;
    size_t cursor_ = 0, used_ = 0;
};

} // namespace vegajet::sampling
