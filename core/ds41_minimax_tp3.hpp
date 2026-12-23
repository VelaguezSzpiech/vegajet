// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_MINIMAX_TP3=1: opt-in asymmetric TP=3 profile for the 3x MI50 rig where the card on the
// Gen3 x8 slot (rank 1) is slower at every BAR0 AllReduce handoff. 32-aligned ~35 / 30 / 35 % shares
// keep ranks 0 and 2 off the slow rank's critical path for the DS41 split families:
//   wo_a R = 1024      -> 352 / 320 / 352 (8 groups, wo_b K = 2816 / 2560 / 2816)
//   k7_moe expert_ff   -> 800 / 704 / 800  (2304 rows)
//   head.weight vocab  -> 45248 / 38784 / 45248 (129280 rows)
// Default off: the existing equal / measured-bandwidth behaviour is unchanged unless the env is set.
//
// VJ_DS41_MINIMAX_AUTO=1 (default off): arena-safe automatic variant of the same profile.  The fixed
// 35/30/35 split can overflow the 30.5 GiB arena when routed-expert shards grow past the per-rank
// budget.  The auto planner takes the actual per-rank weight bytes (including the smaller images left
// by VJ_DS41_WOA_W4=1 / VJ_DS41_QKV_W4=1 and the extra DSpark blocks when enabled) and searches the
// largest 32-aligned skew in [equal, 35/30/35] that keeps every rank at or below 30.1 GiB inside the
// 30.5 GiB arena.  It never exceeds the 35/30/35 cap and falls back cleanly to equal 33.3/33.3/33.3%.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace vegajet::ds41_minimax_tp3 {

inline bool truthy_env(const char* name, const char* (*getenv_fn)(const char*) = nullptr) {
    const char* v = getenv_fn ? getenv_fn(name) : std::getenv(name);
    if (!v || !*v) return false;
    return !std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true") || !std::strcmp(v, "yes");
}

inline bool env_on(const char* (*getenv_fn)(const char*) = nullptr) {
    return truthy_env("VJ_DS41_MINIMAX_TP3", getenv_fn);
}

// VJ_DS41_MINIMAX_AUTO=1: arena-safe automatic skew. Off unless explicitly enabled.
inline bool auto_env_on(const char* (*getenv_fn)(const char*) = nullptr) {
    return truthy_env("VJ_DS41_MINIMAX_AUTO", getenv_fn);
}

inline constexpr double kEqualShare = 1.0 / 3.0;
inline constexpr double kMaxShare = 0.35;
inline constexpr double kMidShare = 0.30;
inline constexpr double kArenaGiB = 30.5;
inline constexpr double kSafeCapGiB = 30.1;

inline constexpr uint64_t kGiB = 1ull << 30;
inline constexpr uint64_t kSafeCapBytes = static_cast<uint64_t>(30.1 * 1073741824.0);
inline constexpr uint64_t kArenaBytes = 30ull * 1024ull * 1024ull * 1024ull + 512ull * 1024ull * 1024ull;
inline constexpr uint64_t safe_cap_bytes() { return kSafeCapBytes; }
inline constexpr uint64_t arena_bytes() { return kArenaBytes; }

// The documented 3-card profile: 35 / 30 / 35 (sum 1). Returned only for TP=3.
inline std::vector<double> weights(uint32_t tp) {
    if (tp != 3u) return {};
    return {0.35, 0.30, 0.35};
}

inline std::vector<double> equal_weights(uint32_t tp) {
    if (tp == 0u) return {};
    return std::vector<double>(tp, 1.0 / static_cast<double>(tp));
}

// Interpolated symmetric skew off rank 1: progress in [0,1] maps equal (1/3,1/3,1/3) to the capped
// 35/30/35 profile.  Every boundary stays aligned to the split functions' 32/64-row units.
inline std::vector<double> skew_weights(double progress) {
    const double t = std::max(0.0, std::min(1.0, progress));
    return {kEqualShare + t * (kMaxShare - kEqualShare), kEqualShare + t * (kMidShare - kEqualShare),
            kEqualShare + t * (kMaxShare - kEqualShare)};
}

struct AutoPlan {
    std::vector<double> weights = equal_weights(3);  // selected TP=3 shares
    double skew = 0.0;                                // 0 = equal, 1 = 35/30/35
    bool feasible = false;                            // equal baseline itself fits the caps
    bool fallback_equal = false;                      // equal did not fit; clean equal fallback returned
    uint32_t search_levels = 0;                       // discrete grid levels searched
};

// Arena-safe automatic planner.  `rank_weight_bytes(weights, out3)` returns the exact per-rank weight
// allocation bytes for candidate shares; `caps[3]` is the maximum allowed weight bytes per rank
// (safe total cap minus the non-weight state/scratch reserve).  The search assumes the usual monotone
// feasibility (more skew moves bytes from rank 1 to ranks 0 and 2) and binary-searches a fine grid so
// the returned shares are the largest safe skew <= 35/30/35.  Equal is always the fallback, so a
// tight budget never produces a partition larger than the equal baseline's worst rank.
template <class RankBytesFn>
inline AutoPlan plan_auto(const std::array<uint64_t, 3>& caps, RankBytesFn&& rank_weight_bytes,
                          uint32_t search_levels = (1u << 20)) {
    AutoPlan out;
    out.weights = equal_weights(3);
    out.skew = 0.0;
    out.search_levels = search_levels;
    uint64_t used[3] = {0, 0, 0};
    rank_weight_bytes(out.weights, used);
    const auto fits = [&](const uint64_t u[3]) {
        return u[0] <= caps[0] && u[1] <= caps[1] && u[2] <= caps[2];
    };
    if (!fits(used)) {
        out.feasible = false;
        out.fallback_equal = true;
        return out;
    }
    out.feasible = true;
    if (search_levels == 0u) return out;

    auto test = [&](uint32_t level) {
        const std::vector<double> w = skew_weights(static_cast<double>(level) / static_cast<double>(search_levels));
        uint64_t u[3] = {0, 0, 0};
        rank_weight_bytes(w, u);
        return fits(u);
    };
    if (test(search_levels)) {
        out.weights = weights(3);
        out.skew = 1.0;
        return out;
    }
    uint32_t lo = 0u, hi = search_levels;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + (hi - lo) / 2u;
        if (test(mid)) lo = mid;
        else hi = mid;
    }
    // Guard against a discrete non-monotonic step around the boundary: walk down to the largest
    // verified-safe level (bounded by the search grid).
    uint64_t check[3] = {0, 0, 0};
    while (lo > 0u) {
        const std::vector<double> w = skew_weights(static_cast<double>(lo) / static_cast<double>(search_levels));
        rank_weight_bytes(w, check);
        if (fits(check)) break;
        --lo;
    }
    out.skew = static_cast<double>(lo) / static_cast<double>(search_levels);
    out.weights = skew_weights(out.skew);
    return out;
}

// QKV W4 savings for the two verbatim FP8 projections (wq_a + wkv): the current Q8_DP4A image costs
// rows*cols + rows*(cols/32)*2 bytes; the transcoded VJ_Q4_DOT8 image costs rows*(cols/2) +
// rows*(cols/32)*2, so the saving is rows*cols/2 per tensor.  Useful for budget tests and callers that
// model the QKV_W4 toggle before their weight table carries the smaller image.
inline uint64_t qkv_w4_saved_bytes(uint64_t rows, uint64_t cols) {
    if (!rows || !cols || (cols & 31u)) return 0;
    return rows * (cols / 2u);
}

}  // namespace vegajet::ds41_minimax_tp3
