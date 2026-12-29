// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/spine/vram_planner.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace vegajet::spine {
SizingPlan compute_vram_plan(const ModelGeometry& g, const RigBudget& r, int chats, int ctx) {
    SizingPlan plan{};
    if (g.num_layers <= 0 || g.num_kv_heads <= 0 || g.head_dim <= 0 ||
        r.num_cards <= 0 || chats < 0 || ctx < 0 ||
        !std::isfinite(g.weights_gib) || g.weights_gib < 0 ||
        !std::isfinite(g.overhead_gib) || g.overhead_gib < 0 ||
        !std::isfinite(g.kv_bytes_per_elem) || g.kv_bytes_per_elem <= 0 ||
        !std::isfinite(r.usable_vram_per_card_gib) || r.usable_vram_per_card_gib <= 0)
        return plan;

    const long double weights = static_cast<long double>(g.weights_gib) / r.num_cards;
    const long double available = static_cast<long double>(r.usable_vram_per_card_gib)
                                  - weights - g.overhead_gib;
    plan.weights_per_card_gib = static_cast<double>(weights);
    plan.headroom_per_card_gib = static_cast<double>(available);
    if (available <= 0) return plan;

    const long double per_token = 2.L * g.num_layers * g.num_kv_heads * g.head_dim
                                  * g.kv_bytes_per_elem / (1ULL << 30) / r.num_cards;
    if (!std::isfinite(per_token) || per_token <= 0) return plan;
    const auto capacity = [&](int fixed) {
        return static_cast<int>(std::min<long double>(std::numeric_limits<int>::max(),
                                                      available / (per_token * fixed)));
    };
    if (ctx == 0) {
        chats = std::max(chats, 1);
        ctx = capacity(chats) / 1024 * 1024;
    } else if (chats == 0) {
        chats = capacity(ctx);
    }
    const long double kv = per_token * ctx * chats;
    plan.max_ctx = ctx;
    plan.max_chats = chats;
    plan.kv_per_card_gib = static_cast<double>(kv);
    plan.headroom_per_card_gib = static_cast<double>(available - kv);
    plan.fits = chats > 0 && ctx > 0 && kv <= available;
    return plan;
}
} // namespace vegajet::spine
