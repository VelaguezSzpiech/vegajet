// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

namespace vegajet::spine {
struct ModelGeometry {
    int num_layers;
    int num_kv_heads;
    int head_dim;
    double weights_gib;
    double kv_bytes_per_elem = 1.0;
    double overhead_gib = 1.8; // reserved on each card
};
struct RigBudget {
    int num_cards = 3;
    double usable_vram_per_card_gib = 30.2;
};
struct SizingPlan {
    int max_ctx;
    int max_chats;
    double weights_per_card_gib;
    double kv_per_card_gib;
    double headroom_per_card_gib;
    bool fits;
};
// Assumes even weight and KV sharding. Both zero selects one chat and auto context.
SizingPlan compute_vram_plan(const ModelGeometry& geom, const RigBudget& rig,
                             int requested_chats, int requested_ctx = 0);
} // namespace vegajet::spine
