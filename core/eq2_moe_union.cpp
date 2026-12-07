// SPDX-License-Identifier: AGPL-3.0-only
#include "core/eq2_moe_union.hpp"

#include <cstdlib>
#include <cstring>

namespace vegajet::eq2 {
namespace {

// -1 = not resolved yet, 0 = off, 1 = on.
int g_enabled = -1;

int read_environment() {
    const char* v = std::getenv("VEGAJET_EQ2_MOE_UNION");
    return (v && std::strcmp(v, "1") == 0) ? 1 : 0;
}

} // namespace

bool moe_union_enabled() {
    if (g_enabled < 0) g_enabled = read_environment();
    return g_enabled == 1;
}

void moe_union_set_enabled_for_test(int value) {
    g_enabled = value > 0 ? 1 : (value == 0 ? 0 : -1);
}

const char* union_geometry_violation(const UnionGeometry& g) {
    if (g.experts == 0u) return "moe union: layer has no routed experts";
    if (g.experts > kMaxExpertId) return "moe union: expert count exceeds the union plan domain";
    if (g.top_k == 0u || g.top_k > kMaxTopK) return "moe union: top_k is not supported (1..8)";
    if (g.tp_world != 1u && g.tp_world != 3u) return "moe union: TP world must be 1 or 3";
    // The down projection multiplies the expert width, so it must be a whole number of 8-weight dot-product groups
    // and must not exceed the batch-tile bound the kernels size their LDS for.
    if (g.ff_local == 0u || (g.ff_local % kQ4GroupWeights) != 0u)
        return "moe union: expert width is not a multiple of the 8-weight dot group";
    if (g.ff_local > 512u) return "moe union: expert width exceeds the 512-column union tile";
    if (g.d_model == 0u || (g.d_model % kQ4GroupWeights) != 0u)
        return "moe union: model width is not a multiple of the 8-weight dot group";
    if (g.d_model > 16384u) return "moe union: model width exceeds the supported reduction";
    if (g.tp_world == 3u) {
        // A TP=3 rank carries a quantum-16 shard of the expert width, and each shard must hold whole dot groups.
        for (uint32_t r = 0; r < 3u; ++r) {
            const uint32_t cols = tp3_shard_cols(r);
            if (cols == 0u || (cols % kQuantumCols) != 0u) return "moe union: TP=3 shard is not quantum aligned";
            if ((cols % kQ4GroupWeights) != 0u) return "moe union: TP=3 shard is not dot-group aligned";
        }
        if (tp3_shard_cols(0u) + tp3_shard_cols(1u) + tp3_shard_cols(2u) != kTp3TotalCols)
            return "moe union: TP=3 shards do not cover the 512-column expert plane";
    }
    return nullptr;
}

bool union_slots_fit(uint32_t M, uint32_t top_k) {
    if (M == 0u || M > kMaxM) return false;
    if (top_k == 0u || top_k > kMaxTopK) return false;
    return M * top_k <= kMaxSlots;
}

} // namespace vegajet::eq2
