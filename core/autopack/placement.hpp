// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vegajet/planner.hpp"
#include "core/kv_cache.hpp"

namespace vegajet::pack {
// Internal metadata placement, not a serving ABI or a repacker.
struct PlacementOptions {
    uint32_t context = 32768, batch = 1;
    kv::KvTier kv_type = kv::KvTier::F16;
    uint64_t reserve = 512ull << 20, workspace = 256ull << 20;
};
struct TensorSlice {
    GgufTensorInfo source;
    std::string role;
    uint32_t layer = UINT32_MAX, expert = UINT32_MAX;
    int rank = -1; // -1: RAM; cut payloads are retained, never silently discarded.
    bool cut = false;
    shard::Range rows;
    uint64_t source_offset = 0, bytes = 0;
};
struct CardCapacity {
    uint64_t capacity = 0, weights = 0, kv = 0, activations = 0, workspace = 0, reserve = 0, total = 0;
};
struct Placement {
    bool fits = false;
    std::string error;
    std::vector<TensorSlice> slices;
    std::vector<CardCapacity> cards;
    uint64_t ram_bytes = 0;
    PlacementOptions options;
    std::string to_json() const;
    std::string table() const;
};
// Passthrough source bytes; quant prediction is advisory until a repacker exists.
// Host/cut expert identities must be explicit; fractions alone are refused.
Placement place(const GgufFile&, const HwProfile&, const planning::Plan&, const PlacementOptions& = {});
} // namespace vegajet::pack
