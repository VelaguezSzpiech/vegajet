// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/safetensors_reader.hpp"
#include "core/vm_ds41_engram_host.hpp"

namespace vegajet::vmds41 {
// Match the external pair by its canonical checkpoint names, not just by byte ranges.
inline bool matches_engram_overlay(const SafetensorsSet& shard, const EngramSource& src) {
    const std::string prefix = "layers." + std::to_string(src.layer) + ".engram.embed.";
    const auto matches = [&](const char* role, const char* dtype, uint64_t cols, uint64_t offset) {
        const auto* t = shard.tensor(prefix + role);
        return t && t->dtype == dtype && t->n_dims == 2 && t->ne[0] == src.rows && t->ne[1] == cols &&
               t->offset == offset && src.rows <= UINT64_MAX / cols && t->n_bytes == src.rows * cols;
    };
    return matches("weight", "F8_E4M3", 256, src.weight_offset) &&
           matches("scale", "F8_E8M0", 8, src.scale_offset);
}
} // namespace vegajet::vmds41
