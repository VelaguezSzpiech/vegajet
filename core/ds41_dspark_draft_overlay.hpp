// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/safetensors_reader.hpp"
#include "core/vjpack_manifest.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace vegajet::vmengine {
// W26-10 fast_align.py: 19 learned weights plus four inseparable UE8M0 planes.
// Route through pack_span, including scale and sliced reads, without copying payloads.
inline bool overlay_dspark_draft(const vjpack::manifest::Manifest& base, vjpack::manifest::Index& index,
                                 std::vector<std::string>& paths, std::vector<uint64_t>& starts, std::string* why) {
    const char* path = std::getenv("VEGAJET_DSPARK_DRAFT_OVERLAY");
    if (!path || !*path) return true;
    auto fail = [&](const std::string& msg) {
        if (why) *why = "VEGAJET_DSPARK_DRAFT_OVERLAY: " + msg;
        return false;
    };
    if (base.arch != "deepseek_v41" || base.n_layer != 40 || base.n_embd != 5120 || base.rotation.on() ||
        std::find(paths.begin(), paths.end(), path) != paths.end())
        return fail("incompatible base or duplicate shard");

    SafetensorsSet side;
    uint64_t size = 0;
    if (!side.open_overlay_file(path, size)) return fail(side.error());
    if (size > UINT64_MAX - index.data_bytes) return fail("payload size overflow");
    std::vector<std::pair<size_t, uint64_t>> redirects;
    auto plane = [&](const std::string& name, const char* dtype, uint64_t rows, uint64_t cols = 0) {
        const auto* t = side.tensor(name);
        const auto* e = index.find(name);
        const uint64_t width = cols ? cols : 1;
        if (!t || !e || !e->drafter || e->converted || e->group || e->format != vjpack::manifest::kIndexVerbatimFormat ||
            t->dtype != dtype || e->disk_type != t->disk_type || t->n_dims != (cols ? 2u : 1u) ||
            t->ne[0] != rows || t->ne[1] != width || e->rows != rows || e->cols != width ||
            e->bytes != t->n_bytes || e->bytes != rows * width * (t->dtype == "BF16" ? 2 : 1))
            return fail("missing or incompatible plane: " + name);
        redirects.emplace_back(index.index_of(name), index.data_bytes + t->offset);
        return true;
    };
    auto projection = [&](const std::string& key, uint64_t rows, uint64_t cols) {
        return plane(key + ".weight", "F8_E4M3", rows, cols) && plane(key + ".scale", "F8_E8M0", rows / 32, cols / 32);
    };
    if (!projection("mtp.0.main_proj", 5120, 15360) || !plane("mtp.0.main_norm.weight", "BF16", 5120) ||
        !plane("mtp.2.norm.weight", "BF16", 5120) || !plane("mtp.2.confidence_head.proj.weight", "BF16", 1, 5376))
        return false;
    for (unsigned i = 0; i < 3; ++i) {
        const auto prefix = "mtp." + std::to_string(i) + ".";
        if (!projection(prefix + "attn.wq_a", 1280, 5120) || !plane(prefix + "attn_norm.weight", "BF16", 5120) ||
            !plane(prefix + "ffn_norm.weight", "BF16", 5120) || !plane(prefix + "attn.q_norm.weight", "BF16", 1280) ||
            !plane(prefix + "attn.kv_norm.weight", "BF16", 512)) return false;
    }
    if (redirects.size() != side.tensors().size()) return fail("unexpected tensor");
    for (size_t i = 0; i < index.entries.size(); ++i) {
        const auto& name = index.entries[i].name;
        if (side.tensor(name) && index.index_of(name) != i) return fail("duplicate pack entry: " + name);
    }
    // Publish only after all checks. StTensor offsets already include the header.
    paths.emplace_back(path);
    starts.push_back(index.data_bytes);
    for (const auto& [i, offset] : redirects) index.entries[i].offset = offset;
    index.data_bytes += size;
    std::fprintf(stderr, "[vegajet] VEGAJET_DSPARK_DRAFT_OVERLAY: %zu draft planes from %s\n", redirects.size(), path);
    return true;
}
} // namespace vegajet::vmengine
