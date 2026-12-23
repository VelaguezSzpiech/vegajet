// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/quant_repacker.hpp"
#include "core/vjpack_manifest.hpp"
#include <set>
#include <sys/stat.h>

namespace vegajet::vmengine {
// Recipe D only. Replace entire banks, never match sparse stored slots to source IDs.
// Keep base router, shared experts, heads, and all non-MTP tensors at their original offsets.
inline bool overlay_mtp(const std::string& dir, const vjpack::manifest::Manifest& base, vjpack::manifest::Index& index,
                        std::vector<std::string>& paths, std::vector<uint64_t>& starts, std::string* why) {
    namespace mf = vjpack::manifest;
    auto fail = [&](const std::string& msg) {
        if (why) *why = "VEGAJET_MTP_OVERLAY: " + msg;
        return false;
    };
    mf::Manifest side;
    mf::Index extra;
    std::string err;
    if (!side.load(dir, &err) || !extra.load(dir, &err)) return fail(err);
    if (base.arch != "deepseek_v41" || base.n_layer != 40 || base.n_embd != 5120 || side.arch != base.arch ||
        side.n_layer != base.n_layer || side.n_embd != base.n_embd || base.source_dir.empty() ||
        side.source_dir != base.source_dir || side.source_shards != base.source_shards || base.rotation.on() ||
        side.rotation.on() || side.prune.present() || !side.external.empty() || side.data_bytes != extra.data_bytes ||
        base.data_bytes != index.data_bytes || extra.data_bytes > UINT64_MAX - index.data_bytes)
        return fail("incompatible checkpoint or manifest");

    std::vector<std::string> files;
    std::vector<uint64_t> ends;
    std::set<std::string> seen;
    uint64_t size = 0;
    for (const auto& file : side.data_shards) {
        if (file.empty() || file.find('/') != std::string::npos || file.find('\0') != std::string::npos ||
            !seen.insert(file).second)
            return fail("bad shard name");
        const auto path = dir + "/" + file;
        struct stat st {};
        if (::stat(path.c_str(), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
            uint64_t(st.st_size) > extra.data_bytes - size)
            return fail("bad shard " + path);
        files.push_back(path);
        size += uint64_t(st.st_size);
        ends.push_back(size);
    }
    if (size != extra.data_bytes) return fail("shard size mismatch");

    // Exact spellings avoid alternate decimal IDs, duplicate roles and prefix collisions.
    std::set<std::string> expected;
    for (unsigned m = 0; m < 3; ++m) {
        const auto prefix = "mtp." + std::to_string(m) + ".ffn.";
        const auto* router = index.find(prefix + "gate.weight");
        if (!router || router->rows != 128 || router->cols != 5120 || router->converted || router->disk_type != 30 ||
            router->bytes != 128 * 5120 * 2)
            return fail(prefix + "expected BF16 router");
        for (const char* key : {"gate.bias", "gate.bias_vl"}) {
            const auto* b = index.find(prefix + key);
            if (!b || b->rows != 128 || b->cols != 1 || b->converted || b->disk_type != 0 || b->bytes != 512)
                return fail(prefix + "expected FP32 bias");
        }
        for (unsigned id = 0; id < 128; ++id)
            for (unsigned w = 1; w <= 3; ++w)
                expected.insert(prefix + "experts." + std::to_string(id) + ".w" + std::to_string(w) + ".weight");
    }
    const auto routed = [](const std::string& n) {
        return n.rfind("mtp.", 0) == 0 && n.find(".ffn.experts.") != std::string::npos;
    };
    std::vector<mf::IndexEntry> merged;
    merged.reserve(index.entries.size() + expected.size());
    for (const auto& e : index.entries)
        if (!routed(e.name)) merged.push_back(e);
    uint64_t cursor = 0;
    size_t sh = 0;
    for (const auto& e : extra.entries) {
        if (sh < ends.size() && cursor == ends[sh]) ++sh;
        if (sh == ends.size() || e.offset != cursor || e.bytes > ends[sh] - cursor || e.name.rfind("mtp.", 0) != 0 ||
            extra.find(e.name) != &e)
            return fail("invalid side index at " + e.name);
        cursor += e.bytes;
        if (!routed(e.name)) {
            if (!index.find(e.name)) return fail("unexpected tensor " + e.name);
            continue; // Includes verbatim .scale companions without the drafter flag.
        }
        const bool down = e.name.find(".w2.weight") != std::string::npos;
        if (!expected.erase(e.name) || !e.drafter || !e.converted ||
            e.format != uint32_t(quant::NativeFormat::VJ_Q3_DOT8) || e.group != 64 ||
            e.rows != (down ? 5120u : 2304u) || e.cols != (down ? 2304u : 5120u) ||
            e.bytes != e.rows * (e.cols / 32 * 12 + e.cols / 64 * 4) + 16)
            return fail("invalid Q3 bank: " + e.name);
        merged.push_back(e);
        merged.back().offset += index.data_bytes;
    }
    if (!expected.empty()) return fail("missing " + *expected.begin());
    const auto offset = index.data_bytes;
    if (cursor != size || !index.reset_entries(std::move(merged), offset + size)) return fail("invalid merged index");
    for (size_t i = 0; i < files.size(); ++i) {
        paths.push_back(files[i]);
        starts.push_back(offset + (i ? ends[i - 1] : 0));
    }
    return true;
}
} // namespace vegajet::vmengine
