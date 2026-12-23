// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/ds41_verify_rows.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include <cstring>

namespace vegajet::ds41slots {
// Registration walks packed standalones; admission independently walks the full
// target plan, so a missing standalone cannot hide behind another writer.
enum class Writer { None, Window, Chain, Pool, IndexPool, FusedPool, Invalid };

template<class Launch>
Writer circular_writer(const Launch& l, bool slot_spec, vmengine::ds41rows::CircularWrite* pool = nullptr) {
    using namespace vmds41;
    if (l.attrs.count("draft_only")) return Writer::None;
    if (l.tag == kTagRingWrite || l.tag == kTagRingFuse || l.tag == kTagCsaRopeRingFused)
        return Writer::Window;
    if (slot_spec && l.tag == kTagAttnChain) return Writer::Chain;
    const bool index = slot_spec && l.tag == kTagCsaIndexTail;
    const bool fused = slot_spec && l.tag == "kv_comp_fused";
    if (!index && !fused && l.tag != kTagCsaPool) return Writer::None;
    if (index) {
        const auto has = l.attrs.find("has_pool");
        if (has == l.attrs.end() || has->second <= 0.5) return Writer::None;
    }
    const auto ratio = l.attrs.find("ratio");
    if (ratio == l.attrs.end() || !(ratio->second >= 1 && ratio->second <= UINT32_MAX) ||
        uint32_t(ratio->second) != ratio->second) return Writer::Invalid;
    if (fused) return ratio->second == 2 ? Writer::FusedPool : Writer::None;
    if (ratio->second == 1) return Writer::None;
    const auto dim = l.attrs.find(index ? "pool_dim" : "dim");
    if (!index && dim == l.attrs.end()) return Writer::Invalid;
    const auto width = dim == l.attrs.end() ? 512.0 : dim->second;
    if (!(width >= 1 && width <= UINT32_MAX / 8u) || uint32_t(width) != width) return Writer::Invalid;
    if (pool) *pool = {0, 0, uint32_t(ratio->second), 8u * uint32_t(width)};
    return index ? Writer::IndexPool : Writer::Pool;
}

inline bool chain_window(const std::vector<uint8_t>& args, vmengine::ds41rows::CircularWrite& w) {
    vjds41spec::AttnChainArgs a{};
    if (args.size() != sizeof a) return false;
    std::memcpy(&a, args.data(), sizeof a);
    const auto& r = a.ring;
    if (!r.ring_dst || (r.ring_dst & 3u) || r.m != 1 || r.ring_slots != 128 ||
        r.D != 512 || r.fmt != vmds41::kFmtFp8E4m3) return false;
    w = {r.ring_dst, 0, r.ring_slots, r.D + r.D / 32};
    return true;
}

template<class Launches, class Ranks>
bool undo_complete(const Launches& launches, const Ranks& ranks) {
    for (size_t li = 0; li < launches.size(); ++li) {
        const auto writer = circular_writer(launches[li], true);
        if (writer == Writer::Invalid) return false;
        if (writer == Writer::None) continue;
        for (const auto& rank : ranks)
            if (!rank.ds41_undo.count(li)) return false;
    }
    return true;
}
} // namespace vegajet::ds41slots
