// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/kfd_device.hpp"
#include <cstring>

namespace vegajet::kfd {

inline bool bake_kernarg_words(AqlPrebakedState& pb, const std::vector<AqlPrebakedDispatch>& launches) {
    for (uint32_t i = 0; i < launches.size(); ++i) {
        const auto& l = launches[i];
        const uint64_t bits = l.raw_words.bits;
        if (!(bits & 255) || !l.kernargs || (l.kernarg_bytes & 3)) return false;
        for (auto mask = bits >> 8; mask; mask &= mask - 1) {
            const uint32_t off = 4 * ((bits & 255) - 1 + __builtin_ctzll(mask));
            if (off + 4 > l.kernarg_bytes) return false;
            pb.words.push_back({i, off, pb.shadow_off[i] + off});
        }
    }
    return true;
}

inline void bake_raw_words(KfdAqlQueue& q, AqlPrebakedState& pb,
                           const std::vector<AqlPrebakedDispatch>& launches) {
    if (!bake_kernarg_words(pb, launches) || q.raw_next_id > UINT64_MAX - launches.size()) return;
    pb.transitions.resize(launches.size());
    q.raw_slot_ids.resize(q.ring_packets);
    pb.packet_id = q.raw_next_id;
    q.raw_next_id += launches.size();
}

inline void patch_kernarg_words(KfdAqlQueue& q, AqlPrebakedState& pb,
                                const std::vector<AqlPrebakedDispatch>& launches, bool first_window = true) {
    auto* slots = static_cast<uint8_t*>(q.kernarg_host) + pb.base_slot * 1024ull;
    uint8_t* probe = nullptr;
    for (const auto& w : pb.words) {
        const auto* src = static_cast<const uint8_t*>(launches[w.launch].kernargs) + w.offset;
        auto* sh = pb.shadow.data() + w.shadow;
        if (!std::memcmp(src, sh, 4)) continue;
        auto* dst = slots + w.launch * 1024ull + w.offset;
        std::memcpy(sh, src, 4);
        std::memcpy(dst, src, 4);
        if (!probe) probe = dst;
    }
    if (!pb.words_validated) {
        // Validate the predicted image before publishing anything. Never learn
        // offsets by observing a token pair: e.g. KV pointer carries are rare.
        for (size_t i = 0; i < launches.size(); ++i) {
            const auto& l = launches[i];
            if (!l.kernarg_bytes || !std::memcmp(pb.shadow.data() + pb.shadow_off[i], l.kernargs, l.kernarg_bytes))
                continue;
            pb.packet_id = 0; // permanently stock until the next bake
            pb.verify_words = false;
            for (size_t j = 0; j < launches.size(); ++j) {
                const auto& a = launches[j];
                if (!a.kernarg_bytes) continue;
                std::memcpy(pb.shadow.data() + pb.shadow_off[j], a.kernargs, a.kernarg_bytes);
                std::memcpy(slots + j * 1024ull, a.kernargs, a.kernarg_bytes);
            }
            probe = slots + i * 1024ull;
            break;
        }
        // A later slice of the initial step may still contain exactly the cold image.
        // It must not consume the full comparison on the next step's first replay.
        pb.words_validated = first_window && (pb.packet_id != 0 || pb.verify_words);
    }
    if (probe && q.kernarg_vram) {
        q.kernarg_dirty = true;
        q.kernarg_probe = probe;
    }
}

// Ring slots rotate independently of kernarg slots. Cache the exact transition
// from the *previous physical occupant*, not from last token's logical launch.
// Only immutable host templates are read (never WC ring memory).
inline uint32_t raw_transition(const KfdAqlQueue& q, uint64_t id, const AqlDispatchPacket& next) {
    for (const auto& e : q.verify_prebaked_chunks) {
        const auto& p = e.state;
        if (!p.valid || !p.packet_id || id - p.packet_id >= p.packets.size()) continue;
        const auto* old = reinterpret_cast<const uint8_t*>(&p.packets[id - p.packet_id]);
        const auto* src = reinterpret_cast<const uint8_t*>(&next);
        uint32_t mask = 0;
        for (unsigned j = 1; j < 16; ++j)
            if (std::memcmp(old + 4*j, src + 4*j, 4)) mask |= 1u << j;
        return mask;
    }
    return UINT32_MAX;
}

inline void raw_payload(KfdAqlQueue& q, AqlPrebakedState& pb, size_t i, uint32_t slot, AqlDispatchPacket* pkt) {
    auto& owner = q.raw_slot_ids[slot];
    auto& delta = pb.transitions[i];
    const auto& next = pb.packets[i];
    auto* dst = reinterpret_cast<uint8_t*>(pkt);
    const auto* src = reinterpret_cast<const uint8_t*>(&next);
    if (owner && owner != delta.from) delta = {owner, raw_transition(q, owner, next)};
    if (!owner || delta.mask == UINT32_MAX) {
        std::memcpy(dst + 2, src + 2, 62);
    } else {
        pkt->setup = next.setup; // CP may invalidate the first dword
        for (auto m = delta.mask; m; m &= m - 1) {
            const unsigned off = 4 * __builtin_ctz(m);
            std::memcpy(dst + off, src + off, 4);
        }
    }
    owner = pb.packet_id + i;
}
} // namespace vegajet::kfd
