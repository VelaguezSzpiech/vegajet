// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/ds41_slot_scheduler.hpp"
#include <atomic>
#include <condition_variable>
#include <mutex>

namespace vegajet::ds41slots {

template<class Ranks>
uint32_t common_width(const Ranks& ranks, uint32_t slots) {
    if (ranks.empty() || !slots || slots > kMaxSlots) return 0;
    uint32_t width = kMaxVerifyRows;
    for (const auto& s : ranks) {
        if (!s.batch_eligible || !s.hy4_hybrid || !s.ds41_verify || s.max_batch_slots != slots) return 0;
        width = std::min({width, s.batch_M, s.hybrid_verify_rows});
    }
    return width >= slots ? width : 0;
}

// Only persistent, recorded CSA allocations participate. Byte padding is not usable storage.
template<class Rank>
bool kv_address(const Rank& s, uint32_t sid, uint64_t base, uint64_t local, uint64_t bytes, uint64_t& va) {
    const auto it = s.slot_stride_bytes.find(base);
    if (sid >= s.max_batch_slots || !base || !bytes || it == s.slot_stride_bytes.end()) return false;
    for (const auto& r : s.prefix_kv_regions) {
        if (r.va != base) continue;
        if (r.bytes > it->second || bytes > r.bytes || local > r.bytes - bytes ||
            (sid && it->second > (UINT64_MAX - base) / sid)) return false;
        const uint64_t start = base + sid * it->second;
        if (r.bytes - 1 > UINT64_MAX - start) return false;
        va = start + local;
        return true;
    }
    return false;
}

// Undo scratch is shared across slots but indexed by the unique packed row.
// Live window/pool destinations, in contrast, must always be slot-relative.
template<class Rank, class Write>
bool circular_address(const Rank& rank, const Write& w, const DecodeBatchPlan& b, uint32_t m, uint64_t& va) {
    return w.slots && w.undo && m < b.M && m < kMaxVerifyRows &&
           kv_address(rank, b.slot_ids[m], w.base, uint64_t(b.slot_pos[m] % w.slots) * w.bytes, w.bytes, va);
}

using KeptRows = std::array<uint32_t, kMaxSlots>;

// Restore in reverse write order: a short pool can wrap several times in one span.
// Position-addressed compressed/index rows are masked until overwritten on replay.
template<class Rank, class Copy>
bool restore_rejected(const Rank& rank, const DecodeBatchPlan& b, const KeptRows& kept, Copy copy) {
    if (b.M > kMaxVerifyRows) return false;
    for (uint32_t m = b.M; m-- > 0;) {
        const uint32_t sid = b.slot_ids[m];
        if (sid >= kMaxSlots || b.spans[sid].base_m > m || kept[sid] > b.spans[sid].count) return false;
        if (b.parent_row[m] == DecodeBatchPlan::root || m-b.spans[sid].base_m < kept[sid]) continue;
        for (auto it = rank.ds41_undo.rbegin(); it != rank.ds41_undo.rend(); ++it) {
            const auto& w = it->second;
            uint64_t dst = 0;
            if (!circular_address(rank, w, b, m, dst)) return false;
            copy(dst, w.saved(m), w.bytes);
        }
    }
    return true;
}

struct JobMailbox {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    std::atomic<bool> cancelled{false};
    std::deque<int32_t> tokens;

    static constexpr size_t kMaxBufferedTokens = 4096;

    bool push(int32_t id) {
        std::lock_guard<std::mutex> lock(mu);
        if (cancelled || tokens.size() >= kMaxBufferedTokens) return false;
        tokens.push_back(id);
        cv.notify_one();
        return true;
    }
    // Last worker access: a stack owner cannot destroy cv before notification.
    void finish() {
        std::lock_guard<std::mutex> lock(mu);
        done = true;
        cv.notify_one();
    }
};

class TokenizerGate {
    std::mutex mu;
public:
    template<class Fn, class Request>
    auto run(const Fn& fn, const Request& req) {
        std::lock_guard<std::mutex> lock(mu);
        return fn(req);
    }
};
} // namespace vegajet::ds41slots
