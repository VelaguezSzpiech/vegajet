// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/vm_engine.hpp"
#include <algorithm>
#include <tuple>

namespace vegajet::vmengine {
// Single-replica raw judge only. Preserve every used byte outside immutable
// weight allocations, including descriptor tables, scratch, KV and barriers.
// RankState carries the matching host epochs, senses and cached kernargs.
class WarmCheckpoint {
    struct Region { uint32_t rank; uint64_t va; std::vector<uint8_t> data; };
    std::vector<Region> regions_;
    std::vector<RankState> state_;
    using BufferId = std::tuple<uint64_t, uint64_t, uint64_t, uint32_t, uint32_t>;
    static BufferId identity(const kfd::KfdBuffer& b) {
        return {b.va, b.size, b.handle, b.owner_gpu_id, b.lifetime_nonce()};
    }
    struct Layout {
        uint64_t hot, limit, offset;
        BufferId slab;
        std::vector<BufferId> chunks;
    };
    std::vector<Layout> layouts_;
    const Backend* backend_ = nullptr;
    const Replica* replica_ = nullptr;
    std::vector<uint32_t> ranks_;
    static constexpr uint64_t limit = 8ull << 30;
public:
    bool capture(Backend& be, Replica& r, std::string* why) {
        if (!ranks_.empty() || r.sched_active || r.inflight_jobs.load() || r.ranks.empty() || r.ranks.size() != r.st.size() ||
            !r.history.empty() || r.ranks.size() != be.ranks()) return false;
        WarmCheckpoint pending;
        if (!pending.snapshot(be, r, why)) return false;
        *this = std::move(pending);
        return true;
    }
private:
    bool snapshot(Backend& be, Replica& r, std::string* why) {
        uint64_t remaining = limit;
        const char* mtp_env = std::getenv("VEGAJET_MTP_K");
        const bool mtp_disabled = (mtp_env && std::strcmp(mtp_env, "0") == 0);
        for (size_t t = 0; t < r.st.size(); ++t) {
            const uint32_t rank = r.ranks[t];
            if (rank != t || (r.st[t].mtp.st && !mtp_disabled) || !be.wait(rank, why)) return false;
            const auto& a = be.arena(rank);
            if (!a.quarantine.empty() || a.offset > a.capacity() || a.hot_offset > a.hot_limit ||
                a.hot_limit > a.offset) return false;
            layouts_.push_back({a.hot_offset, a.hot_limit, a.offset, identity(a.slab), {}});
            for (const auto& chunk : a.chunks) layouts_.back().chunks.push_back(identity(chunk));
            const auto base = a.slab.va;
            if (base > UINT64_MAX - a.offset) return false;
            std::vector<std::pair<uint64_t, uint64_t>> skip;
            if (a.hot_offset < a.hot_limit) skip.emplace_back(a.hot_offset, a.hot_limit);
            for (const auto& w : r.st[t].weights) {
                if (!w.bytes) continue;
                if (w.va < base || w.va - base > a.offset || w.bytes > a.offset - (w.va - base)) return false;
                skip.emplace_back(w.va - base, w.va - base + w.bytes);
            }
            std::sort(skip.begin(), skip.end());
            skip.emplace_back(a.offset, a.offset);
            uint64_t cursor = 0;
            for (auto [begin, end] : skip) {
                if (begin < cursor || begin - cursor > remaining) return false;
                remaining -= begin - cursor;
                while (cursor < begin) {
                    const auto n = std::min<uint64_t>(begin - cursor, 4u << 20);
                    regions_.push_back({rank, base + cursor, std::vector<uint8_t>(n)});
                    if (!be.download(rank, regions_.back().data.data(), base + cursor, n, why)) return false;
                    cursor += n;
                }
                cursor = end;
            }
        }
        state_ = r.st;
        ranks_ = r.ranks;
        backend_ = &be;
        replica_ = &r;
        return true;
    }

public:
    bool restore(Backend& be, Replica& r, std::string* why) const {
        if (&be != backend_ || &r != replica_ || ranks_.empty() || r.ranks != ranks_ || r.sched_active ||
            r.inflight_jobs.load() || be.ranks() != ranks_.size() || r.st.size() != state_.size()) return false;
        const char* mtp_env = std::getenv("VEGAJET_MTP_K");
        const bool mtp_disabled = (mtp_env && std::strcmp(mtp_env, "0") == 0);
        for (auto rank : ranks_) {
            if (!be.wait(rank, why)) return false;
            const auto& a = be.arena(rank);
            const auto& layout = layouts_[rank];
            if (!a.quarantine.empty() || a.hot_offset != layout.hot || a.hot_limit != layout.limit ||
                a.offset != layout.offset || identity(a.slab) != layout.slab ||
                a.chunks.size() != layout.chunks.size() || (r.st[rank].mtp.st && !mtp_disabled)) return false;
            for (size_t i = 0; i < a.chunks.size(); ++i)
                if (identity(a.chunks[i]) != layout.chunks[i]) return false;
            const auto& weights = r.st[rank].weights;
            const auto& saved = state_[rank].weights;
            if (weights.size() != saved.size()) return false;
            for (size_t i = 0; i < weights.size(); ++i)
                if (weights[i].va != saved[i].va || weights[i].bytes != saved[i].bytes) return false;
        }
        if (!be.reset_peer_state()) return false;
        for (const auto& reg : regions_)
            if (!be.upload(reg.rank, reg.va, reg.data.data(), reg.data.size(), why)) return false;
        r.st = state_;
        r.history.clear();
        for (auto& h : r.slot_history) h.clear();
        r.emb_raw.clear();
        r.emb_row.clear();
        r.emb_zeros.clear();
        r.emb_hc.clear();
        r.zero_scratch.clear();
        r.xray = {};
        return true;
    }
};
} // namespace vegajet::vmengine
