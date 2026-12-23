// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/vm_engine.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace vegajet::vmengine::hostzero {

// A fresh object per cold validation. KFD holds a reference so eviction and
// allocator address reuse cannot turn a new packet vector into a cache hit.
struct Replay {
    size_t count = 0;
    bool uc = false;
    std::vector<size_t> bar0;
    // Indexed by physical rank, not replica-local ordinal. Empty = generic diff.
    std::vector<std::vector<kfd::RawWordSet>> mutable_words;
    Replay(const std::vector<BatchDispatch>& ds, bool all_uc) : count(ds.size()), uc(all_uc) {
        for (size_t i = 0; i < count; ++i)
            if (ds[i].bar0_collective) bar0.push_back(i);
    }
    // Same two streams and wrap rule as check_bar0_batch_safety. All
    // non-epoch fields were validated when installing this replay.
    bool epochs(const std::vector<BatchDispatch>& ds, uint32_t& last0, uint32_t& last1,
                std::string* why) const {
        if (ds.size() != count) return false;
        uint32_t last[2]{last0, last1};
        for (size_t i : bar0) {
            const auto& d = ds[i];
            auto& prev = last[d.bar0_epoch_stream == 1];
            if (!preflight_guards::bar0_epoch_advances(prev, d.bar0_epoch)) {
                if (why) *why = "verify replay stale BAR0 epoch at " + std::to_string(i);
                return false;
            }
            prev = d.bar0_epoch;
        }
        last0 = last[0];
        last1 = last[1];
        return true;
    }
    // ds41_apply_patch writes only kernargs and mirrored epochs. Check
    // collective agreement before ringing ANY doorbell, even across slices.
    bool agree(const std::vector<std::vector<BatchDispatch>>& ranks, std::string* why) const {
        if (ranks.empty()) return false;
        for (const auto& ds : ranks) {
            if (ds.size() != count) {
                if (why) *why = "verify replay packet count changed";
                return false;
            }
            uint32_t last0 = 0, last1 = 0;
            if (!epochs(ds, last0, last1, why)) return false;
            if (&ds == &ranks.front()) continue;
            for (size_t i : bar0) {
                if (ds[i].bar0_epoch != ranks.front()[i].bar0_epoch) {
                    if (why) *why = "verify replay BAR0 epoch mismatch at " + std::to_string(i);
                    return false;
                }
            }
        }
        return true;
    }
};

// Only the dedicated, read-only raw decode source is persistent. Never
// assume a decoded $en value (or any other batch scratch) survives a step.
struct RawImage {
    std::vector<Backend::SharedUpload> dst;
    std::vector<uint8_t> data;
    bool matches(const std::vector<Backend::SharedUpload>& targets, const uint8_t* src, size_t n) const {
        if (!n || data.size() < n || dst.size() != targets.size()) return false;
        for (size_t i = 0; i < dst.size(); ++i)
            if (dst[i].rank != targets[i].rank || dst[i].va != targets[i].va) return false;
        return std::memcmp(data.data(), src, n) == 0;
    }
};

// Reverse rollback leaves the earliest saved value for each overwritten
// slot. Thus at most one revolution matters, split only at the ring end.
// Prove physical independence first, otherwise use the original order.
template<class Emit>
bool undo_spans(const std::map<uint32_t, ds41rows::CircularWrite>& writes, uint32_t pos,
                uint32_t m, uint32_t keep, Emit emit) {
    if (keep >= m) return true;
    if (pos > UINT32_MAX - m) return false;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(2 * writes.size());
    for (const auto& entry : writes) {
        const auto& w = entry.second;
        if (!w.slots || !w.bytes || w.bytes % 4 || w.bytes > UINT32_MAX / m) return false;
        if (pos + m <= w.slots) continue;
        const auto live = uint64_t(w.slots) * w.bytes, saved = uint64_t(m) * w.bytes;
        if (!w.base || !w.undo || w.base > UINT64_MAX - live || w.undo > UINT64_MAX - saved) return false;
        ranges.emplace_back(w.base, w.base + live);
        ranges.emplace_back(w.undo, w.undo + saved);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i].first < ranges[i - 1].second) return false;
    for (const auto& entry : writes) {
        const auto& w = entry.second;
        const uint32_t first = std::max(keep, w.slots > pos ? w.slots - pos : 0u);
        if (first >= m) continue;
        const uint32_t n = std::min(m - first, w.slots);
        const uint32_t tail = std::min(n, w.slots - (pos + first) % w.slots);
        emit(w.live(pos + first), w.saved(first), tail * w.bytes);
        if (tail < n) emit(w.base, w.saved(first + tail), (n - tail) * w.bytes);
    }
    return true;
}

// One pinned download_many wave, including *all* sticky status words. Keep
// predictions private until transport and status checks have both succeeded.
template<size_t Capacity, class Download>
bool read_head(const std::vector<uint32_t>& ranks, const std::vector<RankState>& states,
               size_t m, bool plain, bool sharded, bool ling, int32_t* tokens, float* maxima,
               Download download, std::string* why) {
    constexpr size_t limit = kfd::kMaxGpus;
    std::array<IoBlock, limit> io{};
    std::array<Backend::DownloadRequest, 2 * limit> req{};
    std::array<std::array<uint8_t, Capacity * ds41rows::stride(true)>, limit> rows;
    if (!m || m > Capacity || ranks.empty() || ranks.size() > limit || ranks.size() != states.size()) {
        if (why) *why = "invalid DS41 readback shape";
        return false;
    }
    const size_t heads = plain || !sharded ? 1 : ranks.size();
    const size_t stride = ds41rows::stride(plain);
    size_t n = 0;
    for (size_t t = 0; t < ranks.size(); ++t) {
        req[n++] = {ranks[t], &io[t], states[t].io, sizeof(IoBlock)};
        if (t < heads) req[n++] = {ranks[t], rows[t].data(), states[t].batch_toks_va, m * stride};
    }
    for (size_t i = 0; i < n; ++i) {
        if (const auto g = preflight_guards::check_kfd_va(req[i].va, req[i].bytes, "verify readback"); !g.ok) {
            if (why) *why = g.why;
            return false;
        }
    }
    if (!download(req.data(), n, why)) return false;
    for (size_t t = 0; t < ranks.size(); ++t) {
        if (!io[t].status) continue;
        if (why) *why = "DS41 rank " + std::to_string(ranks[t]) + " kernel status " +
                        std::to_string(io[t].status) + (io[t].status & 2 ? " (AllReduce timeout)" : "");
        return false;
    }
    for (size_t i = 0; i < m; ++i) {
        int32_t best = 0;
        float score = 0;
        for (size_t t = 0; t < heads; ++t) {
            const auto* p = rows[t].data() + i * stride;
            int32_t id;
            float v;
            std::memcpy(&id, p, 4);
            std::memcpy(&v, p + ds41rows::score_offset(plain), 4);
            if (!t || v > score || (v == score && id < best)) { score = v; best = id; }
        }
        if (!plain && maxima) maxima[i] = score;
        tokens[i] = (plain || ling) && (!std::isfinite(score) || score <= -3.402823466e+38f) ? -1 : best;
    }
    return true;
}
} // namespace vegajet::vmengine::hostzero
