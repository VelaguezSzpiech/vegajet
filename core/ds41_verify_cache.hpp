// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <utility>

namespace vegajet::ds41cache {

// Ten ordinary M/context combinations, plus room for partial windows at cuts
// and different output ranges. Legacy host-fast keeps its original FIFO budget.
template <class Entry, class Key, class GetKey>
Entry* find(std::list<Entry>& entries, const Key& key, GetKey get_key, bool lru) {
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (!(get_key(*it) == key)) continue;
        if (lru) entries.splice(entries.end(), entries, it);
        return &*it;
    }
    return nullptr;
}

template <class Entry>
Entry& insert(std::list<Entry>& entries, Entry entry, bool lru) {
    const size_t limit = lru ? 64 : 12;
    while (entries.size() >= limit) entries.pop_front();
    return entries.emplace_back(std::move(entry));
}

// Multi-width verify (task-1506): K varying M=6 -> 3 -> 2 must not make one width evict another's templates.
// Entries are bucketed by verify width; a full bucket evicts its OWN least-recently-used entry (list order is LRU:
// find() splices hits to the back), and the global bound only trims when every width is saturated. The legacy
// host-fast FIFO (lru == false) keeps its original 12-entry budget.
inline constexpr size_t kPerWidthEntries = 64;
inline constexpr size_t kAllWidthEntries = 6 * kPerWidthEntries;

template <class Entry, class GetBucket>
Entry& insert_bucketed(std::list<Entry>& entries, Entry entry, bool lru, GetBucket bucket_of) {
    if (!lru) return insert(entries, std::move(entry), lru);
    const auto bucket = bucket_of(entry);
    size_t same = 0;
    for (const auto& e : entries) same += bucket_of(e) == bucket;
    for (auto it = entries.begin(); same >= kPerWidthEntries && it != entries.end();) {
        if (bucket_of(*it) == bucket) {
            it = entries.erase(it);
            --same;
        } else {
            ++it;
        }
    }
    while (entries.size() >= kAllWidthEntries) entries.pop_front();
    return entries.emplace_back(std::move(entry));
}

template <class Entry, class GetBucket>
size_t bucket_size(const std::list<Entry>& entries, uint32_t bucket, GetBucket bucket_of) {
    size_t n = 0;
    for (const auto& e : entries) n += bucket_of(e) == bucket;
    return n;
}

inline uint16_t cut_mask(uint32_t pos, uint32_t m, uint32_t cut) {
    uint16_t bits = 0;
    for (uint32_t t = 0; t < m; ++t)
        if (uint64_t(pos) + t >= cut) bits |= 1u << t;
    return bits;
}

} // namespace vegajet::ds41cache
