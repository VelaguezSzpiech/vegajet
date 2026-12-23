// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstddef>
#include <cstdint>

namespace vegajet::ram {
// One immutable contiguous blob (caller defines offsets, packing and padding).
// For TP register each shard separately; for whole experts use any_rank on fetch.
constexpr uint32_t any_rank = UINT32_MAX;
struct Key {
    uint32_t layer, expert, shard = 0;
    bool operator==(Key b) const {
        return layer == b.layer && expert == b.expert && shard == b.shard;
    }
};
struct Lease {
    const void* data = nullptr; // rank-local address; readable only after wait
    size_t bytes = 0;
    uint32_t rank = any_rank;
    uint64_t ticket = 0; // opaque; one release per successful fetch
};
enum class Result { ok, missing, busy, invalid, failed };
struct Stats {
    uint64_t requests = 0, hits = 0, copies = 0, bytes = 0, wait_ns = 0;
    uint64_t evictions = 0, guesses = 0, useful = 0;
};
// Calls externally serialized. Register all weights before fetching. Source
// storage borrowed until destruction: rank=any_rank means pinned host source,
// otherwise permanent card address. A fixed fetch rank must match a resident.
class Tier {
  public:
    virtual ~Tier() = default;
    virtual Result add(Key, const void*, size_t, uint32_t rank = any_rank) = 0;
    // Submit immediately after routing. On busy, drain/release or split batch.
    virtual Result fetch(Key, Lease& out, uint32_t rank = any_rank) = 0;
    virtual Result wait(const Lease&) = 0;
    // Release only after wait and completion of ALL downstream readers.
    virtual Result release(const Lease&) = 0;
    virtual void guess(Key, uint32_t rank = any_rank) = 0; // best effort
    virtual Stats stats() const = 0; // cumulative, including speculative traffic
};
} // namespace vegajet::ram
