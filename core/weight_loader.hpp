// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/offload/host.hpp"
#include "core/row_source.hpp"
#include <deque>
#include <stdexcept>
#include <unordered_map>

namespace vegajet::load {
// Reuses the existing huge-page-aligned HostArena. Pinning is best effort for
// CPU loading, NOT a promise of GPU registration; report pinned() explicitly.
class RegisteredArena {
public:
    RegisteredArena(size_t slot_bytes, uint32_t slots, bool pin = true);
    void* slot(uint32_t index) const;
    size_t stride() const { return stride_; }
    size_t allocated_bytes() const { return memory_.size(); }
    bool pinned() const { return memory_.pinned(); }
    const std::vector<iovec>& regions() const { return regions_; }
private:
    size_t stride_;
    uint32_t slots_;
    offload::HostArena memory_;
    std::vector<iovec> regions_;
};
struct LoaderOptions {
    uint32_t slots = 8, iodepth = 8, queue_capacity = 32;
    bool pin = true;
    prefetch::IoUringOptions io;
};
struct LoadStats {
    uint64_t bytes = 0, reads = 0, hits = 0, misses = 0, prefetch_hits = 0;
    uint64_t evictions = 0, errors = 0, queued = 0, dropped = 0;
    uint32_t peak_in_flight = 0, peak_queue = 0;
};
struct RowView { const uint8_t* data; size_t bytes; };
class LoaderBusy : public std::runtime_error {
public:
    LoaderBusy() : std::runtime_error("loader: all eligible host slots are leased") {}
};
struct RowLease {
    uint32_t index = 0;
    uint64_t generation = 0, issuer = 0;
    RowView view{nullptr, 0};
};
// Externally serialized CPU loader; all payload and queue sizes are fixed at
// construction. Ordinary views expire at the NEXT mutating call. Exclusive row
// leases survive mutations until explicit release. Drain downstream consumers
// before destruction; the thread-safe UploadQueue owns and enforces that order.
class WeightLoader {
public:
    WeightLoader(std::unique_ptr<RowSource> source, LoaderOptions options = {});
    ~WeightLoader();
    WeightLoader(const WeightLoader&) = delete;
    WeightLoader& operator=(const WeightLoader&) = delete;
    size_t prefetch(const uint64_t* rows, size_t count);
    void poll();
    void wait_idle();
    RowView fetch(uint64_t row); // throws on invalid row or incomplete read
    RowLease lease(uint64_t row); // LoaderBusy instead of waiting for a held lease
    bool release(RowLease lease); // false for stale/foreign/already released leases
    const LoadStats& stats() const { return stats_; }
    const RowSource& source() const { return *source_; }
    size_t allocated_bytes() const { return arena_.allocated_bytes(); }
    bool pinned() const { return arena_.pinned(); }
    bool registered() const { return io_ && io_->buffers_registered(); }
    bool ring_ok(std::string* why = nullptr) const { return io_ && io_->ok(why); }
    uint64_t registered_bytes() const;
    const char* backend_name() const;
    prefetch::IoUringStats io_stats() const;
private:
    enum class State { Empty, Reading, Ready, Failed };
    struct Slot {
        State state = State::Empty;
        uint64_t row = 0, age = 0;
        bool prefetched = false, leased = false;
        uint64_t generation = 0;
        RowRead read;
        std::string error;
    };
    std::unique_ptr<RowSource> source_;
    LoaderOptions options_;
    RegisteredArena arena_;
    std::vector<Slot> slots_;
    std::unique_ptr<prefetch::IoUringBackend> io_; // destroyed BEFORE arena/source
    std::unordered_map<uint64_t, uint32_t> resident_;
    std::deque<uint64_t> queue_;
    std::vector<prefetch::Completion> completions_;
    uint32_t in_flight_ = 0;
    uint64_t clock_ = 0, generation_ = 0;
    const uint64_t issuer_;
    LoadStats stats_;
    int available() const;
    void issue(uint64_t row, uint32_t slot, bool prefetched, std::vector<prefetch::ReadOp>* batch = nullptr);
    void complete(uint32_t slot, int64_t result);
    void reap(int wait_ms);
    void pump();
};
} // namespace vegajet::load
