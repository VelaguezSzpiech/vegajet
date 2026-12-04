// SPDX-License-Identifier: AGPL-3.0-only
// Read-only host-side streamer for tables that do not fit VRAM (Engram / PLE embedding tables).
//
// Why a mapping instead of reads: a table above ~96 GiB is walked a row at a time and almost every
// byte is wanted once per token, so the cost is page faults and TLB pressure, not copies.
// core/offload/engram.cpp stages batches through pread into a pinned arena with caller-owned slots;
// this streamer serves the same access shape with ONE read-only mapping per table per process, so a
// second handle (a second worker, the PLE pre-gatherer, a doctor probe) faults the same physical
// pages instead of opening a second descriptor and building a second copy. Handles are cheap; the
// mapping is process-wide and refcounted, and it is dropped when the last handle closes.
//
// Throughput assumption (analytic - this worktree is CPU-only and no measurement was taken here):
// a warm page cache sustains roughly 5-8 GiB/s of single-threaded 4 KiB page faults on this class of
// host (~0.5-0.8 us per fault), while a cold queue-1 NVMe stream is bounded near 2 GiB/s. The chunk
// budget keeps one prefetch call under ~2 ms at 2 GiB/s so a decode step is never blocked longer than
// that, and the window budget bounds how much of the table stays resident in the address space.
// Those are order-of-magnitude ceilings, not measurements.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::offload {

// Process-wide mapping record; one instance per (file, page-aligned window), defined in the .cpp.
struct StreamerMapping;

struct StreamerStats {
    uint64_t prefetch_calls = 0;
    uint64_t bytes_prefetched = 0;
    uint64_t chunks_touched = 0;   // chunk-sized windows faulted in
    uint64_t chunks_evicted = 0;   // chunk hints dropped with MADV_DONTNEED
    uint64_t hint_bytes = 0;       // bytes covered by MADV_WILLNEED
};

// Namespace scope so the constructor's default argument is a complete type (a nested struct is still
// incomplete at that point); EngramStreamer::Options aliases it.
struct StreamerOptions {
    uint64_t chunk_bytes = 4ull << 20;      // bounded work per prefetch step
    uint64_t window_bytes = 256ull << 20;   // resident working set kept hot (0 = never evict)
    bool readahead_hint = true;             // MADV_WILLNEED before touching a chunk
};

class EngramStreamer {
public:
    using Options = StreamerOptions;
    static constexpr uint64_t kPageBytes = 4096;

    // table_bytes must be a positive multiple of row_bytes; table_offset is the table's start inside
    // the file (0 for a standalone table file). Never throws: inspect ok() and error().
    EngramStreamer(std::string path, uint64_t table_bytes, uint64_t row_bytes,
                   Options opt = Options(), uint64_t table_offset = 0);
    ~EngramStreamer();
    EngramStreamer(const EngramStreamer&) = delete;
    EngramStreamer& operator=(const EngramStreamer&) = delete;

    bool ok() const { return base_ != nullptr; }
    const std::string& error() const { return error_; }
    const std::string& path() const { return path_; }
    uint64_t table_bytes() const { return table_bytes_; }
    uint64_t row_bytes() const { return row_bytes_; }
    uint64_t rows() const { return rows_; }

    const uint8_t* data() const { return base_; }
    // Zero-copy pointer into the mapping; the caller's first touch faults the pages in. nullptr when
    // the row is out of range or the table is not mapped.
    const uint8_t* row(uint64_t r) const;
    // Faults [offset, offset+length) in at most chunk_bytes steps and keeps the window bounded.
    // Returns the number of bytes actually covered (clamped to the table).
    uint64_t prefetch_bytes(uint64_t offset, uint64_t length);
    uint64_t prefetch_rows(uint64_t first_row, uint64_t count);

    const StreamerStats& stats() const { return stats_; }
    uint64_t mapping_refs() const;        // handles sharing this process's mapping
    static uint64_t mappings_live();      // process-wide live mappings
    static uint64_t mappings_created();   // monotonic mmap count (test hook: one per process per table)

private:
    struct ChunkHint {
        uint64_t offset = 0;
        uint64_t bytes = 0;
    };

    void note_chunk(uint64_t offset, uint64_t bytes);
    void evict_oldest();

    std::string path_, error_;
    uint64_t table_bytes_ = 0, row_bytes_ = 0, rows_ = 0, table_offset_ = 0;
    const uint8_t* base_ = nullptr;
    StreamerMapping* map_ = nullptr;
    Options opt_;
    StreamerStats stats_;
    std::vector<ChunkHint> lru_;   // oldest first, bounded by window_bytes and kMaxChunkHints
    uint64_t resident_bytes_ = 0;
    uint64_t checksum_ = 0;        // keeps the page touches from being elided
};

} // namespace vegajet::offload
