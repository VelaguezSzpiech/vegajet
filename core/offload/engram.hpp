// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/offload/engram_streamer.hpp"
#include "core/offload/host.hpp"
#include "core/async_table_prefetch.hpp"
#include <memory>
#include <string>
namespace vegajet::offload {
// Single decode-thread owner. One outstanding batch. The backend borrows its buffers.
//
// shared=true replaces the staged read path with a read-only MAP_SHARED mapping of the whole table
// (EngramStreamer): the first touch faults the pages in and every worker in the process shares that one
// mapping, so N placement workers do not each hold their own copy of the table's RAM. submit() then becomes
// a prefetch hint and poll() completes immediately, because the bytes are addressed rather than copied.
class Engram {
    HostArena staging_;
    int fd_=-1, buffered_fd_=-1;
    std::vector<uint64_t> ids_;
    uint64_t rows_; size_t row_bytes_, capacity_, pending_=0;
    bool direct_=false, success_=true;
    std::unique_ptr<prefetch::IoBackend> io_;
    // One shared read-only mapping of the table; null unless constructed with shared=true and the table mapped.
    std::unique_ptr<EngramStreamer> map_;

public:
    Engram(const std::string& path, size_t row_bytes, uint64_t rows, size_t capacity, bool uring,
           bool shared = false);
    ~Engram();
    bool submit(const std::vector<uint64_t>& ids);
    bool poll(); // true when batch complete; data(i) is then valid until next submit
    bool success() const { return success_; }
    const void* data(size_t i) const;
    bool pinned() const { return staging_.pinned(); }
    bool direct() const { return direct_; }
    bool registered() const;
    const char* backend() const { return io_->name(); }
    // True when reads are served from a shared read-only mapping instead of staged into a private buffer.
    bool shared() const { return map_ != nullptr; }
    // Handles sharing this process's mapping of the table (1 when not shared, 0 when nothing is mapped).
    uint64_t mapping_refs() const { return map_ ? map_->mapping_refs() : 0; }
};
}
