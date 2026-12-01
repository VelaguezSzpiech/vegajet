// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/async_table_prefetch.hpp"
#include <cstddef>
#include <memory>
#include <string>

namespace vegajet::load {
enum class SourceMode { Mmap, Direct };
struct RowRead {
    prefetch::ReadOp op;
    uint8_t* data = nullptr;
    uint64_t row = 0;
    bool direct = false;
};
// Immutable fixed-row file view. No model-sized heap allocation. Direct reads use
// page-rounded slot storage, including unaligned model tensor offsets and tails.
// Calls are externally serialized; keep the source alive until all reads finish.
class RowSource {
public:
    RowSource(const std::string& path, uint64_t row_bytes, uint64_t rows,
              SourceMode mode = SourceMode::Direct, uint64_t file_offset = 0);
    ~RowSource();
    RowSource(const RowSource&) = delete;
    RowSource& operator=(const RowSource&) = delete;
    uint64_t row_bytes() const { return bytes_; }
    uint64_t rows() const { return rows_; }
    size_t slot_bytes() const;
    bool direct() const { return direct_; }
    bool mapped() const { return map_ != nullptr; }
    const std::string& fallback_reason() const { return reason_; }
    uint64_t fallbacks() const { return fallbacks_; }
    // slot must be page-aligned with at least slot_bytes() bytes. Mmap is
    // synchronous; other sources submit op through the EXISTING IoBackend.
    RowRead prepare(uint64_t row, void* slot, uint64_t tag) const;
    int64_t mapped_read(const RowRead&) const;
    bool finish(const RowRead&, int64_t result, std::string* error = nullptr);
private:
    int fd_ = -1, direct_fd_ = -1;
    const uint8_t* map_ = nullptr;
    size_t map_bytes_ = 0;
    uint64_t bytes_, rows_, offset_;
    bool direct_ = false, aligned_ = false;
    std::string reason_;
    uint64_t fallbacks_ = 0;
};
} // namespace vegajet::load
