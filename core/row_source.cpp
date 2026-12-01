// SPDX-License-Identifier: AGPL-3.0-only
#include "core/row_source.hpp"
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace vegajet::load {
namespace {
constexpr uint64_t alignment = 4096; // conservative filesystem/direct-I/O boundary
uint64_t rounded(uint64_t n) { return (n + alignment - 1) & ~(alignment - 1); }
}
RowSource::RowSource(const std::string& path, uint64_t bytes, uint64_t rows,
                     SourceMode mode, uint64_t offset)
    : bytes_(bytes), rows_(rows), offset_(offset) {
    // Bound a single SQE and leave room for both alignment and signed CQE bytes.
    if (!bytes || bytes > (1ull << 30) || !rows || offset > uint64_t(INT64_MAX) ||
        rows > (uint64_t(INT64_MAX) - offset) / bytes)
        throw std::invalid_argument("row source: invalid/overflowing geometry");
    fd_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) throw std::runtime_error("row source: open failed: " + std::string(strerror(errno)));
    struct stat s{};
    if (fstat(fd_, &s) || !S_ISREG(s.st_mode) || s.st_size < 0 || uint64_t(s.st_size) < offset + rows * bytes) {
        close(fd_); fd_ = -1;
        throw std::invalid_argument("row source: table exceeds regular file");
    }
    aligned_ = offset % alignment == 0 && bytes % alignment == 0;
    if (mode == SourceMode::Mmap) {
        // Map only the table's covering window, not any unrelated model tensors.
        const uint64_t begin = offset & ~(alignment - 1);
        const uint64_t length = offset + rows * bytes - begin;
        if (length > std::numeric_limits<size_t>::max()) {
            close(fd_); fd_ = -1;
            throw std::invalid_argument("row source: mapping exceeds address space");
        }
        map_bytes_ = size_t(length);
        void* p = mmap(nullptr, map_bytes_, PROT_READ, MAP_PRIVATE, fd_, off_t(begin));
        if (p == MAP_FAILED) {
            close(fd_); fd_ = -1;
            throw std::runtime_error("row source: mmap failed");
        }
        map_ = static_cast<const uint8_t*>(p);
    } else {
#ifdef O_DIRECT
        direct_fd_ = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        direct_ = direct_fd_ >= 0;
        if (!direct_) reason_ = "O_DIRECT open refused: " + std::string(strerror(errno));
        if (direct_) {
            struct stat direct_stat{};
            if (fstat(direct_fd_, &direct_stat) || direct_stat.st_dev != s.st_dev || direct_stat.st_ino != s.st_ino) {
                close(direct_fd_); direct_fd_ = -1; direct_ = false;
                reason_ = "O_DIRECT reopen did not identify the same source file";
            }
        }
#else
        reason_ = "O_DIRECT unavailable";
#endif
        if (!direct_) ++fallbacks_;
    }
}
RowSource::~RowSource() {
    if (map_) munmap(const_cast<uint8_t*>(map_), map_bytes_);
    if (direct_fd_ >= 0) close(direct_fd_);
    if (fd_ >= 0) close(fd_);
}
size_t RowSource::slot_bytes() const {
    return size_t(aligned_ ? bytes_ : rounded(bytes_ + alignment - 1));
}
RowRead RowSource::prepare(uint64_t row, void* slot, uint64_t tag) const {
    if (row >= rows_ || !slot || reinterpret_cast<uintptr_t>(slot) % alignment)
        throw std::invalid_argument("row source: row/slot alignment");
    RowRead r;
    r.row = row; r.direct = direct_ && !mapped();
    const uint64_t off = offset_ + row * bytes_;
    const uint64_t delta = r.direct ? off % alignment : 0;
    r.data = static_cast<uint8_t*>(slot) + delta;
    r.op.fd = r.direct ? direct_fd_ : fd_;
    r.op.offset = off - delta;
    r.op.user_data = tag;
    r.op.iov.push_back({slot, size_t(r.direct ? rounded(delta + bytes_) : bytes_)});
    return r;
}
int64_t RowSource::mapped_read(const RowRead& r) const {
    if (!map_) throw std::logic_error("row source: not mapped");
    memcpy(r.data, map_ + offset_ % alignment + r.row * bytes_, size_t(bytes_));
    return int64_t(bytes_);
}
bool RowSource::finish(const RowRead& r, int64_t result, std::string* error) {
    const auto expected = mapped() ? bytes_ : r.op.iov.front().iov_len;
    if (result == int64_t(expected)) return true;
    if (r.direct) {
        ++fallbacks_;
        // A final unaligned file tail can legitimately be short with O_DIRECT.
        // Retry exactly the logical row through the buffered fd. Never publish
        // partially filled data and never quietly pretend the direct path ran.
        reason_ = "direct short/error read repaired with buffered preadv";
        if (result < 0) direct_ = false;
        prefetch::ReadOp op;
        op.fd = fd_; op.offset = offset_ + r.row * bytes_;
        op.iov.push_back({r.data, size_t(bytes_)});
        result = prefetch::preadv_full(op);
        if (result == int64_t(bytes_)) return true;
    }
    if (error) *error = "row source: incomplete read (bytes or negative errno=" + std::to_string(result) + ")";
    return false;
}
} // namespace vegajet::load
