// SPDX-License-Identifier: AGPL-3.0-only
// The start of the Engram table (all rows of layer 1) a second time, on another drive: byte for byte the start of the source file, so a row has the same place in both.
// A help only: whatever is wrong with it, the caller goes on with the source alone and says why.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
namespace vegajet::hy41 {
class TableCopy {
public:
    ~TableCopy() { if (fd_ >= 0) ::close(fd_); }
    TableCopy() = default;
    TableCopy(const TableCopy&) = delete;
    TableCopy& operator=(const TableCopy&) = delete;
    // source: opened for direct reads. need: the copy must reach this byte of the source. Empty: the copy is in use; otherwise the reason why not.
    // The whole file was hashed when it was made (sha256 beside it); here first, last and 254 pages between must equal the source, so that the copy of another model is not taken.
    std::string open(const std::string& path, int source, uint64_t need) {
        struct stat c{}, s{};
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (fd < 0) return "not there";
        std::string why;
        if (fstat(fd, &c) || fstat(source, &s) || !S_ISREG(c.st_mode)) why = "no regular file";
        else if (c.st_dev == s.st_dev) why = "on the drive of the table";
        else if (c.st_size % 4096 || c.st_size > s.st_size || uint64_t(c.st_size) < need) why = "wrong size";
        void* m = nullptr;
        if (why.empty() && posix_memalign(&m, 4096, 8192)) why = "no memory";
        for (uint64_t i = 0, pages = uint64_t(c.st_size) / 4096u; why.empty() && i < 256u; ++i) {
            const uint64_t at = (pages - 1u) * i / 255u * 4096u;
            auto* p = static_cast<uint8_t*>(m);
            if (::pread(fd, p, 4096, off_t(at)) != 4096 || ::pread(source, p + 4096, 4096, off_t(at)) != 4096) why = "unreadable";
            else if (std::memcmp(p, p + 4096, 4096)) why = "differs from the table";
        }
        std::free(m);
        if (!why.empty()) { ::close(fd); return why; }
        if (fd_ >= 0) ::close(fd_);
        fd_ = fd, bytes_ = uint64_t(c.st_size);
        return {};
    }
    bool on() const { return fd_ >= 0; }
    // Which file read number n takes: the copy for the bits set in `share`, if it holds all pages of the read.
    static constexpr uint32_t kShare = 0xEEEEu;                  // 12 of 16: measured best (work/table-copy-cpu.log); 14 and 16 are no faster
    int pick(int source, uint32_t n, uint64_t at, uint32_t bytes, uint32_t share = kShare) const { return on() && (share >> n % 16u & 1u) && at + bytes <= bytes_ ? fd_ : source; }
private:
    int fd_ = -1;
    uint64_t bytes_ = 0;
};
}  // namespace vegajet::hy41
