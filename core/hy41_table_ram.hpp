// SPDX-License-Identifier: AGPL-3.0-only
// All rows of Engram layer 1 in RAM (8.9 GB), so that layer 1 does not wait for a drive. The rows of the later layers stay on the drive: they are not needed for milliseconds.
// A help only: whatever is wrong, the caller goes on with the drives and says why.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>
namespace vegajet::hy41 {
class TableRam {
public:
    static constexpr uint64_t kChunk = 8ull << 20, kKeepFree = 24ull << 30;      // kKeepFree: RAM that must be left for others; more than the 20 GiB at which memguard.sh ends a run
    ~TableRam() { if (map_) munmap(map_, size_); }
    TableRam() = default;
    TableRam(const TableRam&) = delete;
    TableRam& operator=(const TableRam&) = delete;
    static uint64_t available() {
        uint64_t kib = 0; char line[256];
        if (FILE* f = std::fopen("/proc/meminfo", "r")) { while (std::fgets(line, sizeof line, f)) if (std::sscanf(line, "MemAvailable: %lu kB", &kib) == 1) break; std::fclose(f); }
        return kib << 10;
    }
    // Bytes [at, at + bytes) of the files in fds, all of them opened for direct reads and equal in this range. Empty: ready; otherwise the reason why not.
    std::string open(const std::vector<int>& fds, uint64_t at, uint64_t bytes, uint64_t keep_free = kKeepFree, uint32_t threads = 4u) {
        if (map_ || fds.empty() || !bytes) return "wrong call";
        const uint64_t from = at & ~4095ull, all = (at - from + bytes + 4095ull) & ~4095ull;
        if (std::getenv("VJ_HY41_RAM_MAP")) {                    // CPU replay only: the file itself, mapped; its pages need no memory of their own
            void* m = mmap(nullptr, all, PROT_READ, MAP_SHARED, fds[0], off_t(from));
            if (m == MAP_FAILED) return "cannot map the table";
            map_ = m, size_ = all, from_ = from, at_ = at, end_ = at + bytes;
            return {};
        }
        if (available() < all + keep_free) return "too little RAM is free";
        void* m = mmap(nullptr, all, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (m == MAP_FAILED) return "no memory";
        (void) madvise(m, all, MADV_HUGEPAGE);
        auto* p = static_cast<uint8_t*>(m);
        std::atomic<uint64_t> next{0};
        std::atomic<bool> bad{false};
        std::vector<std::thread> ts;
        for (uint32_t t = 0; t < threads; ++t) ts.emplace_back([&, fd = fds[t % fds.size()]] {
            for (uint64_t o; !bad && (o = next.fetch_add(kChunk)) < all;) {
                const uint64_t end = std::min(o + kChunk, all);
                while (o < end) {
                    const ssize_t n = ::pread(fd, p + o, end - o, off_t(from + o));
                    if (n > 0 && (n % 4096 == 0 || o + uint64_t(n) >= at - from + bytes)) { o += uint64_t(n); if (n % 4096) break; } else { bad = true; break; }
                }
            }
        });
        for (auto& t : ts) t.join();
        if (bad) { munmap(m, all); return "the table could not be read"; }
        (void) mprotect(m, all, PROT_READ);
        map_ = m, size_ = all, from_ = from, at_ = at, end_ = at + bytes;
        return {};
    }
    bool on() const { return map_ != nullptr; }
    uint64_t bytes() const { return size_; }
    // Where the bytes at file offset `at` lie, or nullptr if they are not all here.
    const uint8_t* find(uint64_t at, uint32_t n) const { return map_ && at >= at_ && at + n <= end_ ? static_cast<const uint8_t*>(map_) + (at - from_) : nullptr; }
private:
    void* map_ = nullptr;
    uint64_t size_ = 0, from_ = 0, at_ = 0, end_ = 0;
};
}  // namespace vegajet::hy41
