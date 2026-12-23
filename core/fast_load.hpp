// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in parallel cold-loader support shared by WeightStreamer, .vjpack upload and pack verification.
//
// VJ_FAST_LOAD_THREADS (opt-in, unset = disabled):
//   0 / off / false / no          -> disabled (single-threaded legacy path)
//   1 / on / true / yes / empty   -> enabled with the default 4 workers
//   N >= 2                        -> enabled with min(N, 16) workers
//
// Every worker staging reservation is accounted against kMaxStagingBytes (2 GiB), so the total
// in-flight staging across all cold-loader threads can never exceed 2 GiB (keeping >= 16 GiB of a
// 64 GiB host free). The helpers below are header-only and CPU/offline only.
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace vegajet::fastload {

inline constexpr uint64_t kMaxStagingBytes = 2ull << 30;  // hard host staging ceiling
inline constexpr unsigned kDefaultThreads = 4;
inline constexpr unsigned kMaxThreads = 16;

inline bool ieq(const char* a, const char* b) {
    if (!a || !b) return false;
    while (*a && *b) {
        char ca = *a, cb = *b;
        if (ca >= 'A' && ca <= 'Z') ca = char(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = char(cb - 'A' + 'a');
        if (ca != cb) return false;
        ++a;
        ++b;
    }
    return *a == 0 && *b == 0;
}

inline unsigned parse_threads(const char* value) {
    if (!value) return 0;  // opt-in: unset keeps the legacy serial path
    if (!*value) return kDefaultThreads;
    if (ieq(value, "0") || ieq(value, "off") || ieq(value, "false") || ieq(value, "no")) return 0;
    if (ieq(value, "on") || ieq(value, "true") || ieq(value, "yes")) return kDefaultThreads;
    char* end = nullptr;
    errno = 0;
    const long n = std::strtol(value, &end, 10);
    if (end == value || errno != 0) return kDefaultThreads;
    while (*end == ' ' || *end == '\t' || *end == '\n') ++end;
    if (*end != 0) return kDefaultThreads;
    if (n <= 0) return 0;
    if (n == 1) return kDefaultThreads;  // opt-in spelling "=1" selects the default worker count
    return static_cast<unsigned>(std::min<long>(n, kMaxThreads));
}

inline unsigned env_threads() { return parse_threads(std::getenv("VJ_FAST_LOAD_THREADS")); }

// Unlike general cold loading, Q3->Q2 transcode is parallel by default. Keep the explicit off
// spelling useful for diagnostics; only overrides of at least four replace the Q2 default.
inline unsigned q2_threads(const char* value, unsigned hardware) {
    const unsigned requested = value ? parse_threads(value) : 0u;
    if (value && !requested) return 1;
    return std::min(std::max(1u, hardware), requested >= 4 ? requested : 8u);
}

inline unsigned q2_threads() {
    return q2_threads(std::getenv("VJ_FAST_LOAD_THREADS"), std::thread::hardware_concurrency());
}

// Largest per-buffer size so `buffers` concurrent staging buffers stay within kMaxStagingBytes.
inline uint64_t bounded_staging_bytes(uint64_t requested, unsigned buffers) {
    if (buffers == 0) return 0;
    const uint64_t cap = kMaxStagingBytes / buffers;
    return std::min(requested, cap);
}

inline std::atomic<uint64_t>& current_staging() {
    static std::atomic<uint64_t> v{0};
    return v;
}
inline std::atomic<uint64_t>& peak_staging() {
    static std::atomic<uint64_t> v{0};
    return v;
}
inline uint64_t current_staging_bytes() { return current_staging().load(std::memory_order_relaxed); }
inline uint64_t peak_staging_bytes() { return peak_staging().load(std::memory_order_relaxed); }
inline void reset_peak_staging() { peak_staging().store(current_staging_bytes(), std::memory_order_relaxed); }

// RAII reservation: refuses (ok() == false) rather than ever allowing the global staging total past 2 GiB.
class StagingReservation {
public:
    explicit StagingReservation(uint64_t bytes) : bytes_(bytes) {
        if (bytes_ == 0) {
            ok_ = true;
            return;
        }
        uint64_t cur = current_staging().load(std::memory_order_relaxed);
        for (;;) {
            if (bytes_ > kMaxStagingBytes || cur > kMaxStagingBytes - bytes_) {
                ok_ = false;
                bytes_ = 0;
                return;
            }
            const uint64_t next = cur + bytes_;
            if (current_staging().compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                                        std::memory_order_relaxed)) {
                ok_ = true;
                uint64_t p = peak_staging().load(std::memory_order_relaxed);
                while (next > p &&
                       !peak_staging().compare_exchange_weak(p, next, std::memory_order_relaxed)) {
                }
                return;
            }
        }
    }
    ~StagingReservation() {
        if (ok_ && bytes_) current_staging().fetch_sub(bytes_, std::memory_order_acq_rel);
    }
    StagingReservation(const StagingReservation&) = delete;
    StagingReservation& operator=(const StagingReservation&) = delete;
    bool ok() const { return ok_; }
    uint64_t bytes() const { return bytes_; }

private:
    uint64_t bytes_ = 0;
    bool ok_ = false;
};

inline bool pread_exact(int fd, void* dst, size_t n, uint64_t offset) {
    auto* p = static_cast<uint8_t*>(dst);
    while (n > 0) {
        if (offset > uint64_t(std::numeric_limits<off_t>::max())) return false;
        const ssize_t got = ::pread(fd, p, n, static_cast<off_t>(offset));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        p += got;
        n -= static_cast<size_t>(got);
        offset += static_cast<uint64_t>(got);
    }
    return true;
}

// Multi-threaded pread of one contiguous range into caller-owned memory (no extra staging allocation).
// Chunks are handed out atomically so slow disk regions do not serialize a fixed split.
inline bool parallel_pread(int fd, void* dst, uint64_t len, uint64_t base_offset, unsigned threads,
                           uint64_t chunk_bytes = 8ull << 20) {
    if (!len) return true;
    if (threads <= 1 || len <= (1ull << 20)) return pread_exact(fd, dst, size_t(len), base_offset);
    const uint64_t chunk = std::max<uint64_t>(2ull << 20, chunk_bytes);
    const uint64_t n_chunks = (len + chunk - 1) / chunk;
    const unsigned n_threads = static_cast<unsigned>(
        std::min<uint64_t>(threads, std::max<uint64_t>(1, (len + (2ull << 20) - 1) / (2ull << 20))));
    if (n_threads <= 1 || n_chunks <= 1) return pread_exact(fd, dst, size_t(len), base_offset);
    std::atomic<uint64_t> next{0};
    std::atomic<bool> failed{false};
    auto worker = [&]() {
        auto* out = static_cast<uint8_t*>(dst);
        for (;;) {
            if (failed.load(std::memory_order_relaxed)) return;
            const uint64_t c = next.fetch_add(1, std::memory_order_relaxed);
            if (c >= n_chunks) return;
            const uint64_t off = c * chunk;
            const size_t n = static_cast<size_t>(std::min<uint64_t>(chunk, len - off));
            if (!pread_exact(fd, out + off, n, base_offset + off)) {
                failed.store(true, std::memory_order_relaxed);
                return;
            }
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(n_threads - 1);
    for (unsigned t = 1; t < n_threads; ++t) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
    return !failed.load(std::memory_order_relaxed);
}

}  // namespace vegajet::fastload
