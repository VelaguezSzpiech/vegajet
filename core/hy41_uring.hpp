// SPDX-License-Identifier: AGPL-3.0-only
// Rows of host tables by one io_uring submission: no thread to wake, reads finish in groups. Direct reads as in core/hy41_rows.hpp, nothing cached.
#pragma once
#include "core/hy41_rows.hpp"
#include <cerrno>
#include <chrono>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
namespace vegajet::hy41 {
class RowRing {
public:
    static constexpr unsigned kDepth = 256, kGroups = 8, kPage = 8192;      // a row crosses at most one page border
    ~RowRing() {
        if (fd_ < 0) return;
        (void) drain(2000000);                                   // the kernel may still write into the pages
        if (sq_) munmap(sq_, sq_bytes_);
        if (cq_) munmap(cq_, cq_bytes_);
        if (sqe_) munmap(sqe_, kDepth * sizeof(io_uring_sqe));
        ::close(fd_);
        if (!left_) std::free(pages_);
    }
    bool open() {
        io_uring_params p{};
        fd_ = int(syscall(__NR_io_uring_setup, kDepth, &p));
        if (fd_ < 0) return false;
        sq_bytes_ = p.sq_off.array + p.sq_entries * 4u, cq_bytes_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        const auto map = [&](size_t n, off_t at) { void* q = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, at); return q == MAP_FAILED ? nullptr : static_cast<uint8_t*>(q); };
        sq_ = map(sq_bytes_, IORING_OFF_SQ_RING), cq_ = map(cq_bytes_, IORING_OFF_CQ_RING), sqe_ = map(kDepth * sizeof(io_uring_sqe), IORING_OFF_SQES);
        void* m = nullptr;
        if (!sq_ || !cq_ || !sqe_ || posix_memalign(&m, 4096, size_t(kDepth) * kPage)) return false;
        pages_ = static_cast<uint8_t*>(m);
        std::memset(pages_, 0, size_t(kDepth) * kPage);
        const auto at = [](uint8_t* b, uint32_t o) { return reinterpret_cast<uint32_t*>(b + o); };
        tail_ = at(sq_, p.sq_off.tail), mask_ = *at(sq_, p.sq_off.ring_mask), array_ = at(sq_, p.sq_off.array);
        chead_ = at(cq_, p.cq_off.head), ctail_ = at(cq_, p.cq_off.tail), cmask_ = *at(cq_, p.cq_off.ring_mask);
        cqes_ = reinterpret_cast<io_uring_cqe*>(cq_ + p.cq_off.cqes);
        return true;
    }
    // group[i] < kGroups for reads[i]. The reads are copied; their targets must live until the group has finished. Groups are submitted in the order of
    // the reads: start() hands over group 0 up to `first`, more() the rest, because the submission itself takes about 4 us per read.
    bool start(const std::vector<RowRead>& reads, const std::vector<uint8_t>& group, uint32_t first = kGroups) {
        if (left_ || reads.size() > kDepth || group.size() != reads.size()) return false;
        reads_ = reads, group_ = group, ok_ = true;
        std::memset(open_, 0, sizeof open_);
        uint32_t t = *tail_;
        for (uint32_t i = 0; i < reads_.size(); ++i) {
            const RowRead& r = reads_[i];
            const uint64_t a = r.at & ~4095ull, want = (r.at - a + r.bytes + 4095ull) & ~4095ull;
            if (want > kPage || group_[i] >= kGroups) return false;
            io_uring_sqe& e = reinterpret_cast<io_uring_sqe*>(sqe_)[t & mask_];
            e = {};
            e.opcode = IORING_OP_READ, e.fd = r.fd, e.off = a, e.addr = reinterpret_cast<uint64_t>(pages_ + size_t(i) * kPage), e.len = uint32_t(want), e.user_data = i;
            array_[t & mask_] = t & mask_, ++t;
        }
        __atomic_store_n(tail_, t, __ATOMIC_RELEASE);
        for (uint32_t i = 0; i < reads_.size(); ++i) ++open_[group_[i]];
        left_ = uint32_t(reads_.size());
        uint32_t now = 0;
        while (now < reads_.size() && group_[now] <= first) ++now;
        held_ = left_ - now;
        return enter(now);
    }
    bool more(uint32_t most = kDepth) { const uint32_t n = held_ < most ? held_ : most; held_ -= n; return enter(n); }
private:
    bool enter(uint32_t todo) {
        while (todo) {
            const long n = syscall(__NR_io_uring_enter, fd_, todo, 0, 0, nullptr, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            todo -= uint32_t(n);
        }
        return true;
    }
public:
    // Spins (the wait is about 100 us) until the group is there. False: a read failed or the limit passed.
    bool wait(uint32_t group, uint64_t limit_us = 2000000) {
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            reap();
            if (!open_[group]) return ok_;
            if (std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(limit_us)) return false;
            __builtin_ia32_pause();
        }
    }
    bool drain(uint64_t limit_us = 2000000) { bool ok = !held_ || more(); for (uint32_t g = 0; g < kGroups; ++g) ok = wait(g, limit_us) && ok; return ok; }
    bool ready(uint32_t group) { reap(); return !open_[group] || !ok_; }
    bool busy() const { return left_ != 0; }
private:
    void reap() {
        uint32_t h = *chead_;
        const uint32_t t = __atomic_load_n(ctail_, __ATOMIC_ACQUIRE);
        for (; h != t; ++h) {
            const io_uring_cqe& c = cqes_[h & cmask_];
            const uint32_t i = uint32_t(c.user_data);
            const RowRead& r = reads_[i];
            const uint64_t lead = r.at & 4095ull;
            if (c.res < 0 || uint64_t(c.res) < lead + r.bytes) ok_ = false; else std::memcpy(r.out, pages_ + size_t(i) * kPage + lead, r.bytes);
            --open_[group_[i]], --left_;
        }
        __atomic_store_n(chead_, h, __ATOMIC_RELEASE);
    }
    int fd_ = -1;
    uint8_t *sq_ = nullptr, *cq_ = nullptr, *sqe_ = nullptr, *pages_ = nullptr;
    size_t sq_bytes_ = 0, cq_bytes_ = 0;
    uint32_t *tail_ = nullptr, *array_ = nullptr, *chead_ = nullptr, *ctail_ = nullptr, mask_ = 0, cmask_ = 0, open_[kGroups]{}, left_ = 0, held_ = 0;
    io_uring_cqe* cqes_ = nullptr;
    std::vector<RowRead> reads_;
    std::vector<uint8_t> group_;
    bool ok_ = true;
};
}  // namespace vegajet::hy41
