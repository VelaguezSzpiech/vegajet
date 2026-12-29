// SPDX-License-Identifier: AGPL-3.0-only
// Rows of host tables (Engram table in part 2, token_embd in part 1) by direct reads from the NVMe: nothing cached across batches.
// Uses a single worker thread driving Linux io_uring (QD=128) with per-batch 4 KiB page coalescing; falls back to a lock-free pread pool if io_uring is unavailable.
#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace vegajet::hy41 {
struct RowRead { int fd; uint64_t at; uint32_t bytes; uint8_t* out; };

class RowReader {
public:
    explicit RowReader(uint32_t threads = 16) {
        use_uring_ = init_uring(kUringDepth);
        if (use_uring_) {
            pool_.emplace_back([this] { work_uring(); });
        } else {
            const uint32_t nt = threads ? threads : 16u;
            for (uint32_t i = 0; i < nt; ++i) pool_.emplace_back([this] { work_pread(); });
        }
    }
    ~RowReader() {
        { std::lock_guard<std::mutex> g(m_); stop_ = true; ++gen_; }
        go_.notify_all();
        for (auto& t : pool_) t.join();
        if (uring_bufs_) std::free(uring_bufs_);
        if (sq_ptr_ && sq_ptr_ != MAP_FAILED) munmap(sq_ptr_, sq_sz_);
        if (cq_ptr_ && cq_ptr_ != MAP_FAILED) munmap(cq_ptr_, cq_sz_);
        if (sqes_ && sqes_ != MAP_FAILED) munmap(sqes_, sqes_sz_);
        if (ring_fd_ >= 0) ::close(ring_fd_);
    }
    RowReader(const RowReader&) = delete;
    RowReader& operator=(const RowReader&) = delete;

    // Starts the reads; `r` must live until wait() returns. False from wait(): a read failed.
    void start(const std::vector<RowRead>& r) {
        std::lock_guard<std::mutex> g(m_);
        reads_ = &r;
        ok_.store(true, std::memory_order_relaxed);
        done_flag_ = r.empty();
        if (!done_flag_) {
            if (!use_uring_) {
                if (!build_pages(r)) {
                    ok_.store(false, std::memory_order_relaxed);
                    done_flag_ = true;
                    return;
                }
                next_.store(0, std::memory_order_relaxed);
                left_.store(pages_.size(), std::memory_order_relaxed);
                if (pages_.empty()) { done_flag_ = true; return; }
            }
            ++gen_;
        }
        go_.notify_all();
    }
    bool wait() {
        std::unique_lock<std::mutex> g(m_);
        done_.wait(g, [&] { return done_flag_; });
        reads_ = nullptr;
        return ok_.load(std::memory_order_relaxed);
    }

private:
    static constexpr uint64_t kPage = 16384;
    static constexpr uint32_t kUringDepth = 128;

    struct Item {
        uint64_t key;
        uint32_t idx;
        uint16_t lead;
        uint16_t want;
    };
    struct PageReq {
        int fd;
        uint64_t at;
        uint32_t want;
        uint32_t first;
        uint32_t count;
    };

    bool build_pages(const std::vector<RowRead>& rvec) {
        items_.clear();
        pages_.clear();
        items_.reserve(rvec.size());
        for (size_t i = 0; i < rvec.size(); ++i) {
            const RowRead& r = rvec[i];
            if (r.bytes == 0) continue;
            const uint64_t a = r.at & ~4095ull;
            const uint64_t lead = r.at - a;
            const uint64_t want = (lead + r.bytes + 4095ull) & ~4095ull;
            if (want > kPage || r.fd < 0) return false;
            const uint64_t key = (uint64_t(uint32_t(r.fd)) << 48) | (a >> 12);
            items_.push_back({key, uint32_t(i), uint16_t(lead), uint16_t(want)});
        }
        if (items_.empty()) return true;
        std::sort(items_.begin(), items_.end(), [](const Item& x, const Item& y) { return x.key < y.key; });
        pages_.reserve(items_.size());
        for (size_t i = 0; i < items_.size(); ) {
            const uint64_t k = items_[i].key;
            const int fd = rvec[items_[i].idx].fd;
            const uint64_t at = (k & ((1ull << 48) - 1ull)) << 12;
            uint32_t want = items_[i].want;
            size_t j = i + 1;
            while (j < items_.size() && items_[j].key == k) {
                if (items_[j].want > want) want = items_[j].want;
                ++j;
            }
            pages_.push_back({fd, at, want, uint32_t(i), uint32_t(j - i)});
            i = j;
        }
        return true;
    }

    bool init_uring(uint32_t depth) {
        qd_ = depth;
        io_uring_params p{};
        ring_fd_ = int(syscall(SYS_io_uring_setup, qd_, &p));
        if (ring_fd_ < 0) return false;
        sq_sz_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        sqes_sz_ = p.sq_entries * sizeof(io_uring_sqe);
        sq_ptr_ = mmap(nullptr, sq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
        cq_ptr_ = mmap(nullptr, cq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
        sqes_ = static_cast<io_uring_sqe*>(mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES));
        if (sq_ptr_ == MAP_FAILED || cq_ptr_ == MAP_FAILED || sqes_ == MAP_FAILED) return false;
        sq_head_ = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_ptr_) + p.sq_off.head);
        sq_tail_ = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_ptr_) + p.sq_off.tail);
        sq_mask_ = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_ptr_) + p.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_ptr_) + p.sq_off.array);
        cq_head_ = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_ptr_) + p.cq_off.head);
        cq_tail_ = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_ptr_) + p.cq_off.tail);
        cq_mask_ = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_ptr_) + p.cq_off.ring_mask);
        cqes_ = reinterpret_cast<io_uring_cqe*>(static_cast<char*>(cq_ptr_) + p.cq_off.cqes);
        void* raw = nullptr;
        if (posix_memalign(&raw, 4096, size_t(qd_) * kPage)) return false;
        uring_bufs_ = static_cast<uint8_t*>(raw);
        return true;
    }

    bool run_uring_batch(const std::vector<RowRead>& rvec) {
        if (!build_pages(rvec)) return false;
        const size_t P = pages_.size();
        if (P == 0) return true;
        size_t sent = 0, completed = 0;
        std::vector<uint32_t> free_slots(qd_);
        for (uint32_t i = 0; i < qd_; ++i) free_slots[i] = i;
        std::vector<uint32_t> slot_page(qd_, 0u);
        bool ok = true;
        while (completed < P) {
            uint32_t to_submit = 0;
            uint32_t tail = *sq_tail_;
            const uint32_t mask = *sq_mask_;
            while (sent < P && !free_slots.empty()) {
                const uint32_t s = free_slots.back();
                free_slots.pop_back();
                const PageReq& pr = pages_[sent];
                slot_page[s] = uint32_t(sent);
                const uint32_t idx = tail & mask;
                io_uring_sqe& sqe = sqes_[idx];
                std::memset(&sqe, 0, sizeof sqe);
                sqe.opcode = IORING_OP_READ;
                sqe.fd = pr.fd;
                sqe.off = pr.at;
                sqe.addr = uint64_t(uring_bufs_ + size_t(s) * kPage);
                sqe.len = pr.want;
                sqe.user_data = s;
                sq_array_[idx] = idx;
                ++tail; ++sent; ++to_submit;
            }
            __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);
            const uint32_t inflight = uint32_t(sent - completed);
            const uint32_t min_wait = (sent < P && free_slots.empty()) ? std::min<uint32_t>(16u, inflight) : inflight;
            const long ret = syscall(SYS_io_uring_enter, ring_fd_, to_submit, min_wait, IORING_ENTER_GETEVENTS, nullptr, 0);
            if (ret < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            uint32_t head = *cq_head_;
            const uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            const uint32_t cmask = *cq_mask_;
            while (head != ctail) {
                const io_uring_cqe& cqe = cqes_[head & cmask];
                const uint32_t s = uint32_t(cqe.user_data);
                const PageReq& pr = pages_[slot_page[s]];
                const uint8_t* buf = uring_bufs_ + size_t(s) * kPage;
                if (cqe.res < 0) {
                    ok = false;
                } else {
                    const uint32_t got = uint32_t(cqe.res);
                    for (uint32_t k = 0; k < pr.count; ++k) {
                        const Item& it = items_[pr.first + k];
                        const RowRead& r = rvec[it.idx];
                        if (got < uint32_t(it.lead) + r.bytes) ok = false;
                        else std::memcpy(r.out, buf + it.lead, r.bytes);
                    }
                }
                free_slots.push_back(s);
                ++head; ++completed;
            }
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
        }
        return ok;
    }

    void work_uring() {
        uint64_t my_gen = 0;
        for (;;) {
            const std::vector<RowRead>* rptr = nullptr;
            {
                std::unique_lock<std::mutex> g(m_);
                go_.wait(g, [&] { return stop_ || gen_ != my_gen; });
                if (stop_) break;
                my_gen = gen_;
                rptr = reads_;
            }
            const bool batch_ok = run_uring_batch(*rptr);
            {
                std::lock_guard<std::mutex> g(m_);
                ok_.store(batch_ok, std::memory_order_relaxed);
                done_flag_ = true;
            }
            done_.notify_all();
        }
    }

    void work_pread() {
        void* page = nullptr;
        if (posix_memalign(&page, 4096, kPage)) std::abort();
        uint64_t my_gen = 0;
        for (;;) {
            const std::vector<RowRead>* rptr = nullptr;
            {
                std::unique_lock<std::mutex> g(m_);
                go_.wait(g, [&] { return stop_ || gen_ != my_gen; });
                if (stop_) break;
                my_gen = gen_;
                rptr = reads_;
            }
            const size_t P = pages_.size();
            for (;;) {
                const size_t i0 = next_.fetch_add(8, std::memory_order_relaxed);
                if (i0 >= P) break;
                const size_t i1 = std::min(i0 + 8, P);
                bool lok = true;
                for (size_t i = i0; i < i1; ++i) {
                    const PageReq& pr = pages_[i];
                    const ssize_t n = ::pread(pr.fd, page, pr.want, off_t(pr.at));
                    if (n < 0) {
                        lok = false;
                    } else {
                        const uint64_t got = uint64_t(n);
                        for (uint32_t k = 0; k < pr.count; ++k) {
                            const Item& it = items_[pr.first + k];
                            const RowRead& r = (*rptr)[it.idx];
                            if (got < uint64_t(it.lead) + r.bytes) lok = false;
                            else std::memcpy(r.out, static_cast<uint8_t*>(page) + it.lead, r.bytes);
                        }
                    }
                }
                if (!lok) ok_.store(false, std::memory_order_relaxed);
                if (left_.fetch_sub(i1 - i0, std::memory_order_acq_rel) == (i1 - i0)) {
                    std::lock_guard<std::mutex> g(m_);
                    done_flag_ = true;
                    done_.notify_all();
                }
            }
        }
        std::free(page);
    }

    bool use_uring_ = false;
    int ring_fd_ = -1;
    uint32_t qd_ = kUringDepth;
    void *sq_ptr_ = nullptr, *cq_ptr_ = nullptr;
    size_t sq_sz_ = 0, cq_sz_ = 0, sqes_sz_ = 0;
    io_uring_sqe* sqes_ = nullptr;
    uint32_t *sq_head_ = nullptr, *sq_tail_ = nullptr, *sq_mask_ = nullptr, *sq_array_ = nullptr;
    uint32_t *cq_head_ = nullptr, *cq_tail_ = nullptr, *cq_mask_ = nullptr;
    io_uring_cqe* cqes_ = nullptr;
    uint8_t* uring_bufs_ = nullptr;

    std::vector<Item> items_;
    std::vector<PageReq> pages_;
    std::vector<std::thread> pool_;
    std::mutex m_;
    std::condition_variable go_, done_;
    const std::vector<RowRead>* reads_ = nullptr;
    std::atomic<size_t> next_{0}, left_{0};
    std::atomic<bool> ok_{true};
    uint64_t gen_ = 0;
    bool done_flag_ = true, stop_ = false;
};
}  // namespace vegajet::hy41
