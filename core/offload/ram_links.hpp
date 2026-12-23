// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_cache.hpp"
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <thread>

namespace vegajet::ram {
// Single producer. One FIFO per SDMA queue. The blocking callback owns that
// queue exclusively and must return only after fence completion or quarantine.
class Links final : public Copies {
    struct Link {
        std::mutex m;
        std::condition_variable cv;
        std::deque<std::packaged_task<bool()>> jobs;
        bool stop = false;
        std::thread thread{[this] {
            std::unique_lock<std::mutex> lock(m);
            for (;;) {
                cv.wait(lock,[&]{ return stop || !jobs.empty(); });
                if (jobs.empty()) return;
                auto task = std::move(jobs.front());
                jobs.pop_front();
                lock.unlock();
                task();
                lock.lock();
            }
        }};
        ~Link() {
            { std::lock_guard<std::mutex> lock(m); stop = true; }
            cv.notify_one();
            thread.join();
        }
    };
    std::function<bool(Slot,const void*,size_t)> copy;
    std::atomic<bool> failed{false};
    std::vector<std::future<bool>> fences;
    std::vector<Link> links;
  public:
    Links(size_t ranks, size_t slots, decltype(copy) fn)
        : copy(std::move(fn)), fences(slots), links(ranks) {}
    bool start(size_t i, Slot dst, const void* src, size_t n) override {
        if (failed || i >= fences.size() || fences[i].valid() || dst.rank >= links.size() ||
            !src || !dst.data || !n || n > dst.bytes) return false;
        auto& link = links[dst.rank];
        std::packaged_task<bool()> task([=]{
            if (failed) return false;
            try { if (copy(dst,src,n)) return true; } catch (...) {}
            failed = true;
            return false;
        });
        fences[i] = task.get_future();
        { std::lock_guard<std::mutex> lock(link.m); link.jobs.push_back(std::move(task)); }
        link.cv.notify_one();
        return true;
    }
    bool ready(size_t i) override {
        return i < fences.size() && fences[i].valid() &&
               fences[i].wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    }
    bool finish(size_t i) override {
        return i < fences.size() && fences[i].valid() && fences[i].get() && !failed;
    }
    bool healthy() const { return !failed; }
};
} // namespace vegajet::ram
