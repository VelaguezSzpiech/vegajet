// SPDX-License-Identifier: AGPL-3.0-only
// A few helper threads for the short host work of a step (30 chats: 480 table rows, 1.5 MB of uploads).
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace vegajet::q4 {

// The helpers sleep between steps. run() works along and returns when all n parts are done and every helper has left the round.
class HostPool {
public:
    explicit HostPool(uint32_t n) { for (uint32_t i = 0; i < n; ++i) threads.emplace_back([this] { loop(); }); }
    ~HostPool() { stop = true; ++round; round.notify_all(); for (auto& t : threads) t.join(); }
    HostPool(const HostPool&) = delete;
    HostPool& operator=(const HostPool&) = delete;
    uint32_t size() const { return uint32_t(threads.size()); }
    void run(uint32_t n, const std::function<void(uint32_t)>& f) {
        if (threads.empty() || n < 2u) { for (uint32_t i = 0; i < n; ++i) f(i); return; }
        job = &f; parts = n; next = 0; busy = size();
        ++round; round.notify_all();
        for (uint32_t i; (i = next++) < n;) f(i);
        for (uint32_t b; (b = busy.load()) != 0u;) busy.wait(b);
    }
private:
    void loop() {
        for (uint32_t seen = 0;;) {
            round.wait(seen);
            seen = round.load();
            if (stop) return;
            for (uint32_t i; (i = next++) < parts;) (*job)(i);
            if (--busy == 0u) busy.notify_one();
        }
    }
    const std::function<void(uint32_t)>* job = nullptr;
    uint32_t parts = 0;
    std::atomic<uint32_t> next{0}, busy{0}, round{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> threads;
};

}  // namespace vegajet::q4
