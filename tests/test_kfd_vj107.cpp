// SPDX-License-Identifier: AGPL-3.0-only
// CPU model: a CP that will not wake without a doorbell. Uses the SAME
// publication and wait helpers as the device path, not a copied producer.
#include "core/kfd_aql.hpp"
#include "core/power_telemetry.hpp"
#include "tests/test_common.hpp"

#include <array>
#include <atomic>
#include <cstdio>
#include <limits>
#include <thread>

using namespace vegajet::kfd;

namespace {
struct Mock {
    std::array<AqlDispatchPacket, 8> packets{};
    uint64_t read = 0, write = 0, bell = 0;
    AmdSignal signal{};
    KfdAqlQueue q;
    explicit Mock(uint64_t origin = 0) : read(origin), write(origin), bell(origin - 1) {
        q.ring_packets = packets.size();
        q.read_ptr = &read;
        q.write_ptr = &write;
        q.doorbell = &bell;
        q.next_write_idx = origin;
        q.completion_sig = &signal;
        for (auto& p : packets)
            p.header = kPacketTypeInvalid;
    }
    void enqueue() {
        auto& p = packets[q.next_write_idx % packets.size()];
        VJ_CHECK(__atomic_load_n(&p.header, __ATOMIC_ACQUIRE) == kPacketTypeInvalid);
        p.kernel_object = q.next_write_idx;
        p.kernarg_address = ~q.next_write_idx;
        aql_publish_header(&p.header, kPacketTypeKernelDispatch);
        ++q.next_write_idx;
    }
};

void header_last() {
    Mock m;
    auto& p = m.packets[0];
    std::atomic<bool> saw_invalid{false};
    std::thread cp([&] {
        VJ_CHECK(__atomic_load_n(&p.header, __ATOMIC_ACQUIRE) == kPacketTypeInvalid);
        saw_invalid.store(true, std::memory_order_release);
        while (__atomic_load_n(&p.header, __ATOMIC_ACQUIRE) == kPacketTypeInvalid)
            std::this_thread::yield();
        VJ_CHECK(p.kernel_object == 42 && p.kernarg_address == 123);
    });
    while (!saw_invalid.load(std::memory_order_acquire))
        std::this_thread::yield();
    p.kernel_object = 42;
    VJ_CHECK(__atomic_load_n(&p.header, __ATOMIC_ACQUIRE) == kPacketTypeInvalid);
    p.kernarg_address = 123;
    aql_publish_header(&p.header, kPacketTypeKernelDispatch);
    cp.join();
}

void ring_regression(uint64_t origin) {
    Mock m(origin);
    constexpr uint64_t count = 10000;
    __atomic_store_n(&m.signal.value, 1LL, __ATOMIC_RELEASE);
    std::atomic<bool> stop{false};
    std::thread cp([&] {
        uint64_t r = origin;
        while (!stop.load(std::memory_order_acquire)) {
            // Acquire the doorbell FIRST. A write-index-only consumer would
            // hide the real deadlock (a sleeping CP cannot see those writes).
            const uint64_t end = __atomic_load_n(&m.bell, __ATOMIC_ACQUIRE) + 1;
            const uint64_t available = end - r;
            if (available == 0) {
                std::this_thread::yield();
                continue;
            }
            VJ_CHECK(available <= m.packets.size());
            const uint64_t published = __atomic_load_n(&m.write, __ATOMIC_ACQUIRE);
            VJ_CHECK(published - r >= available);
            auto& p = m.packets[r % m.packets.size()];
            VJ_CHECK(__atomic_load_n(&p.header, __ATOMIC_ACQUIRE) == kPacketTypeKernelDispatch);
            VJ_CHECK(p.kernel_object == r && p.kernarg_address == ~r);
            aql_publish_header(&p.header, kPacketTypeInvalid);
            ++r;
            __atomic_store_n(&m.read, r, __ATOMIC_RELEASE);
            if (r - origin == count) __atomic_store_n(&m.signal.value, 0LL, __ATOMIC_RELEASE);
        }
    });
    // Freeze the historical failing schedule: fill the reserved boundary with
    // valid headers but no write-index/doorbell publication, then ask for space.
    for (unsigned i = 0; i < 6; ++i)
        m.enqueue();
    const auto start = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - start < std::chrono::milliseconds(2)) {
        VJ_CHECK(__atomic_load_n(&m.read, __ATOMIC_ACQUIRE) == origin);
    }
    VJ_CHECK(m.q.next_write_idx - __atomic_load_n(&m.read, __ATOMIC_ACQUIRE) == 6);
    // The old wait-without-publish cannot escape that state. The live guard
    // publishes BEFORE waiting and the very same CP is now able to advance.
    VJ_CHECK(aql_wait_space(m.q, 2, 5000000));
    VJ_CHECK(m.q.forced_flushes == 1);
    for (uint64_t i = 6; i < count; ++i) {
        VJ_CHECK(aql_wait_space(m.q, 2, 5000000));
        m.enqueue();
    }
    VJ_CHECK(aql_publish_packets(m.q));
    VJ_CHECK(aql_wait_completion(m.q, 5000000));
    stop.store(true, std::memory_order_release);
    cp.join();
    VJ_CHECK(m.read == origin + count);
    VJ_CHECK(m.write == origin + count && m.bell == origin + count - 1);
    VJ_CHECK(m.q.forced_flushes > 1);
}

void invalid_and_timeout() {
    Mock m;
    VJ_CHECK(aql_wait_space(m.q, 2, 0));
    VJ_CHECK(m.bell == std::numeric_limits<uint64_t>::max()); // empty must not ring
    VJ_CHECK(!aql_wait_space(m.q, 8, 0));
    VJ_CHECK(!aql_wait_space(m.q, 9, 0)); // previously underflowed and returned true
    for (unsigned i = 0; i < 6; ++i)
        m.enqueue();
    VJ_CHECK(!aql_wait_space(m.q, 2, 1000)); // no consumer
    VJ_CHECK(m.write == 6 && m.bell == 5 && m.q.forced_flushes == 1);
    VJ_CHECK(!aql_wait_space(m.q, 2, 0));
    VJ_CHECK(m.q.forced_flushes == 1); // already published, no duplicate flush
    m.q.kernarg_slot = 17;
    m.q.kernarg_fence_end = 6;
    m.read = m.write; // CP consumption alone must not count as completion
    m.signal.value = 1;
    VJ_CHECK(!aql_wait_completion(m.q, 0));
    VJ_CHECK(!aql_wait_completion(m.q, 1000));
    VJ_CHECK(m.q.kernarg_slot == 17 && m.q.kernarg_fence_end == 6 && m.signal.value == 1);
    m.signal.value = -1;
    VJ_CHECK(!aql_wait_completion(m.q, 0)); // previous >0 loop falsely succeeded
    m.signal.value = 0;
    VJ_CHECK(aql_wait_completion(m.q, 0));
    m.q.read_ptr = nullptr;
    VJ_CHECK(!aql_wait_space(m.q, 2, 0));
}

void wrapped_zero_publish() {
    Mock m(std::numeric_limits<uint64_t>::max());
    m.enqueue(); // next wraps to zero; ring_doorbell used to silently skip it
    VJ_CHECK(m.q.next_write_idx == 0);
    VJ_CHECK(aql_publish_packets(m.q));
    VJ_CHECK(m.write == 0 && m.bell == std::numeric_limits<uint64_t>::max());
}

void t25_power() {
    using namespace vegajet::telemetry;
    // Under-load observations shorter than one sampler period must retain real
    // watts, not a zero-filled ten-second denominator or an empty-window 0 W.
    for (double duration : {0.001, 0.125, 9.75, 10.0, 25.0}) {
        Card c;
        c.id = "card0";
        c.observe(1000, 150, 50, 150);
        c.observe(1000 + duration, 150, 50, 150);
        VJ_CHECK(std::abs(c.power.avg_w() - 150) < 1e-8);
        VJ_CHECK(c.verdict(3) == Verdict::pass);
        VJ_CHECK(report({c}).find("avg=150.000000 W") != std::string::npos);
    }
    // Keep the N-aware policy read-only: 200 W is allowed with up to three cards (1200 W reference PSU), not
    // four. No runtime power-cap/clock writes are part of the T-25 fix.
    Card c;
    c.observe(0, 150, 50, 200);
    c.observe(1, 150, 50, 200);
    VJ_CHECK(c.verdict(3) == Verdict::pass && c.verdict(4) == Verdict::fail);
}
} // namespace

int main() {
    header_last();
    ring_regression(0);
    ring_regression(std::numeric_limits<uint64_t>::max() - 7);
    invalid_and_timeout();
    wrapped_zero_publish();
    t25_power();
    std::puts("PASS VJ-107: header-last, deadlock schedule, 20000 mock dispatches, wrap, timeouts, T-25 power policy");
}
