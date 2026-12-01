// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "core/kfd_device.hpp"

#include <chrono>
#include <thread>

namespace vegajet::kfd {

// Single host producer per queue. The CP may inspect a packet as soon as its
// header becomes valid, even before the next doorbell: publish the header last.
inline void aql_publish_header(uint16_t* header, uint16_t value) {
    __atomic_store_n(header, value, __ATOMIC_RELEASE);
}

inline bool aql_publish_packets(KfdAqlQueue& q) {
    if (!q.write_ptr || !q.doorbell) return false;
    if (__atomic_load_n(q.write_ptr, __ATOMIC_ACQUIRE) == q.next_write_idx) return true;
    // Do not test next_write_idx == 0: a nonempty queue can wrap through zero.
    __atomic_store_n(q.write_ptr, q.next_write_idx, __ATOMIC_RELEASE);
    __atomic_store_n(q.doorbell, q.next_write_idx - 1u, __ATOMIC_RELEASE);
    return true;
}

// Packet consumption is NOT kernel completion. Only zero is success; negative
// signals indicate protocol failure. Timeout never cancels work or frees args.
inline bool aql_wait_completion(const KfdAqlQueue& q, uint64_t timeout_us) {
    if (!q.completion_sig) return false;
    const auto start = std::chrono::steady_clock::now();
    uint32_t spins = 0;
    for (;;) {
        const auto value = __atomic_load_n(&q.completion_sig->value, __ATOMIC_ACQUIRE);
        if (value == 0) return true;
        if (value < 0) return false;
        if ((spins++ & 1023u) == 0u) {
            const auto elapsed =
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
            if (static_cast<uint64_t>(elapsed) >= timeout_us) return false;
        }
#if defined(__x86_64__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }
}

} // namespace vegajet::kfd
