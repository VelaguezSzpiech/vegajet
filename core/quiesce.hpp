// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <atomic>
#include <csignal>
#include <initializer_list>

namespace vegajet {
// One-way process latch. Never call into a server, allocator or queue from
// the signal handler, and never interrupt a rank group halfway through submit.
static_assert(std::atomic<bool>::is_always_lock_free);
inline std::atomic<bool> vj_quiescing{false};
inline void vj_request_quiesce(int) noexcept { vj_quiescing.store(true, std::memory_order_relaxed); }
inline bool vj_quiesce_requested() noexcept { return vj_quiescing.load(std::memory_order_relaxed); }
namespace quiesce {
inline bool requested() noexcept { return vj_quiesce_requested(); }
} // namespace quiesce
inline void vj_install_quiesce_signals() {
    for (int sig : {SIGUSR1, SIGINT, SIGTERM}) std::signal(sig, vj_request_quiesce);
}
} // namespace vegajet
