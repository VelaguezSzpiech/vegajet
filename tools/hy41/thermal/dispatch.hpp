// SPDX-License-Identifier: AGPL-3.0-only
// Embedded in core/heat_frame.hpp at build time (Linux, C++20).
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <sys/socket.h>
#include <sys/un.h>
namespace hy41_heat {
inline long long nanos() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Establish the single local datagram channel before starting the watchdog.
// There is no stdio lock, pipe wait, file write or retry on the fault path.
inline int diagnostic_fd = -1;
inline void connect_diagnostic() {
    if (diagnostic_fd >= 0) return;
    const char* name = std::getenv("HY41_PULSE_SOCKET");
    sockaddr_un dst{};
    if (!name || !*name || std::strlen(name) > sizeof(dst.sun_path)-1) std::_Exit(75);
    dst.sun_family = AF_UNIX;
    std::memcpy(dst.sun_path+1, name, std::strlen(name));
    const auto len = offsetof(sockaddr_un, sun_path)+1+std::strlen(name);
    diagnostic_fd = ::socket(AF_UNIX, SOCK_DGRAM|SOCK_NONBLOCK|SOCK_CLOEXEC, 0);
    if (diagnostic_fd < 0 ||
        ::connect(diagnostic_fd, reinterpret_cast<sockaddr*>(&dst), len) != 0)
        std::_Exit(75);
}
inline void report_fault(const char* reason, int err, long long start, long long stamp,
                         bool owner) {
    if (diagnostic_fd < 0) return;
    char line[256];
    char* pos = line;
    const auto add = [&](const char* s) {
        while (*s && pos < line+sizeof line) *pos++ = *s++;
    };
    const auto value = [&](long long v) {
        pos = std::to_chars(pos, line+sizeof line, v).ptr;
    };
    add("HY41PULSE_FAILURE cause="); add(reason);
    add(" errno="); value(err);
    add(" started="); value(start);
    add(" checked="); value(nanos());
    add(" sample="); value(stamp);
    add(owner ? " owner\n" : " watchdog\n");
    if (pos < line+sizeof line) {
        const auto ignored = ::send(diagnostic_fd,line,pos-line,MSG_DONTWAIT|MSG_NOSIGNAL);
        (void)ignored;
    }
}

// Also enforce continuity across a stall of the whole child. No reader
// advances this deadline until it has checked a committed, valid frame.
inline std::atomic<long long> observed_sample{0};
static_assert(std::atomic<long long>::is_always_lock_free);
inline bool covered(long long now, long long stamp) {
    auto previous = observed_sample.load(std::memory_order_relaxed);
    for (;;) {
        if (previous && now-previous > 750000000LL) return false;
        if (stamp < previous) return false;
        if (stamp == previous) return true;
        // A delayed acknowledgement must not release an unseen sample
        // later than the publisher's acquisition-to-confirmation budget.
        if (now-stamp > 500000000LL) return false;
        if (observed_sample.compare_exchange_strong(previous, stamp,
                                                   std::memory_order_relaxed)) return true;
    }
}
}
