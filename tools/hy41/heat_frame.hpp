// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <thread>
#include <charconv>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
namespace hy41_heat {
inline bool read(const char* path, long long now, int& m, int& j, int& vr, int& pause) {
    if (!path) return false;
    // Both the owner and watchdog read the supervisor's immutable frame.
    // Never block either thread opening a FIFO or follow a replaced link.
    const int fd = ::open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return false;
    struct stat st{};
    char buf[96];
    bool ok = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == ::geteuid()
              && !(st.st_mode & 0022) && st.st_size > 0 && st.st_size < (off_t)sizeof(buf);
    const ssize_t len = ok ? ::read(fd, buf, sizeof(buf)) : -1;
    if (::close(fd) != 0 || !ok || len != st.st_size) return false;
    const char* next = buf;
    const char* end = buf + len;
    if (end[-1] == '\n') --end;
    const auto number = [&](auto& value, bool last = false) {
        if (next == end || *next < '0' || *next > '9') return false;
        const auto result = std::from_chars(next, end, value);
        if (result.ec != std::errc{} || (*next == '0' && result.ptr-next != 1)) return false;
        next = result.ptr;
        if (last) return next == end;
        return next < end && *next++ == ' ';
    };
    long long t;
    if (!number(m) || !number(j) || !number(vr) || !number(pause) || !number(t,true)) return false;
    if (now == 0) now = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return
           m > 0 && m < 75 && j > 0 && j < 95 && vr > 0 && vr < 133 &&
           (pause == 0 || pause == 1) && t > 0 && t <= now && now-t <= 750000000LL;
}
inline void gate(int& m, int& j, int& vr) {
    static const char* path = std::getenv("HY41_HEAT");
    bool paused = false;
    for (;;) {
        int pause;
        if (!read(path, 0, m, j, vr, pause)) {
            std::fputs("HY41 thermal heartbeat missing, stale or unsafe\n", stderr);
            std::_Exit(75);
        }
        if (!pause && (paused ? vr <= 126 && j <= 78 && m <= 64
                              : vr < 131 && j < 88 && m < 71)) return;
        paused = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
}
inline void gate(int& m, int& j) { int vr; gate(m, j, vr); }
// Fail closed even while the owning thread is blocked in a long host operation.
// Only the TP3 owner pauses dispatch, at a boundary shared by all ranks.
inline void watchdog(std::stop_token stop) {
    const char* path = std::getenv("HY41_HEAT");
    while (!stop.stop_requested()) {
        int m,j,vr,p;
        if (!read(path,0,m,j,vr,p)) std::_Exit(75);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}
inline void check() { int m, j; gate(m, j); }
}
