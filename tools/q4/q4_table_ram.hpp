// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// The word table in memory of its own: other programs cannot push it out of the page cache, so no step reads the disk. Returns false when there is not enough free memory.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>
inline bool table_to_ram(const std::string& file, const uint8_t*& place) {
    long free_kb = 0; { std::ifstream f("/proc/meminfo"); for (std::string k, u; f >> k;) { long v; f >> v; std::getline(f, u); if (k == "MemAvailable:") free_kb = v; } }
    const int fd = open(file.c_str(), O_RDONLY | O_DIRECT); if (fd < 0) return false;
    const size_t size = size_t(lseek(fd, 0, SEEK_END)), part = 16u << 20, len = (size + part) & ~(part - 1);
    uintptr_t from = 0; { std::ifstream f("/proc/self/maps"); for (std::string l; std::getline(f, l);) { unsigned long a, b, off; char prot[8]; if (std::sscanf(l.c_str(), "%lx-%lx %7s %lx", &a, &b, prot, &off) == 4 && uintptr_t(place) >= a && uintptr_t(place) < b) from = uintptr_t(place) - a + off; } }
    if (!from || size_t(free_kb) * 1024 < size + (size_t(10) << 30)) { close(fd); std::printf("TABLE stays in the page cache: %.1f GB available\n", double(free_kb) / 1e6); return false; }
    auto* m = static_cast<uint8_t*>(mmap(nullptr, len + (2u << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0)); if (m == MAP_FAILED) { close(fd); return false; }
    m = reinterpret_cast<uint8_t*>((uintptr_t(m) + (2u << 20) - 1) & ~uintptr_t((2u << 20) - 1)); madvise(m, len, MADV_HUGEPAGE);
    std::atomic<size_t> at{0}, got{0}; std::vector<std::thread> th;
    for (int i = 0; i < 6; ++i) th.emplace_back([&] { for (size_t p; (p = at.fetch_add(part)) < size;) for (size_t d = 0; d < part && p + d < size;) { const ssize_t r = pread(fd, m + p + d, part - d, off_t(p + d)); if (r <= 0) return; d += size_t(r), got += size_t(r); if (r & 4095) break; } });
    for (auto& t : th) t.join(); close(fd);
    if (got != size) { munmap(m, len); std::printf("TABLE read failed, %zu of %zu\n", got.load(), size); return false; }
    std::printf("TABLE %.1f GB in memory of its own\n", double(size) / 1e9); place = m + from; return true;
}
