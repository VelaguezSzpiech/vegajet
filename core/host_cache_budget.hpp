// SPDX-License-Identifier: AGPL-3.0-only
// Joint host-RAM budget for the two large DS4.1 host caches: the single-copy prefix KV cache (core/prefix_cache_12g)
// and the Engram row LRU (core/vj_engram_t0_prefetch RowLru). Both are sized together so that, with zero flags, the
// sum stays well below physical RAM (no swap thrash) while each cache gets its useful working set:
//
//   caches_total = min(24 GiB, 40 % of MemTotal, MemAvailable - 8 GiB headroom)        (never negative)
//   prefix       = min(requested prefix cap (<= 12 GiB), 60 % of caches_total)
//   engram       = clamp(min(8 GiB, caches_total - prefix), 64 MiB, 12 GiB)
//
// On the 62 GiB DS4.1 rig (MemAvailable ~50 GiB after the pinned staging buffers) this is prefix 12 GiB + Engram
// 8 GiB = 20 GiB of host caches (~32 % of RAM). Explicit overrides:
//   VJ_DS41_ENGRAM_LRU_GIB   : Engram LRU GiB (0 disables the LRU; clamped to 12 GiB; skips the joint split)
//   VJ_DS41_VERIFY_ENGRAM_LRU_MB (legacy, MiB) still wins inside EngramHost::open.
//   VEGAJET_PREFIX_CACHE_GIB : prefix cache GiB (<= 12, core/prefix_cache_12g)
// Pure arithmetic is separated from the /proc/meminfo probe so the CPU tests can pin every case.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace vegajet::hostcache {

inline constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint64_t kCachesTotalMax = 24ull * kGiB;
inline constexpr uint64_t kHeadroomBytes = 8ull * kGiB;
inline constexpr uint64_t kPrefixMax = 12ull * kGiB;
inline constexpr uint64_t kEngramDefaultMax = 8ull * kGiB;
inline constexpr uint64_t kEngramHardMax = 12ull * kGiB;
inline constexpr uint64_t kEngramFloor = 64ull * kMiB;  // the historical default; never go below it

struct MemInfo {
    uint64_t total = 0;      // MemTotal (0 = unknown)
    uint64_t available = 0;  // MemAvailable (0 = unknown)
};

struct Budget {
    uint64_t caches_total = 0;
    uint64_t prefix_bytes = 0;
    uint64_t engram_bytes = 0;
    bool engram_explicit = false;
};

// engram_request: < 0 = automatic, otherwise explicit bytes (0 disables the LRU).
inline Budget plan_budget(const MemInfo& m, uint64_t prefix_request, int64_t engram_request) {
    Budget b;
    uint64_t total = kCachesTotalMax;
    if (m.total) total = std::min<uint64_t>(total, m.total / 10u * 4u);
    if (m.available) total = std::min<uint64_t>(total, m.available > kHeadroomBytes ? m.available - kHeadroomBytes : 0u);
    b.caches_total = total;
    b.prefix_bytes = std::min<uint64_t>({prefix_request, kPrefixMax, total / 10u * 6u});
    if (engram_request >= 0) {
        b.engram_explicit = true;
        b.engram_bytes = std::min<uint64_t>(uint64_t(engram_request), kEngramHardMax);
        return b;
    }
    const uint64_t rest = total > b.prefix_bytes ? total - b.prefix_bytes : 0u;
    b.engram_bytes = std::clamp<uint64_t>(std::min<uint64_t>(kEngramDefaultMax, rest), kEngramFloor, kEngramHardMax);
    return b;
}

// Parses VJ_DS41_ENGRAM_LRU_GIB: unset/empty/invalid -> -1 (automatic), "0" -> 0 (LRU off), else GiB (fractional ok).
inline int64_t parse_engram_lru_gib(const char* v) {
    if (!v || !*v) return -1;
    errno = 0;
    char* end = nullptr;
    const double g = std::strtod(v, &end);
    if (errno || end == v || (end && *end) || !(g >= 0.0)) return -1;
    if (g >= double(kEngramHardMax) / double(kGiB)) return int64_t(kEngramHardMax);
    return int64_t(g * double(kGiB));
}

inline MemInfo read_meminfo(const char* path = "/proc/meminfo") {
    MemInfo m;
    std::FILE* f = std::fopen(path, "r");
    if (!f) return m;
    char line[256];
    while (std::fgets(line, sizeof line, f)) {
        unsigned long long kb = 0;
        if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) m.total = kb * 1024ull;
        else if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) m.available = kb * 1024ull;
    }
    std::fclose(f);
    return m;
}

inline std::string describe(const Budget& b) {
    char buf[192];
    std::snprintf(buf, sizeof buf, "host caches %.2f GiB: prefix %.2f GiB + engram LRU %.2f GiB%s",
                  double(b.caches_total) / double(kGiB), double(b.prefix_bytes) / double(kGiB),
                  double(b.engram_bytes) / double(kGiB), b.engram_explicit ? " (explicit)" : "");
    return std::string(buf);
}

}  // namespace vegajet::hostcache
