// SPDX-License-Identifier: AGPL-3.0-only
// Small shared helpers for the HY4.1 CPU trial pack: deterministic RNG, timing, checks.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace vegajet::hy41::trials {

// SplitMix64 deterministic RNG; independent of std:: distribution implementations.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 0x9e3779b97f4a7c15ull) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    uint32_t next_u32() { return uint32_t(next_u64() >> 32); }
    uint32_t uniform(uint32_t n) { return n ? uint32_t(next_u64() % n) : 0u; }
    float unit_f32() { return float(next_u64() >> 40) * (1.0f / 16777216.0f); }  // [0,1)
    float signed_f32() { return unit_f32() * 2.0f - 1.0f; }
};

inline uint64_t fnv1a64(const void* data, size_t bytes, uint64_t h = 1469598103934665603ull) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
inline uint64_t fnv1a64_u32(uint32_t v, uint64_t h = 1469598103934665603ull) {
    return fnv1a64(&v, sizeof v, h);
}

class Stopwatch {
public:
    using Clock = std::chrono::steady_clock;
    Stopwatch() : t0_(Clock::now()) {}
    double ns() const { return std::chrono::duration<double, std::nano>(Clock::now() - t0_).count(); }
    double us() const { return ns() / 1000.0; }
    double ms() const { return ns() / 1e6; }
    void reset() { t0_ = Clock::now(); }
private:
    Clock::time_point t0_;
};

// Exact float bit compare/format helpers used in strict-parity tests.
inline uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline uint32_t argmax_lowest(const float* v, uint32_t n) {
    if (!n) return UINT32_MAX;
    uint32_t best = 0; float bv = v[0];
    for (uint32_t i = 1; i < n; ++i) if (v[i] > bv) { bv = v[i]; best = i; }
    return best;
}
inline bool same_bits(float a, float b) { return fbits(a) == fbits(b); }
inline bool finite_vec(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}
inline std::string fmt_bytes(uint64_t b) {
    char buf[64];
    if (b >= (1ull << 30)) std::snprintf(buf, sizeof buf, "%.3f GiB", double(b) / double(1ull << 30));
    else if (b >= (1ull << 20)) std::snprintf(buf, sizeof buf, "%.3f MiB", double(b) / double(1ull << 20));
    else if (b >= (1ull << 10)) std::snprintf(buf, sizeof buf, "%.2f KiB", double(b) / 1024.0);
    else std::snprintf(buf, sizeof buf, "%llu B", (unsigned long long)b);
    return buf;
}

}  // namespace vegajet::hy41::trials
