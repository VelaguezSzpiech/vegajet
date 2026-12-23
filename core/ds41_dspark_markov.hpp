// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_dspark_ultra_v2.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace vjdsparkv2 {
// Read-only lattice probe matching pack_markov() exactly. Returns BF16, kQ8Exact,
// or Wave64 without modifying the input buffer.
inline unsigned detect_markov_format(const uint8_t* data, size_t bytes) {
    const size_t n = bytes / 4;
    if (!data || !n || bytes % 128) return vjdsparkstraight::Wave64;
    const auto bits = [&](size_t i) {
        uint32_t u;
        std::memcpy(&u, data + 4 * i, 4);
        return u;
    };
    bool bf = true;
    for (size_t i = 0; i < n; ++i)
        if (bits(i) & 65535u) { bf = false; break; }
    if (bf) return vjdsparkstraight::BF16;
    for (size_t b = 0; b < n; b += 32) {
        float x[32], mx = 0;
        std::memcpy(x, data + b * 4, sizeof x);
        for (float v : x) {
            if (!std::isfinite(v)) return vjdsparkstraight::Wave64;
            mx = std::max(mx, std::abs(v));
        }
        bool exact = false;
        for (unsigned peak = 8; peak && !exact; --peak) {
            const float scale = mx ? mx / peak : 1.f;
            if (!std::isnormal(scale)) continue;
            exact = true;
            for (unsigned j = 0; j < 32; ++j) {
                const int q = x[j] == 0 && std::signbit(x[j]) ? -128 : int(std::round(x[j] / scale));
                const float y = q == -128 ? -0.f : q * scale;
                if (std::memcmp(&x[j], &y, 4)) { exact = false; break; }
            }
        }
        if (!exact) return vjdsparkstraight::Wave64;
    }
    return kQ8Exact;
}

// Pack an F32 Markov image into an explicit target format (BF16, kQ8Exact, or Wave64).
// Never modifies `image` on failure; returns Wave64 if the requested format is not exact.
inline unsigned pack_markov_as(std::vector<uint8_t>& image, unsigned fmt) {
    const size_t n = image.size() / 4;
    if (!n || image.size() % 128 || fmt == vjdsparkstraight::Wave64 || fmt == 0u) return vjdsparkstraight::Wave64;
    const auto bits = [&](size_t i) {
        uint32_t u;
        std::memcpy(&u, image.data() + 4 * i, 4);
        return u;
    };
    if (fmt == vjdsparkstraight::BF16) {
        for (size_t i = 0; i < n; ++i)
            if (bits(i) & 65535u) return vjdsparkstraight::Wave64;
        for (size_t i = 0; i < n; ++i) {
            uint16_t hi = bits(i) >> 16;
            std::memcpy(image.data() + 2 * i, &hi, 2);
        }
        image.resize(2 * n);
        return vjdsparkstraight::BF16;
    }
    if (fmt == kQ8Exact) {
        std::vector<uint8_t> dst(markov_bytes(n, kQ8Exact));
        for (size_t b = 0; b < n; b += 32) {
            float x[32], mx = 0;
            std::memcpy(x, image.data() + b * 4, sizeof x);
            for (float v : x) {
                if (!std::isfinite(v)) return vjdsparkstraight::Wave64;
                mx = std::max(mx, std::abs(v));
            }
            bool exact = false;
            for (unsigned peak = 8; peak && !exact; --peak) {
                const float scale = mx ? mx / peak : 1.f;
                if (!std::isnormal(scale)) continue;
                exact = true;
                for (unsigned j = 0; j < 32; ++j) {
                    const int q = x[j] == 0 && std::signbit(x[j]) ? -128 : int(std::round(x[j] / scale));
                    const float y = q == -128 ? -0.f : q * scale;
                    if (std::memcmp(&x[j], &y, 4)) { exact = false; break; }
                    dst[b + j] = static_cast<uint8_t>(q);
                }
                if (exact) std::memcpy(dst.data() + n + b / 8, &scale, 4);
            }
            if (!exact) return vjdsparkstraight::Wave64;
        }
        image.swap(dst);
        return kQ8Exact;
    }
    return vjdsparkstraight::Wave64;
}

// Run AFTER the local row gather. Never modify the source on failure. The
// checkpoint may contain decoded Q4 * half products, not BF16 values. Recover
// their exact lattice when possible; never round the products back to half.
inline unsigned pack_markov(std::vector<uint8_t>& image) {
    const unsigned fmt = detect_markov_format(image.data(), image.size());
    return pack_markov_as(image, fmt);
}
} // namespace vjdsparkv2
