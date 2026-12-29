// SPDX-License-Identifier: AGPL-3.0-only
// Host-side check of every copy between host and card (kfd_memcpy_u32), fail closed. The launch lists have Bounds and SynthGuard; uploads had
// nothing until run acc1 wrote past the arena of card 0 and hung it. A copy names the buffer it is meant for, not only an address:
// a copy that runs into the NEXT buffer of the same arena is refused too.
#pragma once
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>
namespace vegajet::hy41 {
class UploadGuard {
public:
    std::string error;
    explicit UploadGuard(uint32_t cards = 3) : card_(cards) {}
    void add(uint32_t c, uint64_t va, uint64_t n, const std::string& name, bool weight) { card_.at(c)[va] = {n, 0, name, weight}; }
    // Copy into the buffer that STARTS at base, bytes [off, off + n). The kernel copies whole words, so n counts rounded up.
    bool into(uint32_t c, uint64_t base, uint64_t off, uint64_t n) {
        const auto& m = card_.at(c);
        const auto it = m.find(base);
        if (it == m.end()) return no(c, base, off, n, "no buffer starts at this address");
        const uint64_t w = words(n), size = words(it->second.bytes);
        if (!n || w < n || off % 4u || off > size || w > size - off) return no(c, base, off, n, "leaves buffer " + it->second.name + " of " + std::to_string(it->second.bytes) + " bytes");
        return true;
    }
    // The loader fills each matrix from its first to its last byte, so a piece must go on exactly where the last one ended.
    bool weight(uint32_t c, uint64_t dst, uint64_t n) {
        auto& m = card_.at(c);
        auto it = m.upper_bound(dst);
        if (it == m.begin()) return no(c, dst, 0, n, "below every buffer");
        --it;
        Buffer& b = it->second;
        if (!b.weight) return no(c, dst, 0, n, "loader writes into " + b.name);
        if (dst - it->first != b.filled) return no(c, dst, 0, n, "weights out of order: " + std::to_string(b.filled) + " bytes are filled");
        if (!into(c, it->first, b.filled, n)) return false;
        b.filled += n;
        return true;
    }
    bool weights_complete() {
        for (uint32_t c = 0; c < card_.size(); ++c) for (const auto& [va, b] : card_[c])
            if (b.weight && words(b.filled) != words(b.bytes)) return no(c, va, b.filled, 0, "weight matrix of " + std::to_string(b.bytes) + " bytes is not filled");
        return true;
    }
    // Reads and fills: inside one buffer.
    bool span(uint32_t c, uint64_t va, uint64_t n) {
        const auto& m = card_.at(c);
        auto it = m.upper_bound(va);
        if (it == m.begin()) return no(c, va, 0, n, "below every buffer");
        --it;
        const uint64_t w = words(n), size = words(it->second.bytes), off = va - it->first;
        if (!n || w < n || off > size || w > size - off) return no(c, va, 0, n, "leaves buffer " + it->second.name + " of " + std::to_string(it->second.bytes) + " bytes");
        return true;
    }
    // True for an address in a weight matrix or in a buffer with one of these names, which no launch of a step writes.
    bool read_only(uint32_t c, uint64_t va, std::initializer_list<const char*> names) const {
        const auto& m = card_.at(c);
        auto it = m.upper_bound(va);
        if (it == m.begin()) return false;
        --it;
        if (va - it->first >= words(it->second.bytes)) return false;
        if (it->second.weight) return true;
        for (const char* n : names) if (it->second.name == n) return true;
        return false;
    }
private:
    struct Buffer { uint64_t bytes, filled; std::string name; bool weight; };
    std::vector<std::map<uint64_t, Buffer>> card_;
    static uint64_t words(uint64_t n) { return (n + 3u) & ~3ull; }
    bool no(uint32_t c, uint64_t base, uint64_t off, uint64_t n, const std::string& why) {
        char s[200];
        std::snprintf(s, sizeof s, "copy refused, card %u: 0x%llx + %llu, %llu bytes: ", c, (unsigned long long)base, (unsigned long long)off, (unsigned long long)n);
        error = s + why;
        return false;
    }
};
}  // namespace vegajet::hy41
