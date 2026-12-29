// SPDX-License-Identifier: AGPL-3.0-only
// Room on a card for reading prompts and writing in one program, added up BEFORE the first weight is loaded. Every part has a name; the program refuses with the whole list if less than kRoomReserve would stay free.
// After loading the sum is held against what was really taken: a part that was forgotten or has grown is an error, not a surprise in the middle of a prompt.
#pragma once
#include "core/hy41_layout.hpp"
#include <cstdio>
#include <stdint.h>
#include <string>
#include <vector>
namespace vegajet::hy41 {
constexpr uint64_t kRoomReserve = 200ull << 20;
class Room {
public:
    std::string error;
    explicit Room(uint64_t arena) : arena_(arena) {}
    // Bytes as the arena hands them out: every buffer rounded up to `align`.
    void add(uint32_t card, const std::string& name, uint64_t bytes, uint64_t align = 256) { if (card >= kCards) { wrong_ = true; return; } bytes = (bytes + align - 1u) / align * align; for (Part& p : part_[card]) if (p.name == name) { p.bytes += bytes; return; } part_[card].push_back({name, bytes}); }
    uint64_t sum(uint32_t card) const { uint64_t n = 0; for (const Part& p : part_[card]) n += p.bytes; return n; }
    bool check() {      // before loading
        if (wrong_) return error = "room: a part of a card that does not exist", false;
        for (uint32_t c = 0; c < kCards; ++c) {
            if (part_[c].empty()) return error = "room: nothing is planned for card " + std::to_string(c), false;
            const uint64_t need = sum(c); if (need <= arena_ && arena_ - need >= kRoomReserve) continue;
            error = "room: card " + std::to_string(c) + " needs " + mib(need) + " of " + mib(arena_) + (need > arena_ ? ", " + mib(need - arena_) + " too much" : ", only " + mib(arena_ - need) + " would stay free") + "; " + mib(kRoomReserve) + " must stay free. Nothing was loaded. Parts:"; for (const Part& p : part_[c]) error += " " + p.name + " " + mib(p.bytes) + ","; error.back() = '.'; return false;
        }
        return true;
    }
    bool taken(uint32_t card, uint64_t used, uint64_t slack = 1ull << 20) {      // after loading: what the arena has really handed out
        if (card >= kCards) return error = "room: card", false; const uint64_t s = sum(card), d = used > s ? used - s : s - used; if (d <= slack) return true;
        return error = "room: card " + std::to_string(card) + " was planned with " + mib(s) + " and took " + mib(used) + ": the plan does not fit the program", false;
    }
    void print() const { for (uint32_t c = 0; c < kCards; ++c) { std::printf("ROOM card %u:", c); for (const Part& p : part_[c]) std::printf(" %s %s |", p.name.c_str(), mib(p.bytes).c_str()); std::printf(" sum %s of %s, %s free\n", mib(sum(c)).c_str(), mib(arena_).c_str(), sum(c) > arena_ ? "0 MiB" : mib(arena_ - sum(c)).c_str()); } }
private:
    struct Part { std::string name; uint64_t bytes; };
    static std::string mib(uint64_t n) { char b[32]; std::snprintf(b, sizeof b, "%.1f MiB", double(n) / 1048576.0); return b; }
    std::vector<Part> part_[kCards]; uint64_t arena_; bool wrong_ = false;
};
}  // namespace vegajet::hy41
