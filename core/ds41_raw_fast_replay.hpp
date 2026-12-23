// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in Raw M=1 fast replay helpers: coalesced upload accounting and strict AGENT/SYSTEM raw fences.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace vegajet::rawfast {

inline bool env_exact_one(const char* name) {
    const char* v = std::getenv(name);
    return v && std::strcmp(v, "1") == 0;
}

inline bool seeded_raw_fast_replay_enabled() {
    return env_exact_one("VJ_DS41_SEEDED_RAW_FAST_REPLAY");
}

inline bool raw_fast_replay_enabled() {
    return env_exact_one("VJ_DS41_RAW_FAST_REPLAY") || seeded_raw_fast_replay_enabled();
}

// Raw M=1 fast replay stages every dynamic per-step word into one contiguous pinned patch list per rank.
// Individual word()/upload() calls are part of that single coalesced batch, not separate host->device
// transfers. Count one logical coalesced upload per rank per token plus the one pinned Q8 row write.
struct RawUploadCoalescer {
    static constexpr size_t kMaxRanks = 8;
    bool coalesced = false;
    std::array<uint8_t, kMaxRanks> counted{};
    size_t calls = 0;
    size_t bytes = 0;

    void begin(bool on) {
        coalesced = on;
        counted.fill(0);
        calls = 0;
        bytes = 0;
    }
    void logical(size_t nbytes, size_t n = 1) {
        bytes += nbytes;
        if (!coalesced) calls += n;
    }
    void packet(uint32_t rank, size_t record_bytes) {
        bytes += record_bytes;
        if (!coalesced) {
            ++calls;
            return;
        }
        if (rank >= kMaxRanks) {
            ++calls;
            return;
        }
        if (!counted[rank]) {
            counted[rank] = 1;
            ++calls;
        }
    }
};

}  // namespace vegajet::rawfast
