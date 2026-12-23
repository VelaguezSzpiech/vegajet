// SPDX-License-Identifier: AGPL-3.0-only
// Hard upper bound on ONE un-flushed AQL window (Ledger D2 2026-12-14, hard rule 3: never exceed the 2,048-packet
// AQL ring in a single chunk).
//
// Device::enqueue_kernel writes packet `idx` into slot `idx % ring_packets` and advances next_write_idx at once, so
// a chunk that stages more than ring_packets packets before the next publish overwrites a slot whose previous
// occupant the command processor has not fetched yet: the ring wraps silently, the CP dispatches a truncated batch
// and the PC freezes (M=6 froze; HY4 M=64 emitted 3,300 packets, 2,624 of them MoeIq). aql_wait_space() bounds
// (next_write_idx - read_ptr) but can only free room by publishing, and the packets it is waiting for may be later
// packets of the same chunk, so it cannot bound one un-flushed submission. This object can: it counts what the
// queue staged since the last publish and refuses to let the producer pass capacity - reserve.
//
// Pure host state: no KFD, no torch, no GPU headers, no I/O, no allocation. The queue owns one; the enqueue path
// consults it before writing every packet; aql_publish_packets() clears it because a publish drains everything
// staged. Every decision is available from a const function so a unit test can drive it with no device.
#pragma once

#include <cstdint>

namespace vegajet::kfd {

// What the enqueue path must do with the packet it is about to write.
enum class GuardAction : uint8_t {
    Allow,        // write the packet
    FlushAndWait, // publish what is staged, wait for the CP to consume it, then re-consult (guard mode flush)
    Reject,       // do not write the packet: fail the enqueue (guard mode error)
};

inline const char* aql_guard_action_name(GuardAction a) noexcept {
    switch (a) {
        case GuardAction::Allow: return "allow";
        case GuardAction::FlushAndWait: return "flush+wait";
        case GuardAction::Reject: return "reject";
    }
    return "unknown";
}

// VJ_AQL_RING_GUARD: Flush (default, safe), Error (refuse instead of flushing), Off (A/B only: reproduces the
// pre-guard wrap). Only Off can overflow the ring; it exists to measure the old behaviour.
enum class AqlGuardMode : uint8_t { Off, Flush, Error };

// std::strcmp is not constexpr in C++17; this is (needs no <cstring> and no I/O).
constexpr bool aql_guard_streq(const char* a, const char* b) noexcept {
    if (!a || !b) return false;
    for (; *a != '\0' && *b != '\0'; ++a, ++b) {
        if (*a != *b) return false;
    }
    return *a == *b;
}

// "flush" | "error" | "off". Null, empty and anything else map to the safe default Flush.
constexpr AqlGuardMode aql_guard_mode_from_name(const char* name) noexcept {
    if (aql_guard_streq(name, "off")) return AqlGuardMode::Off;
    if (aql_guard_streq(name, "error")) return AqlGuardMode::Error;
    return AqlGuardMode::Flush;
}

// Pure policy: maps the guard's decision to the effective action for a mode. Off keeps the pre-guard behaviour
// (the ring may wrap); Error turns a full window into a refusal; Flush (default) publishes and waits.
constexpr GuardAction aql_guard_apply(AqlGuardMode mode, GuardAction due) noexcept {
    if (mode == AqlGuardMode::Off) return GuardAction::Allow;
    if (mode == AqlGuardMode::Error) return (due == GuardAction::Allow) ? GuardAction::Allow : GuardAction::Reject;
    return due;
}

struct AqlRingGuard {
    static constexpr uint32_t kDefaultCapacity = 2048u;  // q.ring_packets (kfd_runtime.cpp:1330)
    static constexpr uint32_t kDefaultReserve = 64u;     // slack left free, so a forced flush never races the CP

    static_assert(kDefaultCapacity >= 512u, "AQL ring guard: a capacity under 512 packets cannot hold a wave of work");
    static_assert(kDefaultReserve >= 32u, "AQL ring guard: a reserve under 32 packets leaves a forced flush no room");
    static_assert(kDefaultReserve <= kDefaultCapacity / 4u, "AQL ring guard: a reserve over capacity/4 wastes the ring");
    static_assert((kDefaultCapacity - kDefaultReserve) % 8u == 0u,
                  "AQL ring guard: capacity - reserve must be a multiple of 8 (64 B dispatch packets)");

    uint32_t capacity = kDefaultCapacity;                  // ring slots
    uint32_t reserve = kDefaultReserve;                    // slots kept free at all times
    uint32_t pending = 0u;                                 // packets staged since the last publish
    uint32_t limit = kDefaultCapacity - kDefaultReserve;   // capacity - reserve: the hard bound on one window
    uint64_t trips = 0;                                    // times the bound was reached
    uint64_t forced_flushes = 0;                           // flushes this guard caused

    constexpr AqlRingGuard() noexcept = default;
    constexpr explicit AqlRingGuard(uint32_t cap, uint32_t res = kDefaultReserve) noexcept { retune(cap, res); }

    // The same invariant the static_asserts pin for the defaults, checked for a runtime capacity.
    static constexpr bool valid(uint32_t cap, uint32_t res) noexcept {
        return cap >= 512u && res >= 32u && res <= cap / 4u && (cap - res) % 8u == 0u;
    }

    // Follows ring_packets: an invalid (capacity, reserve) falls back to the defaults rather than leaving a bound
    // that does not protect the ring. A queue that resizes its ring must retune, or the guard protects the old size.
    constexpr void retune(uint32_t cap, uint32_t res = kDefaultReserve) noexcept {
        capacity = valid(cap, res) ? cap : kDefaultCapacity;
        reserve = valid(cap, res) ? res : kDefaultReserve;
        limit = capacity - reserve;
        pending = 0u;
    }

    // Pure decision for the next packet: no state change.
    constexpr GuardAction due() const noexcept {
        return (pending >= limit) ? GuardAction::FlushAndWait : GuardAction::Allow;
    }

    // Consult before writing one packet. Allow: the caller writes the packet and this call counted it.
    // FlushAndWait: the window is full; the caller publishes + waits, calls reset_on_publish(), then calls this
    // again (which then returns Allow). Reject is never returned here: the mode decides that via aql_guard_apply.
    constexpr GuardAction on_enqueue() noexcept {
        if (pending >= limit) {
            ++trips;
            return GuardAction::FlushAndWait;
        }
        ++pending;
        return GuardAction::Allow;
    }

    // Bulk consult for a pre-baked chunk: caller has already checked pending + n <= limit.
    constexpr void on_enqueue_bulk(uint32_t n) noexcept { pending += n; }

    // A publish drains every staged packet, so the window restarts empty.
    constexpr void reset_on_publish() noexcept { pending = 0u; }

    constexpr void note_forced_flush() noexcept { ++forced_flushes; }

    // Packets the window can still take before the bound fires.
    constexpr uint32_t remaining() const noexcept { return (pending >= limit) ? 0u : (limit - pending); }
};

} // namespace vegajet::kfd
