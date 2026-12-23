// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/vm_aql.hpp"
#include "core/forensic_timeout.hpp"
#include <algorithm>
#include <atomic>
#include <memory>

namespace vegajet::rawfast {

// Own only the inserted taps and seed epilogue. Every body argument remains
// bound to the raw rank's live standalone storage (including both BAR0 streams).
struct IndexedSeed {
    struct Position { size_t arg; uint32_t offset, bias; };
    std::vector<kfd::TokenLaunch> launches;
    std::vector<uint8_t> slots; // legacy submission ABI, not read by direct replay
    std::vector<size_t> raw_indices;
    std::vector<std::vector<uint8_t>> args;
    std::vector<Position> positions;

    void patch_positions(uint32_t pos) {
        for (const auto& p : positions) {
            const uint32_t value = pos + p.bias;
            std::memcpy(args[p.arg].data() + p.offset, &value, sizeof value);
        }
    }
    template<class Rank>
    void patch(const Rank& raw, uint32_t pos) {
        // patch_positions already chose the live kernel/grid on the raw view.
        for (const auto& g : raw.grid_patches) {
            auto& dst = launches[raw_indices[g.launch]];
            const auto& src = raw.launches[g.launch];
            dst.kernel_object = src.kernel_object;
            dst.grid_x = src.grid_x;
        }
        patch_positions(pos);
    }
    template<class Offsets>
    void bind_words(Offsets& offsets) const {
        for (const auto& a : args) offsets[a.data()]; // constant taps count too
        for (const auto& p : positions) offsets[args[p.arg].data()].push_back(p.offset);
    }
};

inline unsigned grid_band(uint32_t pos) {
    return unsigned(pos >= 128) + unsigned(pos >= 512) + unsigned(pos >= 513);
}

// Layout is fixed before a ticket arrives. A ready ticket must never mutate
// a cold slice's prefix/result helpers or reuse its cached spec pointers.
template<class Slice>
struct ReplayProgram {
    std::vector<Slice> split;
    std::unique_ptr<Slice> whole;
    bool bind(const std::vector<size_t>& cuts, size_t count, const IndexedSeed* seed,
              size_t cap, bool allow_whole) {
        static std::atomic<uint64_t> next_key{1};
        auto init = [&](Slice& s, size_t begin, size_t end) {
            s.begin = begin;
            s.end = end;
            s.key = next_key.fetch_add(4, std::memory_order_relaxed); // four geometry bands
        };
        split.resize(cuts.size() + 1);
        size_t begin = 0;
        for (size_t i = 0; i < split.size(); ++i) {
            const size_t end = i == cuts.size() ? count : seed ? seed->raw_indices.at(cuts[i]) : cuts[i];
            if (end <= begin || end > count || end - begin + 3 > cap) return false;
            init(split[i], begin, end);
            begin = end;
        }
        if (allow_whole && !cuts.empty() && count + 3 <= cap) {
            whole = std::make_unique<Slice>();
            init(*whole, 0, count);
        }
        return true;
    }
};

// vmflow checks that phase-zero host values stay live through their consumers.
// Also check the actual row extents and addresses on *each* rank, not just VA equality.
template<class States>
bool whole_rows_safe(const States& states, const std::vector<std::vector<uint64_t>>& rows, size_t bytes) {
    if (!bytes || rows.empty() || states.empty()) return false;
    for (size_t t = 0; t < states.size(); ++t) {
        if (states[t].ds41_en_host_bytes < bytes) return false;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i].size() != states.size()) return false;
            const uint64_t a = rows[i][t];
            if (!a || a > UINT64_MAX - bytes) return false;
            for (size_t j = 0; j < i; ++j) {
                const uint64_t b = rows[j][t];
                if (a < b + bytes && b < a + bytes) return false;
            }
        }
    }
    return true;
}

// Never short-circuit a TP drain, even when a peer times out. Preserve the
// first failure rather than overwriting it with a secondary quarantine error.
template<class Ranks, class Wait, class OnFailure>
bool drain_all(const Ranks& ranks, Wait wait, std::string* why, OnFailure first_failure) {
    return vmengine::drain_with_snapshot(ranks, wait, first_failure, why);
}

template<class Ranks, class Wait>
bool drain_all(const Ranks& ranks, Wait wait, std::string* why) {
    return drain_all(ranks, wait, why, [] {});
}

template<class Ranks, class Results>
bool peers_ok(const Ranks& ranks, const Results& results, std::string* why) {
    for (size_t t = 1; t < ranks.size(); ++t) {
        if (!results[t].status) continue;
        if (why) *why = "DS41 raw rank " + std::to_string(ranks[t]) + " kernel status " +
                        std::to_string(results[t].status);
        return false;
    }
    return true;
}

// A partially prepared group can have consumed epochs on only some ranks.
// Burn that range everywhere; neither a retry nor a verify may reuse it.
template<class States>
void sync_streams(States& owner, States& raw) {
    uint32_t ar = 0, handoff = 0;
    for (auto* states : {&owner, &raw}) for (const auto& s : *states) {
        ar = std::max(ar, s.epoch);
        handoff = std::max(handoff, s.handoff_epoch);
    }
    for (auto* states : {&owner, &raw}) for (auto& s : *states) {
        s.epoch = ar;
        s.handoff_epoch = handoff;
    }
}

} // namespace vegajet::rawfast
