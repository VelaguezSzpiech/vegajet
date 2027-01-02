// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only HY41 admission arithmetic. Device activation requires measured peaks.
#pragma once
#include "core/hy41_far.hpp"
#include "core/hy41_room.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace vegajet::hy41::slots {
using Amount = int64_t;
using Ranks = std::array<Amount, kCards>;
static_assert(kCards == 3 && kPool == 4 && kTopPositions == 2048);
constexpr Amount MiB = 1 << 20;
constexpr Amount aligned(Amount b) { return (b + 255) & ~Amount{255}; }
constexpr Amount ceil_div(Amount n, Amount d) { return (n + d - 1) / d; }
constexpr auto format_for(uint32_t c) { return c <= 262144 ? far::kFar8 : far::kFar5; }
constexpr Amount slot_fixed =
    Amount{kWindowLayers} * kWindowRing * kCacheRowBytes +
    Amount{kSparseLayers} * (far::kRegionBytes + kRawRing * kIdxDim * 4) + far::kStageBytes;

inline bool valid_length(uint32_t prompt, uint32_t output, uint32_t context) {
    return context <= kMaxContext && prompt > 0 && prompt < context &&
           output > 0 && output <= context - prompt;
}

struct Geometry {
    uint32_t context;
    Amount pools, record, tiles, packed, index, state;
    explicit Geometry(uint32_t c): context(c) {
        if (c <= kTopPositions || c > kMaxContext || c % kPool)
            throw std::invalid_argument("unsupported far context");
        pools = far::pools(c);
        record = far::record(format_for(c));
        tiles = key_row((c - 1) / kPool) + 1;
        packed = kSparseLayers * aligned(pools * record);
        index = kSparseLayers * (aligned(tiles * kIdxDim * kIndexKeyBytes) + aligned(tiles * kScreenBytes));
        state = packed + index + slot_fixed;
    }
};

// One route descriptor per logical page. Each layer has the same route.
struct PageRoute {
    uint32_t slot, page, owner, local;
    uint64_t generation, version;
};
static_assert(sizeof(PageRoute) == 32);

struct Projection {
    Amount replicated_pack, striped_pack, tables, staging, writable_tails, private_bytes;
    Ranks replicated{}, striped{}, with_costs{};
};

struct Calibration {
    // All values are bytes taken from the arena AFTER prefill workspace, before reserve.
    Ranks short_taken, deep_taken;
    Amount arena;

    Projection project(uint32_t slots, uint32_t context, uint32_t page_tokens,
                       uint32_t replicated_far_tokens, uint32_t rows) const {
        if (!(context == 262144 || context == 524288 || context == kMaxContext) ||
            !(slots == 1 || slots == 2 || slots == 4 || slots == 8) ||
            !(page_tokens == 64 || page_tokens == 128 || page_tokens == 256) ||
            replicated_far_tokens > context - kTopPositions || replicated_far_tokens % page_tokens ||
            !(rows == 4 || rows == 8 || rows == 16 || rows == 32) || rows < slots ||
            arena <= Amount{kRoomReserve} || arena > 32LL * 1024 * MiB)
            throw std::invalid_argument("invalid projection geometry");
        const Geometry g(context), deep(kMaxContext);
        const Amount hot = replicated_far_tokens / kPool, grain = page_tokens / kPool;
        // The lower bound is the original campaign formula (one aligned slab per layer).
        // All ranks reserve the largest local stride; no shared-prefix credit.
        const Amount extent = hot + ceil_div(g.pools - hot, grain * kCards) * grain;
        Projection p{};
        p.private_bytes = g.state;
        p.replicated_pack = g.packed;
        p.striped_pack = kSparseLayers * aligned(extent * g.record);
        // Keep one route table and one full copy of the gathered records per target row.
        // Reserve two pages for a speculative write straddling a page boundary per slot.
        p.tables = aligned(slots * ceil_div(g.pools, grain) * sizeof(PageRoute));
        p.staging = aligned(Amount{rows} * kSparseLayers * kTopPools * g.record);
        p.writable_tails = slots * 2 * kSparseLayers * aligned(grain * g.record);
        for (size_t r = 0; r < kCards; ++r) {
            if (short_taken[r] < Geometry(262144).state || short_taken[r] > arena ||
                deep_taken[r] < deep.state || deep_taken[r] > arena)
                throw std::invalid_argument("bad observed arena");
            const auto one = context == 262144 ? short_taken[r] : deep_taken[r] - deep.state + g.state;
            p.replicated[r] = arena - Amount{kRoomReserve} - one - (slots - 1) * g.state;
            p.striped[r] = p.replicated[r] + slots * (g.packed - p.striped_pack);
            p.with_costs[r] = p.striped[r] - p.tables - p.staging - p.writable_tails;
        }
        return p;
    }
};

// Physical resident admission requires separate measurements for fixed workspace,
// worst-case in-flight transfers and host pressure. Absence of either is a veto.
struct PeakEvidence {
    Ranks extra{}, peaks{};
    Amount host_needed{}, host_available{};
    bool verified = false;
};
inline bool sufficient(const Projection& p, Amount arena, const PeakEvidence& e) {
    if (!e.verified || e.host_needed <= 0 || e.host_available < e.host_needed ||
        arena <= Amount{kRoomReserve} || arena > 32LL * 1024 * MiB) return false;
    for (size_t r = 0; r < kCards; ++r) {
        if (e.extra[r] < 0 || e.extra[r] > p.with_costs[r] || e.peaks[r] <= 0 ||
            e.peaks[r] > arena - Amount{kRoomReserve}) return false;
    }
    return true;
}
}  // namespace vegajet::hy41::slots
