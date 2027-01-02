// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "capacity.hpp"

#include <cstring>
#include <span>
#include <vector>

namespace vegajet::hy41::slots {
using Bytes = std::vector<uint8_t>;
using Input = std::span<const uint8_t>;
using Output = std::span<uint8_t>;

// Byte-for-byte transfer of selected token lanes from a packed pool. The Q5
// high-bit plane shares one byte across two latent values and four positions.
// This matches vj_hy41_far_pack, including the scales for all nine groups.
inline void copy_lanes(Output dst, Input src, far::Format fmt, unsigned lo, unsigned hi) {
    if ((fmt != far::kFar5 && fmt != far::kFar8) || lo >= hi || hi > kPool ||
        dst.size() != far::record(fmt) || src.size() != dst.size())
        throw std::invalid_argument("invalid packed lane slice");
    if (lo == 0 && hi == kPool) {
        std::memmove(dst.data(), src.data(), dst.size());
        return;
    }
    const auto merge = [&](size_t i, uint8_t bits) {
        dst[i] = uint8_t((dst[i] & ~bits) | (src[i] & bits));
    };
    if (fmt == far::kFar5) {
        const unsigned mask = ((1u << (hi - lo)) - 1) << lo;
        const unsigned nibbles = (1u << (4 * hi)) - (1u << (4 * lo));
        for (size_t i = 0; i < kKvRank; ++i) {
            merge(2 * i, uint8_t(nibbles));
            merge(2 * i + 1, uint8_t(nibbles >> 8));
        }
        for (size_t i = 0; i < kKvRank / 2; ++i)
            merge(2 * kKvRank + i, uint8_t(mask | (mask << 4)));
    }
    const auto base = fmt == far::kFar8 ? 0u : far::rotary_at(fmt);
    for (size_t i = base; i < far::body(fmt); i += kPool)
        for (size_t lane = lo; lane < hi; ++lane) dst[i + lane] = src[i + lane];
    for (size_t i = far::body(fmt); i < dst.size(); i += 2 * kPool)
        std::memmove(dst.data() + i + 2 * lo, src.data() + i + 2 * lo, 2 * (hi - lo));
}

// Sparse far indices passed to the store are relative to the first packed pool.
// All arithmetic below is index-only. No conversion or reduction of target values.
struct Placement {
    uint32_t owner;  // kCards = replicated
    uint32_t local_pool;
};
inline Placement locate(uint32_t pool, uint32_t page_pools, uint32_t hot_pools) {
    if (page_pools == 0 || hot_pools % page_pools)
        throw std::invalid_argument("unaligned hot prefix");
    if (pool < hot_pools) return {kCards, pool};
    const uint32_t offset = pool - hot_pools, page = offset / page_pools;
    return {page % kCards, hot_pools + (page / kCards) * page_pools + offset % page_pools};
}

// Position-tagged sliding ring. Truncation does not resurrect overwritten rows.
// Callers must replay when the required history no longer fits the native ring.
class Window {
    static constexpr uint32_t invalid = UINT32_MAX;
    Bytes data_ = Bytes(kWindowRing * kCacheRowBytes);
    std::array<uint32_t, kWindowRing> positions_;
    uint32_t end_ = 0;

public:
    Window() { positions_.fill(invalid); }
    void append(Input row) {
        if (row.size() != kCacheRowBytes || end_ >= kMaxContext)
            throw std::invalid_argument("invalid window row");
        const auto i = end_ % kWindowRing;
        std::memmove(data_.data() + i * row.size(), row.data(), row.size());
        positions_[i] = end_++;
    }
    Input at(uint32_t pos) const {
        if (pos >= end_ || end_ - pos > kWindow || positions_[pos % kWindowRing] != pos)
            throw std::out_of_range("row outside active attention window");
        return Input(data_).subspan((pos % kWindowRing) * kCacheRowBytes, kCacheRowBytes);
    }
    bool rewind(uint32_t to) {
        if (to > end_) return false;
        for (uint32_t pos = to - std::min(to, kWindow); pos < to; ++pos)
            if (positions_[pos % kWindowRing] != pos) return false;
        // A shorter branch may retain old bytes, but a position must be rewritten
        // before it re-enters [0, end_).
        end_ = to;
        return true;
    }
    uint32_t size() const { return end_; }
};
}  // namespace vegajet::hy41::slots
