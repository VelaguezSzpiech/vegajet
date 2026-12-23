// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <algorithm>
#include <charconv>
#include <cstring>
#include <vector>
#include "ops/kernels/q4/q4_abi.hpp"

namespace vegajet::q4 {
inline uint32_t draft_vocab_limit(const char* text) {
    if (!text) return 98304;
    uint32_t n = 0;
    const auto end = text + std::strlen(text);
    const auto result = std::from_chars(text, end, n);
    return result.ec == std::errc{} && result.ptr == end && n <= kVocab ? n : 0;
}

// The full Q6K head breaks ties by rank, then workgroup, then the four
// original wave strides (each split into four consecutive slices). Pack
// in that same traversal order on both sides of the repartition.
template<class F> inline void visit_head_rows(uint32_t count, F visit) {
    const uint32_t chunk = (count + 63) / 64;
    for (uint32_t base = 0; base < count; base += chunk)
        for (uint32_t w = 0; w < 4; ++w)
            for (uint32_t i = base + w; i < std::min(base + chunk, count); i += 4) visit(i);
}

inline std::vector<uint32_t> draft_head_rows(uint32_t rank, uint32_t ranks, uint32_t limit) {
    constexpr uint32_t tail = 248000;
    const uint32_t prefix = (limit + 31u) & ~31u;
    if (prefix >= tail) return {}; // alias the full head
    std::vector<uint32_t> order;
    order.reserve(prefix + kVocab - tail);
    for (uint32_t r = 0; r < ranks; ++r) {
        const auto src = make_shard(r, ranks);
        visit_head_rows(src.voc, [&](uint32_t i) {
            const uint32_t id = src.voc0 + i;
            if (id < prefix || id >= tail) order.push_back(id);
        });
    }
    const auto dst = make_shard(rank, ranks, uint32_t(order.size()));
    std::vector<uint32_t> rows(dst.voc);
    uint32_t pos = dst.voc0;
    visit_head_rows(dst.voc, [&](uint32_t i) { rows[i] = order[pos++]; });
    return rows;
}
} // namespace vegajet::q4
