// SPDX-License-Identifier: AGPL-3.0-only
// Drafts copied from the text itself, without the draft model: the end of the text (at least kCopyMin tokens) was seen before, so what followed there is offered.
// The verify pass decides every token, so this changes the speed and never the text. Rule fixed by lane ffn before the texts existed (ffn/work/verify/match_judge.py).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
namespace vegajet::hy41 {
constexpr uint32_t kCopyMin = 5, kCopyMax = 16;
// Longest match (counted up to kCopyMax) of the end of t[0..n-1] with an earlier place, the latest one of equal length. Writes `want` drafts to d, returns the
// length of the match, 0 if it is shorter than kCopyMin. A place close to the end runs into the drafts themselves: a repeating pattern goes on.
inline uint32_t copy_drafts(const std::vector<uint32_t>& t, uint32_t want, uint32_t* d) {
    const size_t n = t.size();
    uint32_t best = 0; size_t at = 0;
    for (size_t p = n < 2u ? 0u : n - 1u; p-- > 0u && best < kCopyMax;) {
        if (t[p] != t[n - 1u]) continue;
        uint32_t l = 1;
        while (l < kCopyMax && l <= p && t[p - l] == t[n - 1u - l]) ++l;
        if (l > best) best = l, at = p;
    }
    if (best < kCopyMin) return 0u;
    for (uint32_t i = 0; i < want; ++i) { const size_t q = at + 1u + i; d[i] = q < n ? t[q] : d[q - n]; }
    return best;
}
}  // namespace vegajet::hy41
