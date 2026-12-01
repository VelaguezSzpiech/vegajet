// SPDX-License-Identifier: AGPL-3.0-only
// Shared synthetic SlimSpec fixtures for VJ-303: a deterministic 8-cycle target and a
// hand-set "copy" head whose weights are exactly the target's transition, so acceptance
// on the mock engine is 1.0 without any training run.
#pragma once

#include "core/draft_sidecar.hpp"
#include "core/slim_head.hpp"

#include <cstdint>
#include <vector>

namespace vj303 {

namespace draft = vegajet::draft;

constexpr uint32_t kCycle = 8;   // target period
constexpr uint32_t kVocab = 16;  // small vocabulary, tokens 1..8 are used
constexpr uint32_t kHidden = 16; // d = f = r = V on purpose: the operands stay readable
constexpr uint32_t kPositions = 4;

inline int32_t cycle_next(int32_t t) {
    return static_cast<int32_t>((static_cast<uint32_t>(t) % kCycle) + 1u);
}
inline int32_t cycle_at(int32_t last, uint32_t p) {
    int32_t t = last;
    for (uint32_t i = 0; i < p; ++i)
        t = cycle_next(t);
    return t;
}

inline draft::SlimHeadSpec geometry(uint32_t positions = kPositions) {
    draft::SlimHeadSpec s;
    s.hidden = kHidden;
    s.ffn = kHidden;
    s.rank = kHidden;
    s.vocab = kVocab;
    s.positions = positions;
    return s;
}

// w1 = w2 = I, u[j][i] = kCopyScale for j == next(i). silu(1) = 0.731 keeps the one-hot
// orientation, and the 8.0 scale makes the winning softmax row ~0.995, above p_min.
constexpr float kCopyScale = 8.0f;

inline draft::Sidecar copy_head(uint32_t positions = kPositions) {
    draft::Sidecar s;
    s.spec = geometry(positions);
    s.w1.assign(static_cast<size_t>(s.spec.ffn) * s.spec.hidden, 0.f);
    for (uint32_t i = 0; i < s.spec.hidden; ++i)
        s.w1[static_cast<size_t>(i) * s.spec.hidden + i] = 1.f;
    s.w2.assign(static_cast<size_t>(s.spec.rank) * s.spec.ffn, 0.f);
    for (uint32_t i = 0; i < s.spec.ffn; ++i)
        s.w2[static_cast<size_t>(i) * s.spec.ffn + i] = 1.f;
    s.u.assign(static_cast<size_t>(s.spec.vocab) * s.spec.rank, 0.f);
    for (uint32_t i = 0; i < kVocab; ++i)
        s.u[static_cast<size_t>((i % kCycle) + 1u) * s.spec.rank + i] = kCopyScale;
    return s;
}

// All-zero operands: uniform logits, confidence 1/V, so the p_min gate drops every draft.
inline draft::Sidecar flat_head(uint32_t positions = kPositions) {
    draft::Sidecar s;
    s.spec = geometry(positions);
    s.w1.assign(static_cast<size_t>(s.spec.ffn) * s.spec.hidden, 0.f);
    s.w2.assign(static_cast<size_t>(s.spec.rank) * s.spec.ffn, 0.f);
    s.u.assign(static_cast<size_t>(s.spec.vocab) * s.spec.rank, 0.f);
    return s;
}

// Hidden row p is the one-hot of the token that precedes position p, given `last`
// (ctx.back() when `draft` is empty, else the last in-cycle draft token). That is the
// contract the frozen engine's draft hook will satisfy with real hidden states.
inline std::vector<float> cycle_hidden(const std::vector<int32_t>& ctx, const std::vector<int32_t>& draft,
                                       uint32_t rows) {
    std::vector<float> h(static_cast<size_t>(rows) * kHidden, 0.f);
    if (ctx.empty()) return h;
    const int32_t last = draft.empty() ? ctx.back() : draft.back();
    for (uint32_t p = 0; p < rows; ++p) {
        const int32_t t = cycle_at(last, p);
        if (t >= 0 && static_cast<uint32_t>(t) < kHidden) h[static_cast<size_t>(p) * kHidden + t] = 1.f;
    }
    return h;
}

} // namespace vj303
