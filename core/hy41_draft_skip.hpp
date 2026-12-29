// SPDX-License-Identifier: AGPL-3.0-only
// Slots of the draft step that nobody will use are not computed (vj_hy41_draft_skip.hip, arm +skip).
// The host takes drafts as long as the product of their confidences stays at or above a limit (rows_for in core/hy41_row_steps.hpp). The launch that writes confidence m
// does the same multiplications in the same order with the same float, which the host puts into the arguments of the step (0: all slots are used).
// If the product is below the limit behind slot m, slots m + 1 .. are not needed: it writes stop = m + 1 and, for those slots, the token kDraftSkipped and confidence 0.
// Slot 0 always runs and always writes the stop word, so nothing of an earlier step is ever read. All launches of a slot are behind the launch that decided about it.
// Every card decides from its own confidence; the three have the same bits (the host compares them). If they ever differed, a card would wait for lines in vain,
// set its status word after 0.2 s, and the program ends.
// "Skipped" and "lost" are two things: a lost line sets the status word. A skipped slot has status 0 and kDraftSkipped, which is no token of the vocabulary, and is accepted
// only behind the slot at which the host's own product is below the limit (draft_slots_ok). A computed slot must hold a token of the vocabulary.
#pragma once
#include "core/hy41_draft_duo.hpp"
#include "core/hy41_layout.hpp"
namespace vegajet::hy41::draft {
constexpr uint32_t kDraftSkipped = 0xfffffffeu, kDraftStopAt = 64u, kDraftSlots = 3u;       // the stop word has a line of its own in the status buffer
static_assert(kDraftSkipped >= kVocab && kDraftStopAt + 4u <= kDraftStatusBytes);
template <class T> struct DraftGatedKA { T a; uint64_t stop; uint32_t slot, pad; };          // the launch does nothing when *stop <= slot
struct DraftStopKA { DraftBoundConfKA a; uint64_t stop, picked; float limit; uint32_t slot; };   // a.c.c: place of confidence `slot`, the earlier ones right before it
static_assert(sizeof(DraftStopKA) == 136);
// Slots that the cards compute for these confidences, 1 .. n.
inline uint32_t draft_slots_needed(const float* conf, uint32_t n, float limit) { float p = 1.0f; for (uint32_t m = 0; m + 1u < n; ++m) if (!((p *= conf[m]) >= limit)) return m + 1u; return n; }
inline bool draft_slots_ok(const uint32_t* token, const float* conf, uint32_t n, float limit) {
    const uint32_t have = draft_slots_needed(conf, n, limit);
    for (uint32_t m = 0; m < n; ++m) if (m < have ? token[m] >= kVocab : token[m] != kDraftSkipped || conf[m] != 0.0f) return false;
    return true;
}
}  // namespace vegajet::hy41::draft
