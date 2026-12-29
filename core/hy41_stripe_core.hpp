// SPDX-License-Identifier: AGPL-3.0-only
// Striped sparse attention: this card's share of the selected positions for all 32 heads, sent to the cards that own the heads.
// Replaces vj_hy41_stripe_score (32 groups, every wave through the whole list): 16 positions per tile, read once for four heads; nobody waits,
// the last tile of a head group folds and sends. How many pools this card holds is only known on the card, so the grid is fixed and each group
// derives its part. Same cells, same status codes, same consumer (vj_hy41_stripe_values).
#pragma once
#include "core/hy41_beside.hpp"
#include "core/hy41_stripe.hpp"
#include "core/hy41_step.hpp"
#include <cstring>
namespace vegajet::hy41 {
constexpr uint32_t kStripeHeads = 32u, kStripeChunks = kStripeHeads / kBesideHeads, kStripeRows = 22u, kStripeGroups = kStripeChunks * kStripeRows;   // 176 of 180 places (3 groups per CU)
struct StripeCoreKA { stripe::Score s; uint64_t tmp, done; };
static_assert(uint64_t(kStripeHeads) * kStripeRows * kBesideStride * 4u <= kBesideTmpBytes && kStripeChunks * 4u <= kBesideDoneBytes && kStripeRows <= 64u);
static_assert(kBesideStride == 3u * stripe::kPerHead);
inline bool stripe_core_launch(const Launch& score, uint64_t tmp, uint64_t done, Launch& out) {
    StripeCoreKA a{};
    if (!score.kernel || std::strcmp(score.kernel, "vj_hy41_stripe_score") || score.bytes != sizeof a.s || score.gx != 32u || score.gy != 1u || !tmp || !done) return false;
    std::memcpy(&a.s, score.ka, sizeof a.s);
    a.tmp = tmp; a.done = done;
    out = score;
    out.kernel = "vj_hy41_stripe_core"; out.gx = kStripeGroups; out.block = 256u; out.bytes = sizeof a;
    std::memcpy(out.ka, &a, sizeof a);
    return true;
}
// The launch it replaces, for an address check by the existing rule of vj_hy41_stripe_score plus the two buffers of its own.
template <class Need> inline bool stripe_core_spans(const Launch& x, Launch& score, Need need) {
    StripeCoreKA a;
    if (!x.kernel || std::strcmp(x.kernel, "vj_hy41_stripe_core") || x.bytes != sizeof a || x.gx != kStripeGroups || x.gy != 1u || x.block != 256u) return false;
    std::memcpy(&a, x.ka, sizeof a);
    if (!need(a.tmp, uint64_t(kStripeHeads) * kStripeRows * kBesideStride * 4u, "tmp") || !need(a.done, kStripeChunks * 4ull, "done")) return false;
    score = x; score.kernel = "vj_hy41_stripe_score"; score.gx = 32u; score.block = 512u; score.bytes = sizeof a.s;
    std::memcpy(score.ka, &a.s, sizeof a.s);
    return true;
}
}  // namespace vegajet::hy41
