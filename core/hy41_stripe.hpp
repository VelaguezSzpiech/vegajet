// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hy41_attn_layout.hpp"
namespace vegajet::hy41::stripe {
constexpr uint32_t kPerHead = 172, kHeads = 11, kGroups = 8;
static_assert(sizeof(AttnPartial) == (3*kPerHead-2)*sizeof(float));
static_assert(head_range(0,0).count == kHeads && head_range(0,1).count == kHeads && head_range(0,2).count == 10);
constexpr uint64_t kList = attn::kPick*sizeof(Cell), kPart = kHeads*kPerHead*sizeof(Cell);
constexpr uint64_t kBytes = kInboxBytes + 2*kCards*(kList+kPart);
constexpr uint64_t candidates(unsigned tag, unsigned src) { return kInboxBytes + ((tag&1)*kCards+src)*kList; }
constexpr uint64_t partials(unsigned tag, unsigned src) { return kInboxBytes + 2*kCards*kList + ((tag&1)*kCards+src)*kPart; }
static_assert(partials(1,2)+kPart == kBytes);
struct Score {
    uint64_t qh, cache, sel, dst[3]; // dst[d] is the start of this source's 11-head section on d
    uint64_t status, scan_status;
    uint32_t pos, card, tag, tiles;
};
struct Values {
    uint64_t src[3], sinks, v_b, gate, o, status; // all weight and output pointers already offset to local heads
    uint32_t tag, groups;
};
static_assert(sizeof(Score)==80 && sizeof(Values)==72);
} // namespace vegajet::hy41::stripe
