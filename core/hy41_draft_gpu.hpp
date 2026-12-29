// SPDX-License-Identifier: AGPL-3.0-only
// GPU arguments of the draft step collectives and embedding lookup (vj_hy41_draft_ex.hip).
// CPU tests call the same helper functions in core/hy41_draft_ex_math.hpp.
#pragma once
#include "core/hy41_draft.hpp"

namespace vegajet::hy41::draft {

// One card's exchange inbox holds [source card][tag & 1][line]. A line is 64 bytes: 15 values and one
// check word over all 60 payload bytes plus the fresh tag (identical arithmetic to split's
// core/hy41_line.hpp). Every exchange carries a fresh tag, so a stale line is never accepted.
constexpr uint32_t kDraftLineValues = 15u, kDraftLineBytes = 64u, kDraftLineTag = 0x9E3779B1u;
struct alignas(64) DraftLine { uint32_t v[kDraftLineValues], check; };
static_assert(sizeof(DraftLine) == kDraftLineBytes);
HY41_HD constexpr uint32_t draft_line_mix(uint32_t h, uint32_t w) { h = (h ^ w) * 0xCC9E2D51u; return h ^ (h >> 15); }
HY41_HD constexpr uint32_t draft_line_part(uint32_t quarter, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    uint32_t h = draft_line_mix(draft_line_mix(draft_line_mix(draft_line_mix(0x1B873593u * (2u * quarter + 1u), a), b), c), d);
    h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; return h ^ (h >> 16);
}
HY41_HD constexpr uint32_t draft_line_tag(uint32_t tag) { return tag * kDraftLineTag; }
HY41_HD constexpr uint32_t draft_line_check(const uint32_t* v, uint32_t tag) {
    return draft_line_part(0u, v[0], v[1], v[2], v[3]) ^ draft_line_part(1u, v[4], v[5], v[6], v[7]) ^
           draft_line_part(2u, v[8], v[9], v[10], v[11]) ^ draft_line_part(3u, v[12], v[13], v[14], 0u) ^ draft_line_tag(tag);
}
constexpr uint32_t kDraftSumValues = kMaxDrafts * kDim; // 21504 floats max per exchange
constexpr uint32_t kDraftSumLines = (kDraftSumValues + kDraftLineValues - 1u) / kDraftLineValues; // 1434 lines
constexpr uint64_t kDraftLinePairBytes = uint64_t(2u) * kDraftSumLines * kDraftLineBytes;    // one source, both banks
constexpr uint64_t kDraftLineInboxBytes = uint64_t(kCards) * kDraftLinePairBytes;
// Old 16-byte cell layout retained for the cell-exchange arm (same inbox BO holds either layout).
constexpr uint32_t kDraftSumCells = kMaxDrafts * kDim / 3u;                 // 21504 floats = 7168 cells
constexpr uint64_t kDraftPairBytes = uint64_t(2u) * kDraftSumCells * 16u;    // one source, both banks
constexpr uint64_t kDraftInboxBytes = uint64_t(kCards) * kDraftPairBytes;
static_assert(kDraftLineInboxBytes <= kDraftInboxBytes);
constexpr uint32_t kDraftStatusBytes = 256;

// SumKA: values[i] = (((p0[i] + p1[i]) + p2[i]) [* scale]), card order 0,1,2, identical bits on all cards.
struct DraftSumKA {
    uint64_t values;                 // f32[n] this card's partial, overwritten by the sum
    uint64_t scale;                  // f32[1] to multiply afterwards, or 0
    uint64_t tx[kCards], rx[kCards]; // cells on peer (this card writes) / own inbox (peer writes here); own card 0
    uint64_t status;                 // u32: set to 1 when an exchange timed out
    uint32_t n, tag, card, pad;
};
// PickKA: best of parts[count] on all cards (ties to the lower id), written to picked[slot].
struct DraftPickKA {
    uint64_t parts;                  // Best[count] of this card
    uint64_t picked;                 // u32[m] slot results
    uint64_t tx[kCards], rx[kCards];
    uint64_t status;
    uint32_t count, slot, tag, card;
};
// EmbedKA: dst[0..kDim) = FP32 row of the target's Q8_0 token_embd row of token *slot ? picked[slot-1] : tok*.
struct DraftEmbedKA { uint64_t dst, picked, embd; uint32_t tok, slot, pad0, pad1; };
// CopyKA: words u32 from src to dst.
struct DraftCopyKA { uint64_t dst, src; uint32_t words, pad; };

static_assert(sizeof(DraftSumKA) == 88 && sizeof(DraftPickKA) == 88 && sizeof(DraftEmbedKA) == 40 && sizeof(DraftCopyKA) == 24);

// Bytes of one Q8_0 token embedding row (kDim / 32 blocks of 34 bytes).
constexpr uint32_t kEmbRowBytes = (kDim / 32u) * 34u;
static_assert(kEmbRowBytes == 3264u);
// Line address in an inbox BO: base + source region [source][bank] + line.
HY41_HD constexpr uint64_t draft_line_addr(uint64_t base, uint32_t source, uint32_t bank, uint32_t line) {
    return base + (uint64_t(source) * 2u + bank) * kDraftSumLines * kDraftLineBytes + uint64_t(line) * kDraftLineBytes;
}
// Cell address (old 16-byte exchange arm).
HY41_HD constexpr uint64_t draft_cell_addr(uint64_t base, uint32_t source, uint32_t bank, uint32_t cell) {
    return base + (uint64_t(source) * 2u + bank) * kDraftSumCells * 16u + uint64_t(cell) * 16u;
}

}  // namespace vegajet::hy41::draft
