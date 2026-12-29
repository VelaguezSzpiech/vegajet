// SPDX-License-Identifier: AGPL-3.0-only
// One exchange of the draft step with the norm behind it in the same launch (vj_hy41_draft_site.hip). It replaces
//   ar_cell + normFv            x = sum over the cards; p = rms(x) * w_post; r = p + residual; out = rms(r) * w_next; residual = r
//   ar_cell + normv (add)       x = sum over the cards; r = x + residual; out = rms(r) * w_next; residual = r (or stays, residual_out = 0)
// bit for bit, for three rows of kDim values. x itself keeps the card's own part: nobody reads the sum later.
// Every 256 columns have a card that adds (draft_site_hub): the others send it their part, it adds in card order and sends the sum to both. Card 1 never adds, so its
// slow link carries each value once per direction instead of twice.
// Lines (core/hy41_line.hpp): wave w = 4 * row + c owns lines 64 w .. 64 w + 51 of a bank. Lane l holds quarter l % 4 of the lines l / 4 + 16 k, k = 0..2: its own four
// values 4 * (64 c + l) + 1024 k + i. The last word of a line is the check, so the value there (lane 4 g + 3, i = 3, number 3 g + k) goes to the lines 48..51.
// The lines lie behind the cells of the small exchanges in the same half of the inbox: the two never share memory.
#pragma once
#include "core/hy41_draft_gpu.hpp"
#include "core/hy41_line.hpp"
namespace vegajet::hy41::draft {
constexpr uint32_t kDraftSiteRows = 3u, kDraftSiteWaves = 4u * kDraftSiteRows, kDraftSiteThreads = 64u * kDraftSiteWaves, kDraftSiteGroups = 2u;    // group 0 sends and adds, group 1 takes the sums and norms
constexpr uint32_t kDraftSiteLines = 52u, kDraftSiteSpare = 48u, kDraftSiteWaveBytes = 64u * kLineBytes;
constexpr uint64_t kDraftSiteAt = 65536u, kDraftSiteBytes = uint64_t(kDraftSiteWaves) * kDraftSiteWaveBytes;
static_assert(uint64_t(kDraftSiteRows) * kDim / 3u * 16u <= kDraftSiteAt && kDraftSiteAt + kDraftSiteBytes <= uint64_t(kDraftSumCells) * 16u && kDim == 3072u);
static_assert((kDraftSiteLines - kDraftSiteSpare) * kLineValues >= kDraftSiteSpare);
struct DraftSiteKA {
    uint64_t x, residual, w_post, w_next, out, residual_out, status;      // w_post 0: no norm of the sum; residual_out: residual or 0
    uint64_t tx[kCards], rx[kCards];                                      // the lines of this exchange on the peers / in the own inbox; own card 0
    uint32_t rows, tag, card, pad;
};
static_assert(sizeof(DraftSiteKA) == 120);
HY41_HD constexpr uint32_t draft_site_hub(uint32_t c) { return c < 2u ? 0u : 2u; }
HY41_HD constexpr uint32_t draft_site_sum_tag(uint32_t tag) { return tag | 0x10000u; }     // exchange tags stay below 65536
HY41_HD constexpr uint64_t draft_site_addr(uint64_t inbox, uint32_t source, uint32_t bank) { return draft_cell_addr(inbox, source, bank, 0u) + kDraftSiteAt; }
}  // namespace vegajet::hy41::draft
