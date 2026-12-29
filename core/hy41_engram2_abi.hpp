// SPDX-License-Identifier: AGPL-3.0-only
// Arm switch engram2: the Engram layers with the key/value product split over the cards and one launch for close + engram + attention site.
//   vj_hy41_site_en_kv   this card's columns of ekv = en_kv . rn, as cells into the Engram boxes of the peers and one of its own
//   vj_hy41_site_en_mix  takes the cells; everything that needs no stream: three vectors per column and 60 sums per group
//   vj_hy41_site_engram  vj_hy41_site4_send64 with the Engram update between the two halves of the site
// Row 1024 m + j of the product (m 0..14, j 0..1023) is value m % 3 of cell (m / 3) * 1024 + j. A card owns whole units of 64 columns j.
#pragma once
#include "core/hy41_ffn_abi.hpp"
#include "core/hy41_step_abi.hpp"
namespace vegajet::hy41 {
constexpr uint32_t kEn2Cols = 1024u, kEn2Units = kEn2Cols / 64u, kEn2Cells = 5u * kEn2Cols, kEn2Waves = 8u, kEn2Recs = 24u;
// Card 1 sits behind the slow slot and has least to send.
HY41_HD constexpr uint32_t en2_first(uint32_t card) { return card == 0u ? 0u : card == 1u ? 6u : card == 2u ? 10u : kEn2Units; }
HY41_HD constexpr uint32_t en2_owner(uint32_t unit) { return unit < en2_first(1u) ? 0u : unit < en2_first(2u) ? 1u : 2u; }
constexpr uint64_t kEn2BoxBytes = uint64_t(kEn2Cells) * sizeof(Cell), kEn2Step = kEngramBox / 4u;   // kEn2Step: a module's box in the inbox
static_assert(kEn2BoxBytes <= kEn2Step && 3u * kEn2Cols == kDim);
struct En2KvKA {
    uint64_t w, x, own;                  // q8s tiles of en_kv, rn, own cells
    uint64_t tx[kCards];                 // box of this module on the peers, own entry 0
    uint32_t card, tag, ahead, pad;      // ahead, right behind the tag (host only): exchanges between this launch and the one whose tag it carries
};
// mix: 7 planes of 1024 x 4 floats: value f = 0..26 of column j in plane f / 4, word f % 4 (f = 3 c + i: K'_c, 12 + 3 c + i: t'_c, 24 + i: s'), then sums[8][60].
constexpr uint32_t kEn2Planes = 7u, kEn2MixSums = 60u, kEn2MixGroups = 8u;
constexpr uint64_t kEn2SumsAt = uint64_t(kEn2Planes) * kEn2Cols * 16u, kEn2MixBytes = kEn2SumsAt + uint64_t(kEn2MixGroups) * kEn2MixSums * 4u;
// Sums of the mix: |k_c|^2, |v|^2, |s'|^2, <s', t'_c>, <t'_c, t'_d> (c <= d), sum_c <fn_mc, t'_c> at H + m, <fn_mc, s'> at F + 4 m + c
enum En2Sum : uint32_t { kEn2KK = 0, kEn2VV = 4, kEn2SS = 5, kEn2ST = 6, kEn2TT = 10, kEn2H = 20, kEn2F = 28 };
struct En2MixKA {
    uint64_t box[kCards];                // cells of every card, the own ones in own memory
    uint64_t kv_b, gate, scale, gamma, fn, mix, status;     // fn packed as for site4
    uint32_t tag, ahead;
};
// Sums of the site behind the 32 of site4: <x_c, K'_c> at 32, <x_c, s'> at 36, <x_c, t'_d> + <x_d, t'_c> (once for c = d) at 40, <yg, K'_c> at 50,
// <yg, t'_c> at 54, <yg, s'> at 58
constexpr uint32_t kEn2SiteCells = 20u;
constexpr uint64_t kEn2SyncBytes = uint64_t(kSiteGroups) * kEn2SiteCells * 16u;
struct En2SiteKA { SiteKA s; uint64_t mix; };                // s.sync has kEn2SyncBytes and belongs to this kernel alone
// Arm switch engram3: the split product as in engram2, and the additions of the base arm in their old order: vj_hy41_site_engram_x does close, mixing and site in one
// launch and its groups meet three times, because each sum needs the result of the one before: |y|^2, then the gates over the closed streams, then the site over the
// mixed ones. sync: 32 cells |y|^2 and the lengths of keys and value (two a wave), 48 cells |x_c|^2 and gates (three a wave), 48 cells of the site (six a group).
struct En3SiteKA { SiteKA s; uint64_t box[kCards], kv_b, gate, scale, gamma; };      // s as in En2SiteKA; box, kv_b, gate, scale, gamma as in En2MixKA
constexpr uint32_t kEn3Groups = 2u * kSiteGroups, kEn3First = 32u, kEn3Second = 48u, kEn3Third = 48u, kEn3Sums = 18u;      // groups 0..7 mix, 8..15 send
static_assert(uint64_t(kEn3First + kEn3Second + kEn3Third) * 16u <= kEn2SyncBytes && sizeof(En3SiteKA) == 224);
static_assert(sizeof(En2KvKA) == 64 && sizeof(En2MixKA) == 88 && sizeof(En2SiteKA) == 176);
}  // namespace vegajet::hy41
