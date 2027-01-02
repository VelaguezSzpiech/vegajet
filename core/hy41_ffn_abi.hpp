// SPDX-License-Identifier: AGPL-3.0-only
// Arguments of the fused kernels of the MoE half (lane ffn): ops/kernels/vj_hy41_ffn_in.hip, vj_hy41_site.hip. Host side: core/hy41_ffn.hpp.
#pragma once
#include "core/hy41_layout.hpp"
#include <cstddef>
#include "ops/kernels/hy41/vj_hy41_q8_abi.hpp"

namespace vegajet::hy41 {
// All products of the normed ffn input in one launch: shared gate/up with SwiGLU, routed_down, router. The last group that finishes router rows
// then chooses the 16 experts, so no launch waits for the logits. `done` is a u32 that is 0 between launches (the last group clears it).
// The first 200 bytes are a Q8Args with at most three segments, so the kernel reads its share with one load; the fourth holds addresses here.
struct alignas(8) FfnInKA {
    Q8Seg s[3];                          // the router, F32, is the last segment; its y holds the logits
    uint64_t bias, ids, w, slots, gate, up;   // slots 0 or ExpertSlot[16]
    uint32_t nseg, abi;
    uint64_t down, done;
    uint32_t gate_stride, up_stride, down_stride, router_groups;   // 0 groups: no choice here
    float scale;
    uint32_t pad;
#ifdef __HIPCC__
    __host__ __device__
#endif
    operator Q8Args() const { Q8Args q; __builtin_memcpy(&q, this, sizeof q); return q; }
};
static_assert(sizeof(Q8Args) == 200 && offsetof(FfnInKA, nseg) == offsetof(Q8Args, nseg) && offsetof(FfnInKA, abi) == offsetof(Q8Args, abi));
static_assert(sizeof(FfnInKA) == 240);
struct FfnInLogKA {                      // vj_hy41_ffn_early_log: the same work with clocks, layout of core/hy41_split_abi.hpp
    FfnInKA a; uint64_t log;
#ifdef __HIPCC__
    __host__ __device__
#endif
    operator Q8Args() const { return a; }
};
static_assert(sizeof(FfnInLogKA) == 248);

// vj_hy41_hc_site with mixes 8 on several groups that meet once: all sums that the site needs are linear or quadratic in x and y, so one
// exchange of kSiteSums values between the groups gives every scalar. sync: Cell[groups][kSiteCells], ordinary card memory.
constexpr uint32_t kSiteThreads = 128, kSiteSums = 32, kSiteCells = 11, kSiteGroups = kCells / kSiteThreads;
constexpr uint64_t kSiteSyncBytes = uint64_t(kSiteGroups) * kSiteCells * 16u;
struct SiteKA {
    HcSiteKA s;                          // M = 1, mixes = 8, partial may be 0
    uint64_t sync;
    uint32_t tag, pad;                   // 1..65535, another one than the last site launch on this sync area
};
// Measuring copy vj_hy41_site4_log (arm form @sitelog): the same work, times of the card's 25 MHz clock into log[group][kSiteLogWords]:
// 0 begins, 1 cells to both peers issued, 2 first weights here, 3 all own values here, 4 starts to wait, 5 first poll answered,
// 6 + 2 wave + p: every cell of peer p (0, 1 in card order) seen by that wave, 10 group sums sent, 11 sums of all groups here, 12 last store issued,
// 13 last store confirmed, 14 polls of wave 0 (a count), 15 unused.
constexpr uint32_t kSiteLogWords = 16, kSiteLogSites = 96;
constexpr uint64_t kSiteLogBytes = uint64_t(kSiteLogSites) * kSiteGroups * kSiteLogWords * 8u;
// vj_hy41_site4_send[_log]: site4 with two teams of kSiteThreads per group, and behind the kSiteGroups mixing groups those that only send this card's cells
// to the peers (arm form @send).
constexpr uint32_t kSiteSendGroups = kSiteGroups + kSiteGroups / 2u;
// vj_hy41_site4_rows[64]: 1..4 rows of a verify step in one launch, kSiteSendGroups groups per row; sync has kSiteSyncBytes per row. Row r of every buffer:
HY41_HD constexpr SiteKA site_row_args(SiteKA k, uint32_t r) {
    for (uint32_t p = 0; p < kCards; ++p) {
        k.s.ex.tx[p] += k.s.ex.tx[p] ? uint64_t(r) * kCells * sizeof(Cell) : 0u;
        k.s.ex.rx[p] += k.s.ex.rx[p] ? uint64_t(r) * kCells * sizeof(Cell) : 0u;
    }
    k.s.partial += uint64_t(r) * kDim * 4u, k.s.streams += uint64_t(r) * kWide * 4u, k.s.post += uint64_t(r) * 16u, k.s.out += uint64_t(r) * kDim * 4u;
    k.sync += uint64_t(r) * kSiteSyncBytes;
    return k;
}
constexpr uint32_t kSiteRowsMax = 4u;
constexpr uint64_t kSiteRowsLineAt = uint64_t(kSiteRowsMax) * kCells * sizeof(Cell);   // lines of row r lie in row 4 + r of the half box, its cells in row r
// vj_hy41_site4_rows64_relay: the card that adds up the 64 columns of a wave, and the tag of its sums (no tag of an exchange, those end at 65535).
HY41_HD constexpr uint32_t site_hub(uint32_t wave) { return wave < kCells / 128u ? 0u : 2u; }
// vj_hy41_site4_send64_mix: only these waves of columns have an adding card, the others go directly to both peers. Both waves of a mixing group alike.
constexpr uint32_t kSiteNoHub = 3u, kSiteMixWaves = 2u;
HY41_HD constexpr uint32_t site_mix_hub(uint32_t wave) { return wave < kSiteMixWaves ? 0u : wave >= kCells / 64u - kSiteMixWaves ? 2u : kSiteNoHub; }
HY41_HD constexpr uint32_t site_sum_tag(uint32_t tag) { return tag | 0x10000u; }
constexpr uint32_t kSiteRelayFrom = 2u;                                                // with one row the second trip costs what the bytes save
static_assert(2u * kSiteRowsMax <= kRows);
struct SiteLogKA { SiteKA a; uint64_t log; };
static_assert(sizeof(SiteLogKA) == 176);
static_assert(sizeof(SiteKA) == 168 && kSiteGroups * kSiteThreads == kCells && kSiteCells * 3u >= kSiteSums);

// Balanced split (lane balance): every card has its rows of [router | routed_down], mine = these values one after the other. One group sends
// them, takes those of the two peers, writes the whole u and chooses the experts: gather and top 16 in one launch. Cells and tags as GatherKA.
struct PickKA {
    uint64_t tx[2], rx[2];               // the two peers in card order; all 0: one card, mine is everything
    uint64_t status, mine, u, bias, ids, w, slots, gate, up, down;
    uint32_t gate_stride, up_stride, down_stride;
    float scale;
    uint32_t card, tag;
    uint16_t router_begin[kCards], router_count[kCards], u_begin[kCards], u_count[kCards];   // rows of each card
};
constexpr uint32_t kPickThreads = 256;   // cells of one card: at most this many
static_assert(sizeof(PickKA) == 160);
}  // namespace vegajet::hy41
