// SPDX-License-Identifier: AGPL-3.0-only
// Expert down product for k = 1..4 rows (verify step): launch arguments, list of distinct experts, split activations, share of the work per wave.
//
// A lane is one output row, a wave a strip of 64 output rows; activations come from scalar registers. One group per compute unit.
// TASK: strip (24) x expert of the list, numbered strip first. Four waves on four SIMDs form a team; each takes a quarter (128) of this card's 512 columns of the
// same tasks at the same time: the quarters share cache lines, and one after the other each line came from card memory 2 to 3.5 times (simulator).
// A team takes the tasks whose first unit of cost falls into its share, so all get the same cost although experts serve 1 to 4 rows.
// Every wave stores one partial sum per task and row it serves. The last group of a strip adds them in the order of the one-row kernel; no group waits for another.
#pragma once
#include <stdint.h>
#include "ops/kernels/hy41/vj_hy41_exp_abi.hpp"

namespace vegajet::hy41 {
// VJ_DR_SMALL: groups of 512 threads, three on a compute unit (at most 40 vector registers) instead of one group of 1024.
#ifdef VJ_DR_SMALL
constexpr uint32_t kDrGroups = 180u, kDrWaves = 8u;
#else
constexpr uint32_t kDrGroups = 60u, kDrWaves = 16u;
#endif
constexpr uint32_t kDownRowsAbi = 0x44524f57u, kDrTeams = kDrWaves / 4u, kDrStrips = kDownUnits / 64u, kDrHalves = 4u, kDrMaxRows = 4u, kDrMaxExperts = 64u;
// List: counts = D | n2 << 8 | n3 << 16 | n4 << 24 (experts that serve at least 2, 3, 4 rows), rows = k, then D entries sorted by served rows, most first:
// {expert, row << 4 | slot of the first served row in byte 0, ...; unused bytes repeat byte 0}.
struct DownList { uint32_t counts, rows; uint32_t e[kDrMaxExperts][2]; };
static_assert(sizeof(DownList) == 520);
struct alignas(8) DownRowsKA {
    uint64_t w, list;
    uint64_t x;      // u32[64][32][16]: pair row * 16 + slot, 16 columns, 8 words hi and 8 words lo of split2(a * weight * boost)
    uint64_t boost;  // u32[64]: bit c = columns 16 c.. were multiplied by 65536
    uint64_t part;   // f32[24][64][4][64], scratch
    uint64_t done;   // u32[24], zero before the first launch; every launch leaves zeros
    uint64_t out;    // f32[k][y_step]
    uint32_t stride, y_step, rows, abi;
};
static_assert(sizeof(DownRowsKA) == 72);
constexpr uint64_t kDrX = 64ull * 2048u, kDrBoost = 256u, kDrPart = uint64_t(kDrStrips) * 64u * 4u * 256u;

// Cost of a task: decoding once per pass of at most two served rows, products per served row (vector instructions / 2 per 16 columns).
VJ_HY_FN constexpr uint32_t dr_decode(uint32_t fmt) { 
#ifdef VJ_DR_DECODE
    return VJ_DR_DECODE;
#else
    (void)fmt; return 11u;                                                 // both formats: rows/sweep.out (11, 20, 30, 45 tried)
#endif
}
constexpr uint32_t kDrPair = 10u;
struct DrPlan { uint32_t n[4], c[4], tasks, cost; };   // class i serves 4 - i rows: tasks per strip, cost per task
VJ_HY_FN constexpr DrPlan dr_plan(uint32_t counts, uint32_t fmt) {
    const uint32_t D = counts & 255u, n2 = (counts >> 8) & 255u, n3 = (counts >> 16) & 255u, n4 = counts >> 24;
    const uint32_t a = dr_decode(fmt);
    DrPlan p{{n4, n3 - n4, n2 - n3, D - n2}, {2u * a + 4u * kDrPair, 2u * a + 3u * kDrPair, a + 2u * kDrPair, a + kDrPair}, D, 0u};
    p.cost = p.n[0] * p.c[0] + p.n[1] * p.c[1] + p.n[2] * p.c[2] + p.n[3] * p.c[3];
    return p;
}
// First task whose cost begins at or after `share` of 240 shares of the whole launch, as strip and place in the strip. Ten shares are one strip, and the other
// divisors are constants of a class: no division at run time (the compiler makes one with a rounded reciprocal, which the check of the rounding refuses).
constexpr uint32_t kDrPart1 = kDrGroups * kDrTeams / kDrStrips;               // shares of one strip: 10, small groups 15
static_assert(kDrGroups * kDrTeams == kDrPart1 * kDrStrips);
struct DrAt { uint32_t strip, in; };
VJ_HY_FN constexpr DrAt dr_at(const DrPlan& p, uint32_t share) {
    const uint32_t s = share / kDrPart1;
    uint32_t rest = p.cost * (share - kDrPart1 * s) / kDrPart1, t = 0u;
#if defined(__clang__)
#pragma unroll
#endif
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t q = (rest + p.c[i] - 1u) / p.c[i];
        if (q <= p.n[i]) { t += q; break; }
        t += p.n[i], rest -= p.n[i] * p.c[i];
    }
    return t < p.tasks ? DrAt{s, t} : DrAt{s + 1u, 0u};
}
VJ_HY_FN constexpr uint32_t dr_first(const DrPlan& p, uint32_t share) { const DrAt a = dr_at(p, share); return a.strip * p.tasks + a.in; }

// Form VJ_DR_DEAL (vj_hy41_down_deal_*): every weight is decoded once for all its rows; a team is eight waves with an eighth of the columns (64) each, five teams have
// one strip together, and a table gives each team its tasks. Shares by the first unit of cost leave the busiest team up to 1.36 times the mean: it has only about four tasks. Here each class of tasks (4, 3, 2 rows)
// goes round the five teams; what is left over (0 to 4 of each class) and the tasks of one row, the smallest, go to the team with the least so far.
constexpr uint32_t kDealTeams = 5u, kDealKeys = 125u, kDealOnes = 20u;
#ifndef VJ_DEAL_GROUP_TEAMS
#define VJ_DEAL_GROUP_TEAMS 2u
#endif
constexpr uint32_t kDealWaves = 8u, kDealGroupTeams = VJ_DEAL_GROUP_TEAMS, kDealGroups = kDealTeams * kDrStrips / kDealGroupTeams;
constexpr uint64_t kDealPart = uint64_t(kDrStrips) * 64u * kDealWaves * 256u;                   // f32[24][64][8][64], in place of kDrPart
static_assert(kDealGroups * kDealGroupTeams == kDealTeams * kDrStrips);
struct Deal { uint64_t extra, ones; };                          // 3 bits each: team of the n-th task left over, team of the n-th task of one row (from 15 on every five)
struct Deals { Deal d[kDealKeys]; };
constexpr Deals make_deals(uint32_t decode, uint32_t row) {
    Deals r{};
    for (uint32_t k = 0; k < kDealKeys; ++k) {
        const uint32_t left[3] = {k / 25u, k / 5u % 5u, k % 5u};
        uint32_t load[kDealTeams] = {}, n = 0u;
        const auto give = [&](uint32_t cost) { uint32_t t = 0u; for (uint32_t i = 1; i < kDealTeams; ++i) if (load[i] < load[t]) t = i; load[t] += cost; return uint64_t(t); };
        for (uint32_t c = 0; c < 3u; ++c) for (uint32_t i = 0; i < left[c]; ++i) r.d[k].extra |= give(decode + (4u - c) * row) << (3u * n++);
        for (uint32_t i = 0; i < kDealOnes; ++i) r.d[k].ones |= give(decode + row) << (3u * i);
    }
    return r;
}
VJ_HY_FN constexpr uint32_t deal_fifth(uint32_t n) { return n * 205u >> 10; }                    // n / 5 for n < 1024
struct DealAt { uint32_t n2, n3, n4, q4, q3, q2, r4, r3, key; };
VJ_HY_FN constexpr DealAt deal_at(uint32_t counts) {
    const uint32_t n2 = (counts >> 8) & 255u, n3 = (counts >> 16) & 255u, n4 = counts >> 24;
    const uint32_t q4 = 5u * deal_fifth(n4), q3 = 5u * deal_fifth(n3 - n4), q2 = 5u * deal_fifth(n2 - n3), r4 = n4 - q4, r3 = n3 - n4 - q3, r2 = n2 - n3 - q2;
    return {n2, n3, n4, q4, q3, q2, r4, r3, (r4 * 5u + r3) * 5u + r2};
}
// Team (0..4) that has task e of a strip.
VJ_HY_FN constexpr uint32_t deal_team(const DealAt& a, const Deal& d, uint32_t e) {
    const uint32_t start = e < a.n4 ? 0u : e < a.n3 ? a.n4 : e < a.n2 ? a.n3 : a.n2, full = e < a.n4 ? a.q4 : e < a.n3 ? a.q3 : e < a.n2 ? a.q2 : 0u;
    const uint32_t before = e < a.n4 ? 0u : e < a.n3 ? a.r4 : a.r4 + a.r3, i = e - start, turn = i - 5u * deal_fifth(i);
    const bool one = e >= a.n2;
    const uint32_t at = 3u * (one ? (i < kDealOnes ? i : kDealOnes - 5u + turn) : i >= full ? before + i - full : 0u);
    return !one && i < full ? turn : uint32_t((one ? d.ones : d.extra) >> at) & 7u;
}

#if !defined(__HIP__)
// Host form of the list; the choice of the experts will write the same words on the card. False: an id outside, or one twice in a row.
inline bool dr_list(DownList& l, const uint32_t (*ids)[kExpSlots], uint32_t rows, uint32_t experts) {
    uint32_t pos[512][4], n[512] = {}, order[64], D = 0;
    if (rows == 0u || rows > kDrMaxRows || experts > 512u) return false;
    for (uint32_t r = 0; r < rows; ++r) for (uint32_t s = 0; s < kExpSlots; ++s) {
        const uint32_t e = ids[r][s];
        if (e >= experts || (n[e] && pos[e][n[e] - 1u] >> 4 == r)) return false;
        if (!n[e]) order[D++] = e;
        pos[e][n[e]++] = r << 4 | s;
    }
    l = {};
    uint32_t at = 0, c[5] = {};
    for (uint32_t p = 4; p > 0; --p) {
        for (uint32_t i = 0; i < D; ++i) if (const uint32_t e = order[i]; n[e] == p) {
            uint32_t b = 0;
            for (uint32_t j = 0; j < 4u; ++j) b |= pos[e][j < p ? j : 0u] << (8u * j);
            l.e[at][0] = e, l.e[at++][1] = b;
        }
        c[p] = at;
    }
    l.counts = c[1] | c[2] << 8 | c[3] << 16 | c[4] << 24, l.rows = rows;
    return true;
}
#endif
}  // namespace vegajet::hy41
