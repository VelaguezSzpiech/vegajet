// SPDX-License-Identifier: AGPL-3.0-only
// Sparse layers of the batched prefill from position 2048 on (ops/kernels/vj_hy41_pre_far.hip). N rows at pos .. pos + N - 1, both multiples of 64.
//   query norm writes the fresh cache rows to a stage of N rows, vj_hy41_far_pack (N / 4 groups) packs the real ones; index store writes raw rows and keys
//   to a stage of N / 4 keys, keys puts them with their screens into the tiles of the cards that hold them.
//   query: index query turned by the position, head weights. score: every card its part of the pools (attn::scan_part of the newest pool), int8 records of the keys against the int8 query.
//   pick: the best 511 of the part, as cells for the sum of the three cards: f32 [N][3][512][2] = score, pool + 1 (0: nothing); the other cards' parts are zeros.
//   exact: these cells get their FP32 score, so the merge of the three cards goes by exact scores; int8 only decides which 511 of a card may take part.
//   The exchange of a hidden vector (N x 3072 FP32) adds the three tables. merge: 511 best of all, own pool last, the same list on every card. attend: scores, softmax
//   with the sink, weighted latents of one head and row straight from the packed records.
#pragma once
#include "core/hy41_far.hpp"
namespace vegajet::hy41::far {
constexpr uint32_t kPreRows = 64, kScoreRows = 16, kPart = 512;            // rows of a batch; rows a group of the score launch takes; cells of a card
struct PreKeysKA { uint64_t from, keys, screen; uint32_t pos, card; };                          // grid N / 4
struct PreQueryKA { uint64_t iq, iw, w, cur, rope, q8; uint32_t N, pad; };                      // grid (1, N). q8: int8 [N][heads][128], then f32 [N][heads] = head weight * step / sqrt(2048)
constexpr uint64_t q8_bytes(uint32_t N) { return uint64_t(N) * kIdxHeads * (kIdxDim + 4u); }
struct PreScoreKA { uint64_t q8, screen, score; uint32_t pos, N, stride, card, t0, n0, t1, n; };        // grid (ceil(n / 256), N / 16)
struct PreExactKA { uint64_t iq, iw, keys, cells; uint32_t pos, card; };                        // grid (2, N): the cells of the own part get the FP32 score of their pool
struct PrePickKA { uint64_t score, out; uint32_t pos, stride, card, t0, n0, t1, n, pad; };      // grid (1, N), 1024 threads
struct PreMergeKA { uint64_t in, sel; uint32_t pos, pad; };                                     // grid (1, N), 1024 threads
constexpr uint32_t kAttendHeads = 4;                                       // heads of one group of the attention
constexpr uint32_t attend_groups(uint32_t nh) { return (nh + kAttendHeads - 1u) / kAttendHeads; }
struct PreAttendKA { uint64_t qh, home, packed, sinks, sel, lat; uint32_t pos, nh, format, pools; };    // grid (attend_groups(nh), N)
static_assert(sizeof(PreKeysKA) == 32 && sizeof(PreScoreKA) == 56 && sizeof(PreQueryKA) == 56 && sizeof(PreExactKA) == 40 && sizeof(PrePickKA) == 48 && sizeof(PreAttendKA) == 64);
static_assert(3u * kPart * 2u == kDim);
HY41_HD constexpr uint32_t part_most(uint32_t context) { return context / kPool < kMirroredPools ? context / kPool / kCards + 2u : kMirroredPools / kCards + 2u + (context / kPool - kMirroredPools) / kCards + 1u; }
}  // namespace vegajet::hy41::far
