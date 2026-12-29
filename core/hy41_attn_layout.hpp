// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash attention: every address the attention kernels compute, in one copy for kernels, reference, loader and bounds test.
#pragma once
#include <stddef.h>
#include "core/hy41_layout.hpp"

namespace vegajet::hy41::attn {
// ---- window cache, whole on every card ----
// K: fp16 [kWindowRing][576], slot = pos % kWindowRing, the cache row of hy41_layout.hpp (latent | rotated key, interleaved pairs)
// V: fp16 [512][kMirror], the latent transposed; column = slot, and slot + kWindowRing too when slot < kWindow. Both start as zeros.
constexpr uint32_t kMirror = kWindowRing + kWindow;
constexpr uint64_t kWinK = uint64_t(kWindowRing) * kKvRow, kWinV = uint64_t(kKvRank) * kMirror;     // elements
HY41_HD constexpr uint32_t win_k(uint32_t pos, uint32_t d) { return pos % kWindowRing * kKvRow + d; }
HY41_HD constexpr uint32_t win_v(uint32_t first, uint32_t j, uint32_t d) { return d * kMirror + first % kWindowRing + j; }
struct Span { uint32_t first, n; };                                                                 // rows a token sees
HY41_HD constexpr Span window_span(uint32_t pos) { return pos + 1u < kWindow ? Span{0u, pos + 1u} : Span{pos + 1u - kWindow, kWindow}; }

// ---- window kernel, one token, one launch of wgroups(nh) workgroups of 256 ----
struct GateRows { uint64_t w, x, y; uint32_t rows, pad; };             // Q8 [rows][3072] . f32[3072] -> f32[rows]
constexpr uint32_t kGateMost = 64;                                       // most rows of a group
struct WindowKA {
    uint64_t qa, qa_norm, kv, kv_norm;      // f32[1024] and f32[576] raw products, their gains f32[1024], f32[512]
    uint64_t q_b, k_b, v_b;                 // Q8 rows (hy41_layout.hpp) of the heads h0..: [nh*256][1024], [nh*512][192], [nv][512]
    uint64_t rope, sinks;                   // f32[32][2] cos, sin of pos; f32[nh]
    uint64_t k, v;                          // window cache of the layer
    uint64_t tmp, sync;                     // scratch f32[kTmp], u32[kSync]: counters grow, zero once at start
    uint64_t o;                             // f32[nh*256], before the output gate (OutKA applies it)
    uint32_t pos, nh, epoch, gate_groups;   // groups past wgroups(nh) make the rows of attn_gate meanwhile: bandwidth beside waiting. 0: none
    GateRows gate;
};
static_assert(sizeof(WindowKA) == 160);
HY41_HD constexpr uint32_t groups3(uint32_t nh) { return nh / 3u; }        // groups of 3 heads, the last one takes a rest of 1
HY41_HD constexpr uint32_t wgroups(uint32_t nh) { return groups3(nh) * 8u; }
// Neighbouring compute units share a scalar cache; workgroups go round the four shader engines. So id -> place puts the 8 groups of a head trio together.
HY41_HD constexpr uint32_t place(uint32_t id, uint32_t all) { return (id & 3u) * (all / 4u) + id / 4u; }
HY41_HD constexpr Span split(uint32_t n, uint32_t parts, uint32_t i) { const uint32_t q = n / parts, r = n % parts; return {i * q + (i < r ? i : r), q + (i < r ? 1u : 0u)}; }
// q_b: rows shared among all waves. k_b, v_b: `per_head` waves per head, 128 steps per head of 4 rows (k_b) or 2 rows (v_b).
HY41_HD constexpr uint32_t per_head(uint32_t waves, uint32_t nh) { return waves / nh < 128u ? waves / nh : 128u; }
constexpr uint32_t kQbRows = 32;                                           // most q_b rows of a wave
constexpr uint32_t kH = 24;                                                // room for heads in scratch
constexpr uint32_t kTQr = 0, kTQ = kTQr + 1024, kTQh = kTQ + kH * 256, kTE = kTQh + kH * kKvRow, kTM = kTE + kH * kWindow,
                   kTZ = kTM + kH * 16, kTC = kTZ + kH * 16, kTmp = kTC + kH * kKvRank;
constexpr uint32_t kSyncStep = 16, kPhases = 5, kStatus = kPhases * kSyncStep, kSync = kStatus + 16;

// ---- sparse cache, tiled by pool: fp16 [tile][576][4], tile = key_row(pool); starts as zeros ----
constexpr uint32_t kTile = kKvRow * kPool;                                 // elements

// ---- sparse kernel for contexts below kMirrored, one token, 48 workgroups of 256 ----
struct SparseKA {
    uint64_t qa, qa_norm, kv, kv_norm;
    uint64_t q_b, k_b, v_b;                 // Q8 rows of the card's OWN heads (first row = head h0); v_b [nv][512], whole heads
    uint64_t rope, sinks;                   // as in WindowKA, theta 1e7; sinks of the own heads
    uint64_t sel, sel_flag;                 // u32[512] local tiles, ascending, last = own pool, 0 = the first nsel tiles; flag or 0: wait until it equals `epoch`
    uint64_t cache, tmp, sync, o;           // tmp f32[kSTmp], sync u32[kSSync] zero once; o f32[nh*256] before the output gate
    uint32_t pos, nh, nsel, epoch;          // nsel 0: sel is the output of the merge, with its two counts
    GateRows gate; uint32_t gate_groups, pad;
};
static_assert(sizeof(SparseKA) == 176);
constexpr uint32_t kSGroups = 48, kSH = 12, kSel = kTopPositions;
struct HeadGroup { uint32_t first, n; };                                   // three groups: 4 4 3 or 4 3 3
HY41_HD constexpr HeadGroup head_group(uint32_t nh, uint32_t g) { const uint32_t big = nh - 9u; return {g * 3u + (g < big ? g : big), g < big ? 4u : 3u}; }
constexpr uint32_t kUQr = 0, kUQ = kUQr + 1024, kUQh = kUQ + kSH * 256, kUS = kUQh + kSH * kKvRow, kUE = kUS + 2 * kSH * kSel, kUM = kUE + kSH * kSel,
                   kUZ = kUM + kSH * 16, kUC2 = kUZ + kSH * 16, kUC = kUC2 + 2 * kSH * kKvRank, kSTmp = kUC + kSH * kKvRank;
constexpr uint32_t kSPhases = 6, kPair1 = kSPhases * kSyncStep, kPair2 = kPair1 + 24 * kSyncStep, kSStatus = kPair2 + 24 * kSyncStep, kSSync = kSStatus + 16;
HY41_HD constexpr uint32_t selected_pools(uint32_t pos) { return pos / kPool + 1u < kTopPools ? pos / kPool + 1u : kTopPools; }

// ---- index of a sparse layer ----
// raw:    fp16 [kRawRing][256] = [value . ik | gate . ik] of the last positions
// keys:   f32 [tile][128], pooled, normed, trailing 64 rotated at 4 * pool; written when the pool is complete
// screen: 36 words per tile: int8[128], f32 scale, f32 |k - k8|, f32 |k8|, 0.   tile = key_row(pool)
constexpr uint32_t kScreen = 144;
constexpr uint32_t kIGroups = 60, kBins = 1024, kPick = kTopPools - 1;
struct IndexScanKA {
    uint64_t qa, qa_norm, w;                // f32[1024] raw attn_q_a product and gain; f32[16] raw indexer.proj product (not scaled)
    uint64_t q_b, rope;                     // indexer.attn_q_b, Q8 rows [2048][1024]; cos, sin of pos, theta 1e7
    uint64_t keys, screen;
    uint64_t sel, sel_flag;                 // one card: out u32[512] tiles ascending, own tile last; flag set to epoch when done (0: none)
    uint64_t list, tx[2];                   // three cards: list != 0 replaces sel by cells {ordered score, pool, 0, check}[511], also sent to tx
    uint64_t tmp, sync;                     // tmp kITmpBytes(n), sync u32[kISync], zero once
    uint32_t n, own, epoch;                 // n candidates (sel: at least 512), own = tile of the own pool
    float norm_max;                         // sqrt(128) * max |compressor_norm|
    uint32_t t0, n0, t1, card, tag, pad;    // candidate i is tile i < n0 ? t0 + i : t1 + i - n0
};
static_assert(sizeof(IndexScanKA) == 152);
// Direct scan of a short, contiguous (mirrored) interval. Each row has its
// own interval: even its first tile can move when the next pool closes.
constexpr uint32_t kDirectTiles = 3072;
struct DirectScanKA {
    uint64_t keys, sync;
    struct Row { uint64_t tmp, list, tx[2]; uint32_t first, n; } row[4];
    uint32_t rows, tag, card, pad;
};
static_assert(sizeof(DirectScanKA) == 192);
struct IndexAppendKA {
    uint64_t ik, k_norm, value, gate, ape, c_norm;   // f32[128] raw indexer.attn_k product; F32 matrices [128][128]; ape [4][128]
    uint64_t rope;                                   // cos, sin of the FIRST position of the pool
    uint64_t raw, keys, screen;
    uint32_t pos, tile;                              // tile = key_row(pos / 4), kNoPool: another card holds this pool
};
static_assert(sizeof(IndexAppendKA) == 88);
// Three cards: every card scans a third of the mirrored pools and the striped pools it holds.
struct ScanPart { uint32_t t0, n0, t1, n; };
HY41_HD constexpr ScanPart scan_part(uint32_t own, uint32_t card) {        // own = pool of the token, candidates 0..own-1
    const uint32_t m = own < kMirroredPools ? own : kMirroredPools, a = m * card / kCards, b = m * (card + 1u) / kCards;
    const uint32_t s = own > kMirroredPools ? (own - kMirroredPools + kCards - 1u - card) / kCards : 0u;
    return {a, b - a, kMirroredPools, b - a + s};
}
HY41_HD constexpr uint32_t pool_at(uint32_t tile, uint32_t card) { return tile < kMirroredPools ? tile : kMirroredPools + (tile - kMirroredPools) * kCards + card; }
constexpr uint32_t kNoPool = 0xFFFFFFFFu;
// The merge of the three lists: best 511 of 1533, same choice on every card. Below kMirrored `sel` gets all of them (a card scores its own heads).
// From kMirrored on it gets this card's part (a card scores all heads): its striped pools, and mirrored ones dealt out so that the parts are level.
struct IndexMergeKA {
    uint64_t list, rx[2];                   // cells[511] of this card and of the two others in card order
    uint64_t sel, sel_flag, status;         // out u32[512] tiles, sel[512] = how many, sel[513] = 1 if the own pool is here (it is the last then)
    uint32_t own, card, tag, epoch;         // own = global pool of the token
};
static_assert(sizeof(IndexMergeKA) == 64);
// Up to 512 pools all of them are taken: no scan and no merge in the step (SparseKA.sel = 0). Position 2048 is the first that needs a choice.
HY41_HD constexpr bool scan_needed(uint32_t pos) { return pos / kPool >= kTopPools; }
static_assert(!scan_needed(2047u) && scan_needed(2048u) && selected_pools(2047u) == 512u);
HY41_HD constexpr uint32_t above(uint32_t level, uint32_t s) { return level > s ? level - s : 0u; }
HY41_HD constexpr Span deal(uint32_t m, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t card) {   // m mirrored picks for cards that hold s0, s1, s2 striped ones: the card's part
    uint32_t level = 0u;                                                   // largest level that m still fills
    for (uint32_t step = 256u; step; step >>= 1) if (above(level + step, s0) + above(level + step, s1) + above(level + step, s2) <= m) level += step;
    uint32_t n0 = above(level, s0), n1 = above(level, s1), n2 = above(level, s2), left = m - n0 - n1 - n2;
    if (left && s0 <= level) n0++, left--;
    if (left && s1 <= level) n1++, left--;
    if (left && s2 <= level) n2++, left--;
    return card == 0u ? Span{0u, n0} : card == 1u ? Span{n0, n1} : Span{n0 + n1, n2};
}
// scratch in f32: qr[1024], iq[16][128], q8 u32[16][32], par[32], hist u32[kBins], count u32[60], cand u32[n], exact f32[n] (each workgroup in its share)
constexpr uint32_t kXQr = 0, kXQ = 1024, kXQ8 = kXQ + 2048, kXP = kXQ8 + 512, kXHist = kXP + 64, kXCnt = kXHist + kBins, kXHead = kXCnt + 128;
constexpr uint32_t kPA = 0, kPB = 1, kPT = 2, kPN = 3, kPW = 16, kPS = 32;   // par: A, B, threshold bin, candidates; w scaled [16]; w * scale of q8 [16]
HY41_HD constexpr uint64_t x_cand(uint32_t) { return kXHead; }
HY41_HD constexpr uint32_t x_room(uint32_t n) { return (n + 255u) & ~255u; }
HY41_HD constexpr uint64_t scan_tmp(uint32_t n) { return kXHead + 2ull * x_room(n); }
constexpr uint32_t kShareTiles = 4608;                                     // most tiles of a workgroup, whole batches (262,144 tiles on one card)
constexpr uint32_t kIPhases = 8, kIStatus = kIPhases * kSyncStep, kISync = kIStatus + 16;
HY41_HD constexpr Span scan_share(uint32_t n, uint32_t id) {               // whole batches of 256 tiles per workgroup
    const uint32_t batches = (n + 255u) / 256u, a = batches * id / kIGroups, b = batches * (id + 1u) / kIGroups;
    const uint32_t end = b * 256u < n ? b * 256u : n;
    return {a * 256u, end > a * 256u ? end - a * 256u : 0u};
}

// ---- output product of the attention half: partial[r] = sum_c W[r][c] * o[c] / (1 + exp(-gate[c])), sent to the other cards by the workgroup that made it ----
// W: Q8 rows [3072][cols], cols = 256 nb. A task is the three rows of one cell: r, r + 1024, r + 2048. 16 lanes hold a block of 256 inputs.
struct OutKA {
    uint64_t w, o, gate;                    // gate f32[cols] logits, or 0: o is gated already
    uint64_t partial;                       // f32[3072] of this card
    uint64_t tx[2];                         // cells u32[1024][4] on the two other cards, or 0
    uint32_t nb, tag;
};
static_assert(sizeof(OutKA) == 56);
constexpr uint32_t kOutLanes = 384, kOutGroups = 120, kOutTasks = 9, kOutBlocks = 24;   // most tasks of a group, most blocks
HY41_HD constexpr Span out_share(uint32_t id) { const uint32_t q = kCells / kOutGroups, r = kCells % kOutGroups; return {id * q + (id < r ? id : r), q + (id < r ? 1u : 0u)}; }
}  // namespace vegajet::hy41::attn
