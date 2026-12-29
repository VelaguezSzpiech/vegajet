// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash on three cards: the contract between all lanes. Owner: lane core (propose changes in core/work/INBOX.md).
// Part 1 constants, part 2 split per card, part 3 memory per card, part 4 kernel arguments (host and device, plain PODs).
// Reasons with prices: proofs/hy41_layout/PROOF.md. Tested on the CPU by tests/test_hy41_layout.cpp.
#pragma once
#include <stdint.h>

#if defined(__HIP__) || defined(__CUDACC__)
#define HY41_HD __host__ __device__
#else
#define HY41_HD
#endif

namespace vegajet::hy41 {

// ---------------------------------------------------------------- 1. constants
constexpr uint32_t kLayers = 42, kCards = 3, kDim = 3072, kStreams = 4, kWide = kDim * kStreams;
constexpr uint32_t kLatent = 1536;                 // expert input and output width
constexpr uint32_t kInter = 1536;                  // expert and shared inner width
constexpr uint32_t kDenseInter = 13824;            // layer 0
constexpr uint32_t kExperts = 512, kTopK = 16;
constexpr uint32_t kQRank = 1024, kKvRank = 512, kRot = 64, kKvRow = kKvRank + kRot;  // cache row: latent 512, then rotary key 64
constexpr uint32_t kHeadDim = 256, kNope = 192;    // q of a head: 192 plain, then 64 rotary
constexpr uint32_t kIdxHeads = 16, kIdxDim = 128, kPool = 4, kTopPools = 512, kTopPositions = 2048;
constexpr uint32_t kWindow = 512;
constexpr uint32_t kVocab = 120832;
constexpr uint32_t kMaxContext = 1048576;
constexpr uint32_t kRows = 8;                      // rows of one decode step: 1 token + 7 drafts. Prefill has its own buffers.
constexpr float kRmsEps = 1e-5f, kHcEps = 1e-6f, kHcMagnitude = 2.0f, kExpertClamp = 10.0f;
constexpr float kRouterMinSum = 6.103515625e-5f;   // expert_weights_scale (3.998) comes from the file

HY41_HD constexpr bool is_sparse(uint32_t l) { return l == 0u || l % 4u == 1u; }      // 0,1,5,9,...,41: index, 32 heads, theta 1e7
HY41_HD constexpr bool has_engram(uint32_t l) { return l == 1u || l == 11u || l == 21u || l == 31u; }
HY41_HD constexpr uint32_t heads(uint32_t l) { return is_sparse(l) ? 32u : 64u; }     // the others: window 512, 64 heads, theta 1e4

enum Fmt : uint32_t { kF32 = 0, kF16 = 1, kQ8_0 = 8, kIQ2_XXS = 16, kIQ3_XXS = 18, kIQ3_S = 21, kIQ2_S = 22, kIQ4_XS = 23, kBF16 = 30 };
HY41_HD constexpr uint32_t block_weights(uint32_t f) { return f == kQ8_0 ? 32u : f >= kIQ2_XXS && f <= kIQ4_XS ? 256u : 1u; }
HY41_HD constexpr uint32_t block_bytes(uint32_t f) {
    return f == kF32 ? 4u : f == kF16 || f == kBF16 ? 2u : f == kQ8_0 ? 34u : f == kIQ2_XXS ? 66u : f == kIQ2_S ? 82u
         : f == kIQ3_XXS ? 98u : f == kIQ3_S ? 110u : f == kIQ4_XS ? 136u : 0u;
}
HY41_HD constexpr uint64_t row_bytes(uint32_t f, uint32_t cols) { return uint64_t(cols) / block_weights(f) * block_bytes(f); }
// Expected expert formats; the loader refuses a file that says otherwise.
HY41_HD constexpr uint32_t gate_fmt(uint32_t l) { return l <= 5u ? kIQ2_XXS : l <= 15u ? kIQ2_S : l <= 18u ? kIQ3_XXS : l <= 29u ? kIQ3_S : kIQ4_XS; }
HY41_HD constexpr uint32_t up_fmt(uint32_t l) { return l == 15u ? uint32_t(kIQ3_XXS) : gate_fmt(l); }
HY41_HD constexpr uint32_t down_fmt(uint32_t l) { return l <= 7u ? kIQ3_XXS : l <= 18u ? kIQ3_S : kIQ4_XS; }

// ---------------------------------------------------------------- 2. split
// Card 2 is always the one with eight PCIe lanes (the runtime sorts the devices), it gets the smaller share.
struct Range { uint32_t begin, count; HY41_HD constexpr uint32_t end() const { return begin + count; } };

// Attention is split by whole heads: q_b, k_b, v_b, gate rows, output columns. (A split of gate and output by Q8 blocks would save 37 us a
// step, DERIVED, but breaks the units of 256 columns of the dense kernels and computes border heads twice.)
HY41_HD constexpr Range value_cols(uint32_t l, uint32_t card) {
    if (heads(l) == 64u) return card == 0u ? Range{0u, 5632u} : card == 1u ? Range{5632u, 5376u} : Range{11008u, 5376u};   // 22, 21, 21
    return card == 0u ? Range{0u, 2816u} : card == 1u ? Range{2816u, 2816u} : Range{5632u, 2560u};                          // 11, 11, 10
}
HY41_HD constexpr Range head_range(uint32_t l, uint32_t card) {   // heads whose q, k_b and scores this card needs
    const Range v = value_cols(l, card);
    const uint32_t a = v.begin / kHeadDim, b = (v.end() + kHeadDim - 1u) / kHeadDim;
    return {a, b - a};
}
constexpr uint32_t kMaxHeads = 22, kMaxValueCols = 5632;           // largest share of a card, for buffers
// Two ways to cut. kWhole: small matrices are whole on every card; the plain step, the reference. kBalanced: split as follows, the fast step.
enum SplitMode : uint32_t { kWhole = 0, kBalanced = 1 };
// Small matrices, split by rows with a gather behind them (GatherKA): a row gives the same bits on any card, so nothing changes in the result.
// The stack = rows of attn_q_a (0..1023), attn_kv_a_mqa (..1599) and, in sparse layers, indexer.attn_k (..1727): one Q8 matrix of 3072
// columns. Its shares are uneven on purpose: they make up for the whole heads, so that all three cards read the same in the attention half
// (window 49.5 MB, sparse 29.4 MB, proofs/hy41_balance). Hide the gather behind attn_gate, which needs only x.
constexpr uint32_t kStackKv = kQRank, kStackIk = kQRank + kKvRow, kMaxStackShare = 1024;
HY41_HD constexpr uint32_t stack_rows(uint32_t l) { return is_sparse(l) ? kStackIk + kIdxDim : kStackIk; }
HY41_HD constexpr Range stack_range(uint32_t l, uint32_t card) {
    if (is_sparse(l)) return card == 0u ? Range{0u, 352u} : card == 1u ? Range{352u, 352u} : Range{704u, 1024u};
    return card == 0u ? Range{0u, 64u} : card == 1u ? Range{64u, 768u} : Range{832u, 768u};
}
HY41_HD constexpr Range router_range(uint32_t card) { return card == 0u ? Range{0u, 176u} : card == 1u ? Range{176u, 168u} : Range{344u, 168u}; }
constexpr uint32_t kEngramRows = 5u * kDim, kEngramShare = kEngramRows / 3u;    // input known at the start of a step: launch it early
HY41_HD constexpr Range engram_range(uint32_t card) { return {card * kEngramShare, kEngramShare}; }
constexpr uint32_t kInterShare = 512;                              // every expert and the shared expert: 512 of 1536 inner rows per card
constexpr uint32_t kLatentShare = 512;
constexpr uint32_t kDenseShare = 4608;                             // layer 0
HY41_HD constexpr Range inter_range(uint32_t card) { return {card * kInterShare, kInterShare}; }
HY41_HD constexpr Range latent_range(uint32_t card) { return {card * kLatentShare, kLatentShare}; }
HY41_HD constexpr Range dense_range(uint32_t card) { return {card * kDenseShare, kDenseShare}; }
HY41_HD constexpr Range vocab_range(uint32_t card) { return card == 0u ? Range{0u, 40320u} : card == 1u ? Range{40320u, 40256u} : Range{80576u, 40256u}; }

// Per tensor (names without blk.N. and .weight):
//   on every card in full: attn_q_a, attn_kv_a_mqa, ffn_gate_inp, exp_probs_b, ffn_routed_down, ffn_routed_up, hc_*, all norms, engram_*, indexer*
//   kBalanced splits of these: rows [stack_range] attn_q_a, attn_kv_a_mqa, indexer.attn_k as one matrix, one allocation (LayerWeights::stack);
//                          rows [router_range] ffn_gate_inp;   rows [latent_range] ffn_routed_down;   rows [engram_range] engram_kv
//   rows [head_range]:     attn_q_b, attn_k_b, attn_sinks. Sparse layers keep all 32 heads on every card (needed by the striped cache)
//   rows [value_cols]:     attn_v_b (row = head*256 + v), attn_gate
//   columns [value_cols]:  attn_output
//   rows [inter_range]:    ffn_gate_shexp, ffn_up_shexp, ffn_gate_exps, ffn_up_exps;   columns: ffn_down_shexp, ffn_down_exps
//   layer 0 [dense_range]: ffn_gate, ffn_up rows; ffn_down columns
//   rows [vocab_range]:    output.   Host memory only: token_embd (one row per token, with the Engram rows)
// So a layer has two sums over 3072 values per row (after attn_output, after ffn_routed_up + ffn_down_shexp) and two gathers of whole
// values: [qa | kv | ik] and [router logits | u]. Engram layers have one more gather. (Gathers only with kBalanced.)
//
// Weight storage on the cards
//   Q8_0: row after row, a row of the share = int8 q[cols] | fp16 scale[cols/32], cols * 17/16 bytes, the same bytes as in the file.
//        With cols a multiple of 256 this is one "unit" of the dense kernels (lane kexp, vj_hy41_q8_abi.hpp, nb = cols/256, sub 1).
//        Joined matrices (shared gate|up by rows, routed_up|down_shexp by columns) are a loader option: see hy41_loader.hpp.
//   IQ*: ggml blocks as in the file, [expert][row][blocks of the share]; shares are whole blocks (512 = 2 blocks). Repacking is a loader
//        hook per format: lane kexp may ask for another order with the same number of bytes.
//   F32, BF16: as in the file.
HY41_HD constexpr uint64_t align64(uint64_t n) { return (n + 63u) & ~uint64_t(63u); }
HY41_HD constexpr uint64_t q8_stride(uint64_t cols) { return cols + cols / 16u; }
HY41_HD constexpr uint64_t q8_bytes(uint64_t rows, uint64_t cols) { return align64(rows * q8_stride(cols)); }
HY41_HD constexpr uint64_t expert_gate_stride(uint32_t f) { return kInterShare * row_bytes(f, kLatent); }        // bytes per expert and card, gate or up
HY41_HD constexpr uint64_t expert_down_stride(uint32_t f) { return kLatent * row_bytes(f, kInterShare); }

// ---------------------------------------------------------------- cache
// Window layers: every card keeps every row (its heads need all 512), ring of 1024 positions, slot = pos % 1024, fp16[576].
constexpr uint32_t kWindowRing = 1024;
constexpr uint64_t kCacheRowBytes = kKvRow * 2u;   // fp16: latent 512, rotary key 64, one after the other
// Sparse layers: positions below kMirrored on every card, so up to there no exchange is needed for the cache. Positions from kMirrored on
// are striped by pool: pool b = (pos - kMirrored) / 4 lives on card b % 3 as its local pool b / 3. Nothing moves when a context grows.
// Above kMirrored each card scores all 32 heads over the positions it holds and the partial sums are exchanged (AttnPartial below).
// Index keys follow the same rule. They are FP32 like the reference computes them; 2 here would halve them (owner's decision, not taken).
constexpr uint32_t kIndexKeyBytes = 4;
constexpr uint32_t kMirrored = 190464;              // multiple of 12 (pool * cards); leaves about 130 MiB of 31.5 GiB free beside the budgets below
constexpr uint32_t kStripedLocal = (kMaxContext - kMirrored + 11u) / 12u * 4u;   // positions per card
constexpr uint32_t kCacheRows = kMirrored + kStripedLocal;                        // rows of one sparse layer on one card
HY41_HD constexpr uint32_t cache_owner(uint32_t pos) { return pos < kMirrored ? 3u : (pos - kMirrored) / kPool % kCards; }  // 3 = all
HY41_HD constexpr uint32_t cache_row(uint32_t pos) {
    return pos < kMirrored ? pos : kMirrored + (pos - kMirrored) / kPool / kCards * kPool + pos % kPool;
}
HY41_HD constexpr uint32_t key_row(uint32_t pool) { return cache_row(pool * kPool) / kPool; }
// Index scan of n complete pools: each card takes a third of the mirrored pools (tiles, below) and all its own striped tiles.
constexpr uint32_t kMirroredPools = kMirrored / kPool;
HY41_HD constexpr Range mirrored_scan(uint32_t n, uint32_t card) {
    const uint32_t m = n < kMirroredPools ? n : kMirroredPools, a = m * card / kCards;
    return {a, m * (card + 1u) / kCards - a};
}
constexpr uint32_t kCacheTiles = kCacheRows / kPool;
// Sparse cache rows are tiled by pool: fp16 [tile][576][4], tile = key_row(pool), the four positions of a pool side by side per value (lane
// attn). Window rows stay [slot][576]. All caches start as zeros.
HY41_HD constexpr uint64_t sparse_at(uint32_t pos, uint32_t d) { return (uint64_t(cache_row(pos)) / kPool * kKvRow + d) * kPool + pos % kPool; }
constexpr uint32_t kScreenBytes = 144;              // per tile: int8 copy of the key, scale, bounds; the scan reads these, FP32 keys decide (lane attn)
constexpr uint32_t kRawRing = 64;                   // last [iv | ig] rows per sparse layer, fp16[256]: enough for pools and undo of drafts
constexpr uint32_t kSparseLayers = 12, kWindowLayers = 30;
HY41_HD constexpr uint32_t sparse_index(uint32_t l) { return l == 0u ? 0u : (l + 3u) / 4u; }
HY41_HD constexpr uint32_t window_index(uint32_t l) { return l - 2u - (l - 2u) / 4u; }

// ---------------------------------------------------------------- 3. memory of one card
struct CardMemory {
    uint64_t attention, ffn, experts, small, head;   // weights
    uint64_t window_cache, sparse_cache, index_keys, screen, raw_index;
    uint64_t draft, prefill, scratch, runtime;
    HY41_HD constexpr uint64_t weights() const { return attention + ffn + experts + small + head; }
    HY41_HD constexpr uint64_t cache() const { return window_cache + sparse_cache + index_keys + screen + raw_index; }
    HY41_HD constexpr uint64_t total() const { return weights() + cache() + draft + prefill + scratch + runtime; }
};
constexpr uint64_t kGiB = 1ull << 30, kMiB = 1ull << 20;
constexpr uint64_t kCardLimit = 63ull * kGiB / 2u;   // 31.5 GiB
constexpr uint64_t kDraftBudget = 720 * kMiB;        // per card, DFly2.1 in BF16 with its buffers (lane draft)
constexpr uint64_t kPrefillBudget = 512 * kMiB;      // per card, buffers of the batched path
constexpr uint64_t kScratchBudget = 192 * kMiB;      // decode step, exchange inboxes, arguments, second copy of the window values (48 MiB, lane attn)
constexpr uint64_t kRuntimeBudget = 384 * kMiB;      // queues, context save areas, code, page tables

HY41_HD constexpr CardMemory card_memory(uint32_t card, SplitMode mode = kBalanced) {
    CardMemory m{};
    const bool cut = mode == kBalanced;
    for (uint32_t l = 0; l < kLayers; ++l) {
        const bool sp = is_sparse(l);
        const uint64_t nh = sp ? 32u : head_range(l, card).count, v = value_cols(l, card).count;
        m.attention += q8_bytes(cut ? stack_range(l, card).count : stack_rows(l), kDim) + q8_bytes(nh * kHeadDim, kQRank) + q8_bytes(nh * kKvRank, kNope)
                     + q8_bytes(v, kKvRank) + q8_bytes(v, kDim) + q8_bytes(kDim, v);
        if (sp) m.attention += q8_bytes(kIdxHeads * kIdxDim, kQRank) + 4u * (kDim * kIdxHeads + 2u * kIdxDim * kIdxDim + 6u * kIdxDim);
        m.small += 4u * (2u * 8u * kWide + 4u * kDim + kQRank + kKvRank + 128u);
        if (has_engram(l)) m.small += q8_bytes(cut ? kEngramShare : kEngramRows, 1536u) + 4u * (14u * kDim + 1536u);
        if (l == 0u) { m.ffn += 2u * q8_bytes(kDenseShare, kDim) + q8_bytes(kDim, kDenseShare); continue; }
        m.ffn += 4u * ((cut ? router_range(card).count : kExperts) * kDim + kExperts) + q8_bytes(cut ? kLatentShare : kLatent, kDim) + q8_bytes(kDim, kLatent)
               + 2u * q8_bytes(kInterShare, kDim) + q8_bytes(kDim, kInterShare);
        m.experts += kExperts * (expert_gate_stride(gate_fmt(l)) + expert_gate_stride(up_fmt(l)) + expert_down_stride(down_fmt(l)));
    }
    m.head = uint64_t(vocab_range(card).count) * kDim * 2u;
    m.small += 4u * (kWide * 4u + kDim + 8u);
    m.window_cache = kWindowLayers * kWindowRing * kCacheRowBytes;
    m.sparse_cache = kSparseLayers * uint64_t(kCacheRows) * kCacheRowBytes;
    m.index_keys = kSparseLayers * uint64_t(kCacheRows / kPool) * kIdxDim * kIndexKeyBytes;
    m.screen = kSparseLayers * uint64_t(kCacheTiles) * kScreenBytes;
    m.raw_index = kSparseLayers * kRawRing * 256u * 2u;
    m.draft = kDraftBudget, m.prefill = kPrefillBudget, m.scratch = kScratchBudget, m.runtime = kRuntimeBudget;
    return m;
}

// ---------------------------------------------------------------- 4. kernel arguments
// All pointers are device addresses as uint64_t, all strides are in ELEMENTS, activations are FP32, rows are [M][...], M <= kRows.
// Every struct ends on 8 bytes. A new field goes to the end; a changed meaning needs a new struct.

// Dense product. y[m][r] (+)= sum_c W[r][c] x[m][c]. d is unused (0).
enum DenseFlags : uint32_t { kAddToOut = 1u };
struct DenseKA {
    uint64_t w, d, x, y;
    uint32_t rows, cols, M, x_stride, y_stride, fmt, flags, rows_per_group;
};
// Several matrices with the same x in one launch. Segment i covers groups [wg_end of i-1, wg_end).
constexpr uint32_t kMaxSegs = 8;
struct DenseSeg { uint64_t w, d, y; uint32_t rows, y_stride, fmt, wg_end, rows_per_group, act; };  // act: 0 none
struct DenseSetKA { uint64_t x; uint32_t cols, M, x_stride, n_segs; DenseSeg seg[kMaxSegs]; };

// Routed experts, this card's 512 inner rows.  ids u32[M][16] and w f32[M][16] in the router's order, u f32[M][1536].
// a[m][j][i] = silu(min(g, clamp)) * min(max(v, -clamp), clamp),  g, v = gate, up[ids[m][j]] row i times u[m]
struct ExpertUpKA {
    uint64_t gate, up;                    // base of expert 0; expert e at base + e * stride (bytes)
    uint64_t ids, u, a;                   // a f32[M][16][512]
    uint32_t gate_stride, up_stride, gate_fmt, up_fmt, M;
    float clamp;
};
// out[m][r] = sum_j w[m][j] * (down[ids[m][j]] row r, this card's 512 columns, times a[m][j]).  out f32[M][1536], partial of this card
struct ExpertDownKA {
    uint64_t down, ids, w, a, out;
    uint32_t down_stride, down_fmt, M, pad;
};
// Shared expert: gate, up via DenseSetKA into g, v f32[M][512]; the product silu(g) * v is applied by the reader:
// y[m][r] = routed_up[r] . z[m] + down_shexp[r] . (silu(g[m]) * v[m]);  then y goes to the peers (tx.on) from the same groups.

// Router: ids and weights of the 16 best of sigmoid(logits) + bias, ties to the lower id; w = p / max(sum p, 2^-14) * scale.
struct RouterKA {
    uint64_t gate_inp, bias, x, ids, w, logits;   // logits f32[M][512], 0 = keep in the group
    uint32_t M, x_stride;
    float scale;
    uint32_t pad;
};

// Attention of one layer on one card. h0, nh = head_range; v0, nv = value_cols.
// q step: qr = rms(q_a . x) * q_a_norm;  q = q_b . qr  [nh][256];  rotary part (last 64, interleaved pairs) turned by pos
//         kv = kv_a . x;  key part [512..576) turned by pos;  latent = rms(kv[0..512)) * kv_a_norm;  cache row = fp16(latent | key)
//         qh[m][h] = k_b[h] . q[h][0..192)  -> f32[M][nh][576] = [absorbed 512 | rotary 64]
struct QueryKA {
    uint64_t qa, kv;                      // f32[M][1024], f32[M][576], outputs of the dense products
    uint64_t qa_norm, kv_norm;
    uint64_t q_b, q_b_d, k_b, k_b_d;      // rows of the heads h0.. only
    uint64_t inv_freq;                    // f32[32]
    uint64_t cache;                       // base of the layer; row by cache_row() or pos % kWindowRing
    uint64_t qr, qh;                      // outputs: f32[M][1024] (index), f32[M][nh][576]
    uint32_t M, pos, h0, nh, sparse, card;
};
// Scores and values: s = qh . row / 16, sink as one more logit, softmax; lat[h] = sum p * row[0..512);  o[c] = (v_b row c . lat[h]) * sigmoid(gate[c])
struct AttnKA {
    uint64_t qh, cache, sinks;            // sinks f32[nh]
    uint64_t sel, n_sel;                  // sparse: u32[M][512] pools ascending (last entry = own pool), u32[M]; 0 = every pool up to pos
    uint64_t v_b, v_b_d, gate;            // gate f32[M][nv], logits
    uint64_t lat;                         // f32[M][nh][512]
    uint64_t o;                           // f32[M][nv], what attn_output takes
    uint32_t M, pos, h0, nh, v0, nv, sparse, card;
};
// Only above kMirrored: what a card holds after its own positions, per row and head (all 32 heads).
// Every card then forms m = max of the three, z = sum exp(max_i - m) * z_i, and the same for sum. sum = sum_t exp(s_t - max) * latent_t
struct AttnPartial { float max, z, sum[kKvRank]; };

// Index of a sparse layer: raw row, pool of four, keys, scan, choice of the best 511 pools and the own one.
struct IndexKA {
    uint64_t qr, ik, w;                   // f32[M][1024], f32[M][128] (attn_k . x), f32[M][16] (proj . x)
    uint64_t q_b, q_b_d, k_norm, value, gate, ape, c_norm, inv_freq;
    uint64_t raw, keys;                   // rings and keys of the layer on this card
    uint64_t sel, n_sel;
    uint64_t tx[kCards], rx[kCards];      // candidate lists, only when the scan is split
    uint32_t M, pos, card, tag, split, pad;
};

// Exchange: each card pushes its partial f32[M][3072] into the inbox of the two others and adds all three in card order (0 + 1 + 2).
// Cell = 16 bytes: three floats and a check word (tag in the upper half, folded xor of the floats in the lower half), so a cell that
// has arrived only in part is never taken. Inbox of card c: [from card][tag & 1][row][1024 cells], uncached memory of c.
constexpr uint32_t kCells = kDim / 3u;
struct alignas(16) Cell { uint32_t v[3], check; };
HY41_HD constexpr uint32_t cell_check(uint32_t a, uint32_t b, uint32_t c, uint32_t tag) {
    uint32_t x = a ^ (b << 7 | b >> 25) ^ (c << 13 | c >> 19);
    return tag << 16 | ((x ^ x >> 16) & 0xFFFFu);
}
constexpr uint64_t kSumInboxBytes = uint64_t(kCards) * 2u * kRows * kCells * sizeof(Cell);
struct ExchangeKA {
    uint64_t tx[kCards], rx[kCards];      // tx[p]: where this card writes on card p; rx[p]: where card p writes here; own entry 0
    uint64_t status;                      // u32, set to 1 after a timeout; the host stops the run
    uint32_t card, tag;                   // tag 1..65535, one more per exchange, the same on all cards
};
// Gather: each card has computed its rows of up to three vectors, `mine` = these values one after the other (segment 0, 1, 2), and every
// card gets the full vectors. Same cells as the sums (the last one is filled up with zeros). Inboxes of card c, behind the one of the sums:
//   layers [from card][tag & 1][row][kGatherCells], Engram [from card][module 0..3][row][kEngramCells].
// A gather uses the tag of the sum that ends its half, so the number of tags per step stays the same.
constexpr uint32_t kGatherCells = 344, kEngramCells = (kEngramShare + 2u) / 3u;
constexpr uint64_t kGatherBox = 2ull * kRows * kGatherCells * sizeof(Cell), kEngramBox = 4ull * kRows * kEngramCells * sizeof(Cell);
constexpr uint64_t kGatherAt = kSumInboxBytes, kEngramAt = kGatherAt + kCards * kGatherBox, kInboxBytes = kEngramAt + kCards * kEngramBox;
constexpr uint32_t kGatherSegs = 3;
struct GatherSeg { uint64_t y; uint32_t stride, pad, begin[kCards], count[kCards]; };   // y f32[M][stride]; rows of card p: begin[p], count[p]
struct GatherKA {
    ExchangeKA ex;                        // no peers (tx all 0): only the own share is copied
    uint64_t mine;                        // f32[M][mine_stride]
    uint32_t mine_stride, M, n_segs, sent;  // sent 1: the producer has pushed the cells already
    uint32_t cells, pad;                  // cells per row in the inbox: kGatherCells or kEngramCells
    GatherSeg seg[kGatherSegs];
};
// After an exchange: close the site (sandwich norm, add to the streams), open the next one, all in one launch.
//   y = sum of the partials;  y = rms(y) * post_norm;  x[c] += y * post[c]
//   n = x * rms_inv(all 12288);  mix = fn . n [8];  pre[c] = sigmoid(mix[c] * scale[0] + base[c]) + 1e-6
//   post'[c] = sigmoid(mix[4+c] * scale[1] + base[4+c]) * 2 + 1e-6;  cur = sum_c x[c] * pre[c];  out = rms(cur) * next_norm
struct HcSiteKA {
    ExchangeKA ex;
    uint64_t partial;                     // f32[M][3072]; 0 at the start of a step (streams are set already)
    uint64_t streams;                     // f32[M][4][3072]
    uint64_t post_norm;                   // of the site that ends
    uint64_t post;                        // f32[M][4]: read for the site that ends, then written for the next
    uint64_t fn, scale, base, next_norm;  // of the next site; for the head: output_hc_* and output_norm (4 mixes, no post)
    uint64_t out;                         // f32[M][3072]
    uint32_t M, mixes, sent, pad;         // mixes 8 or 4; sent 1: the producer has pushed the partial already
};

static_assert(sizeof(DenseKA) == 64 && sizeof(DenseSeg) == 48 && sizeof(DenseSetKA) == 24 + 48 * kMaxSegs);
static_assert(sizeof(ExpertUpKA) == 64 && sizeof(ExpertDownKA) == 56 && sizeof(RouterKA) == 64);
static_assert(sizeof(QueryKA) == 120 && sizeof(AttnKA) == 112 && sizeof(IndexKA) == 192);
static_assert(sizeof(Cell) == 16 && sizeof(ExchangeKA) == 64 && sizeof(HcSiteKA) == 152);
static_assert(sizeof(GatherSeg) == 40 && sizeof(GatherKA) == 216);
static_assert(kGatherCells * 3u >= kMaxStackShare && kGatherCells * 3u >= router_range(0).count + kLatentShare);

}  // namespace vegajet::hy41
