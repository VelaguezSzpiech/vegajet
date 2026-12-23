// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
#include "vj_dspark_straight_abi.hpp"
#include "vj_dspark_attention_abi.hpp"

namespace vjdsparkv3 {
inline constexpr char kObject[] = "vj_dspark_ultra_v3.hsaco";
inline constexpr unsigned kMaxTokens = 5;

// Attention with both draft rope tails folded in:
//  * the forward q tail rotation is applied on-the-fly per head into LDS (q is
//    only consumed here), so no standalone qh rope launch is needed;
//  * the inverse o tail rotation is applied after the output store.
struct alignas(8) AttentionBatchV3Args {
    uint64_t window, block, sinks;
    uint32_t pos, block_rows, heads, queries;
    float scale;
    vjdsparkattn::Query query[vjdsparkattn::kMaxQueries];
    uint64_t rope_table;
    int32_t rope_sign_q;
    int32_t rope_sign_o;
};
static_assert(sizeof(AttentionBatchV3Args) == 160, "AttentionBatchV3Args");

// q_b W4A4 tile + the independent KV block-store rows in one launch.
struct alignas(8) QbStoreV3Args {
    vjdsparkstraight::DenseArgs d;
    vjdsparkattn::BlockStoreArgs s;
};
static_assert(sizeof(QbStoreV3Args) == 248, "QbStoreV3Args");

// ob W4A4 tile with the attention HC-post folded into the per-element epilogue.
struct alignas(8) ObHcPostV3Args {
    uint64_t w, ws;
    struct Row {
        uint64_t x, xs, res, post, comb;
    } row[kMaxTokens];
    uint32_t rows, cols, m, pad;
};
static_assert(sizeof(ObHcPostV3Args) == 232, "ObHcPostV3Args");

// One autoregressive Markov step: embedding lookup (written for confidence),
// Markov-bias GEMV, tropical argmax, local partial fold and TP mailbox fold.
struct alignas(8) MarkovStepV3Args {
    uint64_t w;             // compact Markov head weight image
    uint64_t bias_out;      // optional fp32[rows] diagnostic bias output
    uint64_t base_x;        // base logits fp32[rows]
    uint64_t rowmap;        // optional u32[rows] -> global id map
    uint64_t out_next;      // &$did{step+1}
    uint64_t table;         // fp32[vocab][cols] Markov embedding table
    uint64_t token_id_ptr;  // &$did{step}
    uint64_t me_out;        // fp32[cols] embedding row output
    uint64_t part;          // u64 per-WG partial winners, [rows/4] entries
    uint64_t counter;       // u32 self-resetting arrival counter
    uint64_t status;        // &IoBlock::status
    uint64_t reserved;
    uint64_t peer_pair[4];  // per-rank BAR0 mailbox [2][tp_n] of 8-byte pairs
    uint64_t peer_flag[4];  // per-rank BAR0 flags [tp_n] u32
    uint32_t rows, cols, format, row0;
    uint32_t vocab, me, tp_n, epoch;
};
static_assert(sizeof(MarkovStepV3Args) == 12 * 8 + 8 * 8 + 8 * 4, "MarkovStepV3Args");
inline constexpr const char* kTailObject = "vj_dspark_markov_conf.hsaco";
struct alignas(8) MarkovConfArgs {
    MarkovStepV3Args step; // retain epoch offset for replay
    uint64_t weight, hidden, confidence;
    uint32_t dim, pad;
};
static_assert(sizeof(MarkovConfArgs) == 224, "MarkovConfArgs");
}  // namespace vjdsparkv3
