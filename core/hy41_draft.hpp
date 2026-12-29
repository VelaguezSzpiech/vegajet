// SPDX-License-Identifier: AGPL-3.0-only
// DFly2.1 of Hy4.1 Flash (spec: lane draft SPEC.md): everything host and device must agree on, without any device call.
// Kernel addressing (BF16 products), split of the draft weights over three cards, draft length, accept, pool list.
#pragma once
#include <stdint.h>
#include <math.h>

#include "core/hy41_layout.hpp"

namespace vegajet::hy41::draft {

constexpr uint32_t kLayers = 5, kMaxDrafts = 7, kBlock = kMaxDrafts + 1;   // bonus + 7
constexpr uint32_t kHeads = 32, kFfn = 9216, kFfnShare = 3072, kLcWidth = 3072, kLcShare = 1024, kLcRank = 128;
constexpr uint32_t kMaskToken = 120009;
constexpr uint32_t kTargetLayer[kLayers] = {25u, 29u, 33u, 37u, 41u};
constexpr float kRopeTheta = 1e7f;

// ---- BF16 product y[m][r] = sum_c W[r][c] x[m][c] (kernel vj_hy41_draft_mm, arguments DenseSetKA, fmt kBF16).
// W is TILED by the loader: blocks of 64 rows; in a block, column chunk cc = 8 columns, then lane (row % 64), then the 8 columns.
// One workgroup = one 64-row block of one segment; a lane is a row, its 8 BF16 per step are one 16-byte load, a wave reads
// 1 KiB in a row, the four waves split the columns (cols % 32 == 0). The inputs are the same for all lanes: scalar loads. No reduction between lanes.
constexpr uint32_t kTileRows = 64, kTileCols = 8, kMaxM = 8;
HY41_HD constexpr uint64_t mm_tile_elem(uint32_t block, uint32_t cols, uint32_t cc, uint32_t lane) {
    return ((uint64_t(block) * (cols / kTileCols) + cc) * kTileRows + lane) * kTileCols;
}
HY41_HD constexpr uint64_t mm_w_elem(uint32_t row, uint32_t cols, uint32_t col) {
    return mm_tile_elem(row / kTileRows, cols, col / kTileCols, row % kTileRows) + col % kTileCols;
}
HY41_HD constexpr uint32_t mm_groups(uint32_t rows) { return rows / kTileRows; }
// Fills wg_end and rows_per_group of the segments; returns the number of workgroups, 0 if a shape is not supported.
inline uint32_t mm_plan(DenseSetKA& a) {
    if (a.n_segs == 0u || a.n_segs > kMaxSegs || a.M == 0u || a.M > kMaxM || a.cols == 0u || a.cols % (4u * kTileCols) != 0u) return 0u;
    uint32_t wg = 0;
    for (uint32_t i = 0; i < a.n_segs; ++i) {
        DenseSeg& s = a.seg[i];
        if (s.fmt != kBF16 || s.rows == 0u || s.rows % kTileRows != 0u || s.y_stride < s.rows) return 0u;
        s.rows_per_group = kTileRows;
        s.wg_end = wg += mm_groups(s.rows);
    }
    return wg;
}

// ---- draft weights of one card (names without model.dfly_layers.I.)
// whole: self_attn.q_a_proj, kv_a_proj_with_mqa, q_b_proj, the k rows of kv_b_proj (all 32 heads, like sparse target layers),
//        all norms, sink, mtp_fusion.*, confidence_head.*, logit_correction norms and slot_scale, lc down_proj columns of kLcShare
// by value_cols of a sparse layer (whole heads 11/11/10): the v rows of kv_b_proj, linear_gate rows, o_proj columns
// by rows of 3072: mlp gate_proj and up_proj rows, mlp down_proj columns; by rows of 1024: lc gate_proj/up_proj rows
// by vocab_range: lc out_proj rows (and the target's output matrix)
// kv_b_proj [14336, 512] is stored per head [192 k rows | 256 v rows]; the loader cuts it into the two matrices.
HY41_HD constexpr uint32_t kv_b_k_row(uint32_t head, uint32_t j) { return head * (kNope + kHeadDim) + j; }          // j < 192
HY41_HD constexpr uint32_t kv_b_v_row(uint32_t head, uint32_t j) { return head * (kNope + kHeadDim) + kNope + j; }  // j < 256
HY41_HD constexpr uint64_t layer_bytes(uint32_t card) {
    const uint64_t v = value_cols(kTargetLayer[0], card).count;
    const uint64_t elems = uint64_t(kQRank) * kDim + uint64_t(kKvRow) * kDim + uint64_t(kHeads * kHeadDim) * kQRank
                         + uint64_t(kHeads * kNope) * kKvRank + v * kKvRank + v * kDim + uint64_t(kDim) * v
                         + 2ull * kFfnShare * kDim + uint64_t(kDim) * kFfnShare;
    const uint64_t norms = uint64_t(kQRank) + kKvRank + 3u * kDim + kHeads;   // q_a, kv_a, input, post_proj, post_attention, sink
    return 2u * elems + 4u * norms;
}
HY41_HD constexpr uint64_t shared_bytes(uint32_t card) {
    const uint64_t fusion = 2u * uint64_t(kDim) * 2u * kDim + 4u * 6ull * kDim;
    const uint64_t lc = 2u * (2ull * kLcShare * 2u * kDim + uint64_t(kLcRank) * kLcShare + uint64_t(vocab_range(card).count) * kLcRank)
                        + 4u * (2ull * kDim + kMaxDrafts);
    return fusion + lc + 4u * (kDim + (kDim + kLcRank) + 1u);   // final_norm, confidence head
}
HY41_HD constexpr uint64_t weight_bytes(uint32_t card) { return kLayers * layer_bytes(card) + shared_bytes(card); }
static_assert(weight_bytes(0) <= 720u * kMiB && weight_bytes(1) <= 720u * kMiB && weight_bytes(2) <= 720u * kMiB);

// ---- attention keys: the pools the target's indexer chose for the last accepted row (ascending, the last is that row's own
// pool), followed by the pools the block itself reaches. Positions up to the query row are visible, as in the target.
// anchor = position of the bonus token = number of cached positions. Returns the new count, 0 if the input is not as said.
constexpr uint32_t kSelWidth = kTopPools + 3;
HY41_HD constexpr uint32_t block_pools(uint32_t* sel, uint32_t n, uint32_t anchor, uint32_t rows) {
    if (anchor == 0u || rows == 0u || rows > kBlock || n == 0u || n > kTopPools || sel[n - 1u] != (anchor - 1u) / kPool) return 0u;
    for (uint32_t b = sel[n - 1u] + 1u; b <= (anchor + rows - 1u) / kPool; ++b) sel[n++] = b;
    return n;
}

// ---- accept: drafts d[0..L-1] were verified in rows 1..L of a target pass over [bonus, d...]; t[m] = greedy token of row m.
struct Accept {
    uint32_t matched;    // n
    uint32_t emitted;    // n + 1 tokens to serve: t[0..n]
    uint32_t next;       // the next bonus token, t[n]
    uint32_t new_pos;    // cached positions afterwards: pos of the bonus + n + 1
    uint32_t state_row;  // verify row whose head output and pool choice the next draft step reads: n
};
HY41_HD constexpr Accept accept(const uint32_t* d, const uint32_t* t, uint32_t len, uint32_t bonus_pos) {
    uint32_t n = 0;
    while (n < len && t[n] == d[n]) ++n;
    return {n, n + 1u, t[n], bonus_pos + n + 1u, n};
}

// ---- draft length. conf[s] = the drafter's probability that draft s matches given the ones before.
// Cost of a verify pass of 1 + L rows: base + row * L, plus the draft step. Take the L with the most expected tokens per second.
struct StepCost {
    float base, row, draft;   // any one time unit
};
inline uint32_t choose_len(const float* conf, uint32_t max_len, const StepCost& c, float* rate = nullptr) {
    float p = 1.0f, tok = 1.0f, best = 1.0f / c.base;   // L = 0: no draft step at all
    uint32_t len = 0;
    for (uint32_t L = 1; L <= max_len && L <= kMaxDrafts; ++L) {
        const float q = conf[L - 1u] < 0.0f ? 0.0f : conf[L - 1u] > 1.0f ? 1.0f : conf[L - 1u];
        p *= q;
        tok += p;
        const float r = tok / (c.draft + c.base + c.row * float(L));
        if (r > best) best = r, len = L;
    }
    if (rate) *rate = best;
    return len;
}

// ---- the small ops of a draft step (vj_hy41_draft_ops). FP32 rows are dense: row m of an n-wide buffer starts at m*n.
// rows: for m < M: v = x[m] (+ add[m]); sum_out[m] = v when set; out[m] = rms(v) * w. One workgroup of 256 per row.
struct NormKA { uint64_t x, add, w, out, sum_out; uint32_t n, M; };
// strided row norm for precomputing all lc hidden norms into pair slots: out[m*out_stride+i]
struct NormSKA { uint64_t x, w, out; uint32_t n, M, out_stride, pad; };
// fused post_norm + mlp_norm (two sequential RMS norms of one row in one workgroup, M rows):
//   x <- rms(x)*w_post; residual <- x + residual; out <- rms(residual)*w_mlp
struct NormFKA { uint64_t x, residual, w_post, w_mlp, out; uint32_t M, n, pad0, pad1; };
static_assert(sizeof(NormFKA) == 56);
// mul: a[i] = silu(g[i]) * u[i] for i < n (all rows in one buffer). n / 256 workgroups of 256, rounded up.
struct SiluKA { uint64_t g, u, a; uint32_t n, pad; };
// fusion: e[m] += gate[m] * f for m < 3, e is [M][kDim]. 12 workgroups of 256.
struct FuseKA { uint64_t e, f, gate0, gate1, gate2; uint32_t M, pad; };
// head of one slot: logit of row v = base[v] + dot(out[v], low), v < nvocab; best = {value bits, id + first}, ties to the lower id.
// Workgroups of 256 lanes over the vocabulary, each writes its own best into part[g]; the host or the next launch reduces.
struct Best { float value; uint32_t id; };
struct HeadKA { uint64_t base, out, low, part; uint32_t nvocab, first; };
constexpr uint32_t kHeadGroup = 256;
// confidence: c = sigmoid(dot(w[0..kDim), h) + dot(w[kDim..], low) + b). One workgroup of 256.
struct ConfKA { uint64_t w, b, h, low, c; };
static_assert(sizeof(NormKA) == 48 && sizeof(NormSKA) == 40 && sizeof(NormFKA) == 56 && sizeof(SiluKA) == 32 && sizeof(FuseKA) == 48 && sizeof(HeadKA) == 40 && sizeof(ConfKA) == 40);

// ---- draft attention over the target's sparse cache (vj_hy41_draft_attn), plain form: contexts below kMirrored only.
// Launch order per layer: norm, products (q_a, kv_a, gate), norm(qa), product q_b (own heads), append, attention, product o.
// append: cache rows anchor..anchor+M-1 from kv[M][576] = [rms(latent)*kv_norm | rotated key]; M groups of 256.
// attention: one group of 256 per own head. Row m sees the listed positions <= anchor+m; the block's pools must be listed.
// rope: f32[M][32][2] = cos, sin of position anchor+m and pair i (interleaved pairs, as the target's cache).
struct AppendKA { uint64_t cache, kv, kv_norm, rope; uint32_t anchor, M; };
struct AttnDKA {
    uint64_t cache, pools;                // pools u32[n_pools] ascending, the block's last
    uint64_t q;                           // f32[M][nh*256], product of the own q_b rows, not rotated
    uint64_t k_b, v_b;                    // BF16 tiles of the OWN heads: [nh*512][192], [nh*256][512]
    uint64_t sinks, rope, gate;           // f32[nh] own heads, f32[M][32][2], f32[M][nh*256] logits
    uint64_t scores, o;                   // scratch f32[nh][M][4*kSelWidth]; o f32[M][nh*256]
    uint32_t anchor, M, nh, n_pools;
};
static_assert(sizeof(AppendKA) == 40 && sizeof(AttnDKA) == 96);
constexpr uint32_t kDraftCols = kMaxDrafts * kSelWidth * kPool;   // LDS of the attention: 7 x 2060 scores
static_assert(kDraftCols * 4u <= 65536u - 256u && kDraftCols >= kMaxDrafts * (kKvRow + 8u));
// Head sharing in score/sum for long contexts: one group audits H heads on the same cache keys/values.
// Used only when n_pools >= kDraftAttnHPools so short contexts keep the higher group count.
constexpr uint32_t kDraftAttnHScore = 4u, kDraftAttnHSum = 3u, kDraftAttnHPools = 128u;
// heads per group of sum4H: as many as fit 64 registers (H = 4 with 7 rows needed 71)
HY41_HD constexpr uint32_t draft_hsum(uint32_t rows) { return rows <= 4u ? 4u : kDraftAttnHSum; }

}  // namespace vegajet::hy41::draft
