// SPDX-License-Identifier: AGPL-3.0-only
// Batched prefill of Hy4.1 Flash as a list of launches per card (host code only). The CPU proof (tests/test_hy41_prefill_ffn_emu.cpp) and the
// card probe (tools/hy41_prefill_ffn_probe.cpp) run the same list. N tokens, a multiple of 32; activations in groups of 32: [N / 32][column][32].
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#include "core/hy41_layout.hpp"
namespace vegajet::hy41::prefill {

struct Launch { std::string kernel; uint32_t gx, gy, block, bytes; bool barrier; alignas(8) uint8_t ka[512]; uint16_t layer = 0; const char* what = ""; };   // barrier: wait for everything before
using Alloc = std::function<uint64_t(const char* name, uint64_t bytes)>;

// ---- kernel arguments, same bytes as in ops/kernels/vj_hy41_prefill_*.hip
struct GemmKA { uint64_t w, x, y, scratch, count; uint32_t cols, rows, groups, stride, chunk, chunks, flags, mats, x_cols, y_rows; };
struct GemmMultiKA { uint64_t x, scratch, count; uint64_t w[3], y[3]; uint32_t rows[3], flags[3]; uint32_t cols, groups, stride, chunk, chunks, n_out; };
struct StreamKA { uint64_t x, xs, scratch, count, w[4], y[4]; uint32_t rb_end[4], flags[4]; uint32_t cols, groups, stride, workers, parts_max, mats, x_cols, y_rows; };
struct ExpertKA { uint64_t gate, up, tasks, x, y, table, y2, count; uint32_t gate_stride, up_stride, n_tasks, pad; };
struct PqExpertKA { uint64_t gate, up, tasks, x, y, table, y2, count, scratch, cnt; uint32_t gate_stride, up_stride, n_tasks, waves; };
struct MoeKA { uint64_t logits, bias, ids, w, bitmap, count, map, expert[5], token[5], x[5], d[5], u, out; uint32_t cap[5], N; float scale; uint32_t cls; };
struct QuantKA { uint64_t u; uint32_t N, pad; };      // vj_hy41_prefill_i8x.hip
struct GatherI8KA { uint64_t u, count, token[4], x[4]; uint32_t N, stride; };
struct ActKA { uint64_t g, v, y, count; float clamp; uint32_t per; };
struct ActAllKA { uint64_t d[4], a[4], count; uint32_t cap[4]; float clamp; uint32_t stride; };
struct QueryPreKA { uint64_t qa, kv, qa_norm, kv_norm, rope, cache, qr; uint32_t pos, sparse; };
struct TurnKA { uint64_t q, rope, qh; uint32_t nh, pad; };
struct ScoreKA { uint64_t qh, cache, sinks, e, mz, f, count; uint32_t pos, nh, W, sparse; };
struct LatentKA { uint64_t cache, e, f, lat; uint32_t pos, nh, W, sparse; };
struct PqCacheKA { uint64_t qh, cache, sinks, e, mz, f, count, lat, scratch, cnt; uint32_t pos, nh, W, sparse, groups, workers, parts_max, units; };
struct LatentV2KA { uint64_t cache, e, f, lat, scratch, count; uint32_t pos, nh, W, sparse, chunk_w, chunks; };
struct GateKA { uint64_t v, gate, o; };
struct SiteKA { uint64_t part[3], more[3], streams, post_norm, post, fn, scale, base, next_norm, out; uint32_t mixes, pad; };
struct SiteParKA { uint64_t part[3], more[3], streams, post_norm, post, fn, scale, base, next_norm, out; uint64_t scratch, count; uint32_t mixes, chunks; };
struct BeginPreKA { uint64_t emb, streams; uint32_t N, pad; };
struct PreExKA { uint64_t tx[3], rx[3], status, part, more, out; uint32_t card, tag, N, pad; };
struct PreEngramKA { uint64_t rows, norm, rn, kv, kv_b, gate, scale, gamma, streams; uint32_t N, pad; };
struct PreIndexStoreKA { uint64_t ik, k_norm, value, gate, ape, c_norm, pool_rope, raw, keys; uint32_t pos, N, real_n, pad; };
struct PreHeadLastKA { uint64_t w, cur, logits; uint32_t rows, cols, tok, pad; };
struct DiagKA { uint64_t x, scratch, count, w[4], y[4]; uint32_t rows[4], y_rows[4], flags[4], chunk[4], stride[4], kind[4]; uint32_t cols, x_cols, groups, mats, n_out, pad; };
struct PreArgmaxKA { uint64_t logits, best; uint32_t n, first; };
// Exchange by relay (ops/kernels/vj_hy41_prefill_relay.hip): card 1 sends halves, cards 0 and 2 add one half each and send the sums. Same bits, off by default.
struct PreRelayKA { uint64_t tx[3], rx[3], status, part, more, out; uint32_t card, tag, N, sum_at; };
inline bool relay_exchange = false;
constexpr uint32_t relay_lines(uint32_t N) { return N / 32u * 3277u; }                   // one half: 1536 columns, lines of 15 values, whole lines per group of 32 tokens
constexpr uint32_t relay_waves(uint32_t N) { return (relay_lines(N) + 15u) / 16u; }
// The box half of one sender (max_N x 16384 bytes, as today) holds the parts first and the sums behind them.
constexpr uint32_t relay_sum_at(uint32_t max_N) { return max_N * 8192u; }
static_assert(relay_lines(32) * 64u <= relay_sum_at(32) && sizeof(PreRelayKA) == 96);
// One tag per exchange. The cells of today's exchange carry 16 bits of it, the lines of the relay all 32: those never come round.
// Odd and even take turns always (boxes), and 0 or a multiple of 65536 never reaches today's cells: their all-zero cell would pass.
inline uint32_t next_ex_tag(uint32_t tag) { return tag >= (relay_exchange ? 0xFFFFFFFFu : 65535u) ? 3u - (tag & 1u) : tag + 1u; }
// First tag of a case after one with another exchange: `tag` is already the next one, the same parity below 65536 if this exchange needs that.
inline uint32_t first_ex_tag(uint32_t tag) { return !relay_exchange && tag > 65535u ? 2u + (tag & 1u) : tag; }
// In every word of a box between two cases. Today's cells refuse it for every tag. No word is refused by the relay for all 2^32 tags: this one is up to tag 914010 (zero only up to 3557).
constexpr uint32_t kBoxEmpty = 0x732C914Eu, kRelayTagMost = 900000u;
constexpr uint64_t pre_inbox_bytes(uint32_t max_N) { return uint64_t(kCards) * 2u * max_N * kCells * sizeof(Cell); }
constexpr uint32_t kTokenMajor = 1, kClasses = 5, kClasses4 = 4, kSiteChunks = 48;
constexpr uint32_t class_tokens(uint32_t c) { return 16u >> c; }
constexpr uint32_t class4_tokens(uint32_t c) { return 8u >> c; }
// Most tasks a class can have: 16 slots per token; the last tile of an expert goes to class c only with more than half of its slots used.
constexpr uint32_t class_cap(uint32_t c, uint32_t N) {
    return c == 0 ? N * 16 / 9 : std::min(kExperts, N * 16 / (c == 1 ? 5u : c == 2 ? 3u : c == 3 ? 2u : 1u));
}
constexpr uint32_t class4_cap(uint32_t c, uint32_t N) {
    return c == 0 ? N * 16 / 5 : std::min(kExperts, N * 16 / (c == 1 ? 3u : c == 2 ? 2u : 1u));
}

// Plan that keeps the tile groups of the two halves (plan_keep): an expert can have two tiles of 2, one from each half's rest and one more.
constexpr uint32_t keep_cap(uint32_t c, uint32_t N) { return c == 2u ? N * 8u : class4_cap(c, N); }

struct FfnWeights { uint64_t router, bias, routed_down, routed_up, sh_gate, sh_up, sh_down, e_gate, e_up, e_down; uint32_t layer; };
// q_b, k_b, sinks: from this card's first head on. nh whole heads.
struct AttnWeights { uint64_t q_a, kv_a, gate, q_b, k_b, v_b, out, q_a_norm, kv_a_norm, sinks; uint32_t nh, sparse; };
struct AttnBuffers { uint64_t qa, kv, gate, qr, q, qh, e, mz, f, count, lat, v, o, scratch, gemm_count; uint64_t total = 0; };
constexpr uint32_t kWindowWaves = 9;                                   // 512 positions before a group of 32 and its own
constexpr uint32_t score_waves(bool sparse, uint32_t pos, uint32_t N) { return sparse ? (pos + N + 63) / 64 : kWindowWaves; }
struct FfnBuffers {
    uint64_t u, logits, sg, sv, sz, lp, ids, w, bitmap, count, map, gemm_scratch, gemm_count;
    uint64_t ex_scratch, ex_count;         // partial sums of the even expert stream
    uint64_t expert[kClasses], token[kClasses], x[kClasses], a[kClasses], d[kClasses];
    uint64_t total = 0;
};
constexpr uint32_t kGemmChunk = 512;
// The cache is rounded to half. Shorter FP32 partials keep the KV projection
// inside the per-row rounding interval even after the opening HC site.
constexpr uint32_t kCacheChunk = 128;
inline uint32_t chunks_of(uint32_t cols, uint32_t chunk) { return (cols + chunk - 1) / chunk; }
// Batches of 128 rows with the sums of 64 rows (way rows128): every product and the latents are cut as in a batch of 64, and layers with IQ4_XS keep each token in the tile group of its own 64 rows
// (vj_hy41_prefill_rows128.hip). rows128_room: buffers are large enough for the pieces. A batch of any other size is cut as always.
inline bool rows128 = false, rows128_room = false;
inline uint32_t cut_rows(uint32_t N) { return rows128 && N == 128u ? 64u : N; }
inline bool mixed_iq4(uint32_t l) { return gate_fmt(l) == kIQ4_XS || up_fmt(l) == kIQ4_XS || down_fmt(l) == kIQ4_XS; }      // tiles of 8 and 4 add in another order than tiles of 2 and 1 only in this format
// Choose K-chunk (multiple of 64) to reach >= 480 waves (8 waves/CU on 60 CUs) for small GEMMs while bounding scratch chunks <= 24.
inline uint32_t choose_chunk(uint32_t rows, uint32_t cols, uint32_t N, uint32_t mats = 1, uint32_t max_chunk = kGemmChunk) {
    N = cut_rows(N); uint32_t ch = std::min(cols, max_chunk);
    const uint32_t base = (rows / 64u) * (N / 32u) * mats;
    while (ch > 64u && base * chunks_of(cols, ch) < 480u) {
        const uint32_t next = std::max(64u, (ch / 2u) & ~63u);
        if (next == ch || chunks_of(cols, next) > 24u) break;
        ch = next;
    }
    if (cols == 1536u && ch == 256u && base * 6u < 480u) ch = 192u;
    if (cols == 192u && ch > 64u && base < 480u) ch = 64u;
    return ch;
}
// Even stream (vj_hy41_pq_stream_*): the work is a line of tiles (64 rows x 64 columns x 32 tokens), every group of 64 threads gets the same share.
// Groups: as many as fit on the card at once (4 waves of up to 64 registers on each SIMD), not more than tiles, at most 24 parts per 64 rows (scratch),
// and enough of them that a part is not longer than max_chunk columns, where the caller asks for that (cache rows).
constexpr uint32_t kWavePlaces = 60u * 4u * 4u, kMaxParts = 24u;
struct StreamPlan { uint32_t tiles, workers, parts; };
inline StreamPlan stream_plan(uint32_t rows, uint32_t cols, uint32_t N, uint32_t mats = 1, uint32_t max_chunk = 0) {
    const uint32_t ct = cols / 64u, blocks = rows / 64u * (N / 32u) * mats, T = blocks * ct;
    uint32_t W = std::min({kWavePlaces, T, std::max(blocks, uint32_t(uint64_t(blocks) * (kMaxParts - 2u)))});
    if (max_chunk) W = std::max(W, (T + max_chunk / 64u - 1u) / (max_chunk / 64u));
    return {T, W, uint32_t(uint64_t(ct) * W / T) + 2u};
}
// partial sums per 64 rows that either form of the product may need
inline uint32_t parts_of(uint32_t rows, uint32_t cols, uint32_t N, uint32_t mats = 1) { return std::max({chunks_of(cols, choose_chunk(rows, cols, N, mats)), rows128_room ? chunks_of(cols, choose_chunk(rows, cols, 64u, mats)) : 0u, stream_plan(rows, cols, N, mats).parts}); }
inline uint32_t values_chunk_w(uint32_t nh, uint32_t W, uint32_t N) {
    if (W <= 1u) return 1u;
    const uint32_t base = nh * 8u * (cut_rows(N) / 32u);
    uint32_t target_k = std::min<uint32_t>(8u, W);
    while (target_k > 1u && base * (target_k - 1u) >= 960u) --target_k;
    return (W + target_k - 1u) / target_k;
}
// Even streams of the attention core (vj_hy41_pq_score, vj_hy41_pq_values): row blocks of 64 positions x 18 tiles, or of 64 latent columns x units of 32 positions
constexpr uint32_t kScoreUnits = kKvRow / 32u;
inline StreamPlan cache_plan(uint32_t rows, uint32_t units) {
    const uint32_t T = rows * units, W = std::min({kWavePlaces, T, std::max(rows, uint32_t(uint64_t(rows) * (kMaxParts - 2u)))}); return {T, W, uint32_t(uint64_t(units) * W / T) + 2u};
}
inline uint32_t values_units(bool sparse, uint32_t pos, uint32_t N) { const uint32_t last = pos + N - 32u; return (sparse ? last : std::min(last, 512u)) / 32u + 1u; }
inline uint64_t site_par_scratch_words(uint32_t N) { return uint64_t(N / 32u) * (11u * kSiteChunks + 6u) * 32u; }

// Even stream of the experts (vj_hy41_pq_up_*, _down_*): groups of 256 threads, as many as fit at once; per launch every wave has two places for partials.
// 8 launches side by side (4 classes, gate and up of a layer with two formats).
constexpr uint32_t kExpertGroups = 240u;
constexpr uint64_t expert_scratch_words(uint32_t T) { return uint64_t(kExpertGroups) * 4u * 2u * 64u * T; }
constexpr uint64_t kExpertScratchWords = 2u * (expert_scratch_words(8) + expert_scratch_words(4) + expert_scratch_words(2) + expert_scratch_words(1)), kExpertCountWords = 8u * kExpertGroups * 4u * 2u;
// bitmap and gemm_count must be zero before the first batch; the kernels leave them at zero.
inline FfnBuffers alloc_ffn(const Alloc& get, uint32_t N) {
    FfnBuffers b{}; const auto f = [&](const char* n, uint64_t words) { b.total += words * 4; return get(n, words * 4); };
    b.u = f("u", uint64_t(N) * kLatent), b.logits = f("logits", uint64_t(N) * kExperts), b.sg = f("sg", uint64_t(N) * 512), b.sv = f("sv", uint64_t(N) * 512), b.sz = f("sz", uint64_t(N) * 512);
    b.lp = f("lp", uint64_t(N) * kLatent), b.ids = f("ids", N * 16), b.w = f("w", N * 16), b.map = f("map", N * 16), b.bitmap = f("bitmap", 512 * N / 32), b.count = f("count", 5);
    // products that run side by side need their own scratch: router, routed_down, sh_gate, sh_up; then routed_up, sh_down
    const uint64_t sc1 = uint64_t(N) * (uint64_t(kExperts) * parts_of(kExperts, kDim, N) +
        uint64_t(kLatent + 2 * 512) * parts_of(kLatent + 2 * 512, kDim, N));
    const uint64_t sc1_v5 = uint64_t(N) * (kExperts + kLatent + 2 * 512) * chunks_of(kDim, kGemmChunk);
    const uint64_t sc2 = uint64_t(N) * kDim * (parts_of(kDim, 512, N) + parts_of(kDim, kLatent, N));
    b.gemm_scratch = f("gemm scratch", std::max({sc1, sc1_v5, sc2}));
    b.gemm_count = f("gemm count", N / 32 * std::max<uint64_t>(2 * kDim / 64, (kExperts + kLatent + 2 * 512) / 64));
    b.ex_scratch = f("expert scratch", kExpertScratchWords), b.ex_count = f("expert count", kExpertCountWords);
    for (uint32_t c = 0; c < kClasses; ++c) {
        const uint64_t C5 = class_cap(c, N), T5 = class_tokens(c);
        const uint64_t C4 = c < kClasses4 ? class4_cap(c, N) : 0u, T4 = c < kClasses4 ? class4_tokens(c) : 0u;
        const uint64_t C = std::max(C5, C4), slots = std::max(C5 * T5, C4 * T4);
        b.expert[c] = f("expert", C), b.token[c] = f("token", slots), b.x[c] = f("x", slots * kLatent), b.a[c] = f("a", slots * 512), b.d[c] = f("d", slots * kLatent);
    }
    return b;
}
// count and gemm_count must be zero before the first batch. waves: the largest score_waves() that will be asked for
inline AttnBuffers alloc_attn(const Alloc& get, uint32_t N, uint32_t nh, uint32_t waves) {
    AttnBuffers b{}; const auto f = [&](const char* n, uint64_t words) { b.total += words * 4; return get(n, words * 4); }; const uint64_t nv = nh * kHeadDim, M = N;
    b.qa = f("qa", M * kQRank), b.kv = f("kv", M * kKvRow), b.gate = f("gate", M * nv), b.qr = f("qr", M * kQRank), b.q = f("q", M * nv), b.qh = f("qh", M * nh * kKvRow);
    b.e = f("e", M * nh * waves * 64), b.mz = f("mz", M * nh * waves * 2), b.f = f("f", M * nh * waves), b.count = f("count", M / 32 * nh), b.lat = f("lat", M * nh * kKvRank), b.v = f("v", M * nv), b.o = f("o", M * nv);
    const uint64_t first = (kQRank + nv) * parts_of(uint32_t(kQRank + nv), kDim, N) + kKvRow * (chunks_of(kDim, kCacheChunk) + 2u);
    const uint64_t last = uint64_t(kDim) * parts_of(kDim, uint32_t(nv), N);
    const uint64_t qb_sc = nv * parts_of(uint32_t(nv), kQRank, N);
    const uint64_t kb_sc = uint64_t(nh) * kKvRank * parts_of(kKvRank, kNope, N, nh);
    const uint64_t vb_sc = nv * parts_of(kHeadDim, kKvRank, N, nh);
    const uint64_t val_sc = uint64_t(nh) * kKvRank * chunks_of(waves, values_chunk_w(nh, waves, N));
    // parts of a row block: at most one per unit + 2, and as many as 960 waves over the row blocks give
    const auto stream_words = [&](uint64_t rows, uint32_t units) { return uint64_t(rows * cache_plan(uint32_t(rows), units).parts * 2048u); };
    uint64_t pq_sc = stream_words(M / 32 * nh * waves, kScoreUnits); for (uint32_t w = 1; w <= waves; ++w) pq_sc = std::max({pq_sc, stream_words(M / 32 * nh * w, kScoreUnits), stream_words(M / 32 * nh * 8u, 2 * w - 1), stream_words(M / 32 * nh * 8u, 2 * w)});
    b.scratch = f("scratch", std::max({pq_sc, site_par_scratch_words(N), M * std::max({first, last, qb_sc, kb_sc, vb_sc, val_sc})}));
    b.gemm_count = f("gemm count", M / 32 * std::max<uint64_t>({(kQRank + kKvRow + nv) / 64, kDim / 64, nh * 8, nh * waves, 3u}));
    return b;
}
inline const char* fmt_name(uint32_t f) { return f == kIQ4_XS ? "iq4xs" : f == kIQ3_S ? "iq3s" : f == kIQ3_XXS ? "iq3xxs" : f == kIQ2_S ? "iq2s" : "iq2xxs"; }

// Expert tiles of 16 tokens (module vj_hy41_prefill_tiles): one launch reads two neighbour tiles of 8 of an expert. Same buffers, same bits. Off by default.
inline bool tiles16 = false;
// Old sites (module vj_hy41_prefill_sites_v1): the partial sums are read one at a time, as in every engine up to v14. Same bits, slower. Only as the old arm beside the new ones.
inline bool old_sites = false;
// Sites with 8 mixes with joined reads (module vj_hy41_prefill_sites_v2): the same sums in the same order, so the bits of today. The closing site and the site before the head keep today's kernels. Off by default.
inline bool joined_sites = false;
// Piece length of kv_a in the model's lists. 256 is what the new dense products use (error against double 1.3 times that of 128): to see in the emulator what the layers behind it make of that.
inline uint32_t kv_chunk = 128;
// Values of the attention core as even streams (vj_hy41_pq_values_*), scores as before. Another order of sums, so other bits. values_room: buffers are large enough for them.
inline bool even_values = false, values_room = false;
// Dense products without scalar loads of x (vj_hy41_pre_diag, module vj_hy41_prefill_dense): qa+gate+kv_a, out, routed_down+shared+router, shared_down. Off: today's launches.
// Other piece lengths, so other bits, only for kv_a, routed_down and the shared gate and up. dense_room: scratch is large enough for it. A batch always has N rows, a multiple of 32, the rest
// filler: there is one form for all batches.
inline bool dense_form = false, dense_room = false;
// Weighted latents with vector loads, no running sum in memory (module vj_hy41_prefill_vals): the factor of 64 positions goes into the probability, sums in pieces of latent_piece positions, so other bits.
// The number of pieces follows from the positions seen, not from a fixed count. 128: error against double at most 1.36 times today's, 192 and more are over the rule (1.5). Another value only in the emulator.
// MEASURED, card 0, us, before -> after (split-prefill-rows64, rows64a): window at 64 rows 229 -> 157, at 128 rows 506 -> 263, sparse at 1920 with 128 rows 727 -> 394
inline bool latents_form = false, latents_room = false;
inline uint32_t latent_piece = 128;
inline uint32_t latent_pieces(bool sparse, uint32_t pos, uint32_t N) { const uint32_t seen = sparse ? pos + N : std::min(pos + N, kWindow + 32u); return (seen + latent_piece - 1u) / latent_piece; }
// Columns of a piece, chosen per number of rows
struct DensePieces { uint32_t gate, kv, out, sh_down, moe, router; };
// 128 rows and more: MEASURED (diag1), 64 rows: MEASURED (rows64a)
// 64 rows, experts launch: routed_down+shared 512, router 128. MEASURED, card 0 (rows64a): 232 us against 246 with router 256 and 369 today; error of the worst matrix as today
inline DensePieces dense_pieces(uint32_t N) { return N == 64u ? DensePieces{512u, 256u, 512u, 128u, 512u, 128u} : DensePieces{512u, 256u, 512u, 128u, 256u, 128u}; }
// q_b, the values per head and routed_up in the same kernel, pieces of their own, 64 rows only. k_b stays in today's launch. Goes with dense_form (same module), other bits than today only where the piece
// length is another one (q_b of sparse layers, the values). MEASURED, card 0 (heads64a), us today -> new: q_b 173 -> 138 window, 157 -> 101 sparse; values 154 -> 109 and 174 -> 84; routed_up 159 -> 125
inline bool products_form = false;
// The same kernel (vj_hy41_pre_diag) with the piece lengths of today's launches: a row's columns and the pieces are added in the same order, so the bits of today. No bit of full64's lists changes.
// same_products: q_b, the values, routed up, shared down. same_dense: qa+gate+kv_a, router+rd+sh_gu, out. k_b stays in today's kernel, diag is slower there (heads64a). Not together with dense_form or products_form.
inline bool same_products = false, same_dense = false;
// Scores ("attend") without scalar loads of the queries (module vj_hy41_prefill_score), the bits of vj_hy41_pre_score_v2. The form follows from the kind of layer and the position alone, 64 rows only: sparse layers and window layers
// below position 512 with 16 tokens a wave (twice the groups in y), window layers from 512 on with 32 (the keys are read once, level 2 is the limit there).
// MEASURED, card 0 (attend64b): 85.0 and 85.9 us a token less at positions 0 to 383, 50.3 and 50.7 at 1536 to 1919
inline bool attend_form = false;
struct AttendForm { const char* kernel; uint32_t halves; };
inline AttendForm attend_of(bool sparse, uint32_t pos) { return sparse ? AttendForm{"vj_hy41_pre_attend_sparse", 2u} : pos < 512u ? AttendForm{"vj_hy41_pre_attend_window", 2u} : AttendForm{"vj_hy41_pre_attend_window32", 1u}; }
// Weighted latents without scalar loads of the probabilities in today's order of sums (module vj_hy41_prefill_vals_same), the bits of vj_hy41_pre_values_v2 with the same pieces. 64 rows only. Below position 128 today's kernel stays.
// MEASURED, card 0 (latents64a): 13.6 and 14.9 us a token less at positions 0 to 383, 53.1 and 50.7 at 1536 to 1919
inline bool same_latents = false;
inline bool same_latents_at(uint32_t pos) { return same_latents && pos >= 128u; }
// same_rest: Engram kv, index k and the products of layer 0 in dense() as well, with the piece lengths of today (lane plain, sums64a: 16.5 and 15.8 us a token less).
inline bool same_rest = false;
struct ProductPieces { uint32_t q_b, values_window, values_sparse, routed_up; };
inline ProductPieces product_pieces(uint32_t N) { if (N != 64u) { std::fprintf(stderr, "products: measured for 64 rows and for nothing else\n"); std::abort(); } return {256u, 256u, 128u, 256u}; }
inline DensePieces same_pieces(uint32_t nv, uint32_t N) { return {choose_chunk(kQRank + nv, kDim, N), kv_chunk, choose_chunk(kDim, nv, N), choose_chunk(kDim, 512u, N), choose_chunk(kLatent + 1024u, kDim, N), choose_chunk(kExperts, kDim, N)}; }
struct DenseOut { uint64_t w, y; uint32_t rows, flags, fmt, chunk; };
inline uint64_t dense_words(std::initializer_list<std::pair<uint32_t, uint32_t>> rows_chunk, uint32_t cols, uint32_t N) { uint64_t n = 0; for (auto [r, c] : rows_chunk) n += uint64_t(r) * chunks_of(cols, c) * N; return n; }
inline const char* plan_name() { return tiles16 ? "vj_hy41_pre_plan_v3" : "vj_hy41_pre_plan_v2"; }
// routed experts of the four formats with code books read x in pieces of 16 words, two in flight (vj_hy41_prefill_wide.hip, _v9_): the same sums in the same order, so the bits of _v7_ with any number of rows.
// MEASURED, card 0 (wide64a), 64 rows: up -28 to -34 %, down -20 to -28 %. IQ4_XS has read so from the start and keeps _v7_
inline bool wide_experts = false;
inline bool has_wide(bool down, uint32_t fmt) { return down ? fmt == kIQ3_S || fmt == kIQ3_XXS : fmt == kIQ3_S || fmt == kIQ3_XXS || fmt == kIQ2_S || fmt == kIQ2_XXS; }
// gate and up of the routed experts with INT8 inputs, one step a token (vj_hy41_prefill_i8x.hip, _i8_): NOT the bits of today. Mean KLD 0.0012, best word 383 of 384 (CPU check x8, 12-27). Off by default.
inline bool int8_inputs = false;
inline const char* expert_form(bool down, uint32_t fmt) { return int8_inputs && !down ? "_i8_t" : wide_experts && has_wide(down, fmt) ? "_v9_t" : "_v7_t"; }
// index store, query norm, top 16 and plan without their waiting (vj_hy41_prefill_small.hip, _s): the bits of today's kernels, up to 128 rows. Off by default.
inline bool small_launches = false;
inline bool even_streams = false;   // true: dense products, experts and attention core as even streams (vj_hy41_pq_*); off by default, no card has run them
inline bool two_rows = !std::getenv("HY_ONE_ROW");
class Builder {
public:
    std::vector<Launch> list;
    uint16_t cur_layer = 0;
    bool v6 = true;
    bool v7 = true;
    bool even = even_streams;
    // one class of expert tasks: up (gate and, with a.up, up in one launch) or down. half: 1 = second format of the same class
    void expert(bool down, uint32_t fmt, uint32_t c, const ExpertKA& a, const FfnBuffers& b, uint32_t half, bool barrier, const char* what) {
        const uint32_t T = class4_tokens(c); const std::string dir = down ? "down_" : "up_";
        if ((wide_experts || int8_inputs) && (tiles16 || even || (fmt != kIQ4_XS && !has_wide(down, fmt)))) { std::fprintf(stderr, "wide experts: no form for tiles of 16, even streams or this format\n"); std::abort(); }      // never quietly today's form
        if (tiles16 && !even && c == 0u) {       // a.count: number of all tiles of 8, four words further the number of pairs
            const uint32_t per = down ? 6u : a.up ? 4u : 2u, most = down ? 360u : 240u; ExpertKA p = a; p.count = a.count + 16u; p.n_tasks = a.n_tasks / 2u; p.pad = std::min(most, p.n_tasks * per);
            add("vj_hy41_pre_" + dir + fmt_name(fmt) + "_v8_t16", p.pad, 1, 256, p, barrier, what);
            return add("vj_hy41_pre_" + dir + fmt_name(fmt) + "_v8_t8", a.pad, 1, 256, a, false, what);
        }
        if (!even) return add("vj_hy41_pre_" + dir + fmt_name(fmt) + expert_form(down, fmt) + std::to_string(T), a.pad, 1, 256, a, barrier, what);
        uint64_t s = b.ex_scratch + half * (kExpertScratchWords / 2) * 4; for (uint32_t i = 0; i < c; ++i) s += expert_scratch_words(class4_tokens(i)) * 4;
        add("vj_hy41_pq_" + dir + fmt_name(fmt) + "_t" + std::to_string(T), kExpertGroups, 1, 256,
            PqExpertKA{a.gate, a.up, a.tasks, a.x, a.y, a.table, a.y2, a.count, s, b.ex_count + uint64_t(half * 4 + c) * kExpertGroups * 8 * 4, a.gate_stride, a.up_stride, a.n_tasks, kExpertGroups * 4}, barrier, what);
    }
    // dense Q8 products: two rows per lane halve the scalar loads; needs blocks of 128 rows
    static const char* q8_stream(const StreamKA& a) { bool pairs = two_rows; for (uint32_t e : a.rb_end) pairs &= e % 2u == 0u; return pairs ? "vj_hy41_pq_stream_r2" : "vj_hy41_pq_stream_f32"; }
    void stream(const char* kn, StreamKA a, uint32_t rows, uint32_t N, uint64_t& scratch, uint64_t& count, bool barrier, uint32_t mats, uint32_t chunk, const char* what) {
        const StreamPlan p = stream_plan(rows, a.cols, N, mats, chunk == kCacheChunk ? kCacheChunk : 0u);
        a.scratch = scratch; a.count = count; a.groups = N / 32 * mats; a.workers = p.workers; a.parts_max = p.parts; a.mats = mats;
        for (uint32_t i = 1; i < 4; ++i) a.rb_end[i] = std::max(a.rb_end[i], a.rb_end[i - 1]);
        const bool pairs = !std::strcmp(kn, "vj_hy41_pq_stream_r2"); if (pairs) a.workers = std::max(1u, p.workers / 2u);      // groups of two waves
        add(kn, a.workers, 1, pairs ? 128 : 64, a, barrier, what);
        scratch += uint64_t(N) * mats * rows * p.parts * 4; count += uint64_t(a.groups) * (rows / 64) * 4;
    }
    template <class KA> void add(const std::string& k, uint32_t gx, uint32_t gy, uint32_t block, const KA& ka, bool barrier, const char* what = "") {
        static_assert(sizeof(KA) <= sizeof(Launch::ka)); Launch l{k, gx, gy, block, sizeof(KA), barrier, {}, cur_layer, what}; std::memcpy(l.ka, &ka, sizeof ka); list.push_back(l);
    }
    // the four launches that have a small form: G = rows / 32
    void query_norm(uint32_t G, const QueryPreKA& a, const char* what = "") { if (small_launches) add("vj_hy41_pre_query_s", G * 4u, 1, 256, a, true, what); else add("vj_hy41_pre_query", G, 1, 1024, a, true, what); }
    template <class KA> void index_store(uint32_t N, const KA& a) { add(small_launches ? "vj_hy41_pre_index_store_s" : "vj_hy41_pre_index_store", N / kPool, 1, 256, a, false, "index store"); }
    void top16(uint32_t N, const MoeKA& m) { add(small_launches ? "vj_hy41_pre_router_s" : "vj_hy41_pre_router_v2", N, 1, 64, m, true, "top 16"); }
    void plan(uint32_t N, const MoeKA& m, const char* what = "") {
        if (small_launches && (tiles16 || N > 128u)) { std::fprintf(stderr, "small launches: no plan for tiles of 16 or more than 128 rows\n"); std::abort(); }      // never quietly today's form
        if (small_launches) add("vj_hy41_pre_plan_s", 1, 1, 1024, m, true, what); else add(plan_name(), 1, 1, 512, m, true, what);
    }
    // scratch and count are advanced past what the product uses
    void gemm_fmt(uint64_t w, uint64_t x, uint64_t y, uint32_t rows, uint32_t cols, uint32_t N, uint32_t flags, uint64_t& scratch, uint64_t& count, uint32_t fmt, bool barrier, uint32_t mats = 1, uint32_t x_cols = 0, uint32_t y_rows = 0, uint32_t chunk = kGemmChunk, const char* what = "gemm") {
        if (even && fmt != kBF16 && rows % 64u == 0u) {
            StreamKA a{}; a.x = x; a.w[0] = w; a.y[0] = y; a.rb_end[0] = rows / 64; a.flags[0] = flags; a.cols = cols; a.stride = fmt == kF32 ? cols * 4 : uint32_t(q8_stride(cols)); a.x_cols = x_cols ? x_cols : cols; a.y_rows = y_rows ? y_rows : rows;
            return stream(fmt == kF32 ? "vj_hy41_pq_stream_w32" : q8_stream(a), a, rows, N, scratch, count, barrier, mats, chunk, what);
        }
        const uint32_t G = N / 32 * mats, K = chunks_of(cols, chunk);
        const char* kn = fmt == kF32 ? "vj_hy41_pre_gemm_f32" : fmt == kBF16 ? "vj_hy41_pre_gemm_bf16" : "vj_hy41_pre_gemm_q8";
        const uint32_t st = fmt == kF32 ? cols * 4 : fmt == kBF16 ? cols * 2 : uint32_t(q8_stride(cols));
        add(kn, rows / 64, G * K, 64, GemmKA{w, x, y, scratch, count, cols, rows, G, st, chunk, K, flags, mats, x_cols ? x_cols : cols, y_rows ? y_rows : rows}, barrier, what);
        scratch += uint64_t(N) * mats * rows * K * 4; count += uint64_t(G) * (rows / 64) * 4;
    }
    void gemm_q8_multi(uint64_t x, const uint64_t w[3], const uint64_t y[3], const uint32_t rows[3], const uint32_t flags[3], uint32_t n_out, uint32_t cols, uint32_t N, uint64_t& scratch, uint64_t& count, bool barrier, uint32_t chunk, const char* what = "gemm_multi") {
        const uint32_t G = N / 32, K = chunks_of(cols, chunk), st = uint32_t(q8_stride(cols));
        uint32_t tot_rows = 0; for (uint32_t i = 0; i < n_out; ++i) tot_rows += rows[i];
        if (even) {
            StreamKA m{}; m.x = x; m.cols = cols; m.stride = st; uint32_t e = 0;
            for (uint32_t i = 0; i < n_out; ++i) { m.w[i] = w[i]; m.y[i] = y[i]; m.flags[i] = flags[i]; m.rb_end[i] = e += rows[i] / 64; }
            return stream(q8_stream(m), m, tot_rows, N, scratch, count, barrier, 1, chunk, what);
        }
        GemmMultiKA a{}; a.x = x; a.scratch = scratch; a.count = count;
        for (uint32_t i = 0; i < n_out; ++i) { a.w[i] = w[i]; a.y[i] = y[i]; a.rows[i] = rows[i]; a.flags[i] = flags[i]; }
        a.cols = cols; a.groups = G; a.stride = st; a.chunk = chunk; a.chunks = K; a.n_out = n_out;
        add("vj_hy41_pre_gemm_q8_multi", tot_rows / 64, G * K, 64, a, barrier, what);
        scratch += uint64_t(N) * tot_rows * K * 4; count += uint64_t(G) * (tot_rows / 64) * 4;
    }
    // up to four products of the same x in one launch, each with its own piece length. mats: as many matrices one behind the other, each with its own x (one per head)
    void dense(uint64_t x, std::initializer_list<DenseOut> outs, uint32_t cols, uint32_t N, uint64_t& scratch, uint64_t& count, bool barrier, const char* what, uint32_t mats = 1u) {
        DiagKA a{}; a.x = x; a.scratch = scratch; a.count = count; a.cols = a.x_cols = cols; a.groups = N / 32u * mats; a.mats = mats; uint32_t gx = 0, tiles = 0;
        for (const DenseOut& o : outs) { const uint32_t i = a.n_out++, t = o.rows / 64u * a.groups; a.w[i] = o.w; a.y[i] = o.y; a.rows[i] = a.y_rows[i] = o.rows; a.flags[i] = o.flags; a.chunk[i] = o.chunk; a.kind[i] = o.fmt == kF32 ? 0u : 1u;
            a.stride[i] = o.fmt == kF32 ? cols * 4u : uint32_t(q8_stride(cols)); gx += t * chunks_of(cols, o.chunk); tiles += t; }
        add("vj_hy41_pre_diag", gx, 1, 64, a, barrier, what); scratch += uint64_t(gx) * 8192u; count += uint64_t(tiles) * 4u;
    }
    void gemm(uint64_t w, uint64_t x, uint64_t y, uint32_t rows, uint32_t cols, uint32_t N, uint32_t flags, uint64_t& scratch, uint64_t& count, bool f32, bool barrier, uint32_t mats = 1, uint32_t x_cols = 0, uint32_t y_rows = 0, uint32_t chunk = kGemmChunk, const char* what = "gemm") {
        gemm_fmt(w, x, y, rows, cols, N, flags, scratch, count, f32 ? kF32 : kQ8_0, barrier, mats, x_cols, y_rows, chunk, what);
    }
    // cur [N/32][3072][32] -> partial of this card [N/32][3072][32]. pos: a multiple of 32; rope f32[N][32][2]. Without index selection:
    // sparse layers only while pos + N <= 2048. The cache rows of all N tokens are written before the first score.
    void attention(const AttnWeights& w, const AttnBuffers& b, uint64_t cur, uint64_t partial, uint64_t cache, uint64_t rope, uint32_t pos, uint32_t N) {
        const uint32_t nv = w.nh * kHeadDim, G = N / 32, W = score_waves(w.sparse, pos, N); uint64_t s = b.scratch, n = b.gemm_count; const auto again = [&] { s = b.scratch, n = b.gemm_count; };
        if (v6) {
            const uint64_t ws[3] = {w.q_a, w.gate, 0}, ys[3] = {b.qa, b.gate, 0};
            const uint32_t rs[3] = {kQRank, nv, 0}, fs[3] = {0, 0, 0};
            gemm_q8_multi(cur, ws, ys, rs, fs, 2, kDim, N, s, n, true, choose_chunk(kQRank + nv, kDim, N), "qa+gate");
            gemm(w.kv_a, cur, b.kv, kKvRow, kDim, N, 0, s, n, false, false, 1, 0, 0, kCacheChunk, "kv_a");
        } else {
            gemm(w.q_a, cur, b.qa, kQRank, kDim, N, 0, s, n, false, true);
            gemm(w.kv_a, cur, b.kv, kKvRow, kDim, N, 0, s, n, false, false, 1, 0, 0, kCacheChunk);
            gemm(w.gate, cur, b.gate, nv, kDim, N, 0, s, n, false, false);
        }
        query_norm(G, QueryPreKA{b.qa, b.kv, w.q_a_norm, w.kv_a_norm, rope, cache, b.qr, pos, w.sparse});
        again(); gemm(w.q_b, b.qr, b.q, nv, kQRank, N, 0, s, n, false, true, 1, 0, 0, v6 ? choose_chunk(nv, kQRank, N) : kGemmChunk);
        again(); gemm(w.k_b, b.q, b.qh, kKvRank, kNope, N, 0, s, n, false, true, w.nh, kHeadDim, kKvRow, v6 ? choose_chunk(kKvRank, kNope, N, w.nh) : kGemmChunk);
        add("vj_hy41_pre_turn", w.nh, G, 64, TurnKA{b.q, rope, b.qh, w.nh, 0}, false);
        if (even) {
            PqCacheKA k{b.qh, cache, w.sinks, b.e, b.mz, b.f, b.count, b.lat, b.scratch, b.gemm_count, pos, w.nh, W, w.sparse, G, 0, 0, kScoreUnits};
            const StreamPlan p = cache_plan(G * w.nh * W, kScoreUnits); k.workers = p.workers; k.parts_max = p.parts; add("vj_hy41_pq_score", p.workers, 1, 64, k, true);
            k.units = values_units(w.sparse, pos, N); const StreamPlan q = cache_plan(G * w.nh * 8u, k.units); k.workers = q.workers; k.parts_max = q.parts; add(w.sparse ? "vj_hy41_pq_values_sparse" : "vj_hy41_pq_values_window", q.workers, 1, 64, k, true);
        } else add(v6 ? "vj_hy41_pre_score_v2" : "vj_hy41_pre_score", w.nh * W, G, 64, ScoreKA{b.qh, cache, w.sinks, b.e, b.mz, b.f, b.count, pos, w.nh, W, w.sparse}, true);
        if (even) {}
        else if (v6) {
            const uint32_t cw = values_chunk_w(w.nh, W, N), ck = chunks_of(W, cw);
            add("vj_hy41_pre_values_v2", w.nh * 2u, G * ck, 256, LatentV2KA{cache, b.e, b.f, b.lat, b.scratch, b.gemm_count, pos, w.nh, W, w.sparse, cw, ck}, true);
        } else {
            add("vj_hy41_pre_values", w.nh * 8, G, 64, LatentKA{cache, b.e, b.f, b.lat, pos, w.nh, W, w.sparse}, true);
        }
        again(); gemm(w.v_b, b.lat, b.v, kHeadDim, kKvRank, N, 0, s, n, false, true, w.nh, 0, 0, v6 ? choose_chunk(kHeadDim, kKvRank, N, w.nh) : kGemmChunk);
        add("vj_hy41_pre_gate", N * nv / 1024, 1, 256, GateKA{b.v, b.gate, b.o}, true);
        again(); gemm(w.out, b.o, partial, kDim, nv, N, 0, s, n, false, true, 1, 0, 0, v6 ? choose_chunk(kDim, nv, N) : kGemmChunk);
    }
    void site(const SiteKA& a, uint32_t N, uint64_t scratch = 0, uint64_t count = 0, const char* what = "site") {
        if (!v6 || !scratch || !count) { add("vj_hy41_pre_site", N / 32, 1, 512, a, true, what); return; }
        SiteParKA p{};
        for (int i = 0; i < 3; ++i) { p.part[i] = a.part[i]; p.more[i] = a.more[i]; }
        p.streams = a.streams; p.post_norm = a.post_norm; p.post = a.post; p.fn = a.fn; p.scale = a.scale; p.base = a.base; p.next_norm = a.next_norm; p.out = a.out;
        p.scratch = scratch; p.count = count; p.mixes = a.mixes; p.chunks = kSiteChunks;
        const uint32_t G = N / 32u;
        const bool has_part = (a.part[0] | a.part[1] | a.part[2]) != 0;
        const bool joined = joined_sites && a.mixes == 8u;
        if (joined && (old_sites || a.part[1] || a.part[2] || a.more[0] || a.more[1] || a.more[2])) { std::fprintf(stderr, "joined sites: one summed output only, and not with the old sites\n"); std::abort(); }      // never quietly today's form
        const std::string old = joined ? "_v2" : old_sites ? "_v1" : "";
        if (has_part) add("vj_hy41_pre_site_part" + old, kSiteChunks, G, 256, p, true, what);
        add("vj_hy41_pre_site_mix" + old, kSiteChunks, G, 256, p, true, what);
        if (a.mixes) {
            add("vj_hy41_pre_site_out" + old, kSiteChunks, G, 256, p, true, what);
            add(std::string("vj_hy41_pre_site_norm") + (joined ? "_v2" : ""), kSiteChunks, G, 256, p, true, what);
        }
    }
    // cur [N/32][3072][32] -> two partials of this card, routed and shared, [N/32][3072][32] each; the exchange adds them.
    // table(fmt): code book on the card (hy41_prefill_tables.hpp)
    void ffn(const FfnWeights& w, const FfnBuffers& b, uint64_t cur, uint64_t routed, uint64_t shared, uint32_t N, float scale, const std::function<uint64_t(uint32_t)>& table) {
        uint64_t s = b.gemm_scratch, n = b.gemm_count;
        if (v6) {
            gemm(w.router, cur, b.logits, kExperts, kDim, N, kTokenMajor, s, n, true, true, 1, 0, 0, choose_chunk(kExperts, kDim, N), "router");
            const uint64_t ws[3] = {w.routed_down, w.sh_gate, w.sh_up}, ys[3] = {b.u, b.sg, b.sv};
            const uint32_t rs[3] = {kLatent, 512, 512}, fs[3] = {kTokenMajor, 0, 0};
            gemm_q8_multi(cur, ws, ys, rs, fs, 3, kDim, N, s, n, false, choose_chunk(kLatent + 1024, kDim, N), "rd+sh_gu");
        } else {
            gemm(w.router, cur, b.logits, kExperts, kDim, N, kTokenMajor, s, n, true, true);
            gemm(w.routed_down, cur, b.u, kLatent, kDim, N, kTokenMajor, s, n, false, false);
            gemm(w.sh_gate, cur, b.sg, 512, kDim, N, 0, s, n, false, false);
            gemm(w.sh_up, cur, b.sv, 512, kDim, N, 0, s, n, false, false);
        }
        MoeKA m{}; m.logits = b.logits, m.bias = w.bias, m.ids = b.ids, m.w = b.w, m.bitmap = b.bitmap, m.count = b.count, m.map = b.map, m.u = b.u, m.out = b.lp, m.N = N, m.scale = scale;
        if (v7) {
            for (uint32_t c = 0; c < kClasses4; ++c) m.expert[c] = b.expert[c], m.token[c] = b.token[c], m.x[c] = b.x[c], m.d[c] = b.d[c], m.cap[c] = class4_cap(c, N);
            top16(N, m);
            add("vj_hy41_pre_act", N * 512 / 1024, 1, 256, ActKA{b.sg, b.sv, b.sz, 0, 0.f, 0}, false);
            plan(N, m);
            m.cls = 64u;
            add("vj_hy41_pre_gather_all", 64u * 6u, 1, 256, m, true);
            const uint32_t gf = gate_fmt(w.layer), uf = up_fmt(w.layer), df = down_fmt(w.layer), gs = uint32_t(expert_gate_stride(gf)), us = uint32_t(expert_gate_stride(uf)), ds = uint32_t(expert_down_stride(df));
            const auto count = [&](uint32_t c) { return b.count + 4 * c; };
            const auto half4 = [&](uint32_t c) { return uint64_t(m.cap[c]) * class4_tokens(c) * 512 * 4; };
            for (uint32_t c = 0; c < kClasses4; ++c) {
                const bool same = gf == uf;
                const uint32_t up_gx = std::min<uint32_t>(240u, m.cap[c] * (same ? 4u : 2u));
                expert(false, gf, c, ExpertKA{w.e_gate, same ? w.e_up : 0, b.expert[c], b.x[c], b.d[c], table(gf), b.d[c] + half4(c), count(c), gs, us, m.cap[c], up_gx}, b, 0, c == 0, "expert up");
                if (!same) {
                    const uint32_t up_gx2 = std::min<uint32_t>(240u, m.cap[c] * 2u);
                    expert(false, uf, c, ExpertKA{w.e_up, 0, b.expert[c], b.x[c], b.d[c] + half4(c), table(uf), 0, count(c), us, 0, m.cap[c], up_gx2}, b, 1, false, "expert up");
                }
            }
            ActAllKA aa{};
            for (uint32_t c = 0; c < kClasses4; ++c) { aa.d[c] = b.d[c]; aa.a[c] = b.a[c]; aa.cap[c] = m.cap[c]; }
            aa.count = b.count; aa.clamp = kExpertClamp; aa.stride = 240u;
            add("vj_hy41_pre_act_all", 240u, 1, 256, aa, true);
            for (uint32_t c = 0; c < kClasses4; ++c) {
                const uint32_t dn_gx = std::min<uint32_t>(360u, m.cap[c] * 6u);
                expert(true, df, c, ExpertKA{w.e_down, 0, b.expert[c], b.a[c], b.d[c], table(df), 0, count(c), ds, 0, m.cap[c], dn_gx}, b, 0, c == 0, "expert down");
            }
            s = b.gemm_scratch, n = b.gemm_count;
            gemm(w.sh_down, b.sz, shared, kDim, 512, N, 0, s, n, false, false, 1, 0, 0, v6 ? choose_chunk(kDim, 512, N) : kGemmChunk);
            add("vj_hy41_pre_combine_v2", 6, (N / 32u) * 8u, 256, m, true);
            gemm(w.routed_up, b.lp, routed, kDim, kLatent, N, 0, s, n, false, true, 1, 0, 0, v6 ? choose_chunk(kDim, kLatent, N) : kGemmChunk);
            return;
        }
        for (uint32_t c = 0; c < kClasses; ++c) m.expert[c] = b.expert[c], m.token[c] = b.token[c], m.x[c] = b.x[c], m.d[c] = b.d[c], m.cap[c] = class_cap(c, N);
        add("vj_hy41_pre_router", N, 1, 64, m, true);
        add("vj_hy41_pre_act", N * 512 / 1024, 1, 256, ActKA{b.sg, b.sv, b.sz, 0, 0.f, 0}, false);
        add("vj_hy41_pre_plan", 1, 1, 512, m, true);
        if (wide_experts) { std::fprintf(stderr, "wide experts: not in the old list\n"); std::abort(); }
        const auto T = [](uint32_t c) { return "_t" + std::to_string(class_tokens(c)); };
        for (uint32_t c = 0; c < kClasses; ++c) { m.cls = c; add("vj_hy41_pre_gather" + T(c), m.cap[c] * 6, 1, 256, m, c == 0); }
        const uint32_t gf = gate_fmt(w.layer), uf = up_fmt(w.layer), df = down_fmt(w.layer), gs = uint32_t(expert_gate_stride(gf)), us = uint32_t(expert_gate_stride(uf)), ds = uint32_t(expert_down_stride(df));
        const auto count = [&](uint32_t c) { return b.count + 4 * c; };
        const auto half = [&](uint32_t c) { return uint64_t(m.cap[c]) * class_tokens(c) * 512 * 4; };      // g and v wait in the d buffers
        for (uint32_t c = 0; c < kClasses; ++c) {
            const bool same = gf == uf;           // layer 15 has two formats: two launches
            add(std::string("vj_hy41_pre_up_") + fmt_name(gf) + T(c), m.cap[c] * (same ? 4 : 2), 1, 256, ExpertKA{w.e_gate, same ? w.e_up : 0, b.expert[c], b.x[c], b.d[c], table(gf), b.d[c] + half(c), count(c), gs, us, 0, 0}, c == 0);
            if (!same) add(std::string("vj_hy41_pre_up_") + fmt_name(uf) + T(c), m.cap[c] * 2, 1, 256, ExpertKA{w.e_up, 0, b.expert[c], b.x[c], b.d[c] + half(c), table(uf), 0, count(c), us, 0, 0, 0}, false);
        }
        for (uint32_t c = 0; c < kClasses; ++c) add("vj_hy41_pre_act", uint32_t((half(c) / 4 + 1023) / 1024), 1, 256, ActKA{b.d[c], b.d[c] + half(c), b.a[c], count(c), kExpertClamp, 512 * class_tokens(c)}, c == 0);
        for (uint32_t c = 0; c < kClasses; ++c) add(std::string("vj_hy41_pre_down_") + fmt_name(df) + T(c), m.cap[c] * 6, 1, 256, ExpertKA{w.e_down, 0, b.expert[c], b.a[c], b.d[c], table(df), 0, count(c), ds, 0, 0, 0}, c == 0);
        s = b.gemm_scratch, n = b.gemm_count;
        gemm(w.sh_down, b.sz, shared, kDim, 512, N, 0, s, n, false, false, 1, 0, 0, v6 ? choose_chunk(kDim, 512, N) : kGemmChunk);        // beside the down products
        add("vj_hy41_pre_combine", 6, N / 32, 256, m, true);
        gemm(w.routed_up, b.lp, routed, kDim, kLatent, N, 0, s, n, false, true, 1, 0, 0, v6 ? choose_chunk(kDim, kLatent, N) : kGemmChunk);
    }
};
static_assert(sizeof(QueryPreKA) == 64 && sizeof(TurnKA) == 32 && sizeof(ScoreKA) == 72 && sizeof(LatentKA) == 48 && sizeof(LatentV2KA) == 72 && sizeof(PqCacheKA) == 112 && sizeof(GateKA) == 24 && sizeof(SiteKA) == 120 && sizeof(SiteParKA) == 136);
static_assert(sizeof(DiagKA) == 208 && sizeof(GemmKA) == 80 && sizeof(GemmMultiKA) == 120 && sizeof(ExpertKA) == 80 && sizeof(MoeKA) == 264 && sizeof(ActKA) == 40 && sizeof(ActAllKA) == 96);
static_assert(sizeof(BeginPreKA) == 24 && sizeof(PreExKA) == 96 && sizeof(PreEngramKA) == 80 && sizeof(PreIndexStoreKA) == 88 && sizeof(PreHeadLastKA) == 40 && sizeof(PreArgmaxKA) == 24);
}  // namespace vegajet::hy41::prefill
