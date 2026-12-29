// SPDX-License-Identifier: AGPL-3.0-only
// Whole 42-layer batched prefill of Hy4.1 Flash on 3 cards (host code only): buffers, RoPE inputs, and ModelBuilder matching core/hy41_step.hpp.
#pragma once
#include "core/hy41_far_pre.hpp"
#include "core/hy41_loader.hpp"
#include "core/hy41_prefill.hpp"
#include "core/hy41_prefill_tables.hpp"
#include <cmath>
#include <map>

namespace vegajet::hy41::prefill {

struct ModelBuffers {
    uint64_t streams, post, cur, part, part2, reduced;
    uint64_t emb, rope_s, rope_w, pool_rope;
    uint64_t en_rows[4], en_rn, en_kv;
    uint64_t dg, dv, dz;                  // layer 0 dense FFN
    uint64_t ik;                          // sparse index k [N][128]
    uint64_t logits, best;
    uint64_t inbox, status;               // prefill peer-mapped exchange inbox + 4 B status
    uint64_t window[kLayers], sparse[kLayers], raw[kLayers], keys[kLayers];
    uint64_t iq, iw, q8, score, sel, stage, key_stage, lists, packed[kLayers], screen[kLayers];      // context over 2048 (core/hy41_far_pre.hpp)
    uint32_t far_format = 0;
    uint32_t context = 0;
    uint64_t tables[5];                   // IQ2_XXS, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS
    AttnBuffers attn;
    FfnBuffers ffn;
    uint64_t gemm_scratch, gemm_count;
    uint64_t total = 0;

    uint64_t table(uint32_t fmt) const {
        return fmt == kIQ2_XXS ? tables[0] : fmt == kIQ3_XXS ? tables[1] : fmt == kIQ3_S ? tables[2] : fmt == kIQ2_S ? tables[3] : tables[4];
    }
};

inline uint32_t table_slot(uint32_t fmt) {
    return fmt == kIQ2_XXS ? 0u : fmt == kIQ3_XXS ? 1u : fmt == kIQ3_S ? 2u : fmt == kIQ2_S ? 3u : 4u;
}

inline ModelBuffers alloc_model(const Alloc& get, uint32_t card, uint32_t N, uint32_t context, uint32_t layers = kLayers, bool all_logits = true, uint32_t far_format = far::kFar8, bool compact_pair = false) {
    ModelBuffers b{}; b.context = context, b.far_format = far_format;
    const auto f = [&](const char* n, uint64_t words) { b.total += words * 4u; return get(n, words * 4u); };
    const auto raw = [&](const char* n, uint64_t bytes) { b.total += bytes; return get(n, bytes); };
    const uint64_t M = N;
    // The batched prefill reads at most kTopPositions positions; longer prompts continue with one-row decode steps (tail mode),
    // which share the caches below. Only the caches and index keys grow with context; prefill activations stay at the 2048 shape.
    const uint32_t pf_context = std::min(context, uint32_t(kTopPositions));
    const uint32_t nh_win = head_range(2u, card).count, nv_win = nh_win * kHeadDim;
    const uint32_t nh_sp = head_range(0u, card).count, nv_sp = nh_sp * kHeadDim;
    const uint32_t sp_waves = score_waves(true, pf_context > N ? pf_context - N : 0u, N);
    const uint64_t max_hw = std::max(uint64_t(nh_win) * kWindowWaves, uint64_t(nh_sp) * sp_waves);

    // Paired reader only. Engram -> attention -> routed FFN are separated by
    // barriers. Reuse whole allocations, never suballocate across a bounds region.
    // X is dead after the last expert up, before act_all writes A. Counters,
    // bitmaps and inputs of the next batch must remain dedicated allocations.
    if (compact_pair) {
        if (N != 128 || !rows128_room || !rows128 || even_streams || tiles16 || int8_inputs) std::abort();
        const uint64_t attn_words[kClasses4] = {std::max(M * 15360u, M * max_hw * 64u), M * nh_win * kKvRow, M * nh_win * kKvRank, M * nv_win};
        for (uint32_t c = 0; c < kClasses4; ++c) {
            const uint64_t cap = keep_cap(c, N), slots = cap * class4_tokens(c);
            b.ffn.expert[c] = f("pre_exp", cap);
            b.ffn.token[c] = f("pre_tok", slots);
            const uint64_t scores = !c && context > kTopPositions ? uint64_t(far::kPreRows) * far::part_most(context) : 0;
            b.ffn.x[c] = f("pre_x", std::max(scores, slots * kLatent));
            b.ffn.a[c] = b.ffn.x[c];
            b.ffn.d[c] = f("pre_d", std::max(attn_words[c], slots * kLatent));
        }
        static_assert(kInterShare <= kLatent);
    }
    b.streams = f("pre_streams", M * kWide);
    b.post = f("pre_post", M * 4u);
    b.cur = f("pre_cur", M * kDim);
    b.part = f("pre_part", M * kDim);
    b.part2 = f("pre_part2", M * kDim);
    b.reduced = f("pre_reduced", M * kDim);
    b.emb = f("pre_emb", M * kDim);
    b.rope_s = f("pre_rope_s", M * kRot);
    b.rope_w = f("pre_rope_w", M * kRot);
    b.pool_rope = f("pre_pool_rope", (M / kPool) * kRot);
    for (uint32_t e = 0; e < 4u; ++e) b.en_rows[e] = f("pre_en_rows", M * 1536u);
    b.en_rn = f("pre_en_rn", M * 1536u);
    b.en_kv = compact_pair ? b.ffn.d[0] : f("pre_en_kv", M * 15360u);
    b.dg = f("pre_dg", M * kDenseShare);
    b.dv = f("pre_dv", M * kDenseShare);
    b.dz = f("pre_dz", M * kDenseShare);
    b.ik = f("pre_ik", M * kIdxDim);

    const uint64_t vc = vocab_range(card).count;
    b.logits = f("pre_logits", (all_logits ? M : 1ull) * vc);
    b.best = f("pre_best", (all_logits ? M : 1ull) * 2u);

    // Attention activations (shared gemm_scratch / gemm_count below)
    b.attn.qa = f("pre_qa", M * kQRank);
    b.attn.kv = f("pre_kv", M * kKvRow);
    b.attn.gate = f("pre_gate", M * nv_win);
    b.attn.qr = f("pre_qr", M * kQRank);
    b.attn.q = compact_pair ? b.ffn.d[3] : f("pre_q", M * nv_win);
    b.attn.qh = compact_pair ? b.ffn.d[1] : f("pre_qh", M * nh_win * kKvRow);
    b.attn.e = compact_pair ? b.ffn.d[0] : f("pre_e", M * max_hw * 64u);
    b.attn.mz = f("pre_mz", M * max_hw * 2u);
    b.attn.f = f("pre_f", M * max_hw);
    b.attn.count = f("pre_attn_cnt", (M / 32u) * nh_win);
    b.attn.lat = compact_pair ? b.ffn.d[2] : f("pre_lat", M * nh_win * kKvRank);
    b.attn.v = f("pre_v", M * nv_win);
    b.attn.o = f("pre_o", M * nv_win);

    // FFN activations (shared gemm_scratch / gemm_count below)
    b.ffn.u = f("pre_u", M * kLatent);
    b.ffn.logits = f("pre_rlogits", M * kExperts);
    b.ffn.sg = f("pre_sg", M * kInterShare);
    b.ffn.sv = f("pre_sv", M * kInterShare);
    b.ffn.sz = f("pre_sz", M * kInterShare);
    b.ffn.lp = f("pre_lp", M * kLatent);
    b.ffn.ids = f("pre_ids", M * kTopK);
    b.ffn.w = f("pre_w", M * kTopK);
    b.ffn.map = f("pre_map", M * kTopK);
    b.ffn.bitmap = f("pre_bitmap", uint64_t(kExperts) * (M / 32u));
    b.ffn.count = f("pre_moe_cnt", kClasses);
    if (!compact_pair) for (uint32_t c = 0; c < kClasses; ++c) {
        const uint64_t C5 = class_cap(c, N), T5 = class_tokens(c);
        const uint64_t C4 = c < kClasses4 ? class4_cap(c, N) : 0u, T4 = c < kClasses4 ? class4_tokens(c) : 0u;
        const uint64_t C = std::max({C5, C4, rows128_room && c < kClasses4 ? uint64_t(keep_cap(c, N)) : uint64_t(0)}), slots = std::max({C5 * T5, C4 * T4, rows128_room ? C * T4 : uint64_t(0)});
        b.ffn.expert[c] = f("pre_exp", C);
        b.ffn.token[c] = f("pre_tok", slots);
        b.ffn.x[c] = f("pre_x", slots * kLatent);
        b.ffn.a[c] = f("pre_a", slots * kInterShare);
        b.ffn.d[c] = f("pre_d", slots * kLatent);
    }

    // Shared GEMM scratch and completion counters across every GEMM phase (sized for BOTH window & sparse adaptive choose_chunk + values_v2 + site_par)
    const uint64_t sc_attn1_w = M * ((kQRank + nv_win) * parts_of(kQRank + nv_win, kDim, N) +
        kKvRow * (chunks_of(kDim, kCacheChunk) + 2u));
    const uint64_t sc_attn1_s = M * ((kQRank + nv_sp) * parts_of(kQRank + nv_sp, kDim, N) +
        kKvRow * (chunks_of(kDim, kCacheChunk) + 2u) + kIdxDim * parts_of(kIdxDim, kDim, N));
    const uint64_t sc_attn_h = M * std::max<uint64_t>({
        uint64_t(nv_win) * parts_of(nv_win, kQRank, N),
        uint64_t(nv_sp)  * parts_of(nv_sp, kQRank, N),
        uint64_t(nh_win) * kKvRank * parts_of(kKvRank, kNope, N, nh_win),
        uint64_t(nh_sp)  * kKvRank * parts_of(kKvRank, kNope, N, nh_sp),
        uint64_t(nv_win) * parts_of(kHeadDim, kKvRank, N, nh_win),
        uint64_t(nv_sp)  * parts_of(kHeadDim, kKvRank, N, nh_sp),
        uint64_t(nh_sp)  * kKvRank * chunks_of(sp_waves, values_chunk_w(nh_sp, sp_waves, rows128_room ? 64u : N)),
        uint64_t(nh_win) * kKvRank * chunks_of(kWindowWaves, values_chunk_w(nh_win, kWindowWaves, rows128_room ? 64u : N))});
    const uint64_t sc_attn_out = M * kDim * std::max<uint64_t>(
        parts_of(kDim, nv_win, N),
        parts_of(kDim, nv_sp, N));
    const uint64_t sc_dense = M * std::max<uint64_t>(2ull * kDenseShare * std::max(parts_of(kDenseShare, kDim, N), parts_of(2 * kDenseShare, kDim, N)),
        uint64_t(kDim) * parts_of(kDim, kDenseShare, N));
    const uint64_t sc_moe1 = M * (uint64_t(kExperts) * parts_of(kExperts, kDim, N) +
        uint64_t(kLatent + 2u * kInterShare) * parts_of(kLatent + 2u * kInterShare, kDim, N));
    const uint64_t sc_moe2 = M * kDim * (parts_of(kDim, kInterShare, N) + parts_of(kDim, kLatent, N));
    const uint64_t sc_engram = M * 15360u * parts_of(15360u, 1536u, N);
    const uint64_t sc_head = all_logits ? M * vc * chunks_of(kDim, kGemmChunk) : 0ull;
    uint64_t sc_values = 0; if (values_room) for (const auto& [heads, waves] : {std::pair<uint32_t, uint32_t>{nh_win, kWindowWaves}, std::pair<uint32_t, uint32_t>{nh_sp, sp_waves}})
        for (uint32_t u = 1; u <= 2u * waves; ++u) { const uint32_t rows = M / 32u * heads * 8u; sc_values = std::max(sc_values, uint64_t(rows) * cache_plan(rows, u).parts * 2048u); }
    const uint64_t sc_lat = latents_room ? M * kKvRank * std::max<uint64_t>(uint64_t(nh_win) * latent_pieces(false, kWindow, N), uint64_t(nh_sp) * latent_pieces(true, pf_context > N ? pf_context - N : 0u, N)) : 0ull;
    uint64_t sc_dg = 0; if (dense_room) { const DensePieces p = dense_pieces(N);      // the index product stands beside the first launch, in today's form
        sc_dg = std::max({dense_words({{kQRank + nv_win, p.gate}, {kKvRow, p.kv}}, kDim, N), dense_words({{kQRank + nv_sp, p.gate}, {kKvRow, p.kv}}, kDim, N) + M * kIdxDim * parts_of(kIdxDim, kDim, N),
            dense_words({{kDim, p.out}}, nv_win, N), dense_words({{kDim, p.out}}, nv_sp, N), dense_words({{kLatent + 2u * kInterShare, p.moe}, {kExperts, p.router}}, kDim, N),
            dense_words({{kDim, p.sh_down}}, kInterShare, N) + M * kDim * parts_of(kDim, kLatent, N)}); }
    const uint64_t sc_long = context > kTopPositions ? dense_words({{kIdxHeads * kIdxDim, 512u}}, kQRank, N) : 0ull;
    const uint64_t max_sc = std::max<uint64_t>({sc_dg, sc_values, sc_lat, sc_long, site_par_scratch_words(N), sc_attn1_w, sc_attn1_s, sc_attn_h, sc_attn_out, sc_dense, sc_moe1, sc_moe2, sc_engram, sc_head});
    b.gemm_scratch = f("pre_gemm_scratch", max_sc);
    const uint64_t max_cnt = (M / 32u) * std::max<uint64_t>({(kQRank + kKvRow + nv_win + kIdxDim) / 64u, uint64_t(nh_win) * 8u, 2ull * kDenseShare / 64u,
        (kExperts + kLatent + 2u * kInterShare) / 64u, 2ull * kDim / 64u, 15360u / 64u, all_logits ? vc / 64u : 0ull, 3u});
    b.gemm_count = f("pre_gemm_count", max_cnt);
    if (!compact_pair) { // only the even expert kernels need this pair
        b.ffn.ex_scratch = f("pre_expert_scratch", kExpertScratchWords); b.ffn.ex_count = f("pre_expert_count", kExpertCountWords);
    }
    b.attn.scratch = b.gemm_scratch; b.attn.gemm_count = b.gemm_count;
    b.ffn.gemm_scratch = b.gemm_scratch; b.ffn.gemm_count = b.gemm_count;

    // Codebooks for all 5 IQ formats
    const uint32_t fmts[5] = {kIQ2_XXS, kIQ3_XXS, kIQ3_S, kIQ2_S, kIQ4_XS};
    for (uint32_t i = 0; i < 5u; ++i) b.tables[i] = f("pre_table", prefill_table(fmts[i]).size());

    // Index scan buffers of the sparse layers past kTopPositions (only when context > 2048)
    if (context > kTopPositions) {
        b.iq = f("pre_iq", M * kIdxHeads * kIdxDim);
        b.iw = f("pre_iw", M * kIdxHeads);
        b.score = compact_pair ? b.ffn.x[0] : f("pre_score", M * far::part_most(context)); b.q8 = f("pre_q8", far::q8_bytes(M) / 4u);
        b.sel = f("pre_sel", M * kTopPools);
        b.stage = raw("pre_stage", M * kCacheRowBytes);
        b.key_stage = f("pre_key_stage", M / kPool * kIdxDim);
        b.lists = f("pre_lists", M * kDim);
    }
    // KV and index caches (exact same sizes and layout as core/hy41_step.hpp)
    for (uint32_t l = 0; l < layers; ++l) {
        if (!is_sparse(l)) { b.window[l] = raw("window", kWindowRing * kCacheRowBytes); continue; }
        b.sparse[l] = raw("sparse", uint64_t(pf_context) * kCacheRowBytes);
        b.raw[l] = raw("raw", kRawRing * 512u);
        const uint64_t tiles = context > kTopPositions ? key_row((context - 1u) / kPool) + 1u : context / kPool;
        b.keys[l] = raw("keys", tiles * kIdxDim * kIndexKeyBytes);
        if (context > kTopPositions) b.screen[l] = raw("screen", tiles * kScreenBytes), b.packed[l] = raw("far packed", far::packed_bytes(context, far_format));
    }
    return b;
}

inline void fill_pre_rope(uint32_t pos, uint32_t N, float* rope_s, float* rope_w, float* pool_rope) {
    const auto table = [](float* t, uint32_t p, double theta) {
        for (uint32_t i = 0; i < kRot / 2u; ++i) {
            const float inv = 1.0f / float(std::pow(theta, double(i) / double(kRot / 2u))), a = float(p) * inv;
            t[2 * i] = std::cos(a), t[2 * i + 1] = std::sin(a);
        }
    };
    for (uint32_t m = 0; m < N; ++m) {
        table(rope_s + m * kRot, pos + m, 1e7);
        table(rope_w + m * kRot, pos + m, 1e4);
    }
    for (uint32_t p = 0; p < N / kPool; ++p) table(pool_rope + p * kRot, pos + p * kPool, 1e7);
}

struct ModelShape {
    uint32_t card, cards, pos, N, max_N, layers;
    float router_scale;
    uint32_t tag;
    bool all_logits;
    uint32_t real_n = 0;
    bool more = false;          // another batch follows: the last layer only leaves its cache rows and index keys, no head (switch --lean)
};

inline uint32_t next_pre_tag(uint32_t tag, uint32_t layers) {
    for (uint32_t i = 0; i < layers * 2u; ++i) tag = next_ex_tag(tag);
    return tag;
}

// Label of the launch that holds the router together with routed_down and the shared gate and up: for everybody who looks for one of today's two launches by name
constexpr const char* kJoinedRouter = "router+rd+sh_gu";
inline bool is_router(const std::string& what) { return what == "router" || what == kJoinedRouter; }
inline bool is_routed_in(const std::string& what) { return what == "routed down" || what == "rd+sh_gu" || what == kJoinedRouter; }

class ModelBuilder {
public:
    Builder B;
    ModelBuilder(const ModelShape& s, const CardWeights& w, const ModelBuffers& b, const uint64_t peers[kCards])
        : s_(s), w_(w), b_(b) {
        for (uint32_t p = 0; p < kCards; ++p) peers_[p] = peers[p];
        run();
    }
    const std::vector<Launch>& list() const { return B.list; }

private:
    void exchange(const char* what, uint64_t part, uint64_t more) {
        PreExKA e{};
        e.status = b_.status; e.part = part; e.more = more; e.out = b_.reduced;
        e.card = s_.card; e.N = s_.N;
        if (s_.cards > 1u) {
            e.tag = tag_;
            tag_ = next_ex_tag(tag_);
            const uint64_t box = 2ull * s_.max_N * kCells * sizeof(Cell);
            const uint64_t half = (e.tag & 1u) * uint64_t(s_.max_N) * kCells * sizeof(Cell);
            for (uint32_t p = 0; p < s_.cards; ++p) if (p != s_.card) {
                e.tx[p] = peers_[p] + s_.card * box + half;
                e.rx[p] = b_.inbox + p * box + half;
            }
        }
        if (relay_exchange && s_.cards > 1u) {
            PreRelayKA r{}; std::memcpy(&r, &e, sizeof r); r.sum_at = relay_sum_at(s_.max_N);
            B.add("vj_hy41_pre_relay_tx", 2u * relay_waves(s_.N), 1, 64, r, true, what);
            B.add("vj_hy41_pre_relay_rx", (s_.card == 1u ? 2u : 1u) * relay_waves(s_.N), 1, 64, r, true, what);
            return;
        }
        B.add("vj_hy41_pre_ex_tx", s_.N, 1, 1024, e, true, what);
        B.add("vj_hy41_pre_ex_rx", s_.N, 1, 1024, e, true, what);
    }

    void site(const char* what, uint64_t reduced, uint64_t post_norm, uint32_t mixes, uint64_t fn, uint64_t scale, uint64_t base, uint64_t next_norm) {
        SiteKA a{};
        a.part[0] = reduced;
        a.streams = b_.streams;
        a.post_norm = post_norm;
        a.post = b_.post;
        a.fn = fn; a.scale = scale; a.base = base; a.next_norm = next_norm;
        a.out = b_.cur;
        a.mixes = mixes;
        B.site(a, s_.N, b_.gemm_scratch, b_.gemm_count, what);
    }

    void open(uint32_t l, uint64_t part, uint64_t more, uint64_t post_norm) {
        uint64_t red = 0;
        if (post_norm) { exchange("exchange ffn", part, more); red = b_.reduced; }
        if (l < s_.layers) {
            const LayerWeights& L = w_.layer[l];
            if (has_engram(l)) {
                site("close", red, post_norm, 0, L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base, L.attn_norm);
                B.cur_layer = uint16_t(l);
                const PreEngramKA e{b_.en_rows[l / 10u], L.en_norm, b_.en_rn, b_.en_kv, L.en_kv_b, L.en_gate, L.en_scale, L.en_gamma, b_.streams, s_.N, 0};
                B.add("vj_hy41_pre_engram_rows", 6, s_.N, 256, e, true, "engram rows");
                uint64_t sc = b_.gemm_scratch, cnt = b_.gemm_count;
                if (same_rest) B.dense(b_.en_rn, {{L.en_kv, b_.en_kv, 15360, 0, kQ8_0, kGemmChunk}}, 1536, s_.N, sc, cnt, true, "engram kv");
                else B.gemm_fmt(L.en_kv, b_.en_rn, b_.en_kv, 15360, 1536, s_.N, 0, sc, cnt, kQ8_0, true, 1, 0, 0, kGemmChunk, "engram kv");
                B.add("vj_hy41_pre_engram_apply", 1, s_.N, 1024, e, true, "engram");
                red = 0; post_norm = 0;
            }
            B.cur_layer = uint16_t(l);
            site("site attn", red, post_norm, 8, L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base, L.attn_norm);
        } else {
            B.cur_layer = uint16_t(l);
            site("site head", red, post_norm, 4, w_.head_fn, w_.head_scale, w_.head_base, w_.head_norm);
        }
    }

    void attention(uint32_t l) {
        const LayerWeights& L = w_.layer[l];
        const bool sp = is_sparse(l);
        const Range h = head_range(l, s_.card);
        const uint32_t nh = h.count, nv = nh * kHeadDim, G = s_.N / 32u, W = score_waves(sp, s_.pos, s_.N);
        const uint32_t skip = sp ? h.begin : 0u;
        const uint64_t q_b = L.q_b + uint64_t(skip) * kHeadDim * q8_stride(kQRank);
        const uint64_t k_b = L.k_b + uint64_t(skip) * kKvRank * q8_stride(kNope);
        const uint64_t sinks = L.sinks + uint64_t(h.begin) * 4u;
        const uint64_t cache = sp ? b_.sparse[l] : b_.window[l];
        const uint64_t rope = sp ? b_.rope_s : b_.rope_w;
        uint64_t sc = b_.gemm_scratch, cnt = b_.gemm_count;
        const auto reset = [&] { sc = b_.gemm_scratch; cnt = b_.gemm_count; };

        const uint64_t ws[3] = {L.q_a, L.gate, 0}, ys[3] = {b_.attn.qa, b_.attn.gate, 0};
        const uint32_t rs[3] = {kQRank, nv, 0}, fs[3] = {0, 0, 0};
        const DensePieces dp = same_dense ? same_pieces(nv, s_.N) : dense_pieces(s_.N); const bool big = dense_form || same_dense;
        if (big) B.dense(b_.cur, {{L.q_a, b_.attn.qa, kQRank, 0, kQ8_0, dp.gate}, {L.gate, b_.attn.gate, nv, 0, kQ8_0, dp.gate}, {L.kv_a, b_.attn.kv, kKvRow, 0, kQ8_0, dp.kv}}, kDim, s_.N, sc, cnt, true, "qa+gate+kv_a");
        else {
            B.gemm_q8_multi(b_.cur, ws, ys, rs, fs, 2, kDim, s_.N, sc, cnt, true, choose_chunk(kQRank + nv, kDim, s_.N), "qa+gate");
            B.gemm_fmt(L.kv_a, b_.cur, b_.attn.kv, kKvRow, kDim, s_.N, 0, sc, cnt, kQ8_0, false, 1, 0, 0, kv_chunk, "kv_a");
        }
        if (sp && same_rest) B.dense(b_.cur, {{L.ix_k, b_.ik, kIdxDim, kTokenMajor, kQ8_0, choose_chunk(kIdxDim, kDim, s_.N)}}, kDim, s_.N, sc, cnt, false, "index k");
        else if (sp) B.gemm_fmt(L.ix_k, b_.cur, b_.ik, kIdxDim, kDim, s_.N, kTokenMajor, sc, cnt, kQ8_0, false, 1, 0, 0, choose_chunk(kIdxDim, kDim, s_.N), "index k");
        stores(l);
        reset(); if (products_form || same_products) B.dense(b_.attn.qr, {{q_b, b_.attn.q, nv, 0, kQ8_0, same_products ? choose_chunk(nv, kQRank, s_.N) : product_pieces(s_.N).q_b}}, kQRank, s_.N, sc, cnt, true, "q_b");
        else B.gemm_fmt(q_b, b_.attn.qr, b_.attn.q, nv, kQRank, s_.N, 0, sc, cnt, kQ8_0, true, 1, 0, 0, choose_chunk(nv, kQRank, s_.N), "q_b");
        reset(); B.gemm_fmt(k_b, b_.attn.q, b_.attn.qh, kKvRank, kNope, s_.N, 0, sc, cnt, kQ8_0, true, nh, kHeadDim, kKvRow, choose_chunk(kKvRank, kNope, s_.N, nh), "k_b");
        B.add("vj_hy41_pre_turn", nh, G, 64, TurnKA{b_.attn.q, rope, b_.attn.qh, nh, 0}, false, "turn");
        if (sp && s_.pos >= kTopPositions) {
            // core/hy41_far_pre.hpp: every card scores its part of the pools, the parts are added like a hidden vector, the attention reads the packed records
            uint64_t lsc = b_.gemm_scratch, lcnt = b_.gemm_count;
            B.dense(b_.attn.qr, {{L.ix_q_b, b_.iq, kIdxHeads * kIdxDim, kTokenMajor, kQ8_0, 512u}}, kQRank, s_.N, lsc, lcnt, true, "index q");
            // Keep the search partition of each 64 rows: changing the last pool
            // changes card boundaries in the mirrored region, even for row zero.
            // Recycle score/q8 scratch after each tile, then relay both lists once.
            constexpr uint32_t tile = far::kPreRows;
            const uint32_t stride = far::part_most(b_.context);
            if (s_.N != tile && !(rows128 && s_.N == 2u * tile)) std::abort();
            for (uint32_t r = 0; r < s_.N; r += tile) {
                const uint32_t pos = s_.pos + r;
                const attn::ScanPart p = attn::scan_part((pos + tile - 1u) / kPool, s_.card);
                const uint64_t iq = b_.iq + r * kIdxHeads * kIdxDim * 4ull, iw = b_.iw + r * kIdxHeads * 4ull;
                const uint64_t lists = b_.lists + r * kDim * 4ull;
                B.add("vj_hy41_pre_far_query", 1, tile, 1024, far::PreQueryKA{iq, iw, L.ix_proj, b_.cur + r * kDim * 4ull, b_.rope_s + r * kRot * 4ull, b_.q8, tile, 0}, true, "far query");
                B.add("vj_hy41_pre_far_score", (p.n + 255u) / 256u, tile / far::kScoreRows, 256, far::PreScoreKA{b_.q8, b_.screen[l], b_.score, pos, tile, stride, s_.card, p.t0, p.n0, p.t1, p.n}, true, "far score");
                B.add("vj_hy41_pre_far_pick", 1, tile, 256, far::PrePickKA{b_.score, lists, pos, stride, s_.card, p.t0, p.n0, p.t1, p.n, 0u}, true, "far pick");
                B.add("vj_hy41_pre_far_exact", 2, tile, 256, far::PreExactKA{iq, iw, b_.keys[l], lists, pos, s_.card}, true, "far exact");
            }
            exchange("exchange lists", b_.lists, 0);
            B.add("vj_hy41_pre_far_merge", 1, s_.N, 256, far::PreMergeKA{b_.reduced, b_.sel, s_.pos, 0u}, true, "far merge");
            B.add(b_.far_format == far::kFar5 ? "vj_hy41_pre_far_attend5" : b_.far_format == far::kFar6 ? "vj_hy41_pre_far_attend6" : "vj_hy41_pre_far_attend8", far::attend_groups(nh), s_.N, 512, far::PreAttendKA{b_.attn.qh, b_.sparse[l], b_.packed[l], sinks, b_.sel, b_.attn.lat, s_.pos, nh, b_.far_format, far::pools(b_.context)}, true, "far attend");
        } else {
        const AttendForm at = attend_form ? attend_of(sp, s_.pos) : AttendForm{"vj_hy41_pre_score_v2", 1u};
        B.add(at.kernel, nh * W, G * at.halves, 64, ScoreKA{b_.attn.qh, cache, sinks, b_.attn.e, b_.attn.mz, b_.attn.f, b_.attn.count, s_.pos, nh, W, sp}, true, "attend");
        const uint32_t cw = values_chunk_w(nh, W, s_.N), ck = chunks_of(W, cw);
        if (even_values) {
            PqCacheKA k{b_.attn.qh, cache, sinks, b_.attn.e, b_.attn.mz, b_.attn.f, b_.attn.count, b_.attn.lat, b_.gemm_scratch, b_.gemm_count, s_.pos, nh, W, sp, G, 0, 0, values_units(sp, s_.pos, s_.N)};
            const StreamPlan q = cache_plan(G * nh * 8u, k.units); k.workers = q.workers, k.parts_max = q.parts; B.add(sp ? "vj_hy41_pq_values_sparse" : "vj_hy41_pq_values_window", q.workers, 1, 64, k, true, "latents");
        } else if (latents_form) {
            const uint32_t k = latent_pieces(sp, s_.pos, s_.N);
            B.add(sp ? "vj_hy41_pre_vals_sparse" : "vj_hy41_pre_vals_wparts", nh * 8u, G * k, 64, LatentV2KA{cache, b_.attn.e, b_.attn.f, b_.attn.lat, b_.gemm_scratch, b_.gemm_count, s_.pos, nh, W, sp, latent_piece, k}, true, "latents");
        } else if (same_latents_at(s_.pos)) {
            B.add(sp ? "vj_hy41_pre_same_vals_sparse" : "vj_hy41_pre_same_vals_window", nh * 8u, G * ck, 64, LatentV2KA{cache, b_.attn.e, b_.attn.f, b_.attn.lat, b_.gemm_scratch, b_.gemm_count, s_.pos, nh, W, sp, cw * 64u, ck}, true, "latents");
        } else B.add("vj_hy41_pre_values_v2", nh * 2u, G * ck, 256, LatentV2KA{cache, b_.attn.e, b_.attn.f, b_.attn.lat, b_.gemm_scratch, b_.gemm_count, s_.pos, nh, W, sp, cw, ck}, true, "latents");
        }
        reset(); if (products_form || same_products) B.dense(b_.attn.lat, {{L.v_b, b_.attn.v, kHeadDim, 0, kQ8_0, same_products ? choose_chunk(kHeadDim, kKvRank, s_.N, nh) : sp ? product_pieces(s_.N).values_sparse : product_pieces(s_.N).values_window}}, kKvRank, s_.N, sc, cnt, true, "values", nh);
        else B.gemm_fmt(L.v_b, b_.attn.lat, b_.attn.v, kHeadDim, kKvRank, s_.N, 0, sc, cnt, kQ8_0, true, nh, 0, 0, choose_chunk(kHeadDim, kKvRank, s_.N, nh), "values");
        B.add("vj_hy41_pre_gate", s_.N * nv / 1024u, 1, 256, GateKA{b_.attn.v, b_.attn.gate, b_.attn.o}, true, "attn gate");
        reset(); if (big) B.dense(b_.attn.o, {{L.out, b_.part, kDim, 0, kQ8_0, std::min(nv, dp.out)}}, nv, s_.N, sc, cnt, true, "out");
        else B.gemm_fmt(L.out, b_.attn.o, b_.part, kDim, nv, s_.N, 0, sc, cnt, kQ8_0, true, 1, 0, 0, choose_chunk(kDim, nv, s_.N), "out");
    }

    // What later tokens and the draft model read of a layer whose output nobody reads: cache rows, raw index rows and index keys. Same kernels, same sums.
    void cache_only(uint32_t l) {
        const LayerWeights& L = w_.layer[l]; const bool sp = is_sparse(l); uint64_t sc = b_.gemm_scratch, cnt = b_.gemm_count;
        if (dense_form || same_dense) B.dense(b_.cur, {{L.kv_a, b_.attn.kv, kKvRow, 0, kQ8_0, same_dense ? kv_chunk : dense_pieces(s_.N).kv}}, kDim, s_.N, sc, cnt, true, "kv_a");
        else B.gemm_fmt(L.kv_a, b_.cur, b_.attn.kv, kKvRow, kDim, s_.N, 0, sc, cnt, kQ8_0, true, 1, 0, 0, kv_chunk, "kv_a");
        if (sp && same_rest) B.dense(b_.cur, {{L.ix_k, b_.ik, kIdxDim, kTokenMajor, kQ8_0, choose_chunk(kIdxDim, kDim, s_.N)}}, kDim, s_.N, sc, cnt, false, "index k");
        else if (sp) B.gemm_fmt(L.ix_k, b_.cur, b_.ik, kIdxDim, kDim, s_.N, kTokenMajor, sc, cnt, kQ8_0, false, 1, 0, 0, choose_chunk(kIdxDim, kDim, s_.N), "index k");
        stores(l);
    }

    // Normed query, fresh cache rows, raw index rows, index keys. With a context over 2048 the keys take the way over a stage, for their screens and because not every card
    // holds every key; the raw ring only sees pos % 64, and a batch starts at a multiple of 64.
    void stores(uint32_t l) {
        const LayerWeights& L = w_.layer[l]; const bool sp = is_sparse(l), large = b_.context > kTopPositions, far_rows = sp && s_.pos >= kTopPositions; const uint32_t real = s_.real_n ? s_.real_n : s_.N;
        B.query_norm(s_.N / 32u, QueryPreKA{b_.attn.qa, b_.attn.kv, L.q_a_norm, L.kv_a_norm, sp ? b_.rope_s : b_.rope_w, far_rows ? b_.stage : sp ? b_.sparse[l] : b_.window[l], b_.attn.qr, far_rows ? 0u : s_.pos, sp}, "query norm");
        if (!sp) return;
        B.index_store(s_.N, PreIndexStoreKA{b_.ik, L.ix_k_norm, L.ix_value, L.ix_gate, L.ix_ape, L.ix_norm, b_.pool_rope, b_.raw[l], large ? b_.key_stage : b_.keys[l], large ? 0u : s_.pos, s_.N, real, 0u});
        if (large) B.add("vj_hy41_pre_far_keys", s_.N / kPool, 1, 256, far::PreKeysKA{b_.key_stage, b_.keys[l], b_.screen[l], s_.pos, s_.card}, true, "far keys");
        if (far_rows) B.add("vj_hy41_far_pack", s_.N / kPool, 1, 256, far::PackKA{b_.stage, b_.packed[l], s_.pos, real, b_.far_format, 0u}, !large, "far pack");
    }

    void ffn(uint32_t l) {
        const LayerWeights& L = w_.layer[l];
        uint64_t sc = b_.gemm_scratch, cnt = b_.gemm_count;
        if (l == 0u) {
            if (same_rest) B.dense(b_.cur, {{L.d_gate, b_.dg, kDenseShare, 0, kQ8_0, kGemmChunk}, {L.d_up, b_.dv, kDenseShare, 0, kQ8_0, kGemmChunk}}, kDim, s_.N, sc, cnt, true, "dense gate+up");
            else {
            B.gemm_fmt(L.d_gate, b_.cur, b_.dg, kDenseShare, kDim, s_.N, 0, sc, cnt, kQ8_0, true, 1, 0, 0, kGemmChunk, "dense gate");
            B.gemm_fmt(L.d_up, b_.cur, b_.dv, kDenseShare, kDim, s_.N, 0, sc, cnt, kQ8_0, false, 1, 0, 0, kGemmChunk, "dense up");
            }
            B.add("vj_hy41_pre_act", s_.N * kDenseShare / 1024u, 1, 256, ActKA{b_.dg, b_.dv, b_.dz, 0, 0.f, 0}, true, "act");
            sc = b_.gemm_scratch; cnt = b_.gemm_count;
            if (same_rest) B.dense(b_.dz, {{L.d_down, b_.part, kDim, 0, kQ8_0, kGemmChunk}}, kDenseShare, s_.N, sc, cnt, true, "dense down");
            else B.gemm_fmt(L.d_down, b_.dz, b_.part, kDim, kDenseShare, s_.N, 0, sc, cnt, kQ8_0, true, 1, 0, 0, kGemmChunk, "dense down");
            return;
        }
        const uint32_t rfmt = w_.router_bf16 ? kBF16 : kF32;
        const DensePieces dp = same_dense ? same_pieces(0u, s_.N) : dense_pieces(s_.N); const bool big = dense_form || same_dense, joined = big && rfmt == kF32;      // a router in BF16 stays in today's launch, beside the other three
        if (joined) B.dense(b_.cur, {{L.routed_down, b_.ffn.u, kLatent, kTokenMajor, kQ8_0, dp.moe}, {L.sh_gate, b_.ffn.sg, kInterShare, 0, kQ8_0, dp.moe}, {L.sh_up, b_.ffn.sv, kInterShare, 0, kQ8_0, dp.moe},
            {L.router, b_.ffn.logits, kExperts, kTokenMajor, kF32, dp.router}}, kDim, s_.N, sc, cnt, true, kJoinedRouter);
        else B.gemm_fmt(L.router, b_.cur, b_.ffn.logits, kExperts, kDim, s_.N, kTokenMajor, sc, cnt, rfmt, true, 1, 0, 0, choose_chunk(kExperts, kDim, s_.N), "router");
        const uint64_t ws[3] = {L.routed_down, L.sh_gate, L.sh_up}, ys[3] = {b_.ffn.u, b_.ffn.sg, b_.ffn.sv};
        const uint32_t rs[3] = {kLatent, kInterShare, kInterShare}, fs[3] = {kTokenMajor, 0, 0};
        if (!joined && big) B.dense(b_.cur, {{L.routed_down, b_.ffn.u, kLatent, kTokenMajor, kQ8_0, dp.moe}, {L.sh_gate, b_.ffn.sg, kInterShare, 0, kQ8_0, dp.moe}, {L.sh_up, b_.ffn.sv, kInterShare, 0, kQ8_0, dp.moe}}, kDim, s_.N, sc, cnt, false, "rd+sh_gu");
        else if (!joined) B.gemm_q8_multi(b_.cur, ws, ys, rs, fs, 3, kDim, s_.N, sc, cnt, false, choose_chunk(kLatent + 2u * kInterShare, kDim, s_.N), "rd+sh_gu");

        MoeKA m{};
        m.logits = b_.ffn.logits; m.bias = L.bias; m.ids = b_.ffn.ids; m.w = b_.ffn.w;
        m.bitmap = b_.ffn.bitmap; m.count = b_.ffn.count; m.map = b_.ffn.map; m.u = b_.ffn.u; m.out = b_.ffn.lp;
        m.N = s_.N; m.scale = s_.router_scale;
        const bool pair = rows128 && s_.N == 128u, keep = pair && mixed_iq4(l);
        for (uint32_t c = 0; c < kClasses4; ++c) {
            m.expert[c] = b_.ffn.expert[c]; m.token[c] = b_.ffn.token[c];
            m.x[c] = b_.ffn.x[c]; m.d[c] = b_.ffn.d[c]; m.cap[c] = keep ? keep_cap(c, s_.N) : class4_cap(c, s_.N);
        }
        B.top16(s_.N, m);
        B.add("vj_hy41_pre_act", s_.N * kInterShare / 1024u, 1, 256, ActKA{b_.ffn.sg, b_.ffn.sv, b_.ffn.sz, 0, 0.f, 0}, false, "shared act");
        if (pair) B.add(keep ? "vj_hy41_pre_plan_keep" : "vj_hy41_pre_plan_mix", 1, 1, 1024, m, true, "plan"); else B.plan(s_.N, m, "plan");      // 128 rows: every token stays in the tile group of its own 64
        m.cls = 64u;
        if (int8_inputs) {
            B.add("vj_hy41_pre_quant_u", s_.N, 1, 256, QuantKA{b_.ffn.u, s_.N, 0u}, true, "quantise");
            GatherI8KA q{b_.ffn.u, b_.ffn.count, {}, {}, s_.N, 128u}; for (uint32_t c = 0; c < kClasses4; ++c) q.token[c] = m.token[c], q.x[c] = m.x[c];
            B.add("vj_hy41_pre_gather_i8", 256u, 1, 256, q, true, "gather");
        } else B.add("vj_hy41_pre_gather_all", 64u * 6u, 1, 256, m, true, "gather");

        const uint32_t gf = gate_fmt(l), uf = up_fmt(l), df = down_fmt(l);
        const uint32_t gs = uint32_t(expert_gate_stride(gf)), us = uint32_t(expert_gate_stride(uf)), ds = uint32_t(expert_down_stride(df));
        const auto count_ptr = [&](uint32_t c) { return b_.ffn.count + 4u * c; };
        const auto half4 = [&](uint32_t c) { return uint64_t(m.cap[c]) * class4_tokens(c) * kInterShare * 4u; };
        for (uint32_t c = 0; c < kClasses4; ++c) {
            const bool same = gf == uf;
            const uint32_t up_gx = std::min<uint32_t>(240u, m.cap[c] * (same ? 4u : 2u));
            B.expert(false, gf, c, ExpertKA{L.e_gate, same ? L.e_up : 0ull, b_.ffn.expert[c], b_.ffn.x[c], b_.ffn.d[c], b_.table(gf), b_.ffn.d[c] + half4(c), count_ptr(c), gs, us, m.cap[c], up_gx}, b_.ffn, 0, c == 0u, "expert up");
            if (!same) {
                const uint32_t up_gx2 = std::min<uint32_t>(240u, m.cap[c] * 2u);
                B.expert(false, uf, c, ExpertKA{L.e_up, 0ull, b_.ffn.expert[c], b_.ffn.x[c], b_.ffn.d[c] + half4(c), b_.table(uf), 0ull, count_ptr(c), us, 0, m.cap[c], up_gx2}, b_.ffn, 1, false, "expert up");
            }
        }
        ActAllKA aa{};
        for (uint32_t c = 0; c < kClasses4; ++c) { aa.d[c] = b_.ffn.d[c]; aa.a[c] = b_.ffn.a[c]; aa.cap[c] = m.cap[c]; }
        aa.count = b_.ffn.count; aa.clamp = kExpertClamp; aa.stride = 240u;
        B.add("vj_hy41_pre_act_all", 240u, 1, 256, aa, true, "expert act");
        for (uint32_t c = 0; c < kClasses4; ++c) {
            const uint32_t dn_gx = std::min<uint32_t>(360u, m.cap[c] * 6u);
            B.expert(true, df, c, ExpertKA{L.e_down, 0ull, b_.ffn.expert[c], b_.ffn.a[c], b_.ffn.d[c], b_.table(df), 0ull, count_ptr(c), ds, 0, m.cap[c], dn_gx}, b_.ffn, 0, c == 0u, "expert down");
        }
        sc = b_.gemm_scratch; cnt = b_.gemm_count;
        if (dense_form || same_products) B.dense(b_.ffn.sz, {{L.sh_down, b_.part2, kDim, 0, kQ8_0, same_products ? choose_chunk(kDim, kInterShare, s_.N) : dp.sh_down}}, kInterShare, s_.N, sc, cnt, false, "shared down");
        else B.gemm_fmt(L.sh_down, b_.ffn.sz, b_.part2, kDim, kInterShare, s_.N, 0, sc, cnt, kQ8_0, false, 1, 0, 0, choose_chunk(kDim, kInterShare, s_.N), "shared down");
        B.add("vj_hy41_pre_combine_v2", 6, (s_.N / 32u) * 8u, 256, m, true, "combine");
        if (products_form || same_products) B.dense(b_.ffn.lp, {{L.routed_up, b_.part, kDim, 0, kQ8_0, same_products ? choose_chunk(kDim, kLatent, s_.N) : product_pieces(s_.N).routed_up}}, kLatent, s_.N, sc, cnt, true, "routed up");
        else B.gemm_fmt(L.routed_up, b_.ffn.lp, b_.part, kDim, kLatent, s_.N, 0, sc, cnt, kQ8_0, true, 1, 0, 0, choose_chunk(kDim, kLatent, s_.N), "routed up");
    }

    void run() {
        tag_ = s_.tag;
        B.cur_layer = 0;
        B.add("vj_hy41_pre_begin", 96u * (s_.N / 32u), 1, 1024, BeginPreKA{b_.emb, b_.streams, s_.N, 0}, true, "begin");
        uint64_t last_part = 0, last_more = 0, last_norm = 0;
        for (uint32_t l = 0; l < s_.layers; ++l) {
            const LayerWeights& L = w_.layer[l];
            open(l, last_part, last_more, last_norm);
            if (s_.more && l + 1u == s_.layers) { cache_only(l); return; }
            attention(l);
            exchange("exchange attn", b_.part, 0);
            site("site ffn", b_.reduced, L.post_attn_norm, 8, L.hc_ffn_fn, L.hc_ffn_scale, L.hc_ffn_base, L.ffn_norm);
            ffn(l);
            last_part = b_.part;
            last_more = l == 0u ? 0ull : b_.part2;
            last_norm = L.post_ffw_norm;
        }
        open(s_.layers, last_part, last_more, last_norm);
        B.cur_layer = kLayers;
        const Range v = vocab_range(s_.card);
        if (s_.all_logits) {
            uint64_t sc = b_.gemm_scratch, cnt = b_.gemm_count;
            B.gemm_fmt(w_.head, b_.cur, b_.logits, v.count, kDim, s_.N, kTokenMajor, sc, cnt, kBF16, true, 1, 0, 0, kGemmChunk, "head");
            B.add("vj_hy41_pre_argmax", 1, s_.N, 1024, PreArgmaxKA{b_.logits, b_.best, v.count, v.begin}, true, "argmax");
        } else {
            const uint32_t last_tok = (s_.real_n && s_.real_n <= s_.N ? s_.real_n : s_.N) - 1u;
            B.add("vj_hy41_pre_head_last", (v.count + 7u) / 8u, 1, 256, PreHeadLastKA{w_.head, b_.cur, b_.logits, v.count, kDim, last_tok, 0}, true, "head");
            B.add("vj_hy41_pre_argmax", 1, 1, 1024, PreArgmaxKA{b_.logits, b_.best, v.count, v.begin}, true, "argmax");
        }
    }

    ModelShape s_;
    const CardWeights& w_;
    const ModelBuffers& b_;
    uint64_t peers_[kCards];
    uint32_t tag_ = 1;
};

}  // namespace vegajet::hy41::prefill
