// SPDX-License-Identifier: AGPL-3.0-only
// Launch list of the batched prefill with every matrix split over the three cards by rows and every group of 32 tokens owned by one card.
// Streams, sites, Engram and routed_up run on the owner only. Values travel as:
//   X1 / X3   x after a site: own rows -> all cards
//   X1b       rows of q_a | kv_a | index k -> all cards          X3b  router logits | latent u -> all cards
//   X2        partial of the attention -> owner                  X4   partials of the experts (latent) and of the shared expert -> owner
// Two half batches run in turn, piece by piece. A piece ends with a send; that send rides in the next product launch of the OTHER half.
// Each half has its own inbox and its own tags: the reuse of an inbox slot is proved within one row of exchanges only.
#pragma once
#include "core/hy41_prefill_model.hpp"
#include "core/hy41_prefill_split.hpp"
namespace vegajet::hy41::prefill {
constexpr uint32_t up64(uint32_t n) { return (n + 63u) & ~63u; }
struct SplitShape { uint32_t card, pos, N, layers; float router_scale; uint32_t tag, real_n; bool all_logits; uint32_t cap; SplitMode mode = kWhole; bool two_rows = false; };
struct Piece { std::vector<Launch> list; MoveKA send{}; bool sends = false; };
// Largest exchange of one half batch, in cells from one card to one other.
inline uint32_t split_cap(uint32_t N) {
    uint32_t g0[3], ng[3]; group_split(N, g0, ng); const uint32_t own = std::max({ng[0], ng[1], ng[2]}) * 32u;
    return std::max({own * (kLatent + kDim), N * 1024u, N * (176u + kLatentShare)}) / 15u * 4u + 64u;
}
class SplitBuilder {
public:
    std::vector<Piece> pieces;
    SplitBuilder(const SplitShape& s, const CardWeights& w, const ModelBuffers& b, uint64_t inbox, uint64_t status, const uint64_t peers[3]) : s_(s), w_(w), b_(b), inbox_(inbox), status_(status), tag_(s.tag) {
        for (uint32_t p = 0; p < 3u; ++p) peers_[p] = peers[p];
        group_split(s.N, g0_, ng_); first_ = g0_[s.card], own_ = ng_[s.card] * 32u; pieces.emplace_back(); run();
    }
    uint32_t next_tag() const { return tag_; }
private:
    SplitShape s_; const CardWeights& w_; const ModelBuffers& b_; uint64_t inbox_, status_, peers_[3]; uint32_t tag_, g0_[3], ng_[3], first_, own_; Builder B; uint32_t l_ = 0;

    uint64_t at(uint64_t p, uint32_t cols) const { return p ? p + uint64_t(first_) * cols * 128u : 0ull; }     // the own groups in [group][cols][32]
    void take() { for (Launch& l : B.list) pieces.back().list.push_back(l); B.list.clear(); }
    // ---- exchanges: cut the list, the receiver opens the next piece
    MoveKA move(std::initializer_list<MoveSeg> segs) { MoveKA m{}; for (const MoveSeg& g : segs) if (g.nc[0] | g.nc[1] | g.nc[2]) m.seg[m.n_seg++] = g; move_route(m, s_.card, tag_, inbox_, peers_, s_.cap, status_); tag_ = tag_ == 65535u ? 2u : tag_ + 1u; return m; }
    MoveSeg own_rows(uint64_t p, uint32_t cols) const { MoveSeg g{p, 0, p, cols, kMoveBySender, {}, {}, {}, {}}; for (uint32_t c = 0; c < 3u; ++c) g.g0[c] = g0_[c], g.ng[c] = ng_[c], g.nc[c] = cols; return g; }
    MoveSeg sums(uint64_t p, uint32_t cols) const { MoveSeg g = own_rows(p, cols); g.kind = kMoveAdd; return g; }
    template <class F> MoveSeg columns(uint64_t p, uint32_t cols, uint32_t kind, F range) const { MoveSeg g{p, 0, p, cols, kind, {}, {}, {}, {}}; for (uint32_t c = 0; c < 3u; ++c) { const Range r = range(c); g.ng[c] = s_.N / 32u, g.c0[c] = r.begin, g.nc[c] = r.count; } return g; }
    void exchange(const MoveKA& m, const char* what) {
        take(); Piece& p = pieces.back(); p.send = m; p.sends = true; pieces.emplace_back(); Launch r = move_rx(m, what); r.layer = uint16_t(l_); B.list.push_back(r);
    }
    // ---- products
    struct Out { uint64_t w, y; uint32_t rows, y_rows, flags; };
    void product(uint64_t x, uint32_t cols, uint32_t tokens, std::initializer_list<Out> outs, uint32_t chunk, uint64_t& sc, uint64_t& cnt, bool barrier, const char* what) {
        if (!tokens) return;
        GemmMultiCutKA a{}; uint32_t tot = 0; a.x = x; a.scratch = sc; a.count = cnt;
        for (const Out& o : outs) if (o.rows) { const uint32_t i = a.n_out++, r = up64(o.rows); a.w[i] = o.w; a.y[i] = o.y; a.rows[i] = r; a.cut[i] = r - o.rows; a.y_rows[i] = o.y_rows; a.flags[i] = o.flags; tot += r; }
        if (!tot) return;
        if (s_.two_rows) {
            Rows2KA r{}; r.x = x; r.scratch = sc; r.count = cnt; r.cols = r.x_cols = cols; r.groups = tokens / 32u; r.stride = uint32_t(q8_stride(cols)); r.mats = 1; r.chunk = chunk ? chunk : choose_chunk(tot, cols, tokens); r.chunks = chunks_of(cols, r.chunk);
            for (uint32_t i = 0; i < a.n_out; ++i) r.w[i] = a.w[i], r.y[i] = a.y[i], r.rows[i] = a.rows[i] - a.cut[i], r.y_rows[i] = a.y_rows[i], r.flags[i] = a.flags[i];
            put_rows2(r, kQ8_0, sc, cnt, barrier, what); return;
        }
        a.cols = cols; a.groups = tokens / 32u; a.stride = uint32_t(q8_stride(cols)); a.chunk = chunk ? chunk : choose_chunk(tot, cols, tokens); a.chunks = chunks_of(cols, a.chunk);
        Launch l = gemm_multi_cut(a, nullptr, what); l.barrier = barrier; l.layer = uint16_t(l_); B.list.push_back(l);
        sc += uint64_t(tokens) * tot * a.chunks * 4u; cnt += uint64_t(a.groups) * (tot / 64u) * 4u;
    }
    void put_rows2(const Rows2KA& r, uint32_t fmt, uint64_t& sc, uint64_t& cnt, bool barrier, const char* what) {
        Launch l = rows2(r, fmt, what); l.barrier = barrier; l.layer = uint16_t(l_); B.list.push_back(l);
        sc += uint64_t(r.groups) * (r.rows[0] + r.rows[1] + r.rows[2]) * r.chunks * 128u; cnt += 2ull * r.groups * rows2_units(r) * 4u;
    }
    // One matrix per head, one after the other; x_cols and y_rows: distance of the heads.
    void heads(uint64_t w, uint64_t x, uint64_t y, uint32_t rows, uint32_t cols, uint32_t nh, uint32_t x_cols, uint32_t y_rows, uint64_t& sc, uint64_t& cnt, const char* what) {
        const uint32_t ch = choose_chunk(rows, cols, s_.N, nh);
        if (!s_.two_rows) { B.gemm_fmt(w, x, y, rows, cols, s_.N, 0, sc, cnt, kQ8_0, true, nh, x_cols == cols ? 0 : x_cols, y_rows == rows ? 0 : y_rows, ch, what); return; }
        put_rows2(Rows2KA{x, sc, cnt, {w, 0, 0}, {y, 0, 0}, {rows, 0, 0}, {y_rows, 0, 0}, {0, 0, 0}, cols, s_.N / 32u * nh, uint32_t(q8_stride(cols)), ch, chunks_of(cols, ch), nh, x_cols}, kQ8_0, sc, cnt, true, what);
    }
    // Row r of a small matrix: kWhole has it at its place in the whole matrix, kBalanced starts with the first row of this card.
    uint64_t row(uint64_t w, uint32_t r, uint64_t stride) const { return s_.mode == kBalanced ? w : w + r * stride; }
    Range stack(uint32_t card, uint32_t first, uint32_t rows) const { const Range s = stack_range(l_, card); const uint32_t a = std::clamp(s.begin, first, first + rows), b = std::clamp(s.end(), first, first + rows); return {a - first, b - a}; }

    void site(const char* what, uint64_t part, uint64_t more, uint64_t post_norm, uint32_t mixes, uint64_t fn, uint64_t scale, uint64_t base, uint64_t next_norm) {
        if (!own_) return;
        SiteKA a{}; a.part[0] = at(part, kDim); a.more[0] = at(more, kDim); a.streams = at(b_.streams, kWide); a.post_norm = post_norm; a.post = at(b_.post, 4u); a.fn = fn; a.scale = scale; a.base = base; a.next_norm = next_norm; a.out = at(b_.cur, kDim); a.mixes = mixes;
        B.site(a, own_, b_.gemm_scratch, b_.gemm_count, what);
    }
    // Ends the layer before (sums in part and more), begins layer l or the head.
    void open(uint32_t l, uint64_t part, uint64_t more, uint64_t post_norm) {
        B.cur_layer = uint16_t(l); l_ = l;
        if (l == s_.layers) { l_ = B.cur_layer = kLayers; site("site head", part, more, post_norm, 4, w_.head_fn, w_.head_scale, w_.head_base, w_.head_norm); return; }
        const LayerWeights& L = w_.layer[l];
        if (has_engram(l) && own_) {
            site("close", part, more, post_norm, 0, L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base, L.attn_norm);
            const PreEngramKA e{b_.en_rows[l / 10u] + uint64_t(first_) * 32u * 1536u * 4u, L.en_norm, at(b_.en_rn, 1536u), at(b_.en_kv, kEngramRows), L.en_kv_b, L.en_gate, L.en_scale, L.en_gamma, at(b_.streams, kWide), own_, 0};
            B.add("vj_hy41_pre_engram_rows", 6, own_, 256, e, true, "engram rows");
            uint64_t sc = b_.gemm_scratch, cnt = b_.gemm_count;                                                      // all rows for the own tokens: as much work as a third of the rows for all
            product(at(b_.en_rn, 1536u), 1536u, own_, {{L.en_kv, at(b_.en_kv, kEngramRows), kEngramRows, kEngramRows, 0}}, kGemmChunk, sc, cnt, true, "engram kv");
            B.add("vj_hy41_pre_engram_apply", 1, own_, 1024, e, true, "engram");
            part = more = post_norm = 0;
        }
        site("site attn", part, more, post_norm, 8, L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base, L.attn_norm);
    }
    void attention(uint32_t l) {
        const LayerWeights& L = w_.layer[l]; const bool sp = is_sparse(l); const Range h = head_range(l, s_.card);
        const uint32_t nh = h.count, nv = nh * kHeadDim, G = s_.N / 32u, W = score_waves(sp, s_.pos, s_.N), skip = sp ? h.begin : 0u;
        const uint64_t cache = sp ? b_.sparse[l] : b_.window[l], rope = sp ? b_.rope_s : b_.rope_w, st = q8_stride(kDim); uint64_t sc = b_.gemm_scratch, cnt = b_.gemm_count; const auto reset = [&] { sc = b_.gemm_scratch, cnt = b_.gemm_count; };
        exchange(move({own_rows(b_.cur, kDim)}), "x of the attention");
        const auto q = [&](uint32_t c) { return stack(c, 0, kQRank); }; const auto k = [&](uint32_t c) { return stack(c, kStackKv, kKvRow); }; const auto i = [&](uint32_t c) { return sp ? stack(c, kStackIk, kIdxDim) : Range{0u, 0u}; };
        const Range mq = q(s_.card), mk = k(s_.card), mi = i(s_.card);
        product(b_.cur, kDim, s_.N, {{L.gate, b_.attn.gate, nv, nv, 0}, {row(L.q_a, mq.begin, st), b_.attn.qa + mq.begin * 128ull, mq.count, kQRank, 0}, {sp ? row(L.ix_k, mi.begin, st) : 0ull, b_.ik + mi.begin * 4ull, mi.count, kIdxDim, kTokenMajor}}, 0, sc, cnt, true, "gate | q_a | index k");
        product(b_.cur, kDim, s_.N, {{row(L.kv_a, mk.begin, st), b_.attn.kv + mk.begin * 128ull, mk.count, kKvRow, 0}}, kCacheChunk, sc, cnt, false, "kv_a");
        exchange(move({columns(b_.attn.qa, kQRank, 0, q), columns(b_.attn.kv, kKvRow, 0, k), columns(b_.ik, kIdxDim, kMoveTokenMajor, i)}), "q, kv, index k");
        B.query_norm(G, QueryPreKA{b_.attn.qa, b_.attn.kv, L.q_a_norm, L.kv_a_norm, rope, cache, b_.attn.qr, s_.pos, sp}, "query norm");
        if (sp) B.index_store(s_.N, PreIndexStoreKA{b_.ik, L.ix_k_norm, L.ix_value, L.ix_gate, L.ix_ape, L.ix_norm, b_.pool_rope, b_.raw[l], b_.keys[l], s_.pos, s_.N, s_.real_n ? s_.real_n : s_.N, 0u});
        reset(); product(b_.attn.qr, kQRank, s_.N, {{L.q_b + uint64_t(skip) * kHeadDim * q8_stride(kQRank), b_.attn.q, nv, nv, 0}}, 0, sc, cnt, true, "q_b");
        reset(); heads(L.k_b + uint64_t(skip) * kKvRank * q8_stride(kNope), b_.attn.q, b_.attn.qh, kKvRank, kNope, nh, kHeadDim, kKvRow, sc, cnt, "k_b");
        B.add("vj_hy41_pre_turn", nh, G, 64, TurnKA{b_.attn.q, rope, b_.attn.qh, nh, 0}, false, "turn");
        B.add("vj_hy41_pre_score_v2", nh * W, G, 64, ScoreKA{b_.attn.qh, cache, L.sinks + uint64_t(h.begin) * 4u, b_.attn.e, b_.attn.mz, b_.attn.f, b_.attn.count, s_.pos, nh, W, sp}, true, "attend");
        const uint32_t cw = values_chunk_w(nh, W, s_.N), ck = chunks_of(W, cw);
        B.add("vj_hy41_pre_values_v2", nh * 2u, G * ck, 256, LatentV2KA{cache, b_.attn.e, b_.attn.f, b_.attn.lat, b_.gemm_scratch, b_.gemm_count, s_.pos, nh, W, sp, cw, ck}, true, "latents");
        reset(); heads(L.v_b, b_.attn.lat, b_.attn.v, kHeadDim, kKvRank, nh, kKvRank, kHeadDim, sc, cnt, "values");
        B.add("vj_hy41_pre_gate", s_.N * nv / 1024u, 1, 256, GateKA{b_.attn.v, b_.attn.gate, b_.attn.o}, true, "attn gate");
        reset(); product(b_.attn.o, nv, s_.N, {{L.out, b_.part, kDim, kDim, 0}}, choose_chunk(kDim, nv, s_.N), sc, cnt, true, "out");
        exchange(move({sums(b_.part, kDim)}), "sum of the attention");
        site("site ffn", b_.part, 0, L.post_attn_norm, 8, L.hc_ffn_fn, L.hc_ffn_scale, L.hc_ffn_base, L.ffn_norm);
        exchange(move({own_rows(b_.cur, kDim)}), "x of the experts");
    }
    void ffn(uint32_t l) {
        const LayerWeights& L = w_.layer[l]; uint64_t sc = b_.gemm_scratch, cnt = b_.gemm_count; const uint64_t st = q8_stride(kDim);
        if (!l) {
            product(b_.cur, kDim, s_.N, {{L.d_gate, b_.dg, kDenseShare, kDenseShare, 0}, {L.d_up, b_.dv, kDenseShare, kDenseShare, 0}}, kGemmChunk, sc, cnt, true, "dense gate | up");
            B.add("vj_hy41_pre_act", s_.N * kDenseShare / 1024u, 1, 256, ActKA{b_.dg, b_.dv, b_.dz, 0, 0.f, 0}, true, "act");
            sc = b_.gemm_scratch, cnt = b_.gemm_count; product(b_.dz, kDenseShare, s_.N, {{L.d_down, b_.part, kDim, kDim, 0}}, kGemmChunk, sc, cnt, true, "dense down");
            exchange(move({sums(b_.part, kDim)}), "sum of the dense layer"); return;
        }
        const Range r = router_range(s_.card), u = latent_range(s_.card); const uint32_t rr = up64(r.count), ch = choose_chunk(kExperts, kDim, s_.N), rs = uint32_t(row_bytes(w_.router_bf16 ? kBF16 : kF32, kDim));
        product(b_.cur, kDim, s_.N, {{row(L.routed_down, u.begin, st), b_.ffn.u + u.begin * 4ull, u.count, kLatent, kTokenMajor}, {L.sh_gate, b_.ffn.sg, kInterShare, kInterShare, 0}, {L.sh_up, b_.ffn.sv, kInterShare, kInterShare, 0}}, 0, sc, cnt, true, "routed down | shared gate, up");
        if (s_.two_rows) put_rows2(Rows2KA{b_.cur, sc, cnt, {row(L.router, r.begin, rs), 0, 0}, {b_.ffn.logits + r.begin * 4ull, 0, 0}, {r.count, 0, 0}, {kExperts, 0, 0}, {kTokenMajor, 0, 0}, kDim, s_.N / 32u, rs, ch, chunks_of(kDim, ch), 1u, kDim}, w_.router_bf16 ? kBF16 : kF32, sc, cnt, false, "router");
        else {
        const GemmCutKA rk{{row(L.router, r.begin, rs), b_.cur, b_.ffn.logits + r.begin * 4ull, sc, cnt, kDim, rr, s_.N / 32u, rs, ch, chunks_of(kDim, ch), kTokenMajor, 1u, kDim, kExperts}, rr - r.count, 0};
        B.add(w_.router_bf16 ? "vj_hy41_pre_gemm_bf16_cut" : "vj_hy41_pre_gemm_f32_cut", rr / 64u, rk.g.groups * rk.g.chunks, 64, rk, false, "router");
        }
        exchange(move({columns(b_.ffn.logits, kExperts, kMoveTokenMajor, router_range), columns(b_.ffn.u, kLatent, kMoveTokenMajor, latent_range)}), "logits, latent");
        MoeKA m{}; m.logits = b_.ffn.logits; m.bias = L.bias; m.ids = b_.ffn.ids; m.w = b_.ffn.w; m.bitmap = b_.ffn.bitmap; m.count = b_.ffn.count; m.map = b_.ffn.map; m.u = b_.ffn.u; m.out = b_.ffn.lp; m.N = s_.N; m.scale = s_.router_scale;
        for (uint32_t c = 0; c < kClasses4; ++c) m.expert[c] = b_.ffn.expert[c], m.token[c] = b_.ffn.token[c], m.x[c] = b_.ffn.x[c], m.d[c] = b_.ffn.d[c], m.cap[c] = class4_cap(c, s_.N);
        B.top16(s_.N, m);
        B.add("vj_hy41_pre_act", s_.N * kInterShare / 1024u, 1, 256, ActKA{b_.ffn.sg, b_.ffn.sv, b_.ffn.sz, 0, 0.f, 0}, false, "shared act");
        B.plan(s_.N, m, "plan"); m.cls = 64u;
        B.add("vj_hy41_pre_gather_all", 64u * 6u, 1, 256, m, true, "gather");
        const uint32_t gf = gate_fmt(l), uf = up_fmt(l), df = down_fmt(l), gs = uint32_t(expert_gate_stride(gf)), us = uint32_t(expert_gate_stride(uf)), ds = uint32_t(expert_down_stride(df)); const bool same = gf == uf;
        const auto num = [&](uint32_t c) { return b_.ffn.count + 4u * c; }; const auto half = [&](uint32_t c) { return b_.ffn.d[c] + uint64_t(m.cap[c]) * class4_tokens(c) * kInterShare * 4u; };
        for (uint32_t c = 0; c < kClasses4; ++c) {
            const uint32_t gx = std::min<uint32_t>(240u, m.cap[c] * (same ? 4u : 2u)), g2 = std::min<uint32_t>(240u, m.cap[c] * 2u);
            B.expert(false, gf, c, ExpertKA{L.e_gate, same ? L.e_up : 0ull, b_.ffn.expert[c], b_.ffn.x[c], b_.ffn.d[c], b_.table(gf), half(c), num(c), gs, us, m.cap[c], gx}, b_.ffn, 0, c == 0u, "expert up");
            if (!same) B.expert(false, uf, c, ExpertKA{L.e_up, 0ull, b_.ffn.expert[c], b_.ffn.x[c], half(c), b_.table(uf), 0ull, num(c), us, 0, m.cap[c], g2}, b_.ffn, 1, false, "expert up");
        }
        ActAllKA aa{}; for (uint32_t c = 0; c < kClasses4; ++c) aa.d[c] = b_.ffn.d[c], aa.a[c] = b_.ffn.a[c], aa.cap[c] = m.cap[c]; aa.count = b_.ffn.count; aa.clamp = kExpertClamp; aa.stride = 240u;
        B.add("vj_hy41_pre_act_all", 240u, 1, 256, aa, true, "expert act");
        for (uint32_t c = 0; c < kClasses4; ++c) { const uint32_t gx = std::min<uint32_t>(360u, m.cap[c] * 6u); B.expert(true, df, c, ExpertKA{L.e_down, 0ull, b_.ffn.expert[c], b_.ffn.a[c], b_.ffn.d[c], b_.table(df), 0ull, num(c), ds, 0, m.cap[c], gx}, b_.ffn, 0, c == 0u, "expert down"); }
        sc = b_.gemm_scratch, cnt = b_.gemm_count; product(b_.ffn.sz, kInterShare, s_.N, {{L.sh_down, b_.part2, kDim, kDim, 0}}, choose_chunk(kDim, kInterShare, s_.N), sc, cnt, false, "shared down");
        B.add("vj_hy41_pre_combine_v2", 6, (s_.N / 32u) * 8u, 256, m, true, "combine");
        exchange(move({sums(b_.ffn.lp, kLatent), sums(b_.part2, kDim)}), "sums of the experts");
        sc = b_.gemm_scratch, cnt = b_.gemm_count; product(at(b_.ffn.lp, kLatent), kLatent, own_, {{L.routed_up, at(b_.part, kDim), kDim, kDim, 0}}, own_ ? choose_chunk(kDim, kLatent, own_) : 64u, sc, cnt, true, "routed up");
    }
    void run() {
        if (own_) B.add("vj_hy41_pre_begin", 96u * (own_ / 32u), 1, 1024, BeginPreKA{b_.emb + uint64_t(first_) * 32u * kDim * 4u, at(b_.streams, kWide), own_, 0}, true, "begin");
        uint64_t part = 0, more = 0, norm = 0;
        for (uint32_t l = 0; l < s_.layers; ++l) { open(l, part, more, norm); attention(l); ffn(l); part = b_.part, more = l ? b_.part2 : 0ull, norm = w_.layer[l].post_ffw_norm; }
        open(s_.layers, part, more, norm);
        exchange(move({own_rows(b_.cur, kDim)}), "x of the head");
        const Range v = vocab_range(s_.card);
        if (s_.all_logits) { uint64_t sc = b_.gemm_scratch, cnt = b_.gemm_count; B.gemm_fmt(w_.head, b_.cur, b_.logits, v.count, kDim, s_.N, kTokenMajor, sc, cnt, kBF16, true, 1, 0, 0, kGemmChunk, "head"); B.add("vj_hy41_pre_argmax", 1, s_.N, 1024, PreArgmaxKA{b_.logits, b_.best, v.count, v.begin}, true, "argmax"); }
        else { const uint32_t last = (s_.real_n && s_.real_n <= s_.N ? s_.real_n : s_.N) - 1u; B.add("vj_hy41_pre_head_last", (v.count + 7u) / 8u, 1, 256, PreHeadLastKA{w_.head, b_.cur, b_.logits, v.count, kDim, last, 0}, true, "head"); B.add("vj_hy41_pre_argmax", 1, 1, 1024, PreArgmaxKA{b_.logits, b_.best, v.count, v.begin}, true, "argmax"); }
        take();
    }
};
// One list for the queue. halves: one or two half batches with the same number of pieces, the earlier positions first: piece i of the second reads
// cache rows that piece i of the first has written.
inline std::vector<Launch> weave(const std::vector<const SplitBuilder*>& halves) {
    std::vector<Launch> out; const MoveKA* open = nullptr;
    const auto flush = [&] { if (open) out.push_back(move_tx(*open)), open = nullptr; };
    for (size_t i = 0; i < halves[0]->pieces.size(); ++i) for (const SplitBuilder* h : halves) {
        const Piece& p = h->pieces[i];
        if (halves.size() == 1u) flush();
        size_t host = p.list.size();
        if (open) for (size_t k = 0; k < p.list.size(); ++k) if (p.list[k].kernel == "vj_hy41_pre_gemm_multi_cut") { host = k; break; }
        if (host == p.list.size()) flush();
        for (size_t k = 0; k < p.list.size(); ++k) {
            if (k != host) { out.push_back(p.list[k]); continue; }
            GemmMultiCutKA a; std::memcpy(&a, p.list[k].ka, sizeof a); Launch l = gemm_multi_cut(a, open, p.list[k].what); l.barrier = p.list[k].barrier; l.layer = p.list[k].layer; out.push_back(l); open = nullptr;
        }
        if (p.sends) open = &p.send;
    }
    flush(); return out;
}
}  // namespace vegajet::hy41::prefill
