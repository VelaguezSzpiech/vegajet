// SPDX-License-Identifier: AGPL-3.0-only
// One decode step of Hy4.1 Flash as a list of launches per card. Pure host code: tools/hy41_engine.cpp sends the list to the cards,
// tests/test_hy41_step_emu.cpp runs the same list on the CPU with every buffer behind guard pages.
#pragma once
#include "core/hy41_loader.hpp"
#include "core/hy41_step_abi.hpp"
#include "core/hy41_stripe.hpp"
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <stdexcept>

#include <cmath>
#include <type_traits>

namespace vegajet::hy41 {

struct Launch {
    const char* kernel;
    uint32_t gx, gy, block;          // groups, threads per group
    uint32_t bytes;                  // of ka
    uint16_t layer;                  // kLayers = head
    const char* what;
    alignas(8) uint8_t ka[256];
};

// Buffers of one card. Everything for one token row.
struct StepBuffers {
    uint64_t streams, post, cur, partial, qa, kv, gate, qr, q, qh, lat, o, ik, logits_r, ids, w, u, g, v, z, a, lp, rn, ekv, logits, best;
    uint64_t iq, iw, score, sel;     // index scan
    uint64_t inputs;                 // StepInputs, written by the host before each step
    uint64_t inbox, status;          // written by the other cards
    uint64_t window[kLayers], sparse[kLayers], raw[kLayers], keys[kLayers];
    uint64_t screen[kLayers], scan_tmp, scan_sync, scan_list;
    uint32_t stripe_tiles, capacity;
};
struct StepInputs {
    float embedding[kDim];
    float rope[2][kRot];             // [0] theta 1e7 (sparse), [1] theta 1e4 (window): cos, sin of the 32 pairs
    float pool_rope[kRot];           // theta 1e7 at the first position of the pool
    float engram[4][16 * 96];
};
using Alloc = std::function<uint64_t(const char* name, uint64_t bytes)>;
// Opt in only with stripe::kBytes uncached inbox bytes on each rank. Short positions keep the plain list.
// far: positions from 2048 on live in the packed cache (core/hy41_far.hpp); the fp16 tiles end behind the rows a draft block can reach from there.
inline StepBuffers alloc_step(const Alloc& get, uint32_t context, uint32_t layers = kLayers, bool striped = false, bool far = false) {
    if (context > kMaxContext || (context > kMirrored && !striped && !far) || layers > kLayers) throw std::invalid_argument("invalid Hy41 context or layers");
    StepBuffers b{};
    b.capacity = context;
    const bool large = context > kMirrored && !far;
    const uint32_t tiles = large || far ? key_row((context-1)/kPool)+1 : (context+kPool-1)/kPool;
    const uint32_t nh = large ? 32 : kMaxHeads;
    if (large) {
        b.stripe_tiles = tiles;
        b.scan_tmp = get("scan tmp", 4*attn::scan_tmp(tiles));
        b.scan_sync = get("scan sync", 4*attn::kISync);
        b.scan_list = get("scan list", stripe::kList);
    }
    const auto f = [&](const char* n, uint64_t floats) { return get(n, floats * 4u); };
    b.streams = f("streams", kWide), b.post = f("post", 4), b.cur = f("cur", kDim), b.partial = f("partial", kDim);
    b.qa = f("qa", kQRank), b.kv = f("kv", kKvRow), b.gate = f("gate", kMaxValueCols), b.qr = f("qr", kQRank), b.q = f("q", nh * kHeadDim);
    b.qh = f("qh", nh * kKvRow), b.lat = f("lat", kMaxHeads * kKvRank), b.o = f("o", kMaxValueCols), b.ik = f("ik", kIdxDim);
    b.logits_r = f("router", kExperts), b.ids = f("ids", kTopK), b.w = f("w", kTopK), b.u = f("u", kLatent);
    b.g = f("g", kDenseShare), b.v = f("v", kDenseShare), b.z = f("z", kDenseShare), b.a = f("a", kTopK * kInterShare), b.lp = f("lp", kLatent);
    b.rn = f("rn", 1536), b.ekv = f("ekv", 15360), b.logits = f("logits", vocab_range(0).count), b.best = f("best", 2);
    b.iq = f("iq", kIdxHeads * kIdxDim), b.iw = f("iw", kIdxHeads), b.score = f("score", large ? kMirroredPools : far ? kTopPools : tiles), b.sel = f("sel", kTopPools + (large ? 2 : 0));
    b.inputs = get("inputs", sizeof(StepInputs));
    for (uint32_t l = 0; l < layers; ++l) {
        if (!is_sparse(l)) { b.window[l] = get("window", kWindowRing * kCacheRowBytes); continue; }
        b.sparse[l] = get("sparse", uint64_t(far ? kTopPools + 3u : tiles) * kPool * kCacheRowBytes);
        b.raw[l] = get("raw", kRawRing * 512u);
        b.keys[l] = get("keys", uint64_t(tiles) * kIdxDim * kIndexKeyBytes);
        if (large || far) b.screen[l] = get("screen", uint64_t(tiles) * kScreenBytes);
    }
    return b;
}
inline void fill_rope(StepInputs& in, uint32_t pos) {     // as transformers: angle = float(float(pos) * inv_freq[i])
    const auto table = [](float* t, uint32_t p, double theta) {
        for (uint32_t i = 0; i < kRot / 2u; ++i) {
            const float inv = 1.0f / float(std::pow(theta, double(i) / double(kRot / 2u))), a = float(p) * inv;
            t[2 * i] = std::cos(a), t[2 * i + 1] = std::sin(a);
        }
    };
    table(in.rope[0], pos, 1e7), table(in.rope[1], pos, 1e4), table(in.pool_rope, pos / kPool * kPool, 1e7);
}

struct StepShape { uint32_t card, cards, pos, layers; float router_scale; uint32_t tag; };   // tag: of the first exchange
constexpr uint32_t kExchangesPerLayer = 2;

// peers[p]: inbox of card p as this card sees it (own entry: its own inbox).
class StepBuilder {
public:
    std::vector<Launch> list;
    StepBuilder(const StepShape& s, const CardWeights& w, const StepBuffers& b, const uint64_t peers[kCards]) : s_(s), w_(w), b_(b) {
        if (s.pos >= kMirrored && (!b.stripe_tiles || s.pos >= b.capacity || s.cards != kCards || s.card >= kCards || !s.tag || s.tag > 65535))
            throw std::invalid_argument("striped decode needs allocated context, tag and three ranks");
        for (uint32_t p = 0; p < kCards; ++p) peers_[p] = peers[p];
        run();
    }

private:
    template <class KA> Launch& add(const char* kernel, const char* what, uint32_t gx, uint32_t block, const KA& ka, uint32_t gy = 1) {
        static_assert(std::is_trivially_copyable_v<KA> && sizeof(KA) <= sizeof(Launch::ka));
        Launch x{};
        x.kernel = kernel, x.gx = gx, x.gy = gy, x.block = block, x.bytes = sizeof(KA), x.layer = uint16_t(l_), x.what = what;
        std::memcpy(x.ka, &ka, sizeof ka);
        list.push_back(x);
        return list.back();
    }
    void dense(const char* what, uint64_t w, uint64_t x, uint64_t y, uint32_t rows, uint32_t cols, uint32_t fmt = kQ8_0, uint32_t flags = 0) {
        add("vj_hy41_dense", what, (rows + 7u) / 8u, 256, DenseKA{w, 0, x, y, rows, cols, 1, cols, rows, fmt, flags, 8});
    }
    void act(uint32_t n) { add("vj_hy41_act", "act", (n + 255u) / 256u, 256, ActKA{b_.g, b_.v, b_.z, n, 0}); }
    // Closes a site (post_norm != 0) and opens the next one (mixes 8 or 4, or 0: close only).
    void site(const char* what, uint64_t post_norm, uint32_t mixes, uint64_t fn, uint64_t scale, uint64_t base, uint64_t norm) {
        HcSiteKA a{};
        a.ex.card = s_.card, a.ex.status = b_.status;
        if (post_norm) {
            a.partial = b_.partial, a.post_norm = post_norm;
            if (s_.cards > 1) {
                a.ex.tag = tag_, tag_ = tag_ == 65535u ? 2u : tag_ + 1u;       // 65535 is odd, 2 even: the two halves keep alternating
                const uint64_t box = 2ull * kRows * kCells * sizeof(Cell), half = (a.ex.tag & 1u) * uint64_t(kRows) * kCells * sizeof(Cell);
                for (uint32_t p = 0; p < s_.cards; ++p) if (p != s_.card) {
                    a.ex.tx[p] = peers_[p] + s_.card * box + half;
                    a.ex.rx[p] = b_.inbox + p * box + half;
                }
            }
        }
        a.streams = b_.streams, a.post = b_.post, a.fn = fn, a.scale = scale, a.base = base, a.next_norm = norm, a.out = b_.cur, a.M = 1, a.mixes = mixes;
        add("vj_hy41_hc_site", what, 1, 1024, a);
    }
    void open(uint32_t l, uint64_t post_norm) {            // the attention site of layer l, or the head
        if (l < s_.layers) {
            const LayerWeights& L = w_.layer[l];
            if (has_engram(l)) {
                site("close", post_norm, 0, L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base, L.attn_norm);
                l_ = l;
                const uint64_t rows = b_.inputs + offsetof(StepInputs, engram) + (l / 10u) * sizeof(StepInputs::engram[0]);
                const EngramKA e{rows, L.en_norm, b_.rn, b_.ekv, L.en_kv_b, L.en_gate, L.en_scale, L.en_gamma, b_.streams};
                add("vj_hy41_engram_rows", "engram rows", 6, 256, e);
                dense("engram kv", L.en_kv, b_.rn, b_.ekv, 15360, 1536);
                add("vj_hy41_engram_apply", "engram", 1, 1024, e);
                post_norm = 0;
            }
            site("site attn", post_norm, 8, L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base, L.attn_norm);
        } else site("site head", post_norm, 4, w_.head_fn, w_.head_scale, w_.head_base, w_.head_norm);
        l_ = l;
    }
    void attention(uint32_t l) {
        const LayerWeights& L = w_.layer[l];
        const bool sp = is_sparse(l);
        const bool striped = sp && s_.pos >= kMirrored;
        const bool store = !striped || cache_owner(s_.pos) == s_.card;
        const Range h = striped ? Range{0,32} : head_range(l, s_.card), v = value_cols(l, s_.card);
        const uint32_t skip = sp ? h.begin : 0u;           // sparse layers hold q_b and k_b of all heads; sinks are whole everywhere
        const uint64_t rope = b_.inputs + offsetof(StepInputs, rope) + (sp ? 0u : sizeof(StepInputs::rope[0])), cache = sp ? b_.sparse[l] : b_.window[l];
        dense("q_a", L.q_a, b_.cur, b_.qa, kQRank, kDim);
        dense("kv_a", L.kv_a, b_.cur, b_.kv, kKvRow, kDim);
        dense("gate", L.gate, b_.cur, b_.gate, v.count, kDim);
        add("vj_hy41_query_norm", "query norm", 1, 1024, QueryNormKA{b_.qa, b_.kv, L.q_a_norm, L.kv_a_norm, rope, store ? cache : 0, b_.qr, s_.pos, sp});
        dense("q_b", L.q_b + uint64_t(skip) * kHeadDim * q8_stride(kQRank), b_.qr, b_.q, h.count * kHeadDim, kQRank);
        add("vj_hy41_absorb", "k_b", h.count, 1024, AbsorbKA{b_.q, L.k_b + uint64_t(skip) * kKvRank * q8_stride(kNope), rope, b_.qh, h.count, 0});
        if (sp) {
            dense("index k", L.ix_k, b_.cur, b_.ik, kIdxDim, kDim);
            add("vj_hy41_index_store", "index store", 1, 256, IndexStoreKA{b_.ik, L.ix_k_norm, L.ix_value, L.ix_gate, L.ix_ape, L.ix_norm,
                b_.inputs + offsetof(StepInputs, pool_rope), b_.raw[l], store ? b_.keys[l] : 0, s_.pos, attn::kISync, b_.screen[l], striped ? b_.scan_sync : 0});
        }
        if (striped) {
            static_assert(attn::kISync <= 256);
            const uint32_t c=s_.card, own=s_.pos/kPool;
            const auto part=attn::scan_part(own,c);
            dense("index w", L.ix_proj, b_.cur, b_.iw, kIdxHeads, kDim, kF32);
            // norm_max controls histogram resolution only; both interval endpoints saturate monotonically.
            attn::IndexScanKA scan{b_.qa,L.q_a_norm,b_.iw,L.ix_q_b,rope,b_.keys[l],b_.screen[l],0,0,b_.scan_list,{},
                b_.scan_tmp,b_.scan_sync,part.n,0,0,16.f,part.t0,part.n0,part.t1,c,tag_,0};
            attn::IndexMergeKA merge{b_.scan_list,{},b_.sel,0,b_.status,own,c,tag_,0};
            stripe::Score score{b_.qh,cache,b_.sel,{},b_.status,b_.scan_sync+4*attn::kIStatus,s_.pos,c,tag_,b_.stripe_tiles};
            stripe::Values val{{},L.sinks+4*head_range(l,c).begin,L.v_b,b_.gate,b_.o,b_.status,tag_,stripe::kGroups};
            for (unsigned p=0;p<kCards;p++) {
                if (p!=c) {
                    scan.tx[p-(p>c)] = peers_[p]+stripe::candidates(tag_,c);
                    merge.rx[p-(p>c)] = b_.inbox+stripe::candidates(tag_,p);
                }
                score.dst[p]=peers_[p]+stripe::partials(tag_,c);
                val.src[p]=b_.inbox+stripe::partials(tag_,p);
            }
            add("vj_hy41_index_scan", "index scan", attn::kIGroups, 256, scan);
            add("vj_hy41_index_merge", "index merge", 1, 256, merge);
            add("vj_hy41_stripe_score", "attend", 32, 512, score);
            add("vj_hy41_stripe_values", "values", head_range(l,c).count*val.groups, 256, val);
            dense("out", L.out, b_.o, b_.partial, kDim, v.count);
            return;
        }
        const bool scan = sp && s_.pos >= kTopPositions;
        if (scan) {
            const uint32_t n = s_.pos / kPool;             // pools before the own one
            dense("index q", L.ix_q_b, b_.qr, b_.iq, kIdxHeads * kIdxDim, kQRank);
            dense("index w", L.ix_proj, b_.cur, b_.iw, kIdxHeads, kDim, kF32);
            add("vj_hy41_index_query", "index rope", 1, 512, IndexQueryKA{b_.iq, rope});
            add("vj_hy41_index_score", "index score", (n + 255u) / 256u, 256, IndexScoreKA{b_.iq, b_.iw, b_.keys[l], b_.score, n, 0});
            add("vj_hy41_index_pick", "index pick", 1, 1024, IndexPickKA{b_.score, b_.sel, n, n});
        }
        add("vj_hy41_attend", "attend", h.count, 256, AttendKA{b_.qh, cache, L.sinks + h.begin * 4u, b_.lat, scan ? b_.sel : 0ull, s_.pos, h.count, sp, 0});
        add("vj_hy41_values", "values", v.count / 4u, 256, ValuesKA{b_.lat, L.v_b, b_.gate, b_.o, h.count, 0});
        dense("out", L.out, b_.o, b_.partial, kDim, v.count);
    }
    void ffn(uint32_t l) {
        const LayerWeights& L = w_.layer[l];
        if (l == 0u) {
            dense("dense gate", L.d_gate, b_.cur, b_.g, kDenseShare, kDim);
            dense("dense up", L.d_up, b_.cur, b_.v, kDenseShare, kDim);
            act(kDenseShare);
            dense("dense down", L.d_down, b_.z, b_.partial, kDim, kDenseShare);
            return;
        }
        const uint32_t gf = gate_fmt(l), uf = up_fmt(l), df = down_fmt(l);
        const uint32_t gs = uint32_t(expert_gate_stride(gf)), us = uint32_t(expert_gate_stride(uf)), ds = uint32_t(expert_down_stride(df));
        dense("router", L.router, b_.cur, b_.logits_r, kExperts, kDim, w_.router_bf16 ? kBF16 : kF32);
        dense("routed down", L.routed_down, b_.cur, b_.u, kLatent, kDim);
        dense("shared gate", L.sh_gate, b_.cur, b_.g, kInterShare, kDim);
        dense("shared up", L.sh_up, b_.cur, b_.v, kInterShare, kDim);
        add("vj_hy41_topk", "top 16", 1, 512, TopkKA{b_.logits_r, L.bias, b_.ids, b_.w, 0, L.e_gate, L.e_up, L.e_down, gs, us, ds, s_.router_scale});
        act(kInterShare);
        add("vj_hy41_expert_up", "expert up", kInterShare / 4u, 256, ExpertUpKA{L.e_gate, L.e_up, b_.ids, b_.u, b_.a, gs, us, gf, uf, 1, kExpertClamp}, kTopK);
        add("vj_hy41_expert_down", "expert down", kLatent / 4u, 256, ExpertDownKA{L.e_down, b_.ids, b_.w, b_.a, b_.lp, ds, df, 1, 0});
        dense("routed up", L.routed_up, b_.lp, b_.partial, kDim, kLatent);
        dense("shared down", L.sh_down, b_.z, b_.partial, kDim, kInterShare, kQ8_0, kAddToOut);
    }
    void run() {
        tag_ = s_.tag;
        add("vj_hy41_begin", "begin", kWide / 1024u, 1024, BeginKA{b_.inputs, b_.streams});
        uint64_t last = 0;
        for (uint32_t l = 0; l < s_.layers; ++l) {
            const LayerWeights& L = w_.layer[l];
            open(l, last);
            attention(l);
            site("site ffn", L.post_attn_norm, 8, L.hc_ffn_fn, L.hc_ffn_scale, L.hc_ffn_base, L.ffn_norm);
            ffn(l);
            last = L.post_ffw_norm;
        }
        open(s_.layers, last);
        l_ = kLayers;
        const Range v = vocab_range(s_.card);
        dense("head", w_.head, b_.cur, b_.logits, v.count, kDim, kBF16);
        add("vj_hy41_argmax", "argmax", 1, 1024, ArgmaxKA{b_.logits, b_.best, v.count, v.begin});
    }
    StepShape s_;
    const CardWeights& w_;
    const StepBuffers& b_;
    uint64_t peers_[kCards];
    uint32_t l_ = 0, tag_ = 1;
};
// Tag of the first exchange of the next step.
inline uint32_t next_tag(uint32_t tag, uint32_t layers) { for (uint32_t i = 0; i < layers * kExchangesPerLayer; ++i) tag = tag == 65535u ? 2u : tag + 1u; return tag; }

// Engram rows on the host: ids of the 16 rows of each module (FORWARD.md section 7) and their IQ4_NL values.
inline void engram_ids(const FileMeta& m, uint32_t t0, int64_t t1, int64_t t2, uint64_t ids[4][16]) {   // t1, t2 < 0: before the start
    const auto cid = [&](int64_t t) { return uint64_t(m.token_map[t < 0 ? m.engram_pad : uint64_t(t)]); };
    const uint64_t c[3] = {cid(t0), cid(t1), cid(t2)};
    for (uint32_t e = 0; e < 4u; ++e) {
        uint64_t roll = c[0] * uint64_t(m.engram_mult[3 * e]);
        for (uint32_t o = 1; o < 3u; ++o) {
            roll ^= c[o] * uint64_t(m.engram_mult[3 * e + o]);
            for (uint32_t h = 0; h < 8u; ++h) {
                const uint32_t col = (o - 1u) * 8u + h;
                ids[e][col] = roll % uint64_t(m.engram_primes[16 * e + col]) + uint64_t(m.engram_offs[16 * e + col]);
            }
        }
    }
}
inline float half_value(const uint8_t* p) { uint16_t b; std::memcpy(&b, p, 2); _Float16 h; std::memcpy(&h, &b, 2); return float(h); }
inline void decode_engram(const uint8_t* row, float* y) {      // 3 blocks of fp16 scale and 16 bytes
    static const int8_t v[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (uint32_t b = 0; b < 3u; ++b, row += 18) {               // the scale is converted once a block: the conversion is a library call without F16C
        const float s = half_value(row);
        for (uint32_t k = 0; k < 32u; ++k) y[b * 32u + k] = s * float(v[k < 16u ? row[2 + k] & 15 : row[2 + k - 16] >> 4]);
    }
}
inline void decode_q8_row(const uint8_t* row, uint32_t cols, float* y) {
    for (uint32_t b = 0; b < cols / 32u; ++b, row += 34) {
        const float s = half_value(row);
        for (uint32_t k = 0; k < 32u; ++k) y[b * 32u + k] = s * float(int8_t(row[2 + k]));
    }
}
#if defined(__x86_64__)
[[gnu::target("avx2,f16c")]] inline void decode_q8_row_avx2(const uint8_t* row, uint32_t cols, float* y) {      // the same products, eight at a time
    for (uint32_t b = 0; b < cols; b += 32u, row += 34) {
        uint16_t h; std::memcpy(&h, row, 2);
        const __m256 s = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
        for (uint32_t k = 0; k < 32u; k += 8u) _mm256_storeu_ps(y + b + k, _mm256_mul_ps(s, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + 2 + k))))));
    }
}
#endif
inline void decode_q8_row_fast(const uint8_t* row, uint32_t cols, float* y) {
#if defined(__x86_64__)
    static const bool can = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
    if (can && cols % 32u == 0u) return decode_q8_row_avx2(row, cols, y);
#endif
    decode_q8_row(row, cols, y);
}
}  // namespace vegajet::hy41
