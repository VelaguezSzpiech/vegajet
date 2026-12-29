// SPDX-License-Identifier: AGPL-3.0-only
// The balanced split (SplitMode::kBalanced) as a rewrite of the plain launch list of core/hy41_step.hpp: products of whole small matrices
// become products of this card's rows, each followed by a gather. Same bits as the plain step (tests/test_hy41_balance.cpp). Pure host code.
//
//   q_a, kv_a, index k   -> "stack"         [this card's rows of q_a | kv_a | ix_k]   + "gather attn"   after "gate"
//   router, routed down  -> the same names  [176/168/168 | 512 rows]                  + "gather ffn"    before "top 16"
//   engram kv            -> the same name   [5120 rows]                               + "gather engram"
#pragma once
#include "core/hy41_step.hpp"

namespace vegajet::hy41 {
// Shares on their way into a gather, f32: stack, [logits | u], Engram. Three places, so that a schedule may run them at the same time.
constexpr uint32_t kMineStack = 0, kMineFfn = kMaxStackShare, kMineEngram = kMineFfn + 3u * kGatherCells, kMineFloats = kMineEngram + kEngramShare;

inline uint32_t tag_after(uint32_t tag, uint32_t n) { for (; n; --n) tag = tag == 65535u ? 2u : tag + 1u; return tag; }

struct GatherPart { uint64_t y; uint32_t stride; Range share[kCards]; };
// Rows [at, at + n) of the stack, counted from the start of that tensor.
inline GatherPart stack_part(uint64_t y, uint32_t l, uint32_t at, uint32_t n) {
    GatherPart p{y, n, {}};
    for (uint32_t c = 0; c < kCards; ++c) {
        const Range s = stack_range(l, c);
        const uint32_t a = std::clamp(s.begin, at, at + n), b = std::clamp(s.end(), at, at + n);
        p.share[c] = {a - at, b - a};
    }
    return p;
}
// peers[p] = inbox of card p as this card sees it, inbox = the own one. engram: module 0..3, -1 for the gathers of a layer half.
inline GatherKA gather_args(uint32_t card, uint32_t cards, uint32_t tag, uint64_t mine, uint64_t status, uint64_t inbox, const uint64_t* peers,
                            std::initializer_list<GatherPart> parts, int engram = -1) {
    GatherKA a{};
    a.ex.card = card, a.ex.status = status, a.ex.tag = tag, a.mine = mine, a.M = 1, a.cells = engram < 0 ? kGatherCells : kEngramCells;
    for (const GatherPart& p : parts) {
        GatherSeg& g = a.seg[a.n_segs++];
        g.y = p.y, g.stride = p.stride;
        for (uint32_t c = 0; c < kCards; ++c) g.begin[c] = p.share[c].begin, g.count[c] = p.share[c].count;
        a.mine_stride += p.share[card].count;
    }
    const uint64_t box = engram < 0 ? kGatherBox : kEngramBox;
    const uint64_t at = engram < 0 ? kGatherAt + (tag & 1u) * (kGatherBox / 2u) : kEngramAt + uint64_t(engram) * (kEngramBox / 4u);
    for (uint32_t p = 0; p < cards; ++p) if (p != card) a.ex.tx[p] = peers[p] + at + card * box, a.ex.rx[p] = inbox + at + p * box;
    return a;
}

// mine: f32[kMineFloats] on the card. w: weights loaded with SplitMode::kBalanced.
inline std::vector<Launch> balanced(const std::vector<Launch>& plain, const StepShape& s, const CardWeights& w, const StepBuffers& b,
                                    const uint64_t peers[kCards], uint64_t mine) {
    std::vector<Launch> out;
    const auto dense = [&](Launch x, uint64_t weights, uint64_t y, uint32_t rows, const char* what) {
        DenseKA a;
        std::memcpy(&a, x.ka, sizeof a);
        a.w = weights, a.y = y, a.rows = rows, a.y_stride = rows;
        x.gx = (rows + a.rows_per_group - 1u) / a.rows_per_group, x.what = what;
        std::memcpy(x.ka, &a, sizeof a);
        out.push_back(x);
    };
    const auto gather = [&](uint32_t l, const char* what, uint32_t half, uint32_t from, std::initializer_list<GatherPart> parts, int engram = -1) {
        const GatherKA a = gather_args(s.card, s.cards, tag_after(s.tag, kExchangesPerLayer * l + half), mine + from * 4u, b.status, b.inbox, peers, parts, engram);
        static_assert(sizeof a <= sizeof(Launch::ka));
        Launch x{};
        x.kernel = "vj_hy41_gather", x.gx = x.gy = 1, x.block = 1024, x.bytes = sizeof a, x.layer = uint16_t(l), x.what = what;
        std::memcpy(x.ka, &a, sizeof a);
        out.push_back(x);
    };
    for (const Launch& x : plain) {
        const std::string n = x.what;
        const uint32_t l = x.layer;
        const LayerWeights* L = l < kLayers ? &w.layer[l] : nullptr;
        if (n == "q_a") dense(x, L->stack, mine + kMineStack * 4u, stack_range(l, s.card).count, "stack");
        else if (n == "kv_a" || n == "index k") continue;
        else if (n == "router") dense(x, L->router, mine + kMineFfn * 4u, router_range(s.card).count, x.what);
        else if (n == "routed down") dense(x, L->routed_down, mine + (kMineFfn + router_range(s.card).count) * 4u, kLatentShare, x.what);
        else if (n == "engram kv") {
            dense(x, L->en_kv, mine + kMineEngram * 4u, kEngramShare, x.what);
            gather(l, "gather engram", 0, kMineEngram, {{b.ekv, kEngramRows, {engram_range(0), engram_range(1), engram_range(2)}}}, int(l / 10u));
        } else {
            if (n == "top 16")
                gather(l, "gather ffn", 1, kMineFfn, {{b.logits_r, kExperts, {router_range(0), router_range(1), router_range(2)}}, {b.u, kLatent, {latent_range(0), latent_range(1), latent_range(2)}}});
            out.push_back(x);
            if (n != "gate") continue;
            const GatherPart qa = stack_part(b.qa, l, 0, kQRank), kv = stack_part(b.kv, l, kStackKv, kKvRow);
            if (is_sparse(l)) gather(l, "gather attn", 0, kMineStack, {qa, kv, stack_part(b.ik, l, kStackIk, kIdxDim)});
            else gather(l, "gather attn", 0, kMineStack, {qa, kv});
        }
    }
    return out;
}
}  // namespace vegajet::hy41
