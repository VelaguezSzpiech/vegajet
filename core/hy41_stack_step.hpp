// SPDX-License-Identifier: AGPL-3.0-only
// Drop-in integration helper for +stack (vj_hy41_stack_push2 v2, 38 VGPR 6-wave, bit-exact vs q8_row1_nb12).
// Works directly on synth's fused_arm() std::vector<Placed> output without rebuilding the plain list or changing FFN/attn.
//   1. Call stack_view_stage(...) once per card on synthetic whole weights (0 extra bytes on cards 0 & 1, 115.31 MiB on card 2).
//      (Real model loading uses Loader::load(..., kSplitStack) directly with zero extra VRAM.)
//   2. After fused_arm() builds the dense list, call stack_step_patch(out, split_w, b, peers, card, tag) to replace all
//      42 q_a+kv_a+gate launches with vj_hy41_stack_push2 (sparse cg=240, window cg=360) and remove all 12 separate index k launches.
#pragma once
#include "core/hy41_balance.hpp"
#include "core/hy41_synth_stack_abi.hpp"
#include "core/hy41_q8_plan.hpp"
#include <cstring>
#include <stdexcept>
#include <vector>

namespace vegajet::hy41 {

constexpr uint32_t kStackPush2SparseCg = 240u;
constexpr uint32_t kStackPush2WindowCg = 360u;

// Extra VRAM bytes needed on card c to stage contiguous LayerWeights::stack slices from whole synthetic weights.
// Cards 0 and 1 fit inside existing q_a (0 extra bytes); card 2 spans q_a|kv_a(|ix_k) (115,310,592 B for 42 layers).
inline uint64_t stack_view_bytes(uint32_t card, uint32_t layers = kLayers) {
    if (card >= kCards || layers > kLayers) return 0;
    const uint64_t stride = q8_stride(kDim);
    uint64_t total = 0;
    for (uint32_t l = 0; l < layers; ++l) {
        const Range st = stack_range(l, card);
        // Contiguous inside q_a alone?
        if (st.begin < kQRank && st.end() <= kQRank) continue;
        // Contiguous inside kv_a alone?
        if (st.begin >= kStackKv && st.end() <= kStackIk) continue;
        total += (stride * st.count + 255ull) & ~255ull;
    }
    return total;
}

// Build a CardWeights copy with LayerWeights::stack populated for kSplitStack from whole synthetic weights.
// alloc(bytes) -> device VA (256-byte aligned); copy(CopyKA) -> bool enqueues vj_hy41_copy on this card.
template <class AllocStack, class CopyStack>
inline bool stack_view_stage(const CardWeights& whole, CardWeights& out, uint32_t card, uint32_t layers,
                             AllocStack alloc, CopyStack copy) {
    if (card >= kCards || layers > kLayers) return false;
    out = whole;
    const uint64_t stride = q8_stride(kDim);
    for (uint32_t l = 0; l < layers; ++l) {
        const LayerWeights& s = whole.layer[l];
        LayerWeights& d = out.layer[l];
        if (s.stack) return false;
        const Range st = stack_range(l, card);
        if (!st.count || st.end() > stack_rows(l)) return false;
        if (st.begin < kQRank && st.end() <= kQRank) {
            if (!s.q_a) return false;
            d.stack = s.q_a + stride * st.begin;
            continue;
        }
        const uint64_t dst = alloc(stride * st.count);
        if (!dst || (dst & 15u)) return false;
        d.stack = dst;
        struct Seg { uint32_t at, rows; uint64_t src; };
        const Seg segs[3] = {
            {0u, kQRank, s.q_a},
            {kStackKv, kKvRow, s.kv_a},
            {kStackIk, is_sparse(l) ? kIdxDim : 0u, s.ix_k}
        };
        uint32_t copied = 0;
        for (const Seg& g : segs) {
            if (!g.rows) continue;
            const uint32_t a = std::max(st.begin, g.at), e = std::min(st.end(), g.at + g.rows);
            if (a >= e) continue;
            if (!g.src) return false;
            const uint32_t cnt = e - a;
            const uint64_t src_va = g.src + stride * (a - g.at);
            const uint64_t dst_va = dst + stride * (a - st.begin);
            if (!copy(CopyKA{dst_va, src_va, uint32_t(stride * cnt / 4u)})) return false;
            copied += cnt;
        }
        if (copied != st.count) return false;
    }
    return true;
}

// Patch a fused_arm() launch vector (elements must have .x of type Launch and .covers of type uint32_t).
// Replaces every layer's q_a+kv_a+gate (vj_hy41_q8_row1_nb12) with vj_hy41_stack_push2 and removes the
// absorbed sparse index k launch. Returns false if any layer is missing or malformed.
template <class PlacedVec>
inline bool stack_step_patch(PlacedVec& list, const CardWeights& split_w, const StepBuffers& b,
                             const uint64_t peers[kCards], uint32_t card, uint32_t layers, uint32_t step_tag,
                             uint32_t win_cg = kStackPush2WindowCg, uint32_t sparse_cg = kStackPush2SparseCg) {
    if (card >= kCards || layers > kLayers || !b.inbox || !b.status || !b.cur || !b.qa || !b.kv || !b.gate) return false;
    if (!win_cg || win_cg > 512u || !sparse_cg || sparse_cg > 512u) return false;
    for (uint32_t p = 0; p < kCards; ++p) if (p != card && !peers[p]) return false;

    std::vector<uint8_t> replaced(layers, 0), dropped_ik(layers, 0);
    PlacedVec out;
    out.reserve(list.size());
    for (size_t i = 0; i < list.size(); ++i) {
        auto item = list[i];
        const Launch& lx = item.x;
        const uint32_t l = lx.layer;
        const bool full=l<layers && lx.what && !std::strcmp(lx.what,"q_a+kv_a+gate");
        const bool with_index=l<layers && is_sparse(l) && lx.what && !std::strcmp(lx.what,"q_a+kv_a+gate+index_k");
        if (full || with_index) {
            if (replaced[l] || !lx.kernel || lx.bytes!=sizeof(Q8Args) || lx.gy!=1 || lx.block!=192 ||
                std::strcmp(lx.kernel,with_index?"vj_hy41_q8_attn_in_16":"vj_hy41_q8_row1_nb12")) return false;
            const LayerWeights& L = split_w.layer[l];
            if (!L.stack || !L.gate || (is_sparse(l) && !b.ik)) return false;
            const Range st = stack_range(l, card);
            const uint32_t gr = value_cols(l, card).count;
            const uint32_t cg = is_sparse(l) ? sparse_cg : win_cg;
            const uint32_t tag = tag_after(step_tag, kExchangesPerLayer * l);
            const GatherPart qa = stack_part(b.qa, l, 0u, kQRank);
            const GatherPart kv = stack_part(b.kv, l, kStackKv, kKvRow);
            const GatherKA g = is_sparse(l)
                ? gather_args(card, kCards, tag, 0u, b.status, b.inbox, peers, {qa, kv, stack_part(b.ik, l, kStackIk, kIdxDim)})
                : gather_args(card, kCards, tag, 0u, b.status, b.inbox, peers, {qa, kv});
            const SynthGatherOne one{g.ex, 0u, {b.qa, b.kv, is_sparse(l) ? b.ik : 0ull}, l, kSynthStack};
            const SynthStackPush2KA ka{one, L.stack, L.gate, b.cur, b.gate, st.count, gr, cg, 0u};
            item.x.kernel = "vj_hy41_stack_push2";
            item.x.what = "q_a+kv_a+gate";
            item.x.gx = cg + 1u;
            item.x.gy = 1u;
            item.x.block = 192u;
            item.x.bytes = sizeof(ka);
            std::memcpy(item.x.ka, &ka, sizeof(ka));
            if (with_index) dropped_ik[l]=1;
            else if (is_sparse(l)) item.covers += 1u;
            replaced[l] = 1;
            out.push_back(item);
            continue;
        }
        if (l < layers && is_sparse(l) && lx.what && !std::strcmp(lx.what, "index k")) {
            if (!replaced[l] || dropped_ik[l]) return false;
            dropped_ik[l] = 1;
            continue;
        }
        out.push_back(item);
    }
    for (uint32_t l = 0; l < layers; ++l) {
        if (!replaced[l]) return false;
        if (is_sparse(l) && !dropped_ik[l]) return false;
    }
    list = std::move(out);
    return true;
}

}  // namespace vegajet::hy41
