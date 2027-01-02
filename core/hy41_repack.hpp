// SPDX-License-Identifier: AGPL-3.0-only
// The whole switch of one card between the order of the file (prefill) and the order of the decode engine, as a list of launches (kernels: ops/kernels/vj_hy41_repack.hip, state: core/hy41_weight_order.hpp).
// The weights are loaded as the decode engine loads them (kJoinShared, kJoinUpDown, kRouterBf16, experts in 64-row tiles, then q8s): decode order is what is on the card after its start. Everything goes through one scratch buffer and back to
// its own place. The routers stay in BF16; on the way to the file order they are written once more as F32 into `routers`, which only the prefill reads.
#pragma once
#include "core/hy41_loader.hpp"
#include "core/hy41_weight_order.hpp"
#include "ops/kernels/hy41/vj_hy41_repack_abi.hpp"
#include <vector>
namespace vegajet::hy41 {
struct RepackLaunch { const char* kernel; uint32_t groups, block, bytes; uint16_t layer; const char* what; alignas(8) uint8_t ka[48]; };      // each one behind a barrier
struct RepackPiece { const char* what; uint32_t kind, layer; uint64_t va, bytes; uint32_t rows, cols; };                                   // kind: 0 gate/up, 1 down, 2 q8s, 3 shared, 4 up/down; experts: rows = format of gate or down, cols = of up
constexpr uint64_t kRouterF32 = uint64_t(kExperts) * kDim * 4u;
constexpr uint64_t repack_scratch_min() { return uint64_t(kEngramRows) * q8_stride(1536u); }                                             // the largest matrix; an expert is smaller
// Everything of a card that is rearranged. experts: fewer only in tests.
inline std::vector<RepackPiece> repack_pieces(const CardWeights& w, uint32_t card, uint32_t layers = kLayers, uint32_t experts = kExperts) {
    std::vector<RepackPiece> p; const uint32_t kv = kKvRow;
    for (uint32_t l = 0; l < layers; ++l) {
        const LayerWeights& L = w.layer[l]; const bool sp = is_sparse(l); const uint32_t v = value_cols(l, card).count, qb = sp ? heads(l) * kHeadDim : v, kb = (sp ? heads(l) : head_range(l, card).count) * kKvRank;
        const auto q8 = [&](const char* n, uint64_t va, uint32_t rows, uint32_t cols) { p.push_back({n, 2u, l, va, uint64_t(rows) * q8_stride(cols), rows, cols}); };
        if (l) {
            p.push_back({"experts gate/up", 0u, l, L.e_gate, uint64_t(experts) * repack::gu_piece(gate_fmt(l), up_fmt(l)), gate_fmt(l), up_fmt(l)}), p.push_back({"experts down", 1u, l, L.e_down, uint64_t(experts) * repack::down_piece(down_fmt(l)), down_fmt(l), 0u});
            p.push_back({"shared gate/up", 3u, l, L.sh_gu, repack::kSharedBytes, 2u * kInterShare, kDim}), p.push_back({"routed up/shared down", 4u, l, L.up_down, repack::kUpDownBytes, kDim, kLatent + kInterShare});
        }
        q8("q_a", L.q_a, kQRank, kDim), q8("kv_a", L.kv_a, kv, kDim), q8("gate", L.gate, v, kDim), q8("q_b", L.q_b, qb, kQRank), q8("k_b", L.k_b, kb, kNope), q8("v_b", L.v_b, v, kKvRank), q8("out", L.out, kDim, v);
        if (sp) q8("ix_k", L.ix_k, kIdxDim, kDim); if (has_engram(l)) q8("en_kv", L.en_kv, kEngramRows, 1536u); if (!l) q8("d_gate", L.d_gate, kDenseShare, kDim), q8("d_up", L.d_up, kDenseShare, kDim), q8("d_down", L.d_down, kDim, kDenseShare);
    }
    return p;
}
inline const char* repack_gu_kernel(uint32_t g, uint32_t u) { return g == 16u && u == 16u ? "vj_hy41_repack_gu_16_16" : g == 22u && u == 22u ? "vj_hy41_repack_gu_22_22" : g == 22u && u == 18u ? "vj_hy41_repack_gu_22_18" : g == 18u && u == 18u ? "vj_hy41_repack_gu_18_18" : g == 21u && u == 21u ? "vj_hy41_repack_gu_21_21" : g == 23u && u == 23u ? "vj_hy41_repack_gu_23_23" : nullptr; }
inline const char* repack_down_kernel(uint32_t f) { return f == 18u ? "vj_hy41_repack_down_18" : f == 21u ? "vj_hy41_repack_down_21" : f == 23u ? "vj_hy41_repack_down_23" : nullptr; }
// Places for WeightOrder: one matrix, one place.
inline bool repack_places(WeightOrder& o, const CardWeights& w, uint32_t card, uint32_t layers = kLayers, uint32_t experts = kExperts) { for (const RepackPiece& p : repack_pieces(w, card, layers, experts)) if (!o.add(card, p.layer, p.va, p.bytes, p.what)) return false; return true; }
// false and a text in error: nothing may be started then (the list is built before the first launch goes out).
inline bool repack_plan(const CardWeights& w, uint32_t card, Order to, uint64_t scratch, uint64_t scratch_bytes, uint64_t routers, std::vector<RepackLaunch>& out, std::string& error, uint32_t layers = kLayers, uint32_t experts = kExperts) {
    out.clear(); const auto no = [&](const std::string& e) { error = "switch of the weights: " + e; out.clear(); return false; };
    if ((to != Order::file && to != Order::decode) || card >= kCards || !layers || layers > kLayers || !experts || experts > kExperts) return no("arguments"); if (!scratch || scratch % 64u || scratch_bytes < repack_scratch_min()) return no("scratch is smaller than " + std::to_string(repack_scratch_min()) + " bytes"); if (!w.router_bf16) return no("routers in BF16 are needed");
    const uint32_t back = to == Order::file; uint16_t layer = 0; const char* what = "";
    const auto put = [&](const char* k, uint32_t groups, uint32_t block, const auto& ka) { static_assert(sizeof ka <= sizeof(RepackLaunch::ka)); RepackLaunch x{}; x.kernel = k, x.groups = groups, x.block = block, x.bytes = sizeof ka, x.layer = layer, x.what = what; std::memcpy(x.ka, &ka, sizeof ka); out.push_back(x); };
    const auto home = [&](uint64_t va, uint64_t bytes) { put("vj_hy41_repack_copy", uint32_t((bytes + 4095u) / 4096u), 256u, repack::CopyBackKA{scratch, va, bytes / 4u, 0}); };
    for (const RepackPiece& p : repack_pieces(w, card, layers, experts)) {
        layer = uint16_t(p.layer), what = p.what; if (!p.va || p.va % 16u || p.bytes % 16u) return no(std::string(p.what) + " of layer " + std::to_string(p.layer) + " is not on the card or not at a multiple of 16 bytes"); if (p.va < scratch + scratch_bytes && scratch < p.va + p.bytes) return no("scratch lies in the weights");
        if (p.kind < 2u) {
            const char* k = p.kind ? repack_down_kernel(p.rows) : repack_gu_kernel(p.rows, p.cols); if (!k) return no("no kernel for the formats of layer " + std::to_string(p.layer)); const uint32_t stride = uint32_t(p.bytes / experts), batch = uint32_t(scratch_bytes / stride);
            for (uint32_t e = 0; e < experts; e += batch) { const uint32_t n = std::min(batch, experts - e); const uint64_t at = p.va + uint64_t(e) * stride; put(k, p.kind ? repack::down_groups(n) : repack::gu_groups(n), 64u, repack::RepackKA{at, scratch, n, stride, repack::kAbi, back}); home(at, uint64_t(n) * stride); }
        } else if (p.kind == 2u) { if (p.rows % 64u || p.cols % 64u) return no("shape"); put("vj_hy41_repack_q8", repack::q8_groups(p.rows, p.cols), 64u, repack::Q8KA{p.va, scratch, p.rows, p.cols, repack::kAbi, back}), home(p.va, p.bytes); }
        else { repack::Move m[4]; const uint32_t n = repack::joined_moves(p.kind == 3u, back, m); for (uint32_t i = 0; i < n; ++i) put("vj_hy41_repack_rows", repack::rows_groups(m[i].rows, m[i].bytes), 256u, repack::RowsKA{p.va + m[i].from, scratch + m[i].to, m[i].from_stride, m[i].to_stride, m[i].rows, m[i].bytes, repack::kAbi, 0}); home(p.va, p.bytes); }
    }
    if (back && routers) for (uint32_t l = 1; l < layers; ++l) { layer = uint16_t(l), what = "router"; if (!w.layer[l].router) return no("router of layer " + std::to_string(l)); put("vj_hy41_repack_widen", repack::widen_groups(kExperts * kDim), 256u, repack::WidenKA{w.layer[l].router, routers + (l - 1u) * kRouterF32, kExperts * kDim, repack::kAbi}); }
    return true;
}
// routers = 0: no F32 copies (246 MiB a card), the prefill multiplies the BF16 routers of the decode engine.
// The weights as the prefill sees them after a switch to the file order. Gate and up of an expert stay one piece: up lies expert_gate_stride(gate) behind the gate and BOTH have the stride of the piece (gu_piece).
inline CardWeights prefill_view(const CardWeights& w, uint64_t routers) {
    CardWeights v = w; v.router_bf16 = routers ? 0 : w.router_bf16;
    for (uint32_t l = 1; l < kLayers; ++l) { LayerWeights& L = v.layer[l]; const LayerWeights& x = w.layer[l]; L.sh_gate = x.sh_gu, L.sh_up = x.sh_gu + uint64_t(kInterShare) * q8_stride(kDim), L.routed_up = x.up_down, L.sh_down = x.up_down + uint64_t(kDim) * q8_stride(kLatent), L.e_up = x.e_gate + expert_gate_stride(gate_fmt(l)), L.router = routers ? routers + (l - 1u) * kRouterF32 : x.router, L.sh_gu = L.up_down = 0; }
    return v;
}
}  // namespace vegajet::hy41
