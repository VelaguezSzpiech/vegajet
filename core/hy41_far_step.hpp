// SPDX-License-Identifier: AGPL-3.0-only
// The launches of a step at a position from 2048 on (core/hy41_far.hpp says what they do to the cache). The list is built and fused for near_pos(pos),
// where the plain step takes every pool, and then changed here, sparse layer by sparse layer:
//   in4 -> q/k (fresh row to the stage) + index store + index w -> pack + index query -> scan -> merge -> gather -> core on the region -> the rest as it is
// Rows of one pass: every launch of all rows is done before the next one starts, so a row finds the rows before it packed and their pools in the index.
#pragma once
#include "core/hy41_arms.hpp"
#include "core/hy41_beside.hpp"
#include "core/hy41_far.hpp"
#include "core/hy41_lin.hpp"
#include <string>
#include <cstdlib>
namespace vegajet::hy41::far {
constexpr uint64_t kListBytes = (uint64_t(attn::kPick) * sizeof(Cell) + 255u) & ~255ull;
constexpr uint64_t kInboxBytes = uint64_t(kRowsMax) * 2u * kCards * kListBytes;              // candidates of the other cards, by row, half and sender
HY41_HD constexpr uint64_t box(uint32_t row, uint32_t half, uint32_t from) { return ((row * 2u + half) * kCards + from) * kListBytes; }
struct Buffers {                                                                             // of one row on one card; stage and packed are the same for all rows
    uint64_t stage = 0, packed[kLayers] = {}, region[kLayers] = {}, sel = 0, iw = 0, scan_tmp = 0, scan_sync = 0, scan_list = 0;
    uint64_t inbox[kCards] = {};                                                             // far part of every card's inbox as this card sees it, own entry: its own
    uint32_t format = kFar8, context = 0;
};
constexpr bool draft_reads(uint32_t l) { return l >= 25u && l % 4u == 1u; }                   // layers whose region is read again by the draft step
// get: as for alloc_step. "far stage" and "far packed" must exist once for all rows (RowAlloc::shared).
inline Buffers alloc(const Alloc& get, uint32_t context, uint32_t format, uint32_t layers) {
    Buffers f; f.format = format, f.context = context;
    const uint32_t tiles = key_row((context - 1u) / kPool) + 1u;
    f.stage = get("far stage", kStageBytes), f.sel = get("far sel", (kTopPools + 2u) * 4u), f.iw = get("far iw", kIdxHeads * 4u);
    f.scan_tmp = get("scan tmp", 4u * attn::scan_tmp(tiles)), f.scan_sync = get("scan sync", 4u * attn::kISync), f.scan_list = get("scan list", kListBytes);
    const uint64_t shared = get("far region", kRegionBytes);
    for (uint32_t l = 0; l < layers; ++l) if (is_sparse(l)) f.packed[l] = get("far packed", packed_bytes(context, format)), f.region[l] = draft_reads(l) ? get("far region", kRegionBytes) : shared;
    return f;
}
// Fields that depend on the position and on the exchange tag.
inline void move(attn::IndexScanKA& s, uint32_t pos, uint32_t row, uint32_t tag, uint32_t half, const uint64_t inbox[kCards]) {
    const attn::ScanPart p = attn::scan_part(pos / kPool, s.card);
    s.n = p.n, s.t0 = p.t0, s.n0 = p.n0, s.t1 = p.t1, s.tag = tag, s.own = pos / kPool;
    if (inbox) for (uint32_t q = 0; q < kCards; ++q) if (q != s.card) s.tx[q - (q > s.card)] = inbox[q] + box(row, half, s.card);
}
HY41_HD constexpr uint32_t stage_pos(uint32_t pos, uint32_t row) { return (pos - row) % kPool + row; }
// list: placed launches for near_pos(pos). Empty text: done.
inline std::string patch(std::vector<Placed>& list, const CardWeights& w, const StepBuffers& b, const Buffers& f, uint32_t card, uint32_t pos, uint32_t row, uint32_t layers, bool fused_query = false) {
    if (!is_far(pos) || pos >= f.context || row >= kRowsMax || pos < row + kTopPositions || !f.stage) return "position, row or buffers";
    std::vector<Placed> out; out.reserve(list.size() + 7u * kSparseLayers);
    uint32_t done = 0; uint64_t cur = 0, qa = 0; bool open = false;
    const auto add = [&](const Placed& like, const char* kernel, const char* what, uint32_t gx, uint32_t block, const auto& ka, bool barrier) {
        static_assert(sizeof ka <= sizeof(Launch::ka));
        Launch x{}; x.kernel = kernel, x.what = what, x.gx = gx, x.gy = 1u, x.block = block, x.bytes = sizeof ka, x.layer = like.x.layer; std::memcpy(x.ka, &ka, sizeof ka);
        out.push_back({x, barrier, 1u});
    };
    for (const Placed& p : list) {
        const uint32_t l = p.x.layer;
        if (l >= layers || !is_sparse(l)) { out.push_back(p); continue; }
        const LayerWeights& L = w.layer[l];
        if ((!std::strcmp(p.x.kernel, "vj_hy41_lin_in4") || !std::strcmp(p.x.kernel, "vj_hy41_lin_in4_w8") ||
             !std::strcmp(p.x.kernel, "vj_hy41_lin_in4_t") || !std::strcmp(p.x.kernel, "vj_hy41_lin_in16")) && p.x.bytes == sizeof(LinInKA)) { LinInKA i; std::memcpy(&i, p.x.ka, sizeof i); cur = i.in.x, qa = i.in.y[0]; }
        if (!std::strcmp(p.x.kernel, "vj_hy41_lin_qk") || !std::strcmp(p.x.kernel, "vj_hy41_lin_qk_t")) {
            LinQkKA q; if (open || !cur || !qa || p.x.bytes != sizeof q) return "q/k launch of layer " + std::to_string(l);
            std::memcpy(&q, p.x.ka, sizeof q);
            q.cache = f.stage, q.pos = stage_pos(pos, row);
            Placed y = p; std::memcpy(y.x.ka, &q, sizeof q); out.push_back(y);
            const uint32_t half = done & 1u;                                                 // layers take turns: twelve a pass, so the next pass starts with the other half again
            add(p, "vj_hy41_far_store", "index store", 1, 256, StoreKA{{b.ik}, {}, {f.scan_sync}, L.ix_k_norm, L.ix_value, L.ix_gate, L.ix_ape, L.ix_norm, b.raw[l], b.keys[l], b.screen[l], pos, 1u, card, attn::kISync}, false);
            if (!fused_query) add(p, "vj_hy41_dense", "index w", (kIdxHeads + 7u) / 8u, 256, DenseKA{L.ix_proj, 0, cur, f.iw, kIdxHeads, kDim, 1, kDim, kIdxHeads, kF32, 0, 8}, false);
            add(p, "vj_hy41_far_pack", "far pack", 2, 256, PackKA{f.stage, f.packed[l], pos, 1u, f.format, row}, true);
            attn::IndexScanKA s{qa, L.q_a_norm, f.iw, L.ix_q_b, q.rope, b.keys[l], b.screen[l], 0, 0, f.scan_list, {}, f.scan_tmp, f.scan_sync, 0, 0, 0, 16.f, 0, 0, 0, card, 0, 0};
            move(s, pos, row, 1u, half, f.inbox);
            if (fused_query) add(p, "vj_hy41_far_query", "index query", kIdxHeads, 1024,
                                 QueryKA{L.ix_proj, L.q_a_norm, L.ix_q_b, {{cur, qa, q.rope, f.scan_tmp}}}, false);
            else add(p, "vj_hy41_stripe_query", "index query", attn::kIGroups, 256, s, false);
            add(p, "vj_hy41_stripe_scan", "index scan", attn::kIGroups, 256, s, true);
            attn::IndexMergeKA m{f.scan_list, {}, f.sel, 0, b.status, pos / kPool, card, 1u, 0};
            for (uint32_t q = 0; q < kCards; ++q) if (q != card) m.rx[q - (q > card)] = f.inbox[card] + box(row, half, q);
            add(p, "vj_hy41_far_merge", "index merge", 1, 256, m, true);
            add(p, "vj_hy41_far_gather", "far gather", kGatherGroups, 256, GatherKA{b.sparse[l], f.packed[l], f.sel, f.region[l], f.format, pools(f.context)}, true);
            open = true, cur = qa = 0; continue;
        }
        if (is_lin_core(p.x.kernel)) {
            BesideKA c; if (!open || p.x.bytes != sizeof c) return "core of layer " + std::to_string(l);
            std::memcpy(&c, p.x.ka, sizeof c);
            if (!c.sparse || c.sel) return "core of layer " + std::to_string(l) + " is not that of a near position";
            StoreKA s;                                                                 // the core knows where the first turn of the pool lies
            for (size_t i = out.size(); i--;) if (!std::strcmp(out[i].x.kernel, "vj_hy41_far_store")) { std::memcpy(&s, out[i].x.ka, sizeof s); s.pool_rope[0] = c.pool_rope; if (!c.pool_rope || c.ik != s.ik[0]) return "index inputs"; std::memcpy(out[i].x.ka, &s, sizeof s); break; }
            c.cache = f.region[l], c.store = 0u;
            Placed y = p; y.barrier = true;
            if (!(y.x.gx = beside_move(c, near_pos(pos)))) return "plan of the core";
            std::memcpy(y.x.ka, &c, sizeof c); out.push_back(y);
            open = false, ++done; continue;
        }
        if (open && p.barrier) return std::string("a launch waits between q/k and core: ") + p.x.kernel;
        out.push_back(p);
    }
    uint32_t want = 0; for (uint32_t l = 0; l < layers; ++l) want += is_sparse(l);
    if (open || done != want) return "not one q/k and one core for every sparse layer";
    list = std::move(out);
    return {};
}
// Opt-in: use the maximum global pool count, not the local count, to
// change list lengths at exactly the same position on all three cards.
inline uint32_t direct_width() {
    static const uint32_t width = [] {
        const char* s = std::getenv("VJ_HY41_DIRECT");
        return s && !std::strcmp(s, "4") ? 4u : s && !std::strcmp(s, "2") ? 2u : 0u;
    }();
    return width;
}
using ScanRows = std::vector<const std::vector<Launch>*>;
inline bool direct_shape(const ScanRows& ls, size_t i) {
    if (!direct_width() || ls.empty() || ls.size() > kRowsMax) return false;
    const Launch& x = (*ls.back())[i];
    if (x.bytes != sizeof(attn::IndexScanKA) || std::strcmp(x.kernel, "vj_hy41_stripe_scan")) return false;
    attn::IndexScanKA s; std::memcpy(&s, x.ka, sizeof s);
    static_assert(attn::kDirectTiles * kCards <= kMirroredPools);
    return s.own >= kFirstPool && s.own <= attn::kDirectTiles * kCards;
}
inline bool direct_launch(const ScanRows& ls, size_t i, uint32_t row, uint32_t count, Launch& out) {
    if (!count || count > kRowsMax || row + count > ls.size() || !direct_shape(ls, i)) return false;
    attn::DirectScanKA d{}; d.rows = count;
    for (uint32_t r = 0; r < count; ++r) {
        const Launch& x = (*ls[row + r])[i];
        if (x.bytes != sizeof(attn::IndexScanKA) || std::strcmp(x.kernel, "vj_hy41_stripe_scan")) return false;
        attn::IndexScanKA s; std::memcpy(&s, x.ka, sizeof s);
        if (!r) d.keys = s.keys, d.sync = s.sync, d.tag = s.tag, d.card = s.card;
        if (s.keys != d.keys || s.tag != d.tag || s.card != d.card || s.epoch || s.n != s.n0 || !s.n || s.n > attn::kDirectTiles) return false;
        if (r && (s.t0 < d.row[r-1].first || s.t0 + s.n < d.row[r-1].first + d.row[r-1].n)) return false;
        d.row[r] = {s.tmp, s.list, {s.tx[0], s.tx[1]}, s.t0, s.n};
    }
    out = (*ls[row])[i]; out.kernel = "vj_hy41_far_direct"; out.bytes = sizeof d;
    std::memcpy(out.ka, &d, sizeof d);
    return true;
}
// Every place the launches read or write. have(va, bytes); there(card, va, bytes): in the inbox of another card. False: not one of them, or a wrong grid or number.
template <class Have, class There> inline bool spans(const Launch& x, Have have, There there) {
    const auto is = [&](const char* k) { return !std::strcmp(x.kernel, k); };
    if (is("vj_hy41_far_query")) {
        QueryKA a;
        if (x.bytes != sizeof a || x.gy != 1 || x.block != 1024 || !x.gx || x.gx % kIdxHeads || x.gx > kRowsMax*kIdxHeads) return false;
        std::memcpy(&a, x.ka, sizeof a);
        have(a.proj, kIdxHeads*kDim*4ull); have(a.norm, kQRank*4ull); have(a.qb, kIdxHeads*kIdxDim*q8_stride(kQRank));
        for (uint32_t i = 0; i < x.gx/kIdxHeads; ++i) {
            const QueryRow& r = a.row[i];
            have(r.x, kDim*4ull); have(r.qa, kQRank*4ull); have(r.rope, kRot*4ull); have(r.tmp, attn::kXHead*4ull);
            for (uint32_t j = 0; j < i; ++j) if (a.row[j].tmp == r.tmp) return false;
        }
        return true;
    }
    if (x.gy != 1u || x.block != 256u) return false;
    if (is("vj_hy41_far_direct")) {
        attn::DirectScanKA a; if (x.bytes != sizeof a) return false; std::memcpy(&a, x.ka, sizeof a);
        if (x.gx != attn::kIGroups || a.card >= kCards || !a.rows || a.rows > kRowsMax || !a.tag || a.tag > 65535u) return false;
        have(a.sync, attn::kISync * 4ull);
        for (uint32_t r = 0; r < a.rows; ++r) {
            const auto& q = a.row[r];
            if (!q.n || q.n > attn::kDirectTiles || q.first > kMirroredPools - q.n) return false;
            if (r && (q.first < a.row[r-1].first || q.first + q.n < a.row[r-1].first + a.row[r-1].n)) return false;
            have(a.keys, uint64_t(q.first + q.n) * kIdxDim * 4u); have(q.tmp, 4u * attn::scan_tmp(q.n)); have(q.list, kListBytes);
            there(a.card == 0u ? 1u : 0u, q.tx[0], kListBytes); there(a.card == 2u ? 1u : 2u, q.tx[1], kListBytes);
        }
        return true;
    }
    if (is("vj_hy41_far_pack")) {
        PackKA a; if (x.bytes != sizeof a) return false; std::memcpy(&a, x.ka, sizeof a);
        if (x.gx != 2u || !is_far(a.pos) || a.pos + a.rows > kMaxContext || !a.rows || a.row + a.rows > kRowsMax || a.format > kFar5 || a.pos < a.row + kTopPositions) return false;
        const uint32_t p0 = a.pos / kPool, p1 = (a.pos + a.rows - 1u) / kPool;
        return have(a.stage, kStageBytes), have(a.packed + uint64_t(p0 - kFirstPool) * record(a.format), uint64_t(p1 - p0 + 1u) * record(a.format)), true;
    }
    if (is("vj_hy41_far_store")) {
        StoreKA a; if (x.bytes != sizeof a) return false; std::memcpy(&a, x.ka, sizeof a);
        if (x.gx != 1u || !is_far(a.pos) || a.pos + a.rows > kMaxContext || !a.rows || a.rows > kRowsMax || a.card >= kCards || a.nsync != attn::kISync) return false;
        for (uint32_t r = 0; r < kRowsMax; ++r) { if ((r < a.rows) != (a.ik[r] != 0) || (r < a.rows) != (a.pool_rope[r] != 0) || (r < a.rows) != (a.reset[r] != 0)) return false; if (r < a.rows) have(a.ik[r], kIdxDim * 4ull), have(a.pool_rope[r], kRot * 4ull), have(a.reset[r], attn::kISync * 4ull); }
        const uint64_t sq = uint64_t(kIdxDim) * kIdxDim * 4u, tiles = key_row((a.pos + a.rows - 1u) / kPool) + 1ull;
        have(a.k_norm, kIdxDim * 4ull), have(a.value, sq), have(a.gate, sq), have(a.ape, kPool * kIdxDim * 4ull), have(a.c_norm, kIdxDim * 4ull);
        return have(a.raw, kRawRing * 512ull), have(a.keys, tiles * kIdxDim * 4u), have(a.screen, tiles * kScreenBytes), true;
    }
    if (is("vj_hy41_far_gather")) {
        GatherKA a; if (x.bytes != sizeof a) return false; std::memcpy(&a, x.ka, sizeof a);
        if (x.gx != kGatherGroups || a.format > kFar5 || !a.pools) return false;
        return have(a.home, uint64_t(kFirstPool) * kTileBytes), have(a.packed, uint64_t(a.pools) * record(a.format)), have(a.sel, kTopPools * 4ull), have(a.region, kRegionBytes), true;
    }
    if (is("vj_hy41_far_merge")) {
        attn::IndexMergeKA a; if (x.bytes != sizeof a) return false; std::memcpy(&a, x.ka, sizeof a);
        if (x.gx != 1u || a.card >= kCards || !a.tag || a.tag > 65535u || a.own < kFirstPool || a.own >= kMaxContext / kPool || a.sel_flag) return false;
        return have(a.list, kListBytes), have(a.rx[0], kListBytes), have(a.rx[1], kListBytes), have(a.sel, (kTopPools + 2u) * 4ull), have(a.status, 4), true;
    }
    if (is("vj_hy41_stripe_query") || is("vj_hy41_stripe_scan")) {
        attn::IndexScanKA a; if (x.bytes != sizeof a) return false; std::memcpy(&a, x.ka, sizeof a);
        const uint32_t tiles = a.n > a.n0 ? a.t1 + (a.n - a.n0) : a.t0 + a.n0;
        if (x.gx != attn::kIGroups || a.card >= kCards || !a.tag || a.tag > 65535u || !a.n || a.n0 > a.n || !a.list || a.sel || a.sel_flag || a.epoch || tiles > kCacheTiles) return false;
        have(a.qa, kQRank * 4ull), have(a.qa_norm, kQRank * 4ull), have(a.w, kIdxHeads * 4ull), have(a.q_b, uint64_t(kIdxHeads) * kIdxDim * q8_stride(kQRank)), have(a.rope, kRot * 4ull);
        have(a.keys, uint64_t(tiles) * kIdxDim * 4u), have(a.screen, uint64_t(tiles) * kScreenBytes), have(a.list, kListBytes), there(a.card == 0u ? 1u : 0u, a.tx[0], kListBytes), there(a.card == 2u ? 1u : 2u, a.tx[1], kListBytes);
        return have(a.tmp, 4u * attn::scan_tmp(a.n)), have(a.sync, attn::kISync * 4ull), true;
    }
    return false;
}
inline bool is_far_kernel(const char* k) { return !std::strncmp(k, "vj_hy41_far_", 12) || !std::strcmp(k, "vj_hy41_stripe_query") || !std::strcmp(k, "vj_hy41_stripe_scan"); }
inline bool is_far_list(const std::vector<Launch>& list) { for (const Launch& x : list) if (!std::strcmp(x.kernel, "vj_hy41_far_gather")) return true; return false; }
// Several rows: k packs or stores of one row -> one launch.
inline bool rows_pack(const std::vector<const std::vector<Launch>*>& l, size_t i, Launch& out) {
    PackKA a, b; out = (*l[0])[i];
    if (!std::strcmp(out.kernel, "vj_hy41_far_query")) {
        QueryKA q{};
        if (l.size() > kRowsMax) return false;
        for (size_t m = 0; m < l.size(); ++m) {
            const Launch& x = (*l[m])[i];
            if (x.bytes != sizeof q || x.gx != kIdxHeads || x.gy != 1 || x.block != 1024) return false;
            QueryKA r; std::memcpy(&r, x.ka, sizeof r);
            if (!m) q = r;
            if (r.proj != q.proj || r.norm != q.norm || r.qb != q.qb) return false;
            q.row[m] = r.row[0];
        }
        out.gx *= l.size(); std::memcpy(out.ka, &q, sizeof q); return true;
    }
    if (!std::strcmp(out.kernel, "vj_hy41_far_store") && out.bytes == sizeof(StoreKA)) {
        StoreKA s, t; std::memcpy(&s, out.ka, sizeof s); if (s.rows != 1u) return false;
        for (uint32_t m = 1; m < l.size(); ++m) {
            std::memcpy(&t, (*l[m])[i].ka, sizeof t); StoreKA want = t; want.ik[0] = s.ik[0], want.pool_rope[0] = s.pool_rope[0], want.reset[0] = s.reset[0], want.pos -= m, want.rows = m;
            StoreKA have = s; for (uint32_t r = 1; r < kRowsMax; ++r) have.ik[r] = have.pool_rope[r] = have.reset[r] = 0;
            if (t.rows != 1u || std::memcmp(&want, &have, sizeof want)) return false;
            s.ik[m] = t.ik[0], s.pool_rope[m] = t.pool_rope[0], s.reset[m] = t.reset[0], s.rows = m + 1u;
        }
        std::memcpy(out.ka, &s, sizeof s); return true;
    }
    if (std::strcmp(out.kernel, "vj_hy41_far_pack") || out.bytes != sizeof a) return false;
    std::memcpy(&a, out.ka, sizeof a);
    for (uint32_t m = 0; m < l.size(); ++m) { std::memcpy(&b, (*l[m])[i].ka, sizeof b); PackKA want = a; want.pos += m, want.row += m; if (a.row || std::memcmp(&b, &want, sizeof b)) return false; }
    a.rows = uint32_t(l.size()); std::memcpy(out.ka, &a, sizeof a);
    return true;
}
}  // namespace vegajet::hy41::far
