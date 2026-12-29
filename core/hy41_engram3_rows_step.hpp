// SPDX-License-Identifier: AGPL-3.0-only
// Arm switch engram3 on the merged list of a pass over k = 2..4 rows (core/hy41_engram3_rows_abi.hpp): close, rows, product, mixing and site of the layers 1, 11, 21, 31
// become rows, product with this card's partials, and one launch for the rest. Tags and exchanges are counted as before: one exchange and one site a layer. Host code only.
#pragma once
#include "core/hy41_engram2_step.hpp"
#include "core/hy41_engram3_rows_abi.hpp"
#include "core/hy41_rk.hpp"
#include <cstring>
#include <utility>
namespace vegajet::hy41 {
inline bool is_rows_engram3(const char* k) { return !std::strncmp(k, "vj_hy41_rows_q8s8s_k", 20) || !std::strcmp(k, "vj_hy41_site_engram_rows_x"); }
// Out: RowLaunch. e.sync: kEn2SyncBytes for each row. False: the list has not the expected launches, nothing is changed then.
template <class Out> inline bool rows_engram3(Out& list, uint32_t k, const En2Buffers& e) {
    static const char* const product[] = {"", "", "vj_hy41_rows_q8s8_k2", "vj_hy41_rows_q8s8_k3", "vj_hy41_rows_q8s8_k4"}, *const sending[] = {"", "", "vj_hy41_rows_q8s8s_k2", "vj_hy41_rows_q8s8s_k3", "vj_hy41_rows_q8s8s_k4"};
    if (k < 2u || k > kSiteRowsMax || !e.sync || e.sync & 15u) return false;
    const auto get = [](const Launch& x, const char* a, const char* b, auto& to) { if ((std::strcmp(x.kernel, a) && std::strcmp(x.kernel, b)) || x.bytes != sizeof to) return false; std::memcpy(&to, x.ka, sizeof to); return true; };
    Out out;
    out.reserve(list.size());
    uint32_t done = 0, want = 0;
    for (const auto& q : list) want += !std::strcmp(q.x.what, "engram rows");
    for (size_t i = 0; i < list.size(); ++i) {
        if (std::strcmp(list[i].x.what, "close")) { out.push_back(list[i]); continue; }
        RkKA<HcSiteKA> c; RkKA<EngramKA> r, g; RowsQ8sKA q; RkKA<SiteKA> s;
        if (i + 5u >= list.size() || !get(list[i].x, "vj_hy41_rk_hc_site", "vj_hy41_rkt_close", c) || !get(list[i + 1u].x, "vj_hy41_rk_engram_rows", "vj_hy41_rkt_engram_rows", r) || !get(list[i + 2u].x, product[k], product[k], q) ||
            !get(list[i + 3u].x, "vj_hy41_rk_engram", "vj_hy41_rkt_engram", g) || !get(list[i + 4u].x, "vj_hy41_rk_site", "vj_hy41_rk_site", s)) return false;
        for (uint32_t j = 0; j <= 5u; ++j) if (!list[i + j].barrier || (j < 5u && (list[i + j].rows != k || list[i + j].row))) return false;
        const uint32_t l = list[i + 1u].x.layer, card = c.a.ex.card;
        if (l >= kLayers || !has_engram(l) || !e.fn[l / 10u] || e.fn[l / 10u] & 15u || card >= kCards || c.rows != k || r.rows != k || g.rows != k || s.rows != k || std::strcmp(list[i + 1u].x.what, "engram rows")) return false;
        const HcSiteKA &h = c.a, &t = s.a.s;
        if (h.mixes || h.M != 1u || !h.partial || !h.ex.tag || h.ex.tag > 65535u || h.sent || t.partial || t.mixes != 8u || t.M != 1u || !s.a.tag || t.streams != h.streams || t.post != h.post || g.a.streams != h.streams || t.fn != h.fn || t.out != h.out ||
            r.a.rn != q.x || q.y[0] != g.a.kv || q.nseg != 1u || q.wg_end[0] != kEngramRows / 64u || q.recs != 24u || q.x_step != kMaxValueCols) return false;
        for (uint32_t m = 0; m < k; ++m) {                                      // the distances that the new kernels have built in, for every row
            const HcSiteKA a = rk_row(c, m); const SiteKA b = rk_row(s, m); const EngramKA v = rk_row(g, m);
            SiteKA w{}; w.s = h; w = site_row_args(w, m);
            if (std::memcmp(&w.s, &a, sizeof a) || b.s.streams != a.streams || b.s.post != a.post || b.s.out != a.out || v.streams != a.streams || v.kv != q.y[0] + uint64_t(m) * q.y_step[0] * 4u) return false;
        }
        RowsQ8sSendKA p{};
        p.q = q, p.partial = h.partial, p.tag = h.ex.tag, p.rows = k;
        for (uint32_t o = 0, n = 0; o < kCards; ++o) if (o != card) { if (!h.ex.tx[o] || !h.ex.rx[o]) return false; p.tx[n++] = h.ex.tx[o]; } else if (h.ex.tx[o] || h.ex.rx[o]) return false;
        En3RowsKA a{};
        a.s = s.a, a.s.s = h, a.s.s.fn = e.fn[l / 10u], a.s.s.scale = t.scale, a.s.s.base = t.base, a.s.s.next_norm = t.next_norm, a.s.s.mixes = 8u, a.s.sync = e.sync;
        a.kv = q.y[0], a.kv_step = q.y_step[0] * 4ull, a.rows = k, a.kv_b = g.a.kv_b, a.gate = g.a.gate, a.scale = g.a.scale, a.gamma = g.a.gamma;
        const auto put = [&](size_t from, const char* kernel, uint32_t gx, uint32_t gy, uint32_t block, const auto& ka) {
            auto n = list[from];
            n.x.kernel = kernel, n.x.gx = gx, n.x.gy = gy, n.x.block = block, n.x.bytes = sizeof ka, n.barrier = true;
            static_assert(sizeof ka <= sizeof n.x.ka);
            std::memset(n.x.ka, 0, sizeof n.x.ka), std::memcpy(n.x.ka, &ka, sizeof ka);
            out.push_back(n);
        };
        out.push_back(list[i + 1u]);
        put(i + 2u, sending[k], kEn3SendGroups + q.wg_end[0], 1u, 512u, p);
        put(i + 4u, "vj_hy41_site_engram_rows_x", kSiteGroups, k, kSiteThreads, a);
        i += 4u, ++done;
    }
    if (!done || done != want) return false;
    list = std::move(out);
    return true;
}
// Address rules: need(address, bytes) of own memory, peer(card, address, bytes) of a peer's inbox, box(card, address) = start of the inbox that holds it.
template <class Need, class Peer, class Box> inline bool rows_engram3_spans(const Launch& x, uint32_t card, Need need, Peer peer, Box box) {
    constexpr uint64_t cells = uint64_t(kCells) * sizeof(Cell), half = kRows * cells, lines = uint64_t(kSiteLines) * kLineBytes;
    const auto apart = [](uint64_t p, uint64_t n, uint64_t q, uint64_t m) { return p + n <= q || q + m <= p; };
    if (!std::strncmp(x.kernel, "vj_hy41_rows_q8s8s_k", 20)) {
        RowsQ8sSendKA a; if (x.bytes != sizeof a) return false;
        std::memcpy(&a, x.ka, sizeof a);
        const uint32_t k = a.rows;
        if (k < 2u || k > kSiteRowsMax || std::strlen(x.kernel) != 21u || x.kernel[20] != char('0' + k) || x.gy != 1u || x.block != 512u || a.q.nseg != 1u || a.q.recs != 24u || a.q.q != 3u || a.q.rem || a.q.x_step != kMaxValueCols ||
            a.q.wg_end[0] != kEngramRows / 64u || x.gx != kEn3SendGroups + a.q.wg_end[0] || a.q.y_step[0] < kEngramRows || !a.tag || a.tag > 65535u) return false;
        const uint64_t y = (uint64_t(k - 1u) * a.q.y_step[0] + kEngramRows) * 4u;
        need(a.q.w[0], uint64_t(kEngramRows / 64u) * a.q.recs * kQ8sRec); need(a.q.x, (uint64_t(k - 1u) * a.q.x_step + a.q.recs * 64u) * 4u); need(a.q.y[0], y); need(a.partial, uint64_t(k) * kDim * 4u);
        for (uint32_t p = 0, n = 0; p < kCards; ++p) if (p != card) {
            const uint64_t tx = a.tx[n++];
            if (tx != box(p, tx) + (2u * card + (a.tag & 1u)) * half) return false;
            for (uint32_t r = 0; r < k; ++r) peer(p, tx + kSiteRowsLineAt + r * cells, lines);
        }
        return apart(a.q.y[0], y, a.partial, uint64_t(k) * kDim * 4u) && apart(a.q.y[0], y, a.q.x, uint64_t(k) * a.q.x_step * 4u);
    }
    if (std::strcmp(x.kernel, "vj_hy41_site_engram_rows_x")) return false;
    En3RowsKA a; if (x.bytes != sizeof a) return false;
    std::memcpy(&a, x.ka, sizeof a);
    const HcSiteKA& h = a.s.s;
    const uint64_t own = box(card, h.ex.status), k = a.rows, y = (k - 1u) * a.kv_step + kEngramRows * 4ull;
    if (k < 2u || k > kSiteRowsMax || x.gx != kSiteGroups || x.gy != k || x.block != kSiteThreads || h.ex.status != own + kInboxBytes || h.ex.card != card || !h.ex.tag || h.ex.tag > 65535u || h.ex.rx[card] || h.M != 1u || h.mixes != 8u || h.sent ||
        !a.s.tag || a.s.tag > 65535u || (h.fn | a.s.sync) & 15u || a.kv_step < kEngramRows * 4ull || a.kv_step % 4u) return false;
    for (uint32_t p = 0; p < kCards; ++p) if (p != card) {
        if (h.ex.rx[p] != own + (2u * p + (h.ex.tag & 1u)) * half) return false;
        for (uint32_t r = 0; r < k; ++r) need(h.ex.rx[p] + kSiteRowsLineAt + r * cells, lines);
    }
    need(h.ex.status, 4); need(h.partial, k * kDim * 4u); need(h.streams, k * kWide * 4u); need(h.post, k * 16u); need(h.out, k * kDim * 4u); need(a.s.sync, k * kEn2SyncBytes); need(a.kv, y);
    need(h.post_norm, kDim * 4ull); need(h.next_norm, kDim * 4ull); need(h.scale, 8); need(h.base, 32); need(h.fn, kSite4Bytes); need(a.kv_b, 5u * kDim * 4ull); need(a.gate, kWide * 4ull); need(a.scale, kWide * 4ull); need(a.gamma, kDim * 4ull);
    // A row may be done while another one still reads: what is written lies apart from what is read, and from each other.
    const std::pair<uint64_t, uint64_t> w[] = {{h.streams, k * kWide * 4u}, {h.post, k * 16u}, {h.out, k * kDim * 4u}, {a.s.sync, k * kEn2SyncBytes}}, r[] = {{h.partial, k * kDim * 4u}, {a.kv, y}};
    for (size_t i = 0; i < 4u; ++i) {
        for (size_t j = i + 1u; j < 4u; ++j) if (!apart(w[i].first, w[i].second, w[j].first, w[j].second)) return false;
        for (const auto& q : r) if (!apart(w[i].first, w[i].second, q.first, q.second)) return false;
    }
    return true;
}
}  // namespace vegajet::hy41
