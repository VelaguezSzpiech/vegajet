// SPDX-License-Identifier: AGPL-3.0-only
// k launches of vj_hy41_split_first2 or vj_hy41_split_pick2, one per token row -> one launch (core/hy41_split_rows_abi.hpp). Same form as rows_dense of
// core/hy41_rows_step.hpp: lists[m] is the patched list of row m before rows_shift, so all rows still name the boxes of row 0; area: distance of the rows' boxes.
#pragma once
#include "core/hy41_split_rows_abi.hpp"
#include "core/hy41_split_step.hpp"
#include <cstring>
#include <vector>
namespace vegajet::hy41 {
constexpr uint64_t kSplitRowsArea = kSplitAllBytes - kSplitAt;              // = kSplitRowArea of the k-row step
inline bool rows_split(const std::vector<const std::vector<Launch>*>& l, size_t i, Launch& out, uint64_t area = kSplitRowsArea) {
    const uint32_t k = uint32_t(l.size());
    if (!k || k > kSplitRowsMax || area >> 32) return false;
    const Launch& a = (*l[0])[i];
    bool even = true;
    const auto step = [&](auto get) -> uint32_t {                           // bytes between neighbouring rows; all rows must be evenly apart
        const uint64_t d = k > 1u ? get(1u) - get(0u) : 0u;
        for (uint32_t m = 1; m < k; ++m) even &= get(m) - get(m - 1u) == d;
        even &= d < (1ull << 32) && !(d % 4u);
        return uint32_t(d);
    };
    const auto put = [&](const char* kernel, uint32_t gx, const auto& r) {
        static_assert(sizeof r <= sizeof out.ka);
        out = a, out.kernel = kernel, out.gx = gx, out.bytes = sizeof r;
        std::memset(out.ka, 0, sizeof out.ka), std::memcpy(out.ka, &r, sizeof r);
    };
    if (!std::strcmp(a.kernel, "vj_hy41_split_first2")) {
        SplitFirstKA q[kSplitRowsMax]; SplitFirstRowsKA r{};
        for (uint32_t m = 0; m < k; ++m) { if ((*l[m])[i].bytes != sizeof q[m] || (*l[m])[i].gx != a.gx) return false; std::memcpy(&q[m], (*l[m])[i].ka, sizeof q[m]); }
        if (q[0].nseg != 3u || q[0].s[0].x != q[0].s[1].x || q[0].s[0].x != q[0].s[2].x) return false;
        for (uint32_t j = 0; j < 4u; ++j) r.s[j] = q[0].s[j];
        r.nseg = 3u, r.abi = q[0].abi, r.tx[0] = q[0].tx[0], r.tx[1] = q[0].tx[1], r.rows = k, r.tx_step = uint32_t(area);
        r.x_step = step([&](uint32_t m) { return q[m].s[0].x; });
        for (uint32_t j = 0; j < 3u; ++j) r.y_step[j] = step([&](uint32_t m) { return q[m].s[j].y; });
        for (uint32_t m = 0; m < k; ++m) r.tag[m] = uint16_t(q[m].tag), even &= q[m].tag && q[m].tag <= 65535u;
        if (!even) return false;
        for (uint32_t m = 0; m < k; ++m) {                                  // what the kernel makes of row m is the launch it replaces
            SplitFirstKA w = split_first_row(r, m); w.tx[0] -= m * area, w.tx[1] -= m * area;
            if (std::memcmp(&w, &q[m], sizeof w)) return false;
        }
        put("vj_hy41_split_first2_rows", a.gx * k, r);
        return true;
    }
    if (!std::strcmp(a.kernel, "vj_hy41_split_pick2")) {
        SplitPickKA q[kSplitRowsMax]; SplitPickRowsKA r{};
        for (uint32_t m = 0; m < k; ++m) { if ((*l[m])[i].bytes != sizeof q[m] || (*l[m])[i].gx != 1u) return false; std::memcpy(&q[m], (*l[m])[i].ka, sizeof q[m]); }
        r.a = q[0], r.rows = k, r.rx_step = uint32_t(area);
        r.logits_step = step([&](uint32_t m) { return q[m].logits; }), r.u_step = step([&](uint32_t m) { return q[m].u; }), r.status_step = step([&](uint32_t m) { return q[m].status; });
        r.ids_step = step([&](uint32_t m) { return q[m].ids; }), r.w_step = step([&](uint32_t m) { return q[m].w; }), r.slots_step = step([&](uint32_t m) { return q[m].slots; });
        for (uint32_t m = 0; m < k; ++m) r.tag[m] = uint16_t(q[m].tag), even &= q[m].tag && q[m].tag <= 65535u;
        if (!even) return false;
        for (uint32_t m = 0; m < k; ++m) {
            SplitPickKA w = split_pick_row(r, m); w.rx[0] -= m * area, w.rx[1] -= m * area;
            if (std::memcmp(&w, &q[m], sizeof w)) return false;
        }
        put("vj_hy41_split_pick2_rows", k, r);
        return true;
    }
    return false;
}
// The one-pass form (vj_hy41_split_first2_walk2 for 2 rows, _walk4 for 3 and 4; same arguments, same bytes written): 240 groups for all rows together, 4 on
// each compute unit; 16 matrix rows a group where cells are sent (8 with @walk8: those groups end earlier and their cells leave while the shared product still
// runs), the rest of the groups for the shared product. The number stands in s[0].q and s[1].q, so the check reads what the kernel reads. The old end is kept in s[2].pad, which no
// kernel reads, so that split_first_unwalk gives back the merged launch bit for bit.
constexpr uint32_t kSplitWalkGroups = 240u;
constexpr bool split_walk_rows_ok(uint32_t rows) { return rows == kSplitBlockRows || rows == 2u * kSplitBlockRows; }
inline bool split_first_walk(Launch& x, uint32_t rows) {
    SplitFirstRowsKA r;
    if (!split_walk_rows_ok(rows) || std::strcmp(x.kernel, "vj_hy41_split_first2_rows") || x.bytes != sizeof r) return false;
    std::memcpy(&r, x.ka, sizeof r);
    if (r.rows < 2u || r.rows > 4u || r.s[2].pad || x.gx != r.rows * r.s[2].wg_end) return false;
    r.s[2].pad = r.s[2].wg_end;
    uint32_t end = 0u;
    for (uint32_t j = 0; j < 2u; ++j) r.s[j].q = rows, r.s[j].rem = 0u, r.s[j].wg_end = end += (r.s[j].rows + rows - 1u) / rows;
    const uint32_t groups = kSplitWalkGroups - end;
    r.s[2].wg_end = kSplitWalkGroups, r.s[2].q = r.s[2].rows / groups, r.s[2].rem = r.s[2].rows % groups;
    if (end >= kSplitWalkGroups || r.s[2].q + 1u > 10u) return false;
    x.kernel = r.rows == 2u ? "vj_hy41_split_first2_walk2" : "vj_hy41_split_first2_walk4", x.gx = kSplitWalkGroups;
    std::memcpy(x.ka, &r, sizeof r);
    return true;
}
inline bool split_first_is_walk(const Launch& x) { return !std::strncmp(x.kernel, "vj_hy41_split_first2_walk", 25); }
// Matrix rows of a sending group as the launch has them, 0: not a legal one-pass launch.
inline uint32_t split_first_walk_rows(const Launch& x) {
    SplitFirstRowsKA r;
    if (!split_first_is_walk(x) || x.bytes != sizeof r) return 0u;
    std::memcpy(&r, x.ka, sizeof r);
    return split_walk_rows_ok(r.s[0].q) && r.s[1].q == r.s[0].q ? r.s[0].q : 0u;
}
inline bool split_first_unwalk(Launch& x) {
    SplitFirstRowsKA r;
    const uint32_t rows = split_first_walk_rows(x);
    if (!rows) return false;
    std::memcpy(&r, x.ka, sizeof r);
    const uint32_t a = r.s[0].rows / kSplitBlockRows, b = a + r.s[1].rows / kSplitBlockRows, groups = r.s[2].pad - b;
    if (r.s[2].pad <= b || r.s[2].pad > 4096u || !r.rows || r.rows > kSplitRowsMax) return false;
    for (uint32_t j = 0; j < 2u; ++j) r.s[j].q = kSplitBlockRows, r.s[j].rem = 0u, r.s[j].wg_end = j ? b : a;
    r.s[2].wg_end = r.s[2].pad, r.s[2].pad = 0u, r.s[2].q = r.s[2].rows / groups, r.s[2].rem = r.s[2].rows % groups;
    Launch y = x; y.kernel = "vj_hy41_split_first2_rows", y.gx = r.rows * r.s[2].wg_end, std::memcpy(y.ka, &r, sizeof r);
    Launch z = y;                                                           // only what split_first_walk makes is accepted
    if (!split_first_walk(z, rows) || std::strcmp(z.kernel, x.kernel) || z.gx != x.gx || std::memcmp(z.ka, x.ka, x.bytes)) return false;
    x = y;
    return true;
}
// Every span a merged launch touches. need(address, bytes): one buffer of this card (weights, row buffers, own inbox); peer(j, address, bytes): inside the
// inbox of the lower (0) or higher (1) other card. False: not a merged launch, wrong shape, or a span refused.
template <class Need, class Peer> inline bool rows_split_spans(const Launch& x, uint32_t card, Need need, Peer peer) {
    if (card >= kCards) return false;
    constexpr uint32_t nb = kDim / 256u;
    if (split_first_is_walk(x)) { Launch y = x; return split_first_unwalk(y) && rows_split_spans(y, card, need, peer); }   // the same spans, cut into other groups
    if (!std::strcmp(x.kernel, "vj_hy41_split_first2_rows")) {
        SplitFirstRowsKA r; if (x.bytes != sizeof r) return false;
        std::memcpy(&r, x.ka, sizeof r);
        const uint32_t a = split_router(card).count, b = split_u(card).count, shape = nb | 1u << 8, k = r.rows;
        if (!k || k > kSplitRowsMax || r.nseg != 3u || r.abi != kQ8Abi || x.gy != 1u || x.block != 192u || x.gx != k * r.s[2].wg_end || r.s[2].wg_end <= r.s[1].wg_end) return false;
        if (r.s[0].rows != a || r.s[1].rows != b || r.s[2].rows != kInterShare || r.s[0].wg_end != a / kSplitBlockRows || r.s[1].wg_end != (a + b) / kSplitBlockRows) return false;
        for (uint32_t j = 0; j < 2u; ++j) if (r.s[j].q != kSplitBlockRows || r.s[j].rem) return false;
        const uint32_t units = r.s[2].wg_end - r.s[1].wg_end;               // gate/up pairs over the groups
        if (r.s[2].q * units + r.s[2].rem != kInterShare || r.s[2].rem >= units) return false;
        if (r.s[0].shape != (shape | uint32_t(kQ8Store) << 16 | uint32_t(kFmtBf16) << 24) || r.s[1].shape != (shape | uint32_t(kQ8Store) << 16 | uint32_t(kFmtQ8) << 24) || r.s[2].shape != (shape | uint32_t(kQ8SwiGlu) << 16 | uint32_t(kFmtQ8) << 24)) return false;
        const uint32_t out[3] = {a * 4u, b * 4u, kInterShare * 4u};
        if (k > 1u && (r.x_step < kDim * 4u || r.y_step[0] < out[0] || r.y_step[1] < out[1] || r.y_step[2] < out[2] || r.tx_step != kSplitRowsArea)) return false;
        if (!need(r.s[0].w, uint64_t(a) * dense_unit_bytes(nb, kFmtBf16)) || !need(r.s[1].w, uint64_t(b) * dense_unit_bytes(nb, kFmtQ8)) || !need(r.s[2].w, 2ull * kInterShare * dense_unit_bytes(nb, kFmtQ8))) return false;
        for (uint32_t m = 0; m < k; ++m) {
            const SplitFirstKA q = split_first_row(r, m);
            if (!q.tag || q.s[1].x != q.s[0].x || q.s[2].x != q.s[0].x || !need(q.s[0].x, kDim * 4u)) return false;
            for (uint32_t j = 0; j < 3u; ++j) if (!need(q.s[j].y, out[j])) return false;
            for (uint32_t j = 0; j < 2u; ++j) if (!peer(j, q.tx[j], split_r_cells(card) * sizeof(Cell))) return false;
        }
        return true;
    }
    if (!std::strcmp(x.kernel, "vj_hy41_split_pick2_rows")) {
        SplitPickRowsKA r; if (x.bytes != sizeof r) return false;
        std::memcpy(&r, x.ka, sizeof r);
        const uint32_t k = r.rows, p[2] = {card == 0u ? 1u : 0u, card == 2u ? 1u : 2u};
        if (!k || k > kSplitRowsMax || x.gx != k || x.gy != 1u || x.block != kSplitPickThreads || r.a.card != card) return false;
        if (k > 1u && (r.logits_step < kExperts * 4u || r.u_step < kLatent * 4u || r.ids_step < kTopK * 4u || r.w_step < kTopK * 4u || r.slots_step < kTopK * sizeof(ExpertSlot) || r.rx_step != kSplitRowsArea)) return false;
        if (!need(r.a.bias, kExperts * 4u)) return false;
        for (uint32_t m = 0; m < k; ++m) {
            const SplitPickKA q = split_pick_row(r, m);
            if (!q.tag || !need(q.logits, kExperts * 4u) || !need(q.u, kLatent * 4u) || !need(q.status, 4u) || !need(q.ids, kTopK * 4u) || !need(q.w, kTopK * 4u) || !need(q.slots, kTopK * sizeof(ExpertSlot))) return false;
            for (uint32_t j = 0; j < 2u; ++j) if (!need(q.rx[j], split_r_cells(p[j]) * sizeof(Cell))) return false;
        }
        return true;
    }
    return false;
}
}  // namespace vegajet::hy41
