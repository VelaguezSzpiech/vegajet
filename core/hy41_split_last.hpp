// SPDX-License-Identifier: AGPL-3.0-only
// @last: vj_hy41_split_first2 and the vj_hy41_split_pick2 behind it become one launch, vj_hy41_split_last (its last group chooses). One-row step only.
// Last change of a list, after @card. Same bits, same cells to the peers with the same tags; this card's router rows also go through its own box.
#pragma once
#include "core/hy41_split_last_abi.hpp"
#include "core/hy41_split_step.hpp"
#include <cstring>
#include <utility>
namespace vegajet::hy41 {
constexpr uint32_t kSplitLastQ0 = 4u, kSplitLastQ1 = 8u, kSplitLastShared = 103u;      // rows a group of router and routed_down, groups of the shared product
// Number of layers changed; 0 and the list as it was if a pair does not look as expected.
template <class List> inline uint32_t split_last_patch(List& list, const StepBuffers& b, uint32_t card) {
    if (card >= kCards || !b.inbox) return 0;
    List out;
    out.reserve(list.size());
    uint32_t n = 0;
    for (size_t i = 0; i < list.size(); ++i) {
        const Launch& x = list[i].x;
        if (!x.kernel || std::strcmp(x.kernel, "vj_hy41_split_first2")) { if (x.kernel && !std::strcmp(x.kernel, "vj_hy41_split_pick2")) return 0; out.push_back(list[i]); continue; }
        if (i + 1u >= list.size() || !list[i].barrier || !list[i + 1u].barrier || (i + 2u < list.size() && !list[i + 2u].barrier)) return 0;
        const Launch& y = list[i + 1u].x;
        SplitFirstKA f; SplitPickKA k;
        if (std::strcmp(y.kernel, "vj_hy41_split_pick2") || y.gx != 1u || x.bytes != sizeof f || y.bytes != sizeof k || x.layer != y.layer) return 0;
        std::memcpy(&f, x.ka, sizeof f), std::memcpy(&k, y.ka, sizeof k);
        const uint32_t p[2] = {card == 0u ? 1u : 0u, card == 2u ? 1u : 2u}, l = x.layer;
        const Range r = split_router(card), u = split_u(card);
        if (f.nseg != 3u || f.tag != k.tag || k.card != card || k.status != b.status || f.s[0].x != f.s[1].x || f.s[0].x != f.s[2].x || f.s[0].rows != r.count || f.s[1].rows != u.count || f.s[2].rows != kInterShare ||
            f.s[0].y != k.logits + r.begin * 4ull || f.s[1].y != k.u + u.begin * 4ull) return 0;
        SplitLastKA a{};
        a.x = f.s[0].x, a.box = b.inbox + split_r_box(l, 0u), a.status = k.status, a.bias = k.bias, a.ids = k.ids, a.wt = k.w, a.slots = k.slots, a.gate = k.gate, a.up = k.up, a.down = k.down;
        for (uint32_t q = 0; q < 3u; ++q) a.w[q] = f.s[q].w, a.y[q] = f.s[q].y;
        for (uint32_t q = 0; q < 2u; ++q) { if (k.rx[q] != b.inbox + split_r_box(l, p[q])) return 0; a.tx[q] = f.tx[q]; }
        a.gate_stride = k.gate_stride, a.up_stride = k.up_stride, a.down_stride = k.down_stride, a.scale = k.scale;
        a.q[0] = kSplitLastQ0, a.q[1] = kSplitLastQ1, a.q[2] = kInterShare / kSplitLastShared, a.rem = kInterShare % kSplitLastShared, a.rows[0] = r.count, a.rows[1] = u.count;
        a.wg_end[0] = r.count / kSplitLastQ0, a.wg_end[1] = a.wg_end[0] + u.count / kSplitLastQ1, a.wg_end[2] = a.wg_end[1] + kSplitLastShared;
        a.card = card, a.tag = k.tag, a.abi = kQ8Abi;
        auto o = list[i];
        o.x.kernel = "vj_hy41_split_last", o.x.what = y.what, o.x.gx = a.wg_end[2] + 1u, o.x.gy = 1u, o.x.block = kSplitLastThreads, o.x.bytes = sizeof a, o.covers += list[i + 1u].covers;
        std::memset(o.x.ka, 0, sizeof o.x.ka), std::memcpy(o.x.ka, &a, sizeof a);
        out.push_back(o), ++n, ++i;
    }
    if (n) list = std::move(out);
    return n;
}
}  // namespace vegajet::hy41
