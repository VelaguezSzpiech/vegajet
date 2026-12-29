// SPDX-License-Identifier: AGPL-3.0-only
// Lane split: rewrites a finished +q8s or +q8s+beside list (beside may leave 0 or more gate tiles in the first launch). Part A replaces vj_hy41_q8s_in4 and vj_hy41_query_norm of all layers. Host code only.
#pragma once
#include "core/hy41_balance.hpp"
#include "core/hy41_q8s_step.hpp"
#include "core/hy41_split_abi.hpp"
#include "core/hy41_ffn.hpp"
#include "core/hy41_q8_plan.hpp"

namespace vegajet::hy41 {
// inbox, peers: start of the inboxes as in StepBuilder, each kSplitInboxBytes long. step_tag: tag of the first exchange of this step.
// False without touching the list if a launch is missing or has another shape.
template <class PlacedVec>
inline bool split_step_patch(PlacedVec& list, const StepBuffers& b, const uint64_t peers[kCards], uint32_t card, uint32_t layers, uint32_t step_tag, uint64_t log = 0) {
    if (card >= kCards || !layers || layers > kLayers || !b.inbox || b.status != b.inbox + kInboxBytes || !step_tag || step_tag > 65535u) return false;
    const uint32_t p[2] = {card == 0u ? 1u : 0u, card == 2u ? 1u : 2u};
    if (!peers[p[0]] || !peers[p[1]]) return false;
    PlacedVec out = list;
    std::vector<uint8_t> in(layers, 0), norm(layers, 0);
    for (size_t i = 0; i < out.size(); ++i) {
        Launch& x = out[i].x;
        const uint32_t l = x.layer;
        if (l >= layers || !x.kernel) continue;
        const Range own = split_range(l, card);
        const uint32_t tag = tag_after(step_tag, kExchangesPerLayer * l);      // of the exchange that ends this half
        if (!std::strcmp(x.kernel, "vj_hy41_q8s_in4")) {
            const bool sp = is_sparse(l);
            Q8sInKA a{};
            if (in[l] || norm[l] || x.bytes != sizeof a || x.gy != 1u || x.block != 256u) return false;
            std::memcpy(&a, x.ka, sizeof a);
            if (a.x != b.cur || !a.nseg || a.nseg > kQ8sMaxSeg || x.gx != a.wg_end[a.nseg - 1u]) return false;
            const uint64_t want[4] = {b.qa, b.kv, sp ? b.ik : 0u, b.gate};
            uint64_t w[4]{}, y[4]{};
            uint32_t n[4]{};
            for (uint32_t i = 0; i < a.nseg; ++i) {                                 // segments are known by the vector they write
                uint32_t k = 0;
                while (k < 4u && (!want[k] || want[k] != a.y[i])) ++k;
                if (k == 4u || n[k] || !a.w[i] || a.wg_end[i] <= (i ? a.wg_end[i - 1u] : 0u)) return false;
                w[k] = a.w[i], y[k] = a.y[i], n[k] = a.wg_end[i] - (i ? a.wg_end[i - 1u] : 0u);
            }
            const uint32_t gate = n[3];
            if (n[0] != kSplitQa || n[1] != kSplitKv || n[2] != (sp ? kSplitIk : 0u) || gate > value_cols(l, card).count / 64u) return false;
            SplitInKA s{a.x, {w[0], w[1], w[2], w[3]}, {y[0], y[1], y[2], y[3]},
                        {peers[p[0]] + split_box(l, card), peers[p[1]] + split_box(l, card)}, own.begin, own.count, gate, tag};
            x.kernel = "vj_hy41_split_in", x.gx = own.count + gate, x.bytes = sizeof s;
            std::memcpy(x.ka, &s, sizeof s);
            if (log) {
                const SplitInLogKA g{s, log + uint64_t(l) * kSplitLogWords * 8u};
                x.kernel = "vj_hy41_split_in_log", x.bytes = sizeof g, std::memcpy(x.ka, &g, sizeof g);
            }
            in[l] = 1;
        } else if (!std::strcmp(x.kernel, "vj_hy41_query_norm")) {
            SplitNormKA s{};
            if (!in[l] || norm[l] || i == 0 || std::strncmp(out[i - 1].x.kernel, "vj_hy41_split_in", 16) || !out[i].barrier || x.bytes != sizeof s.q || x.gx != 1u || x.gy != 1u || x.block != kSplitNormThreads) return false;
            std::memcpy(&s.q, x.ka, sizeof s.q);
            if (s.q.qa != b.qa || s.q.kv != b.kv || s.q.sparse != uint32_t(is_sparse(l))) return false;
            s.ik = is_sparse(l) ? b.ik : 0u;
            s.rx[0] = b.inbox + split_box(l, p[0]), s.rx[1] = b.inbox + split_box(l, p[1]);
            s.status = b.status, s.card = card, s.tag = tag;
            for (uint32_t c = 0; c < kCards; ++c) s.begin[c] = split_range(l, c).begin, s.count[c] = split_range(l, c).count;
            x.kernel = "vj_hy41_split_norm", x.bytes = sizeof s;
            std::memcpy(x.ka, &s, sizeof s);
            if (log) {
                const SplitNormLogKA g{s, log + uint64_t(l) * kSplitLogWords * 8u};
                x.kernel = "vj_hy41_split_norm_log", x.bytes = sizeof g, std::memcpy(x.ka, &g, sizeof g);
            }
            norm[l] = 1;
        }
    }
    for (uint32_t l = 0; l < layers; ++l) if (!in[l] || !norm[l]) return false;
    list = std::move(out);
    return true;
}

// Part B: vj_hy41_ffn_early of the layers 1..41 becomes first | pick + shared gate/up. Same conditions on b, peers and step_tag as above.
// status and the exchange tag: of the site that ends the MoE half. loops (split_r3): the choice as loops (vj_hy41_split_pick3).
// warm (measuring only, needs log and two): before the timed choice one group of the choice without clocks collects, then 240 groups of it (1: same data,
// other code) or of the timed kernel itself (2: the same code in every instruction cache) run once. They write the values that are there already.
template <class PlacedVec>
inline bool split_r_step_patch(PlacedVec& list, const StepBuffers& b, const uint64_t peers[kCards], uint32_t card, uint32_t layers, uint32_t step_tag, uint64_t log = 0, bool two = false, bool loops = false, uint32_t warm = 0) {
    if (card >= kCards || layers < 2u || layers > kLayers || !b.inbox || b.status != b.inbox + kInboxBytes || !step_tag || step_tag > 65535u) return false;
    const uint32_t p[2] = {card == 0u ? 1u : 0u, card == 2u ? 1u : 2u}, nb = kDim / 256u;
    if (!peers[p[0]] || !peers[p[1]]) return false;
    PlacedVec out;
    out.reserve(list.size() + 2u * layers);
    std::vector<uint8_t> done(layers, 0);
    for (size_t i = 0; i < list.size(); ++i) {
        const Launch& x = list[i].x;
        if (!x.kernel || std::strcmp(x.kernel, "vj_hy41_ffn_early")) { out.push_back(list[i]); continue; }
        const uint32_t l = x.layer;
        FfnInKA a{};
        if (!l || l >= layers || done[l] || x.bytes != sizeof a || x.block != 192u || x.gy != 1u || !list[i].barrier || i + 1u >= list.size() || !list[i + 1u].barrier) return false;
        std::memcpy(&a, x.ka, sizeof a);
        const auto shape = [&](uint32_t mode, uint32_t fmt) { return nb | 1u << 8 | mode << 16 | fmt << 24; };
        if (a.nseg != 3u || a.abi != kQ8Abi || !a.router_groups || !a.slots || a.s[0].shape != shape(kQ8SwiGlu, kFmtQ8) || a.s[1].shape != shape(kQ8Store, kFmtQ8) || a.s[2].shape != shape(kQ8Store, kFmtBf16) ||
            a.s[1].rows != kLatent || a.s[2].rows != kExperts || a.s[1].y != b.u || a.s[1].x != b.cur || a.s[2].x != b.cur) return false;
        const uint32_t tag = tag_after(step_tag, kExchangesPerLayer * l + 1u);
        const Range r = split_router(card), u = split_u(card);
        const auto share = [&](const Q8Seg& s, Range n, uint32_t fmt, uint32_t wg0) {
            Q8Seg o = s;
            o.w += uint64_t(n.begin) * dense_unit_bytes(nb, fmt), o.y += n.begin * 4ull, o.rows = n.count, o.q = kSplitBlockRows, o.rem = 0u, o.wg_end = wg0 + n.count / kSplitBlockRows;
            return o;
        };
        SplitFirstKA f{};
        f.s[0] = share(a.s[2], r, kFmtBf16, 0u), f.s[1] = share(a.s[1], u, kFmtQ8, f.s[0].wg_end), f.nseg = 2u, f.abi = kQ8Abi, f.tag = tag;
        SplitPickKA k{};
        k.logits = a.s[2].y, k.u = a.s[1].y, k.status = b.status, k.bias = a.bias, k.ids = a.ids, k.w = a.w, k.slots = a.slots, k.gate = a.gate, k.up = a.up, k.down = a.down;
        k.gate_stride = a.gate_stride, k.up_stride = a.up_stride, k.down_stride = a.down_stride, k.scale = a.scale, k.card = card, k.tag = tag;
        for (uint32_t q = 0; q < 2u; ++q) f.tx[q] = peers[p[q]] + split_r_box(l, card), k.rx[q] = b.inbox + split_r_box(l, p[q]);
        FfnInKA g = a;                                           // the shared product alone: same kernel, no choice in it
        Q8Args one{};
        uint32_t groups = 0;
        if (!q8_plan({{a.s[0].rows * 2u, 1, kQ8SwiGlu, kFmtQ8, a.s[0].w, a.s[0].x, a.s[0].y}}, nb, 120u, one, groups)) return false;
        for (uint32_t q = 0; q < 3u; ++q) g.s[q] = one.s[q];
        g.nseg = 1u, g.router_groups = 0u;
        const auto add = [&](const char* kernel, const char* what, uint32_t gx, uint32_t block, const void* ka, uint32_t bytes, bool barrier, uint32_t covers) {
            auto n = list[i];
            n.x = {}, n.x.kernel = kernel, n.x.what = what, n.x.gx = gx, n.x.gy = 1u, n.x.block = block, n.x.bytes = bytes, n.x.layer = uint16_t(l), n.barrier = barrier, n.covers = covers;
            std::memcpy(n.x.ka, ka, bytes);
            out.push_back(n);
        };
        const uint64_t at = log + uint64_t(l) * kSplitRLogWords * 8u;
        if (two) {                                               // the shared product behind the groups that send, in the same launch
            const uint32_t send = f.s[1].wg_end;
            f.s[2] = g.s[0], f.s[2].wg_end = send + groups, f.nseg = 3u;
            const SplitFirstLogKA fl{f, at};
            const SplitPickLogKA kl{k, at};
            add(log ? "vj_hy41_split_first2_log" : "vj_hy41_split_first2", "ffn first", send + groups, 192u, log ? static_cast<const void*>(&fl) : &f, log ? sizeof fl : sizeof f, true, list[i].covers);
            const char* const plain = loops ? "vj_hy41_split_pick3" : "vj_hy41_split_pick2", * const timed = loops ? "vj_hy41_split_pick3_log" : "vj_hy41_split_pick2_log";
            if (warm) {
                if (!log || warm > 2u) return false;
                const SplitPickLogKA aside{k, log};              // the clocks of layer 0, which has no choice
                add(plain, "collect", 1u, kSplitPickThreads, &k, sizeof k, true, 0u);
                if (warm == 1u) add(plain, "warm", 240u, kSplitPickThreads, &k, sizeof k, true, 0u);
                else add(timed, "warm", 240u, kSplitPickThreads, &aside, sizeof aside, true, 0u);
            }
            add(log ? timed : plain, "ffn in", 1u, kSplitPickThreads, log ? static_cast<const void*>(&kl) : &k, log ? sizeof kl : sizeof k, true, 0u);
            done[l] = 1;
            continue;
        }
        const SplitFirstLogKA fl{f, at};
        const SplitPickLogKA kl{k, at};
        if (log) add("vj_hy41_split_first_log", "ffn first", f.s[1].wg_end, 192u, &fl, sizeof fl, true, list[i].covers);
        else add("vj_hy41_split_first", "ffn first", f.s[1].wg_end, 192u, &f, sizeof f, true, list[i].covers);
        if (log) add("vj_hy41_split_pick_log", "ffn in", 1u, kSplitPickThreads, &kl, sizeof kl, true, 0u);
        else add("vj_hy41_split_pick", "ffn in", 1u, kSplitPickThreads, &k, sizeof k, true, 0u);
        add("vj_hy41_ffn_early", "shared gate/up", groups, 192u, &g, sizeof g, false, 0u);         // beside the choice
        done[l] = 1;
    }
    for (uint32_t l = 1; l < layers; ++l) if (!done[l]) return false;
    list = std::move(out);
    return true;
}

// The measuring copy of today's kernel in the same places: nothing else changes.
// deal: the same launch by the kernel that deals the rows out in turn (VJ_HY_DEAL). Arguments and groups stay.
template <class PlacedVec>
inline bool ffn_early_deal_patch(PlacedVec& list) {
    uint32_t n = 0;
    for (auto& p : list) if (p.x.kernel && !std::strcmp(p.x.kernel, "vj_hy41_ffn_early")) p.x.kernel = "vj_hy41_ffn_early_deal", ++n;
    return n != 0u;
}
template <class PlacedVec>
inline bool ffn_early_log_patch(PlacedVec& list, uint64_t log) {
    uint32_t n = 0;
    for (auto& p : list) {
        Launch& x = p.x;
        if (!x.kernel || std::strcmp(x.kernel, "vj_hy41_ffn_early")) continue;
        if (x.bytes != sizeof(FfnInKA) || !x.layer || x.layer >= kLayers || x.gx > kSplitRLogSent) return false;
        FfnInLogKA g{}; std::memcpy(&g.a, x.ka, sizeof g.a); g.log = log + uint64_t(x.layer) * kSplitRLogWords * 8u;
        x.kernel = "vj_hy41_ffn_early_log", x.bytes = sizeof g, std::memcpy(x.ka, &g, sizeof g), ++n;
    }
    return n != 0u;
}
}  // namespace vegajet::hy41
