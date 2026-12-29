// SPDX-License-Identifier: AGPL-3.0-only
// Arm switch engram2 on a finished list: close, rows, kv, engram and the attention site of the layers 1, 11, 21, 31 become rows, en_kv, en_mix beside
// the sites of the layer before and site_engram in the old place. After split_r and lin, before @card. Host code only.
#pragma once
#include "core/hy41_balance.hpp"
#include "core/hy41_engram2_abi.hpp"
#include "core/hy41_q8s_step.hpp"
#include "core/hy41_site4.hpp"
#include "core/hy41_split_abi.hpp"
#include <vector>
namespace vegajet::hy41 {
struct En2Buffers { uint64_t fn[4] = {}, own = 0, mix = 0, sync = 0; };      // fn: hc_attn_fn of the four layers as pack_site4 leaves it; kEn2BoxBytes, kEn2MixBytes, kEn2SyncBytes
constexpr uint64_t en2_box(uint32_t from, uint32_t module) { return kEngramAt + from * kEngramBox + module * kEn2Step; }
// May a sending site start beside this launch? It must have waited itself for everything before it.
inline bool en2_beside(const char* k) { return !std::strcmp(k, "vj_hy41_site_en_kv") || !std::strncmp(k, "vj_hy41_site_en_mix", 19); }
inline bool is_en2_site(const char* k) { return !std::strncmp(k, "vj_hy41_site_engram", 19); }
template <class List> inline bool engram2_patch(List& target, const StepBuffers& b, const uint64_t peers[kCards], uint32_t card, uint32_t layers, uint32_t step_tag, const En2Buffers& e, bool line = false, bool exact = false) {      // exact: engram3, no mix, vj_hy41_site_engram_x
    if (card >= kCards || layers < 2u || layers > kLayers || !b.inbox || b.status != b.inbox + kInboxBytes || !step_tag || step_tag > 65535u || !e.own || !e.mix || !e.sync || (e.own | e.mix | e.sync) & 15u) return false;
    List out;
    out.reserve(target.size());
    const auto get = [](const Launch& x, const char* name, auto& a) { if (std::strcmp(x.kernel, name) || x.bytes != sizeof a) return false; std::memcpy(&a, x.ka, sizeof a); return true; };
    uint32_t done = 0, want = 0;
    for (uint32_t l = 0; l < layers; ++l) want += has_engram(l);
    for (size_t i = 0; i < target.size(); ++i) {
        if (std::strcmp(target[i].x.what, "close")) { out.push_back(target[i]); continue; }
        // The five launches of the base arm, one behind the other, every one waiting for the one before.
        HcSiteKA c; EngramKA r, g; Q8sOneKA q; SiteKA s;
        if (i + 5u >= target.size() || !get(target[i].x, "vj_hy41_hc_site", c) || !get(target[i + 1u].x, "vj_hy41_engram_rows", r) || !get(target[i + 2u].x, "vj_hy41_q8s_one_l8", q) ||
            !get(target[i + 3u].x, "vj_hy41_engram_parallel", g) || !get(target[i + 4u].x, "vj_hy41_site", s)) return false;
        for (uint32_t k = 0; k <= 5u; ++k) if (!target[i + k].barrier) return false;
        const uint32_t l = target[i + 1u].x.layer, module = l / 10u;
        if (l >= layers || !has_engram(l) || !e.fn[module] || e.fn[module] & 15u) return false;
        if (c.mixes || c.M != 1u || !c.partial || c.ex.card != card || !c.ex.tag || c.ex.tag != tag_after(step_tag, kExchangesPerLayer * l - 1u) || c.ex.status != b.status || c.sent ||
            s.s.partial || s.s.mixes != 8u || s.s.M != 1u || !s.tag || s.s.streams != c.streams || s.s.post != c.post || g.streams != c.streams || s.s.fn != c.fn || s.s.out != c.out ||
            r.rn != q.x || q.y != g.kv || q.rows != kEngramRows || q.cols != 1536u || q.mode != kQ8sStore) return false;
        const auto put = [&](const char* kernel, const char* what, uint32_t gx, uint32_t block, const auto& ka, uint32_t covers) {
            auto n = target[i + 4u];
            n.x = {}, n.x.kernel = kernel, n.x.what = what, n.x.gx = gx, n.x.gy = 1u, n.x.block = block, n.x.bytes = sizeof ka, n.x.layer = uint16_t(l), n.barrier = true, n.covers = covers;
            std::memcpy(n.x.ka, &ka, sizeof ka);
            return n;
        };
        // Product and mix need no stream. They run beside the two sites of the layer before, whose memory is idle: rows beside the launch in front of the attention
        // site, en_kv beside that site, en_mix beside the feed-forward site. Neither writes anything that a site or its neighbours read, and none of the two sites
        // waits for them. In layer 1 all stay in line: its rows are the last thing that the step waits for.
        const bool beside = l > 1u && !line;
        size_t at = out.size(), at_mix = out.size();
        if (beside) {
            const auto back = [&](size_t from, const char* what, uint32_t exchange) {      // the site with this exchange, 0: not there
                while (from > 0u && std::strcmp(out[from - 1u].x.what, what)) --from;
                if (from < 2u || from == out.size() || !is_site4(out[from - 1u].x.kernel) || !out[from - 1u].barrier || !out[from].barrier) return size_t(0);
                SiteKA t; std::memcpy(&t, out[from - 1u].x.ka, sizeof t);
                return t.s.ex.tag == tag_after(step_tag, exchange) ? from - 1u : size_t(0);
            };
            at_mix = back(out.size(), "site ffn", kExchangesPerLayer * (l - 1u)); if (!at_mix) return false;
            at = back(at_mix, "site attn", kExchangesPerLayer * (l - 1u) - 1u); if (!at) return false;
        }
        En2KvKA k{};
        k.w = q.w, k.x = q.x, k.own = e.own, k.card = card, k.tag = c.ex.tag, k.ahead = beside ? 2u : 0u;
        En2MixKA m{};
        for (uint32_t p = 0; p < kCards; ++p) {
            if (p != card) { if (!peers[p]) return false; k.tx[p] = peers[p] + en2_box(card, module); }
            m.box[p] = p == card ? e.own : b.inbox + en2_box(p, module);
        }
        m.kv_b = g.kv_b, m.gate = g.gate, m.scale = g.scale, m.gamma = g.gamma, m.fn = e.fn[module], m.mix = e.mix, m.status = b.status, m.tag = c.ex.tag, m.ahead = beside ? 1u : 0u;
        En2SiteKA a{};
        a.s = s, a.s.s = c, a.s.s.fn = e.fn[module], a.s.s.scale = s.s.scale, a.s.s.base = s.s.base, a.s.s.next_norm = s.s.next_norm, a.s.s.mixes = 8u, a.s.sync = e.sync, a.mix = e.mix;
        auto rows = target[i + 1u];
        rows.barrier = !beside;
        const auto product = put("vj_hy41_site_en_kv", "engram kv", 5u * (en2_first(card + 1u) - en2_first(card)), kEn2Waves * 64u, k, target[i + 2u].covers);
        const auto mix = put("vj_hy41_site_en_mix", "engram", kEn2MixGroups, kSiteThreads, m, target[i + 3u].covers);
        if (beside) {                                            // launches that now run at the same time: no address of ours in theirs
            const auto names = [](const Launch& x, uint64_t va) { for (uint32_t o = 0; o + 8u <= x.bytes; o += 8u) { uint64_t v; std::memcpy(&v, x.ka + o, 8); if (v == va) return true; } return false; };
            for (const size_t n : {at - 1u, at, at_mix}) for (const uint64_t va : {q.x, e.own, e.mix, e.sync}) if (names(out[n].x, va)) return false;
            out[at].barrier = false; if (!exact) out[at_mix].barrier = false;
        }
        if (!exact) out.insert(out.begin() + long(at_mix), mix);             // from the back to the front: the places stay right
        out.insert(out.begin() + long(at), product);
        out.insert(out.begin() + long(at), rows);
        if (exact) {
            En3SiteKA x{}; x.s = a.s, x.kv_b = m.kv_b, x.gate = m.gate, x.scale = m.scale, x.gamma = m.gamma;
            for (uint32_t p = 0; p < kCards; ++p) x.box[p] = m.box[p];
            out.push_back(put("vj_hy41_site_engram_x", "site attn", kEn3Groups, kSiteThreads, x, target[i].covers + target[i + 3u].covers + target[i + 4u].covers));
        } else out.push_back(put("vj_hy41_site_engram", "site attn", kSiteSendGroups, 2u * kSiteThreads, a, target[i].covers + target[i + 4u].covers));
        i += 4u, ++done;
    }
    if (done != want) return false;
    target = std::move(out);
    return true;
}
// Address rules for the three kernels: need(address, bytes) of own memory, peer(card, address, bytes) of a peer's inbox, box(card, address) = start of the inbox that holds it.
template <class Need, class Peer, class Box> inline bool engram2_spans(const Launch& x, uint32_t card, Need need, Peer peer, Box box) {
    const auto module_of = [](uint64_t off, uint32_t from) { for (uint32_t e = 0; e < 4u; ++e) if (off == en2_box(from, e)) return int(e); return -1; };
    if (x.gy != 1u) return false;
    if (!std::strcmp(x.kernel, "vj_hy41_site_en_kv")) {
        En2KvKA a; if (x.bytes != sizeof a) return false;
        std::memcpy(&a, x.ka, sizeof a);
        if (a.card != card || !a.tag || a.tag > 65535u || a.ahead > 2u || a.tx[card] || a.own & 15u || x.block != kEn2Waves * 64u || x.gx != 5u * (en2_first(card + 1u) - en2_first(card))) return false;
        need(a.w, uint64_t(kEngramRows / 64u) * kEn2Recs * kQ8sRec); need(a.x, 1536u * 4ull); need(a.own, kEn2BoxBytes);
        int same = -1;
        for (uint32_t p = 0; p < kCards; ++p) if (p != card) {
            const int e = module_of(a.tx[p] - box(p, a.tx[p]), card);
            if (e < 0 || (same >= 0 && e != same)) return false;
            same = e; peer(p, a.tx[p], kEn2BoxBytes);
        }
        return true;
    }
    if (!std::strcmp(x.kernel, "vj_hy41_site_en_mix")) {
        En2MixKA a; if (x.bytes != sizeof a) return false;
        std::memcpy(&a, x.ka, sizeof a);
        const uint64_t own = box(card, a.status);
        if (a.status != own + kInboxBytes || !a.tag || a.tag > 65535u || a.ahead > 1u || (a.fn | a.mix | a.box[card]) & 15u || x.gx != kEn2MixGroups || x.block != kSiteThreads) return false;
        int same = -1;
        for (uint32_t p = 0; p < kCards; ++p) if (p != card) {
            const int e = module_of(a.box[p] - own, p);
            if (e < 0 || (same >= 0 && e != same)) return false;
            same = e;
        }
        for (uint32_t p = 0; p < kCards; ++p) need(a.box[p], kEn2BoxBytes);
        need(a.kv_b, 5u * kDim * 4ull); need(a.gate, kWide * 4ull); need(a.scale, kWide * 4ull); need(a.gamma, kDim * 4ull); need(a.fn, kSite4Bytes); need(a.mix, kEn2MixBytes); need(a.status, 4);
        return true;
    }
    if (!std::strcmp(x.kernel, "vj_hy41_site_engram_x")) {         // what it has more than vj_hy41_site4_send64
        En3SiteKA a; if (x.bytes != sizeof a) return false;
        std::memcpy(&a, x.ka, sizeof a);
        const uint64_t own = box(card, a.s.s.ex.status);
        if (a.s.s.ex.status != own + kInboxBytes || (a.s.s.fn | a.s.sync | a.box[card]) & 15u || x.gx != kEn3Groups || x.block != kSiteThreads) return false;
        int same = -1;
        for (uint32_t p = 0; p < kCards; ++p) if (p != card) {
            const int e = module_of(a.box[p] - own, p);
            if (e < 0 || (same >= 0 && e != same)) return false;
            same = e;
        }
        for (uint32_t p = 0; p < kCards; ++p) need(a.box[p], kEn2BoxBytes);
        need(a.kv_b, 5u * kDim * 4ull); need(a.gate, kWide * 4ull); need(a.scale, kWide * 4ull); need(a.gamma, kDim * 4ull); need(a.s.s.fn, kSite4Bytes); need(a.s.sync, kEn2SyncBytes);
        const auto apart = [](uint64_t p, uint64_t n, uint64_t q, uint64_t m) { return p + n <= q || q + m <= p; };
        for (const auto& [p, n] : {std::pair<uint64_t, uint64_t>{a.box[card], kEn2BoxBytes}, {a.s.sync, kEn2SyncBytes}})
            if (!apart(p, n, a.s.s.partial, kDim * 4ull) || !apart(p, n, a.s.s.streams, kWide * 4ull) || !apart(p, n, a.s.s.out, kDim * 4ull)) return false;
        return apart(a.box[card], kEn2BoxBytes, a.s.sync, kEn2SyncBytes);
    }
    return false;
}
}  // namespace vegajet::hy41
