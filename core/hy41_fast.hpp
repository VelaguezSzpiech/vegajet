// SPDX-License-Identifier: AGPL-3.0-only
// The fast one-row schedule of Hy4.1 Flash. Input: the launch list of core/hy41_step.hpp (the plain, correct step). Output: the same work as
// "slots" in levels. Slots of one level may run in any order and at the same time; the first slot of a level carries the AQL barrier bit.
// Nothing is assumed about which launches are independent: every slot declares the memory it reads and writes (access_of), two slots are
// ordered when these ranges meet, and check() proves the finished schedule against the original order. tests/test_hy41_fast.cpp proves the
// declared ranges (undeclared memory is unmapped while a slot runs) and the result (same bits as the plain step in every tried order).
//
// Slot table (what | kernel | reads | writes). Fused kernels replace several slots through Fusion.
//   begin        vj_hy41_begin         inputs.embedding               | streams
//   site attn    vj_hy41_hc_site       partial streams post peers     | streams post cur     (exchange; "close" and "engram" in Engram layers)
//   q_a          vj_hy41_dense         cur                            | qa
//   kv_a         vj_hy41_dense         cur                            | kv
//   gate         vj_hy41_dense         cur                            | gate                 (may be cut into parts by rows)
//   query norm   vj_hy41_query_norm    qa kv rope                     | qr, cache row pos
//   q_b          vj_hy41_dense         qr                             | q
//   k_b          vj_hy41_absorb        q rope                         | qh
//   index k      vj_hy41_dense         cur                            | ik                   (sparse layers; nothing in this step waits for it)
//   index store  vj_hy41_index_store   ik pool_rope raw               | raw keys
//   attend       vj_hy41_attend        qh cache                       | lat
//   values       vj_hy41_values        lat gate                       | o
//   out          vj_hy41_dense         o                              | partial
//   site ffn     vj_hy41_hc_site       partial streams post peers     | streams post cur     (exchange)
//   router       vj_hy41_dense         cur                            | router
//   routed down  vj_hy41_dense         cur                            | u
//   shared gate  vj_hy41_dense         cur                            | g
//   shared up    vj_hy41_dense         cur                            | v
//   top 16       vj_hy41_topk          router                         | ids w
//   act          vj_hy41_act           g v                            | z
//   shared down  vj_hy41_dense         z                              | partial              (writes; moved before routed up)
//   expert up    vj_hy41_expert_up     ids u                          | a
//   expert down  vj_hy41_expert_down   ids w a                        | lp
//   routed up    vj_hy41_dense         lp                             | partial              (adds; a + b = b + a, so the bits stay)
//   engram rows  vj_hy41_engram_rows   inputs.engram[e]               | rn
//   engram kv    vj_hy41_dense         rn                             | ekv
//   engram       vj_hy41_engram_apply  ekv streams                    | streams
//   head, argmax                       cur; logits                    | logits; best
// Layer 0 has "dense gate", "dense up", "act", "dense down" instead of router .. routed up.
#pragma once
#include "core/hy41_step.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace vegajet::hy41 {

struct Span { uint64_t at, bytes; };
struct Access { std::vector<Span> reads, writes; };
inline bool meet(const std::vector<Span>& a, const std::vector<Span>& b) {
    for (const Span& x : a) for (const Span& y : b) if (x.at < y.at + y.bytes && y.at < x.at + x.bytes) return true;
    return false;
}
inline bool conflict(const Access& a, const Access& b) { return meet(a.writes, b.reads) || meet(a.writes, b.writes) || meet(a.reads, b.writes); }

struct Slot {
    Launch x;
    Access mem;
    uint32_t order = 0;        // place in the plain step
    uint32_t level = 0;
};

// The memory of a plain launch (one row). False: a kernel this table does not know.
inline bool access_of(const Launch& x, Access& m) {
    const std::string k = x.kernel;
    const auto r = [&](uint64_t at, uint64_t bytes) { if (at && bytes) m.reads.push_back({at, bytes}); };
    const auto w = [&](uint64_t at, uint64_t bytes) { if (at && bytes) m.writes.push_back({at, bytes}); };
    const auto get = [&](auto& a) { if (x.bytes != sizeof a) return false; std::memcpy(&a, x.ka, sizeof a); return true; };
    constexpr uint64_t F = 4;
    m = {};
    if (k == "vj_hy41_dense") {
        DenseKA a; if (!get(a) || a.M != 1u) return false;
        r(a.w, a.rows * row_bytes(a.fmt, a.cols)), r(a.x, a.cols * F), w(a.y, a.rows * F);
        if (a.flags & kAddToOut) r(a.y, a.rows * F);
    } else if (k == "vj_hy41_act") {
        ActKA a; if (!get(a)) return false;
        r(a.g, a.n * F), r(a.v, a.n * F), w(a.z, a.n * F);
    } else if (k == "vj_hy41_hc_site") {
        HcSiteKA a; if (!get(a) || a.M != 1u) return false;
        r(a.streams, kWide * F), r(a.fn, uint64_t(a.mixes) * kWide * F), r(a.scale, a.mixes == 8u ? 8 : 4), r(a.base, std::max(a.mixes, 4u) * F), r(a.next_norm, kDim * F);
        w(a.out, kDim * F);
        if (a.partial) r(a.partial, kDim * F), r(a.post_norm, kDim * F), r(a.post, 16), w(a.streams, kWide * F);
        if (a.mixes == 8u) w(a.post, 16);
        if (a.ex.status) r(a.ex.status, 4), w(a.ex.status, 4);        // also keeps the exchanges of a card in their order
        for (uint32_t p = 0; p < kCards; ++p) r(a.ex.rx[p], kCells * sizeof(Cell)), w(a.ex.tx[p], kCells * sizeof(Cell));
    } else if (k == "vj_hy41_topk") {
        TopkKA a; if (!get(a)) return false;
        r(a.logits, kExperts * F), r(a.bias, kExperts * F), w(a.ids, kTopK * F), w(a.w, kTopK * F), w(a.slots, kTopK * sizeof(ExpertSlot));
    } else if (k == "vj_hy41_expert_up") {
        ExpertUpKA a; if (!get(a) || a.M != 1u) return false;
        r(a.gate, uint64_t(kExperts) * a.gate_stride), r(a.up, uint64_t(kExperts) * a.up_stride), r(a.ids, kTopK * F), r(a.u, kLatent * F);
        w(a.a, kTopK * kInterShare * F);
    } else if (k == "vj_hy41_expert_down") {
        ExpertDownKA a; if (!get(a) || a.M != 1u) return false;
        r(a.down, uint64_t(kExperts) * a.down_stride), r(a.ids, kTopK * F), r(a.w, kTopK * F), r(a.a, kTopK * kInterShare * F), w(a.out, kLatent * F);
    } else if (k == "vj_hy41_query_norm") {
        QueryNormKA a; if (!get(a)) return false;
        r(a.qa, kQRank * F), r(a.kv, kKvRow * F), r(a.qa_norm, kQRank * F), r(a.kv_norm, kKvRank * F), r(a.rope, kRot * F), w(a.qr, kQRank * F);
        w(a.cache + uint64_t(a.sparse ? cache_row(a.pos) : a.pos % kWindowRing) * kCacheRowBytes, kCacheRowBytes);
    } else if (k == "vj_hy41_absorb") {
        AbsorbKA a; if (!get(a)) return false;
        r(a.q, a.nh * kHeadDim * F), r(a.k_b, uint64_t(a.nh) * kKvRank * q8_stride(kNope)), r(a.rope, kRot * F), w(a.qh, a.nh * kKvRow * F);
    } else if (k == "vj_hy41_attend") {
        AttendKA a; if (!get(a)) return false;
        r(a.qh, a.nh * kKvRow * F), r(a.sinks, a.nh * F), w(a.lat, a.nh * kKvRank * F);
        r(a.cache, uint64_t(a.sparse ? cache_row(a.pos) + 1u : std::min(a.pos + 1u, kWindowRing)) * kCacheRowBytes);
    } else if (k == "vj_hy41_values") {
        ValuesKA a; if (!get(a)) return false;
        const uint64_t v = a.nh * kHeadDim;
        r(a.lat, a.nh * kKvRank * F), r(a.v_b, v * q8_stride(kKvRank)), r(a.gate, v * F), w(a.o, v * F);
    } else if (k == "vj_hy41_index_store") {
        IndexStoreKA a; if (!get(a)) return false;
        r(a.ik, kIdxDim * F), r(a.k_norm, kIdxDim * F), r(a.value, kIdxDim * kIdxDim * F), r(a.gate, kIdxDim * kIdxDim * F);
        r(a.ape, kPool * kIdxDim * F), r(a.c_norm, kIdxDim * F), r(a.pool_rope, kRot * F), r(a.raw, kRawRing * 512u), w(a.raw, kRawRing * 512u);
        w(a.keys + uint64_t(key_row(a.pos / kPool)) * kIdxDim * F, kIdxDim * F);
    } else if (k == "vj_hy41_engram_rows") {
        EngramKA a; if (!get(a)) return false;
        r(a.rows, 1536 * F), r(a.norm, 1536 * F), w(a.rn, 1536 * F);
    } else if (k == "vj_hy41_engram_apply") {
        EngramKA a; if (!get(a)) return false;
        r(a.kv, 15360 * F), r(a.kv_b, 15360 * F), r(a.gate, kWide * F), r(a.scale, kWide * F), r(a.gamma, kDim * F), r(a.streams, kWide * F), w(a.streams, kWide * F);
    } else if (k == "vj_hy41_begin") {
        BeginKA a; if (!get(a)) return false;
        r(a.embedding, kDim * F), w(a.streams, kWide * F);
    } else if (k == "vj_hy41_argmax") {
        ArgmaxKA a; if (!get(a)) return false;
        r(a.logits, a.n * F), w(a.best, 8);
    } else return false;
    return true;
}

// ---------------------------------------------------------------- fused kernels
// Replaces the slots named in `covers` (all of one layer) by one launch. make() fills x (kernel, grid, arguments) from the covered plain
// slots, which hold every address, and may add memory of its own to extra; false = this layer keeps the plain slots. The fused launch
// counts as reading and writing everything the covered ones did, so it needs no other declaration.
struct Fusion {
    std::string name;
    std::vector<std::string> covers;
    std::function<bool(uint32_t layer, const std::vector<const Slot*>& covered, Launch& x, Access& extra)> make;
};

struct FastOptions {
    uint32_t gate_parts = 3;       // launches the attention gate is cut into, to fill the short levels before "values"
    bool two_cur = true;           // cur alternates between two buffers: the index work may run beside the next site
    bool levels = true;            // false: plain order, a barrier at every launch
    std::vector<Fusion> fusions;   // must outlive the schedule (it points to the names)
};

// Time of a launch, us: alone = whole kernel on a free card; busy = the part of it that fills the card (bandwidth or all compute units).
// A level takes max(max alone, sum busy) + start. ESTIMATE from the forecast table of lane rule until tools/hy41_flow_probe.cpp has run.
struct Price { float alone, busy; };
using PriceFn = std::function<Price(const Launch&)>;
constexpr float kLevelStart = 1.3f, kExtraLaunch = 0.4f;
inline Price price_of(const Launch& x) {
    const std::string k = x.kernel;
    if (k == "vj_hy41_dense") {
        DenseKA a; std::memcpy(&a, x.ka, sizeof a);
        const float mb = float(double(a.rows) * double(row_bytes(a.fmt, a.cols)) / 1e6);
        return {3.0f + mb * 1.35f, 0.4f + mb * 1.3f};
    }
    if (k == "vj_hy41_expert_up" || k == "vj_hy41_expert_down") return {11.0f, 9.0f};
    if (k == "vj_hy41_absorb" || k == "vj_hy41_values") return {8.0f, 4.0f};
    if (k == "vj_hy41_attend") return {6.0f, 3.0f};
    if (k == "vj_hy41_hc_site") return {x.layer == kLayers ? 6.0f : 13.0f, 0.5f};
    return {4.0f, 0.3f};
}

class FastStep {
public:
    std::vector<Slot> slots;       // in launch order; level rises by 0 or 1
    uint32_t levels = 0;
    std::string error;             // empty = usable

    // plain: StepBuilder(...).list of one card. cur2: a second buffer like StepBuffers::cur (two_cur).
    FastStep(const std::vector<Launch>& plain, const StepBuffers& b, uint64_t cur2, const FastOptions& o, const PriceFn& price = price_of) {
        std::vector<Slot> s;
        if (!prepare(plain, b, cur2, o, s)) return;
        if (!o.levels) {
            for (uint32_t i = 0; i < s.size(); ++i) s[i].level = i;
            slots = std::move(s), levels = uint32_t(slots.size());
            return;
        }
        place(s, price);
        error = check(slots);
    }
    // Two slots whose memory meets must stand in different levels, in the order of the plain step. Independent of place().
    static std::string check(const std::vector<Slot>& s) {
        for (size_t i = 0; i < s.size(); ++i) for (size_t j = i + 1; j < s.size(); ++j) {
            const bool right = s[i].order < s[j].order;
            if (s[i].level > s[j].level) return "levels fall";
            if ((s[i].level == s[j].level || !right) && conflict(s[i].mem, s[j].mem))
                return std::string(s[i].x.what) + " (layer " + std::to_string(s[i].x.layer) + ") and " + s[j].x.what + " (layer " + std::to_string(s[j].x.layer) + ") need an order";
        }
        return {};
    }
    bool barrier(size_t i) const { return i == 0 || slots[i].level != slots[i - 1].level; }

private:
    static bool is(const Slot& s, const char* what) { return !std::strcmp(s.x.what, what); }
    bool prepare(const std::vector<Launch>& plain, const StepBuffers& b, uint64_t cur2, const FastOptions& o, std::vector<Slot>& s) {
        uint64_t cur = b.cur;
        for (const Launch& p : plain) {
            Slot n;
            n.x = p;
            const std::string what = p.what;
            // A site belongs to the layer it opens.
            if ((what == "site attn" || what == "close") && !s.empty() && !is(s.back(), "begin") && !is(s.back(), "engram")) ++n.x.layer;
            if (what == "site head") n.x.layer = kLayers;
            if (o.two_cur && cur2) {
                const bool site = !std::strcmp(p.kernel, "vj_hy41_hc_site");
                if (site) cur = cur == b.cur ? cur2 : b.cur;
                for (uint32_t at = 0; at + 8u <= p.bytes; at += 8u) { uint64_t v; std::memcpy(&v, n.x.ka + at, 8); if (v == b.cur) std::memcpy(n.x.ka + at, &cur, 8); }
            }
            if (o.levels && what == "gate" && o.gate_parts > 1u) {       // rows are independent: cut into launches
                DenseKA a; std::memcpy(&a, n.x.ka, sizeof a);
                const uint32_t part = (a.rows / 8u + o.gate_parts - 1u) / o.gate_parts * 8u;
                for (uint32_t r = 0; r < a.rows; r += part) {
                    DenseKA c = a;
                    c.rows = std::min(part, a.rows - r), c.w += r * row_bytes(a.fmt, a.cols), c.y += r * 4ull, c.y_stride = c.rows;
                    n.x.gx = (c.rows + 7u) / 8u;
                    std::memcpy(n.x.ka, &c, sizeof c);
                    s.push_back(n);
                }
                continue;
            }
            if (o.levels && what == "shared down" && !s.empty() && is(s.back(), "routed up")) {   // the sum of two terms commutes exactly
                DenseKA sh, up; std::memcpy(&sh, n.x.ka, sizeof sh), std::memcpy(&up, s.back().x.ka, sizeof up);
                if (sh.y != up.y || !(sh.flags & kAddToOut) || (up.flags & kAddToOut)) { error = "routed up and shared down are not a sum"; return false; }
                sh.flags &= ~uint32_t(kAddToOut), up.flags |= kAddToOut;
                std::memcpy(n.x.ka, &sh, sizeof sh), std::memcpy(s.back().x.ka, &up, sizeof up);
                s.insert(s.end() - 1, n);
                continue;
            }
            s.push_back(n);
        }
        for (uint32_t i = 0; i < s.size(); ++i) {
            s[i].order = i;
            if (!access_of(s[i].x, s[i].mem)) { error = std::string("no memory table for ") + s[i].x.kernel; return false; }
        }
        for (const Fusion& f : o.fusions) for (uint32_t l = 0; l <= kLayers; ++l) if (!fuse(s, f, l)) return false;
        for (uint32_t i = 0; i < s.size(); ++i) s[i].order = i;
        return true;
    }
    bool fuse(std::vector<Slot>& s, const Fusion& f, uint32_t l) {
        std::vector<size_t> at;
        std::vector<const Slot*> in;
        for (const std::string& c : f.covers) {
            size_t found = 0;
            for (size_t i = 0; i < s.size(); ++i) if (s[i].x.layer == l && c == s[i].x.what) at.push_back(i), in.push_back(&s[i]), ++found;
            if (!found) return true;                     // this layer has no such slot: it stays plain
        }
        Slot n;
        n.x = in[0]->x, n.x.layer = uint16_t(l), n.x.what = f.name.c_str();
        if (!f.make(l, in, n.x, n.mem)) return true;
        for (const Slot* p : in) n.mem.reads.insert(n.mem.reads.end(), p->mem.reads.begin(), p->mem.reads.end()), n.mem.writes.insert(n.mem.writes.end(), p->mem.writes.begin(), p->mem.writes.end());
        std::sort(at.begin(), at.end());
        const auto covered = [&](size_t i) { return std::binary_search(at.begin(), at.end(), i); };
        for (size_t p : at) {                             // a place where no covered slot has to pass a slot it depends on
            bool ok = true;
            for (size_t c : at) for (size_t i = std::min(c, p) + 1; ok && i < std::max(c, p); ++i) if (!covered(i) && conflict(s[c].mem, s[i].mem)) ok = false;
            if (!ok) continue;
            s[p] = n;
            for (size_t k = at.size(); k-- > 0;) if (at[k] != p) s.erase(s.begin() + long(at[k]));
            return true;
        }
        error = "fusion " + f.name + " in layer " + std::to_string(l) + ": the covered slots enclose one that must run between them";
        return false;
    }
    // Longest path first: levels of the critical chain, then every slot with room goes where the step gets longest the least.
    void place(std::vector<Slot>& s, const PriceFn& price) {
        const size_t n = s.size();
        std::vector<std::vector<uint32_t>> pre(n), post(n);
        for (uint32_t j = 0; j < n; ++j) for (uint32_t i = 0; i < j; ++i) if (conflict(s[i].mem, s[j].mem)) pre[j].push_back(i), post[i].push_back(j);
        std::vector<uint32_t> lo(n, 0), hi(n);
        uint32_t top = 0;
        for (uint32_t j = 0; j < n; ++j) { for (uint32_t i : pre[j]) lo[j] = std::max(lo[j], lo[i] + 1u); top = std::max(top, lo[j]); }
        for (uint32_t i = uint32_t(n); i-- > 0;) { hi[i] = top; for (uint32_t j : post[i]) hi[i] = std::min(hi[i], hi[j] - 1u); }
        struct Load { float alone = 0, busy = 0; };
        std::vector<Load> load(top + 1u);
        std::vector<Price> cost(n);
        std::vector<uint32_t> loose;
        for (uint32_t i = 0; i < n; ++i) {
            cost[i] = price(s[i].x);
            if (lo[i] != hi[i]) { loose.push_back(i); continue; }
            s[i].level = lo[i];
            load[lo[i]].alone = std::max(load[lo[i]].alone, cost[i].alone), load[lo[i]].busy += cost[i].busy;
        }
        // Big ones first; the window of a slot shrinks as its neighbours find their place.
        std::stable_sort(loose.begin(), loose.end(), [&](uint32_t a, uint32_t b) { return cost[a].busy > cost[b].busy; });
        for (uint32_t i : loose) {
            float best = 1e30f;
            uint32_t at = lo[i];
            for (uint32_t v = lo[i]; v <= hi[i]; ++v) {
                const float before = std::max(load[v].alone, load[v].busy), after = std::max(std::max(load[v].alone, cost[i].alone), load[v].busy + cost[i].busy);
                if (after - before < best - 1e-4f) best = after - before, at = v;
            }
            s[i].level = lo[i] = hi[i] = at;
            load[at].alone = std::max(load[at].alone, cost[i].alone), load[at].busy += cost[i].busy;
            narrow(i, lo, hi, pre, post);
        }
        forecast_us = 0;
        for (const Load& l : load) forecast_us += std::max(l.alone, l.busy) + kLevelStart;
        forecast_us += kExtraLaunch * float(n - load.size());
        // Inside a level the longest launch starts first.
        std::vector<uint32_t> by(n);
        for (uint32_t i = 0; i < n; ++i) by[i] = i;
        std::stable_sort(by.begin(), by.end(), [&](uint32_t a, uint32_t b) { return s[a].level != s[b].level ? s[a].level < s[b].level : cost[a].alone > cost[b].alone; });
        slots.clear();
        for (uint32_t i : by) slots.push_back(s[i]);
        levels = top + 1u;
    }
    static void narrow(uint32_t i, std::vector<uint32_t>& lo, std::vector<uint32_t>& hi, const std::vector<std::vector<uint32_t>>& pre, const std::vector<std::vector<uint32_t>>& post) {
        std::vector<uint32_t> todo{i};
        while (!todo.empty()) {
            const uint32_t k = todo.back(); todo.pop_back();
            for (uint32_t j : post[k]) if (lo[j] < lo[k] + 1u) lo[j] = lo[k] + 1u, todo.push_back(j);
            for (uint32_t j : pre[k]) if (hi[j] + 1u > hi[k]) hi[j] = hi[k] - 1u, todo.push_back(j);
        }
    }
public:
    float forecast_us = 0;         // of the price table, not a measurement
};
}  // namespace vegajet::hy41
