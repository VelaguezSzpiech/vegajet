// SPDX-License-Identifier: AGPL-3.0-only
// Host-only launch-list builder and address check for the DFly2.1 draft step (tools/hy41_draft_block.cpp
// and tests/test_hy41_draft_addr.cpp share it). Every device address in every kernel argument of the exact
// list a card will execute must lie inside an allocation of THAT card; peer pointers only through inboxes.
#pragma once
#include "core/hy41_draft_site.hpp"
#include "core/hy41_draft_duo.hpp"
#include "core/hy41_draft_skip.hpp"
#include "core/hy41_draft_gpu.hpp"
#include "core/hy41_draft_program.hpp"
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace vegajet::hy41::draft {

struct ArmSw { bool site = false, duo = false, skip = false, wide = false, q8 = false, hs = false, split = false, mm8 = false, dpp = false, attn2 = false, mm7l = false, mm1l = false, oldscore = false, sum3 = false, sum4 = false, shlds = false, mm7l8 = false, mm1l8 = false, head2 = false, mm7l8p = false, r16 = false, head3 = false, r2 = false, tail3 = false, ar2 = false, s4 = false, normf = false, normv = false, lines = false, hshare = false, pickpar = false, headp = false; uint32_t rows = 0; /* 2 to 4: the block itself has only that many rows */
    uint32_t drafts() const { return rows ? rows : tail3 ? 3u : kMaxDrafts; } uint32_t block_rows() const { return rows ? rows : kMaxDrafts; } };
// "cur", or "best6" followed by "+switch" parts. Unknown names are refused: a misspelt arm must not run as the base.
inline bool arm_of(const std::string& name, ArmSw& sw, std::string& err) {
    sw = ArmSw{};
    size_t at = 0;
    while (at <= name.size()) {
        const size_t e = std::min(name.find('+', at), name.size());
        const std::string t = name.substr(at, e - at);
        if (at == 0) {
            if (t == "plain") {}
            else if (t == "cur" || t == "best6") {
                sw.split = sw.attn2 = sw.mm7l = sw.mm1l = sw.oldscore = true;
                if (t == "best6") sw.sum4 = sw.shlds = sw.mm7l8 = sw.mm1l8 = sw.mm7l8p = true;
            } else return err = "unknown base arm " + t, false;
        }
        else if (t == "tail3") sw.tail3 = true;
        else if (t == "s4") sw.s4 = true;
        else if (t == "hs") sw.hs = true;               // slots pick by the int8 screen of the output matrix (core/hy41_draft_screen.hpp)
        else if (t == "duo") sw.duo = true;             // independent small launches as extra groups of another one (core/hy41_draft_duo.hpp)
        else if (t == "wide") sw.wide = true;           // +skip: the bounds with four loads a wave under way
        else if (t == "skip") sw.skip = true;           // slots that the host will not use are not computed (core/hy41_draft_skip.hpp)
        else if (t == "site") sw.site = true;           // the ten large sums in one launch each with the norm behind them (core/hy41_draft_site.hpp)
        else if (t == "q8") sw.q8 = true;               // Q8_0 weights in the plain products, needs the Q8_0 file
        else if (t == "normf") sw.normf = true;
        else if (t == "normv") sw.normv = true;
        else if (t == "lines") sw.lines = true;
        else if (t == "hshare") sw.hshare = true;
        else if (t == "pickpar") sw.pickpar = true;
        else if (t == "headp") sw.headp = true;
        else if (t == "r2" || t == "r3" || t == "r4") sw.rows = uint32_t(t[1] - '0');   // the block is causal: its first rows are the same
        else if (t == "sum3") sw.sum3 = true;
        else if (t == "sum4") sw.sum4 = true;
        else if (t == "shlds") sw.shlds = true;
        else return err = "unknown switch " + t, false;
        at = e + 1;
    }
    if (sw.rows && (!(sw.sum4 && sw.shlds && sw.mm7l8p) || sw.tail3)) return err = "r2 to r4 need best6, and replace tail3", false;
    if (sw.hs && (sw.rows != 3u || !sw.headp || sw.head2 || sw.head3)) return err = "hs needs r3 and headp", false;
    if (sw.q8 && sw.rows != 3u) return err = "q8 needs r3", false;
    if (sw.site && (sw.rows != 3u || !sw.normv || !sw.normf || sw.lines)) return err = "site needs r3, normv and normf, and the small sums in cells", false;
    if (sw.duo && (sw.rows != 3u || !sw.normv || !sw.hs)) return err = "duo needs r3, normv and hs", false;
    if (sw.skip && (!sw.duo || !sw.q8 || sw.lines)) return err = "skip needs duo and q8, and the small sums in cells", false;
    if (sw.wide && !sw.skip) return err = "wide needs skip", false;
    if (sw.pickpar && !sw.lines) return err = "pickpar needs lines", false;
    return true;
}
struct DraftLaunch { std::string kernel; uint32_t groups = 0, block = 256; bool barrier = true; std::vector<uint8_t> ka; };
struct LaunchPlan { std::vector<DraftLaunch> l[kCards]; uint32_t marks = 0; };
struct DraftEnv {
    uint64_t emb_init = 0, emb_work = 0, picked = 0, embd = 0, inbox = 0, status = 0, stamp = 0;
    uint32_t card = 0;
    // Uploaded pool indices are addresses too: the same list goes to each card and must address a full
    // pool tile inside that card's cache allocation of `capacity` positions.
    uint32_t capacity = 0, np = 0;
    const uint32_t* pools = nullptr;
    float limit = 0.0f;                                 // +skip: the host uses drafts while the product of confidences is at or above it
};
struct DraftAlloc { uint64_t lo = 0, hi = 0; std::string name; };
struct StampKA { uint64_t dst; uint32_t idx; uint32_t pad; };

template <class KA>
inline void add_launch(std::vector<DraftLaunch>& v, const char* name, uint32_t groups, uint32_t block, const KA& a) {
    DraftLaunch l;
    l.kernel = name; l.groups = groups; l.block = block;
    l.ka.resize(sizeof a);
    std::memcpy(l.ka.data(), &a, sizeof a);
    v.push_back(std::move(l));
}
inline void add_stamp(std::vector<DraftLaunch>& v, uint64_t dst, uint32_t idx) {
    StampKA k{dst, idx, 0};
    add_launch(v, "vj_kfd_stamp_realtime", 1, 64, k);
}
inline uint32_t variant_of(const DraftArgs& x) { return uint32_t(x.index()); }

// Kernel of a Q8 product (ops/kernels/vj_hy41_draft_q8.hip): the distance of the activation vectors is part of the name.
inline bool q8_kernel(const RowsQ8sKA& a, std::string& name, uint32_t& threads) {
    if (a.pad == 1u && a.x_step == kDim) { threads = a.recs == 96u ? 1024u : 512u; name = threads == 1024u ? "vj_hy41_draft_q8w16_1" : "vj_hy41_draft_q8w8_1"; return true; }
    if (a.pad != 3u || (a.x_step != 3072u && a.x_step != 2816u && a.x_step != 2560u && a.x_step != 1024u)) return false;
    threads = 512u; name = "vj_hy41_draft_q8w8_3v" + std::to_string(a.x_step);
    return true;
}
// Puts the small independent launches of a finished list together (core/hy41_draft_duo.hpp). Every place is found by its kernel and its addresses; a list that looks
// different is refused. Embed of slot 0 and the norm behind it read the bonus row of emb_init instead: the first launch of the step wrote it from the same table row.
inline bool join_small(std::vector<DraftLaunch>& v, const DraftEnv& e, std::string& err) {
    const auto is = [&](size_t i, const char* k) { return i < v.size() && v[i].kernel == k; };
    const auto get = [&](size_t i, auto& a) { if (v[i].ka.size() != sizeof a) return false; std::memcpy(&a, v[i].ka.data(), sizeof a); return true; };
    const auto put = [&](size_t i, const char* k, uint32_t groups, const auto& a) { v[i].kernel = k, v[i].groups = groups, v[i].block = 256u, v[i].ka.resize(sizeof a), std::memcpy(v[i].ka.data(), &a, sizeof a); };
    DraftStartKA st{}; size_t slot0 = 0;
    for (size_t i = 0; i < v.size() && !slot0; ++i) if (is(i, "vj_hy41_draft_embed")) slot0 = i;
    DraftEmbedKA em; const uint32_t rows = kDim * 4u;
    if (!is(0, "vj_hy41_draft_copy") || !is(1, "vj_hy41_draft_normv") || !is(2, "vj_hy41_draft_normv") || !slot0 || !is(slot0 + 1u, "vj_hy41_draft_normv") || !get(0, st.copy) || !get(1, st.n[0]) || !get(2, st.n[1]) ||
        !get(slot0, em) || !get(slot0 + 1u, st.n[2]) || em.slot || st.copy.dst != e.emb_work || st.copy.src != e.emb_init || st.n[0].x != e.emb_work || st.n[2].x != em.dst) return err = "duo: start of the list", false;
    for (const NormKA& n : st.n) if (n.M != 1u || n.n != kDim || n.add || n.sum_out) return err = "duo: a first norm", false;
    if (st.n[1].x < e.emb_work + st.copy.words * 4ull && e.emb_work < st.n[1].x + rows) return err = "duo: hidden row inside the inputs", false;
    st.n[0].x = st.n[2].x = e.emb_init;
    put(0, "vj_hy41_draft_start", (st.copy.words + 255u) / 256u + 3u, st);
    v.erase(v.begin() + slot0, v.begin() + slot0 + 2u), v.erase(v.begin() + 1u, v.begin() + 3u);
    uint32_t caches = 0, slots = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (is(i, "vj_hy41_draft_append")) {                        // norm(q_a), product q_b, append: the product stays behind the joined launch
            DraftQaAppendKA k; RowsQ8sKA q; const bool q8 = i >= 2u && v[i - 1u].kernel.rfind("vj_hy41_draft_q8w8_3v1024", 0) == 0;
            if (!q8 || !is(i - 2u, "vj_hy41_draft_normv") || !get(i - 2u, k.n) || !get(i, k.a) || !get(i - 1u, q) || q.x != k.n.out || k.n.x != k.n.out || k.n.add || k.n.sum_out || k.n.n != kQRank || k.n.M != k.a.M) return err = "duo: norm of the query and append", false;
            const uint64_t lo = k.n.x, hi = lo + uint64_t(k.n.M) * k.n.n * 4u;
            if (k.a.kv < hi && lo < k.a.kv + uint64_t(k.a.M) * kKvRow * 4u) return err = "duo: append reads what the norm writes", false;
            put(i - 2u, "vj_hy41_draft_qa_append", k.n.M + k.a.M, k);
            v.erase(v.begin() + i), --i, ++caches;
        } else if (is(i, "vj_hy41_draft_hs_bound")) {
            DraftBoundConfKA k; if (!is(i + 1u, "vj_hy41_draft_hs_pick") || !is(i + 2u, "vj_hy41_draft_conf") || !get(i, k.b) || !get(i + 2u, k.c) || k.c.low != k.b.low || k.c.h != k.b.x) return err = "duo: bounds and confidence", false;
            const uint64_t c = k.c.c; if ((c >= k.b.c && c < k.b.c + k.b.rows * 4ull) || (c >= k.b.hi && c < k.b.hi + k.b.rows * 4ull) || (c >= k.b.thr && c < k.b.thr + v[i].groups * 4ull)) return err = "duo: confidence inside the bounds", false;
            put(i, "vj_hy41_draft_bound_conf", v[i].groups + 1u, k);
            v.erase(v.begin() + i + 2u), ++slots;
        }
    }
    return caches == kLayers && slots == 3u ? true : (err = "duo: number of layers or slots", false);
}
// +skip, after join_small: slot 0 decides about slots 1 and 2, slot 1 about slot 2; their costly launches and all exchanges get the stop word.
// Embed, norm, silu and the small product of a skipped slot still run, on the row of token 0, into buffers that nobody reads then.
inline bool gate_slots(std::vector<DraftLaunch>& v, const DraftEnv& e, bool wide, std::string& err) {
    const uint64_t stop = e.status + kDraftStopAt; uint32_t slot = 0, gated = 0; uint64_t conf0 = 0;
    const auto gate = [&](DraftLaunch& l, const char* to, auto a) {
        if (l.ka.size() != sizeof a) return false;
        std::memcpy(&a, l.ka.data(), sizeof a); DraftGatedKA<decltype(a)> g{a, stop, slot, 0};
        l.kernel = to, l.ka.resize(sizeof g), std::memcpy(l.ka.data(), &g, sizeof g), ++gated; return true;
    };
    size_t at = 0; while (at < v.size() && v[at].kernel != "vj_hy41_draft_bound_conf") ++at;
    for (; at < v.size(); ++at) {
        DraftLaunch& l = v[at]; bool ok = true;
        if (l.kernel == "vj_hy41_draft_bound_conf") {
            DraftStopKA k{}; if (l.ka.size() != sizeof k.a) return err = "skip: bounds", false;
            std::memcpy(&k.a, l.ka.data(), sizeof k.a); if (!slot) conf0 = k.a.c.c;
            if (k.a.c.c != conf0 + slot * 4ull) return err = "skip: place of a confidence", false;
            k.stop = stop, k.picked = e.picked, k.limit = e.limit, k.slot = slot;
            l.kernel = wide ? "vj_hy41_draft_bound_wide" : "vj_hy41_draft_bound_stop", l.ka.resize(sizeof k), std::memcpy(l.ka.data(), &k, sizeof k);
        } else if (l.kernel == "vj_hy41_draft_pick_cell") {
            DraftPickKA k; std::memcpy(&k, l.ka.data(), sizeof k); if (k.slot != slot) return err = "skip: slots out of order", false;
            if (slot) ok = gate(l, "vj_hy41_draft_pick_cell_s", DraftPickKA{});
            ++slot;
        } else if (slot) {
            if (l.kernel == "vj_hy41_draft_q8w16_1") ok = gate(l, "vj_hy41_draft_q8w16_s", RowsQ8sKA{});
            else if (l.kernel == "vj_hy41_draft_hs_pick") ok = gate(l, "vj_hy41_draft_hs_pick_s", HsPickKA{});
            else if (l.kernel == "vj_hy41_draft_ar_cell") ok = gate(l, "vj_hy41_draft_ar_cell_s", DraftSumKA{});
        }
        if (!ok) return err = "skip: arguments of " + l.kernel, false;
    }
    return slot == kDraftSlots && gated == 4u * (kDraftSlots - 1u) ? true : (err = "skip: number of slots or launches", false);
}
// The complete ordered launch list of one step for all three cards. progs[c] belongs to card c.
inline bool build_launches(const std::vector<DraftProgram>& progs, const ArmSw& sw,
                           const std::array<DraftEnv, kCards>& env, uint32_t bonus,
                           uint32_t& tag_next, bool stamped, LaunchPlan& out, std::string& err) {
    if (progs.size() != kCards) return err = "programs per card", false;
    for (uint32_t c = 0; c < kCards; ++c) out.l[c].clear();
    out.marks = 0;
    const size_t nops = progs[0].ops.size();
    int cur_slot = -1; bool in_tail = false;
    for (uint32_t c = 0; c < kCards; ++c) {
        if (progs[c].ops.size() != nops) return err = "op count differs between cards", false;
        const DraftCopyKA cp{env[c].emb_work, env[c].emb_init, uint32_t(sw.block_rows() * kDim), 0};
        if (!cp.dst || !cp.src) return err = "zero copy buffer", false;
        add_launch(out.l[c], "vj_hy41_draft_copy", (cp.words + 255u) / 256u, 256, cp);
    }
    for (size_t j = 0; j < nops; ++j) {
        const DraftOp& o0 = progs[0].ops[j];
        for (uint32_t c = 1; c < kCards; ++c) {
            const DraftOp& oc = progs[c].ops[j];
            if (std::strcmp(o0.name, oc.name) || variant_of(o0.args) != variant_of(oc.args))
                return err = "op list differs between cards at " + std::to_string(j), false;
        }
        if (auto* eb = std::get_if<EmbedKA>(&o0.args)) { cur_slot = int(eb->slot); in_tail = true; }
        if (in_tail && cur_slot >= int(sw.drafts())) continue;   // first three slots only; prefix is identical
        const bool coll = std::holds_alternative<SumKA>(o0.args) || std::holds_alternative<PickKA>(o0.args);
        uint32_t tag = 0;
        if (coll) { if (tag_next > 65000u) return err = "exchange tags exhausted", false; tag = tag_next++; }
        if (const SumKA* sum = std::get_if<SumKA>(&o0.args); sw.site && sum && !sum->scale) {        // with the norm that follows
            if (j + 1u >= nops || (tag >> 16)) return err = "site: no norm behind a sum, or tag", false;
            for (uint32_t c = 0; c < kCards; ++c) {
                const SumKA& x = std::get<SumKA>(progs[c].ops[j].args); const DraftArgs& next = progs[c].ops[j + 1u].args;
                if (x.n != kDraftSiteRows * kDim || x.scale || next.index() != progs[0].ops[j + 1u].args.index()) return err = "site: shape of a sum", false;
                DraftSiteKA k{}; k.x = x.values;
                if (auto* f = std::get_if<NormFKA>(&next)) {
                    if (f->x != x.values || f->n != kDim || f->M != kDraftSiteRows) return err = "site: norm of another buffer", false;
                    k.residual = k.residual_out = f->residual, k.w_post = f->w_post, k.w_next = f->w_mlp, k.out = f->out;
                } else if (auto* g = std::get_if<NormKA>(&next)) {
                    if (g->x != x.values || !g->add || g->n != kDim || g->M != kDraftSiteRows || (g->sum_out && g->sum_out != g->add)) return err = "site: norm of another buffer", false;
                    k.residual = g->add, k.residual_out = g->sum_out, k.w_next = g->w, k.out = g->out;
                } else return err = "site: no norm behind a sum", false;
                k.status = env[c].status, k.rows = kDraftSiteRows, k.tag = tag, k.card = c;
                for (uint32_t p = 0; p < kCards; ++p) if (p != c) k.tx[p] = draft_site_addr(env[p].inbox, c, tag & 1u), k.rx[p] = draft_site_addr(env[c].inbox, p, tag & 1u);
                add_launch(out.l[c], "vj_hy41_draft_site", kDraftSiteGroups, kDraftSiteThreads, k);
            }
            ++j;
            continue;
        }
        for (uint32_t c = 0; c < kCards; ++c) {
            const DraftOp& op = progs[c].ops[j];
            const DraftArgs& args = op.args;
            std::vector<DraftLaunch>& dl = out.l[c];
            if (auto* a = std::get_if<NormKA>(&args)) add_launch(dl, sw.normv ? "vj_hy41_draft_normv" : "vj_hy41_draft_norm", op.groups, 256, *a);
            else if (auto* a = std::get_if<NormSKA>(&args)) add_launch(dl, sw.normv ? "vj_hy41_draft_normSv" : "vj_hy41_draft_normS", op.groups, 256, *a);
            else if (auto* a = std::get_if<NormFKA>(&args)) add_launch(dl, sw.normv ? "vj_hy41_draft_normFv" : "vj_hy41_draft_normF", op.groups, 256, *a);
            else if (auto* a = std::get_if<DenseSetKA>(&args)) {
                if (sw.rows && a->M == sw.rows) {
                    if (a->cols % 256u) return err = "few-row product cols", false;
                    const std::string mm = "vj_hy41_draft_mm" + std::to_string(sw.rows);
                    if (sw.s4) add_launch(dl, (mm + "lS4").c_str(), op.groups * 4u, 256, *a);
                    else if (a->cols % 512u == 0u) add_launch(dl, (mm + "l8p").c_str(), op.groups, 512, *a);
                    else add_launch(dl, (mm + "l").c_str(), op.groups, 256, *a);
                } else if (!std::strcmp(op.name, "vj_hy41_draft_mm7") && sw.s4 && a->cols % 256u == 0u) {
                    add_launch(dl, "vj_hy41_draft_mm7lS4", op.groups * 4u, 256, *a);
                } else if (!std::strcmp(op.name, "vj_hy41_draft_mm1") && sw.s4 && a->cols % 256u == 0u) {
                    add_launch(dl, "vj_hy41_draft_mm1lS4", op.groups * 4u, 256, *a);
                } else if (!std::strcmp(op.name, "vj_hy41_draft_mm7") && sw.r2 && a->cols % 1024u == 0u) {
                    add_launch(dl, "vj_hy41_draft_mm7l8r2", op.groups, 512, *a);
                } else if (!std::strcmp(op.name, "vj_hy41_draft_mm1") && sw.r2 && a->cols % 1024u == 0u) {
                    add_launch(dl, "vj_hy41_draft_mm1l8r2", op.groups, 512, *a);
                } else if (!std::strcmp(op.name, "vj_hy41_draft_mm7") && sw.r16) {
                    add_launch(dl, "vj_hy41_draft_mm7r16", op.groups * 4u, 256, *a);
                } else if (!std::strcmp(op.name, "vj_hy41_draft_mm1") && sw.r16) {
                    add_launch(dl, "vj_hy41_draft_mm1r16", op.groups * 4u, 256, *a);
                } else if (!std::strcmp(op.name, "vj_hy41_draft_mm7") && sw.mm7l8 && a->cols % 512u == 0u) {
                    add_launch(dl, sw.mm7l8p ? "vj_hy41_draft_mm7l8p" : "vj_hy41_draft_mm7l8", op.groups, 512, *a);
                } else if (!std::strcmp(op.name, "vj_hy41_draft_mm7") && sw.mm7l) {
                    if (a->cols % 256u) return err = "mm7l cols not multiple of 256", false;
                    add_launch(dl, "vj_hy41_draft_mm7l", op.groups, 256, *a);
                } else if (!std::strcmp(op.name, "vj_hy41_draft_mm7") && sw.mm8) {
                    if (a->cols % 64u) return err = "mm7w cols not multiple of 64", false;
                    add_launch(dl, "vj_hy41_draft_mm7w", op.groups, 512, *a);
                } else if (!std::strcmp(op.name, "vj_hy41_draft_mm1") && sw.mm1l8 && a->cols % 512u == 0u) {
                    add_launch(dl, "vj_hy41_draft_mm1l8", op.groups, 512, *a);
                } else if (!std::strcmp(op.name, "vj_hy41_draft_mm1") && sw.mm1l) {
                    if (a->cols % 256u) return err = "mm1l cols not multiple of 256", false;
                    add_launch(dl, "vj_hy41_draft_mm1l", op.groups, 256, *a);
                } else add_launch(dl, op.name, op.groups, 256, *a);
            }
            else if (auto* a = std::get_if<HsRowsKA>(&args)) add_launch(dl, "vj_hy41_draft_hs_rows3", op.groups, 512, *a);
            else if (auto* a = std::get_if<HsBoundKA>(&args)) add_launch(dl, "vj_hy41_draft_hs_bound", op.groups, 256, *a);
            else if (auto* a = std::get_if<HsPickKA>(&args)) add_launch(dl, "vj_hy41_draft_hs_pick", op.groups, 256, *a);
            else if (auto* a = std::get_if<RowsQ8sKA>(&args)) {
                std::string kn; uint32_t threads = 0;
                if (!sw.q8 || !q8_kernel(*a, kn, threads)) return err = "Q8 product shape", false;
                add_launch(dl, kn.c_str(), op.groups, threads, *a);
            }
            else if (auto* a = std::get_if<SiluKA>(&args)) add_launch(dl, "vj_hy41_draft_silu", op.groups, 256, *a);
            else if (auto* a = std::get_if<FuseKA>(&args)) add_launch(dl, "vj_hy41_draft_fuse", op.groups, 256, *a);
            else if (auto* a = std::get_if<HeadKA>(&args)) {
                if (sw.head2) add_launch(dl, "vj_hy41_draft_head2", op.groups * 4u, 256, *a);
                else if (sw.head3) add_launch(dl, "vj_hy41_draft_head3", op.groups, 256, *a);
                else if (sw.headp) add_launch(dl, "vj_hy41_draft_headp", op.groups, 256, *a);
                else add_launch(dl, "vj_hy41_draft_head", op.groups, 256, *a);
            }
            else if (auto* a = std::get_if<ConfKA>(&args)) add_launch(dl, "vj_hy41_draft_conf", op.groups, 256, *a);
            else if (auto* a = std::get_if<AppendKA>(&args)) add_launch(dl, "vj_hy41_draft_append", op.groups, 256, *a);
            else if (auto* a = std::get_if<AttnDKA>(&args)) {
                if (sw.rows) {
                    const auto nm = [&](const char* k) { return "vj_hy41_draft_" + std::string(k) + "_r" + std::to_string(sw.rows); };
                    const uint32_t hsum = draft_hsum(sw.rows);
                    const bool hs = sw.hshare && a->n_pools >= kDraftAttnHPools;
                    if (a->M != sw.rows) return err = "attention rows", false;
                    add_launch(dl, nm("q").c_str(), a->nh * 32u, 256, *a);
                    if (hs) add_launch(dl, nm("scoreH").c_str(), ((a->nh + kDraftAttnHScore - 1u) / kDraftAttnHScore) * ((a->n_pools + 3u) / 4u), 256, *a);
                    else add_launch(dl, nm("score").c_str(), a->nh * ((a->n_pools + 3u) / 4u), 256, *a);
                    add_launch(dl, nm("softmax").c_str(), a->nh * sw.rows, 256, *a);
                    if (hs) add_launch(dl, nm("sum4H").c_str(), ((a->nh + hsum - 1u) / hsum) * 32u, 256, *a);
                    else add_launch(dl, nm("sum4").c_str(), a->nh * 32u, 256, *a);
                    add_launch(dl, nm("value").c_str(), a->nh * 16u, 256, *a);
                } else if (!std::strcmp(op.name, "vj_hy41_draft_attn7") && sw.split) {
                    add_launch(dl, "vj_hy41_draft_q", a->nh * 32u, 256, *a);
                    if (sw.attn2) {
                        const bool hs = sw.hshare && a->n_pools >= kDraftAttnHPools;
                        if (hs) add_launch(dl, "vj_hy41_draft_scoreH", ((a->nh + kDraftAttnHScore - 1u) / kDraftAttnHScore) * ((a->n_pools + 3u) / 4u), 256, *a);
                        else if (sw.oldscore) add_launch(dl, "vj_hy41_draft_score", a->nh * ((a->n_pools + 3u) / 4u), 256, *a);
                        else add_launch(dl, "vj_hy41_draft_score2", a->nh * ((a->n_pools + 31u) / 32u), 256, *a);
                        add_launch(dl, "vj_hy41_draft_softmax", a->nh * 7u, 256, *a);
                        if (sw.sum4) {
                            if (hs) add_launch(dl, "vj_hy41_draft_sum4H", ((a->nh + kDraftAttnHSum - 1u) / kDraftAttnHSum) * 32u, 256, *a);
                            else add_launch(dl, "vj_hy41_draft_sum4", a->nh * 32u, 256, *a);
                        }
                        else if (sw.sum3) add_launch(dl, "vj_hy41_draft_sum3", a->nh * 64u, 256, *a);
                        else add_launch(dl, "vj_hy41_draft_sum2", a->nh * 16u, 256, *a);
                    } else {
                        add_launch(dl, "vj_hy41_draft_score", a->nh * ((a->n_pools + 3u) / 4u), 256, *a);
                        add_launch(dl, "vj_hy41_draft_softmax", a->nh * 7u, 256, *a);
                        add_launch(dl, "vj_hy41_draft_sum", a->nh * 7u * 16u, 256, *a);
                    }
                    add_launch(dl, "vj_hy41_draft_value", a->nh * 16u, 256, *a);
                } else add_launch(dl, op.name, op.groups, 256, *a);
            }
            else if (auto* a = std::get_if<DenseKA>(&args)) {
                const char* kn = op.name;
                if (!std::strcmp(op.name, "vj_hy41_draft_shared2")) {
                    if (sw.shlds) kn = sw.rows == 2u ? "vj_hy41_draft_shlds2_r2" : sw.rows == 3u ? "vj_hy41_draft_shlds2_r3" : sw.rows == 4u ? "vj_hy41_draft_shlds2_r4" : "vj_hy41_draft_shlds2";
                    else if (sw.dpp) kn = "vj_hy41_draft_dpp2";
                }
                add_launch(dl, kn, op.groups, 256, *a);
            }
            else if (auto* a = std::get_if<SumKA>(&args)) {
                DraftSumKA k{};
                k.values = a->values; k.scale = a->scale; k.n = a->n; k.tag = tag; k.card = c; k.status = env[c].status;
                const uint32_t bank = tag & 1u;
                for (uint32_t p = 0; p < kCards; ++p) if (p != c) {
                    k.tx[p] = sw.lines ? draft_line_addr(env[p].inbox, c, bank, 0u) : draft_cell_addr(env[p].inbox, c, bank, 0u);
                    k.rx[p] = sw.lines ? draft_line_addr(env[c].inbox, p, bank, 0u) : draft_cell_addr(env[c].inbox, p, bank, 0u);
                }
                if (sw.lines) {
                    const uint32_t lines = (k.n + kDraftLineValues - 1u) / kDraftLineValues;
                    add_launch(dl, "vj_hy41_draft_ar", (lines + 63u) / 64u, 256, k);
                } else add_launch(dl, "vj_hy41_draft_ar_cell", ((k.n + 2u) / 3u + 255u) / 256u, 256, k);
            }
            else if (auto* a = std::get_if<PickKA>(&args)) {
                DraftPickKA k{};
                k.parts = a->parts; k.picked = env[c].picked; k.count = sw.head2 ? a->count * 4u : a->count; k.slot = a->slot; k.tag = tag; k.card = c; k.status = env[c].status;
                const uint32_t bank = tag & 1u;
                for (uint32_t p = 0; p < kCards; ++p) if (p != c) {
                    k.tx[p] = sw.lines ? draft_line_addr(env[p].inbox, c, bank, 0u) : draft_cell_addr(env[p].inbox, c, bank, 0u);
                    k.rx[p] = sw.lines ? draft_line_addr(env[c].inbox, p, bank, 0u) : draft_cell_addr(env[c].inbox, p, bank, 0u);
                }
                if (sw.lines && sw.pickpar) add_launch(dl, "vj_hy41_draft_pickp", 1, 256, k);
                else add_launch(dl, sw.lines ? "vj_hy41_draft_pick" : "vj_hy41_draft_pick_cell", 1, 64, k);
            }
            else if (auto* a = std::get_if<EmbedKA>(&args)) {
                DraftEmbedKA k{a->dest, env[c].picked, env[c].embd, bonus, a->slot, 0, 0};
                add_launch(dl, "vj_hy41_draft_embed", kDim / 256u, 256, k);
            }
            else return err = std::string("unknown draft op ") + op.name, false;
        }
    }
    if (sw.duo) for (uint32_t c = 0; c < kCards; ++c) if (!join_small(out.l[c], env[c], err) || (sw.skip && !gate_slots(out.l[c], env[c], sw.wide, err))) return false;
    const size_t nl = out.l[0].size();
    for (uint32_t c = 1; c < kCards; ++c) if (out.l[c].size() != nl) return err = "launch count differs between cards", false;
    if (nl + 2u >= 512u) return err = "stamp buffer too small", false;
    if (stamped) {
        for (uint32_t c = 0; c < kCards; ++c) {
            std::vector<DraftLaunch> v;
            v.reserve(nl + 2u + nl);
            add_stamp(v, env[c].stamp, 0);
            add_stamp(v, env[c].stamp, 1);
            for (size_t i = 0; i < nl; ++i) {
                v.push_back(std::move(out.l[c][i]));
                add_stamp(v, env[c].stamp, uint32_t(i + 2));
            }
            out.l[c] = std::move(v);
        }
        out.marks = uint32_t(nl + 2);
    }
    return true;
}

inline bool in_alloc(const std::vector<DraftAlloc>& a, uint64_t p, uint64_t bytes, const std::string& what,
                     const DraftAlloc*& hit, std::string& err) {
    if (!p) return err = what + " is address 0", false;
    if (!bytes) { err = what + " zero byte range"; return false; }
    if (p + bytes < p) return err = what + " overflows", false;
    for (const auto& x : a) if (p >= x.lo && p + bytes <= x.hi) { hit = &x; return true; }
    char b[256];
    std::snprintf(b, sizeof b, "%s 0x%llx+%llu is outside card allocations", what.c_str(), (unsigned long long)p, (unsigned long long)bytes);
    return err = b, false;
}

// Checks the exact launch list of ONE card. ibx[c] is card c's inbox BO (mapped on every card).
inline bool check_launch_plan(uint32_t card, const LaunchPlan& plan,
                              const std::vector<DraftAlloc>& allocs,
                              const std::array<DraftAlloc, kCards>& ibx,
                              const DraftEnv& env,
                              uint64_t& addresses, uint32_t& launches, std::string& err) {
    if (card >= kCards) return err = "bad card", false;
    // Pool indices: every uploaded index value must lie below this card's cache capacity (pools of kPool
    // positions), and every cache allocation must cover the full `capacity` rows the attention reads.
    if (!env.pools || !env.np || env.np > kSelWidth || !env.capacity || env.capacity % kPool)
        return err = "pool list shape", false;
    const uint64_t cache_sz = uint64_t(env.capacity) * kKvRow * 2u;
    for (uint32_t i = 0; i < env.np; ++i) {
        const uint32_t p = env.pools[i];
        if (p >= env.capacity / kPool) {
            char b[160]; std::snprintf(b, sizeof b, "pool[%u]=%u outside cache capacity %u pools", i, p, env.capacity / kPool);
            return err = b, false;
        }
        if (i && p <= env.pools[i - 1]) {
            char b[160]; std::snprintf(b, sizeof b, "pool[%u]=%u not ascending after %u", i, p, env.pools[i - 1]);
            return err = b, false;
        }
        // implied tile extent in this card's cache: (p+1)*kPool*kKvRow*2 <= cache_sz
        if (uint64_t(p + 1u) * kPool * kKvRow * 2u > cache_sz) return err = "pool tile beyond cache capacity", false;
    }
    bool any_cache = false;
    for (const auto& a : allocs) if (a.name.rfind("cache[", 0) == 0) {
        any_cache = true;
        if (a.hi - a.lo < cache_sz) {
            char b[160]; std::snprintf(b, sizeof b, "cache allocation %s has %llu bytes, capacity needs %llu", a.name.c_str(),
                                       (unsigned long long)(a.hi - a.lo), (unsigned long long)cache_sz);
            return err = b, false;
        }
    }
    if (!any_cache) return err = "no cache allocation on card", false;
    auto chk = [&](uint64_t p, uint64_t bytes, const std::string& what) -> bool {
        const DraftAlloc* h = nullptr; ++addresses;
        return in_alloc(allocs, p, bytes, what, h, err);
    };
    auto opt = [&](uint64_t p, uint64_t bytes, const std::string& what) -> bool {
        if (!p) return true;
        return chk(p, bytes, what);
    };
    auto box = [&](uint32_t owner, uint64_t p, uint64_t bytes, const std::string& what) -> bool {
        if (!p) return err = what + " is address 0", false;
        ++addresses;
        if (p + bytes < p) return err = what + " overflows", false;
        if (p >= ibx[owner].lo && p + bytes <= ibx[owner].hi) return true;
        char b[256];
        std::snprintf(b, sizeof b, "%s 0x%llx+%llu outside inbox of card %u", what.c_str(), (unsigned long long)p, (unsigned long long)bytes, owner);
        return err = b, false;
    };
    for (const DraftLaunch& l : plan.l[card]) {
        ++launches;
        if (l.ka.empty()) return err = l.kernel + ": empty kernargs", false;
        const size_t kl = l.kernel.size();
        const uint32_t few = kl > 3 && l.kernel[kl - 3] == '_' && l.kernel[kl - 2] == 'r' ? uint32_t(l.kernel[kl - 1] - '0') : 0u;
        const std::string base = few ? l.kernel.substr(0, kl - 3) : l.kernel;   // the twins for 2 to 4 rows take the same arguments
        // products of 2 to 4 rows without s4: mm3l8p, mm3l
        const bool is_l8p = kl == 20 && !l.kernel.compare(17, 3, "l8p");
        const bool few_mm = !l.kernel.compare(0, 16, "vj_hy41_draft_mm") && kl > 17 && l.kernel[16] >= '2' && l.kernel[16] <= '4' && (is_l8p || (kl == 18 && l.kernel[17] == 'l'));
        const auto is = [&](const char* n) { return base == n; };
        const auto size_ok = [&](size_t s) { if (l.ka.size() != s) { err = l.kernel + ": kernarg size mismatch"; return false; } return true; };
        if (is("vj_hy41_draft_copy")) {
            if (!size_ok(sizeof(DraftCopyKA))) return false;
            DraftCopyKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            if (!a.words || a.words > (1u << 22)) return err = "copy words", false;
            if (!chk(a.dst, uint64_t(a.words) * 4u, "copy dst") || !chk(a.src, uint64_t(a.words) * 4u, "copy src")) return false;
        } else if (is("vj_kfd_stamp_realtime")) {
            if (!size_ok(sizeof(StampKA))) return false;
            StampKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            if (a.idx >= 512u) return err = "stamp index", false;
            if (!chk(a.dst, uint64_t(a.idx + 1u) * 8u, "stamp dst")) return false;
        } else if (is("vj_hy41_draft_norm") || is("vj_hy41_draft_normv")) {
            if (!size_ok(sizeof(NormKA))) return false;
            NormKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            const uint64_t sz = uint64_t(a.M) * a.n * 4u;
            if (!a.n || !a.M) return err = "norm shape", false;
            if (is("vj_hy41_draft_normv") && ((a.n & 3u) || (a.x & 15u) || (a.w & 15u) || (a.out & 15u) ||
                (a.add && (a.add & 15u)) || (a.sum_out && (a.sum_out & 15u))))
                return err = "normv alignment/width", false;
            if (!chk(a.x, sz, "norm x") || !opt(a.add, sz, "norm add") || !chk(a.w, uint64_t(a.n) * 4u, "norm w") ||
                !chk(a.out, sz, "norm out") || !opt(a.sum_out, sz, "norm sum_out")) return false;
        } else if (is("vj_hy41_draft_normS") || is("vj_hy41_draft_normSv")) {
            if (!size_ok(sizeof(NormSKA))) return false;
            NormSKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            if (!a.n || !a.M || a.out_stride < a.n) return err = "normS shape", false;
            if (is("vj_hy41_draft_normSv") && ((a.n & 3u) || (a.out_stride & 3u) || (a.x & 15u) || (a.w & 15u) || (a.out & 15u)))
                return err = "normSv alignment/width", false;
            if (!chk(a.x, uint64_t(a.M) * a.n * 4u, "normS x") || !chk(a.w, uint64_t(a.n) * 4u, "normS w") ||
                !chk(a.out, uint64_t(a.M) * a.out_stride * 4u, "normS out")) return false;
        } else if (is("vj_hy41_draft_normF") || is("vj_hy41_draft_normFv")) {
            if (!size_ok(sizeof(NormFKA))) return false;
            NormFKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            if (!a.n || !a.M) return err = "normF shape", false;
            const uint64_t sz = uint64_t(a.M) * a.n * 4u;
            if (is("vj_hy41_draft_normFv") && ((a.n & 3u) || (a.x & 15u) || (a.residual & 15u) || (a.w_post & 15u) ||
                (a.w_mlp & 15u) || (a.out & 15u))) return err = "normFv alignment/width", false;
            if (!chk(a.x, sz, "normF x") || !chk(a.residual, sz, "normF residual") ||
                !chk(a.w_post, uint64_t(a.n) * 4u, "normF w_post") || !chk(a.w_mlp, uint64_t(a.n) * 4u, "normF w_mlp") ||
                !chk(a.out, sz, "normF out")) return false;
        } else if (is("vj_hy41_draft_silu")) {
            if (!size_ok(sizeof(SiluKA))) return false;
            SiluKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            const uint64_t sz = uint64_t(a.n) * 4u;
            if (!chk(a.g, sz, "silu g") || !chk(a.u, sz, "silu u") || !chk(a.a, sz, "silu a")) return false;
        } else if (is("vj_hy41_draft_fuse")) {
            if (!size_ok(sizeof(FuseKA))) return false;
            FuseKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            if (!chk(a.e, 3ull * kDim * 4u, "fuse e") || !chk(a.f, kDim * 4u, "fuse f") ||
                !chk(a.gate0, kDim * 4u, "fuse gate0") || !chk(a.gate1, kDim * 4u, "fuse gate1") || !chk(a.gate2, kDim * 4u, "fuse gate2")) return false;
        } else if (is("vj_hy41_draft_head") || is("vj_hy41_draft_head2") || is("vj_hy41_draft_head3") || is("vj_hy41_draft_headp")) {
            if (!size_ok(sizeof(HeadKA))) return false;
            HeadKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            if (!a.nvocab || a.nvocab > kVocab) return err = "head nvocab", false;
            if (!chk(a.base, uint64_t(a.nvocab) * 4u, "head base") || !chk(a.out, uint64_t(a.nvocab) * kLcRank * 2u, "head out") ||
                !chk(a.low, kLcRank * 4u, "head low") || !chk(a.part, uint64_t(l.groups) * sizeof(Best), "head part")) return false;
        } else if (is("vj_hy41_draft_conf")) {
            if (!size_ok(sizeof(ConfKA))) return false;
            ConfKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            if (!chk(a.w, uint64_t(kDim + kLcRank) * 4u, "conf w") || !chk(a.b, 4u, "conf b") || !chk(a.h, kDim * 4u, "conf h") ||
                !chk(a.low, kLcRank * 4u, "conf low") || !chk(a.c, 4u, "conf c")) return false;
        } else if (few_mm || is("vj_hy41_draft_mm1") || is("vj_hy41_draft_mm7") || is("vj_hy41_draft_mm7w") ||
                   is("vj_hy41_draft_mm7l") || is("vj_hy41_draft_mm1l") ||
                   is("vj_hy41_draft_mm7l8") || is("vj_hy41_draft_mm1l8") || is("vj_hy41_draft_mm7l8p") || is("vj_hy41_draft_mm7r16") || is("vj_hy41_draft_mm1r16") || is("vj_hy41_draft_mm7l8r2") || is("vj_hy41_draft_mm1l8r2") || is("vj_hy41_draft_mm7lS4") || is("vj_hy41_draft_mm2lS4") || is("vj_hy41_draft_mm3lS4") || is("vj_hy41_draft_mm4lS4") || is("vj_hy41_draft_mm1lS4")) {
            if (!size_ok(sizeof(DenseSetKA))) return false;
            DenseSetKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            if (!a.M || a.M > kMaxM || !a.cols || !a.n_segs || a.n_segs > kMaxSegs) return err = "mm shape", false;
            if (is("vj_hy41_draft_mm7w") && a.cols % 64u) return err = "mm7w cols", false;
            if (is("vj_hy41_draft_mm7w") && (l.block != 512 || a.M != 7)) return err = "mm7w shape", false;
            if (few_mm && (a.M != uint32_t(l.kernel[16] - '0') || (is_l8p ? l.block != 512 || a.cols % 512u : l.block != 256 || a.cols % 256u))) return err = "few-row product shape", false;
            if ((is("vj_hy41_draft_mm7l") || is("vj_hy41_draft_mm1l")) &&
                (a.cols % 256u || a.M != (is("vj_hy41_draft_mm7l") ? 7u : 1u)))
                return err = "lds product shape", false;
            if ((is("vj_hy41_draft_mm7l8") || is("vj_hy41_draft_mm1l8") || is("vj_hy41_draft_mm7l8p")) &&
                (l.block != 512 || a.cols % 512u || a.M != ((is("vj_hy41_draft_mm7l8") || is("vj_hy41_draft_mm7l8p")) ? 7u : 1u)))
                return err = "lds8 product shape", false;
            if ((is("vj_hy41_draft_mm7l8r2") || is("vj_hy41_draft_mm1l8r2")) &&
                (l.block != 512 || a.cols % 1024u || a.M != (is("vj_hy41_draft_mm7l8r2") ? 7u : 1u)))
                return err = "r2 product shape", false;
            if ((is("vj_hy41_draft_mm7r16") || is("vj_hy41_draft_mm1r16")) &&
                (l.block != 256 || a.cols % 128u || a.M != (is("vj_hy41_draft_mm7r16") ? 7u : 1u)))
                return err = "r16 product shape", false;
            if (!chk(a.x, uint64_t(a.M) * a.x_stride * 4u, "mm x")) return false;
            for (uint32_t i = 0; i < a.n_segs; ++i) {
                const DenseSeg& s = a.seg[i];
                if (!s.rows || s.rows % 64u || s.fmt != kBF16 || s.y_stride < s.rows) return err = "mm seg", false;
                if ((is("vj_hy41_draft_mm7lS4") || is("vj_hy41_draft_mm2lS4") || is("vj_hy41_draft_mm3lS4") || is("vj_hy41_draft_mm4lS4") || is("vj_hy41_draft_mm1lS4")) &&
                    (l.block != 256 || a.cols % 256u || a.M != (is("vj_hy41_draft_mm7lS4") ? 7u : is("vj_hy41_draft_mm1lS4") ? 1u : uint32_t(l.kernel[16] - '0'))))
                    return err = "S4 product shape", false;
                if (!chk(s.w, uint64_t(s.rows) * a.cols * 2u, "mm w") || !chk(s.y, uint64_t(a.M) * s.y_stride * 4u, "mm y")) return false;
                if (s.d && !chk(s.d, uint64_t(4) * a.M * s.rows * 4u, "mm partial")) return false;
                if ((is("vj_hy41_draft_mm7lS4") || is("vj_hy41_draft_mm2lS4") || is("vj_hy41_draft_mm3lS4") || is("vj_hy41_draft_mm4lS4") || is("vj_hy41_draft_mm1lS4"))) {
                    const uint64_t ctr = uint64_t(s.rows_per_group) | (uint64_t(s.act) << 32);
                    if (!ctr || !chk(ctr, uint64_t(s.rows / 64u) * 4u, "mm counter")) return false;
                }
            }
        } else if (is("vj_hy41_draft_hs_rows3")) {
            if (!size_ok(sizeof(HsRowsKA))) return false;
            HsRowsKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            if (a.rows != vocab_range(card).count || a.rows % 64u || l.groups != a.rows / 64u || l.block != 512) return err = "hs rows shape", false;
            if (!chk(a.q, uint64_t(a.rows / 64u) * kHeadTile, "hs int8") || !chk(a.x, 3u * kDim * 4u, "hs x") || !chk(a.y, 3ull * a.rows * 4u, "hs y")) return false;
        } else if (is("vj_hy41_draft_hs_bound")) {
            if (!size_ok(sizeof(HsBoundKA))) return false;
            HsBoundKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            if (a.rows != vocab_range(card).count || a.rows % 64u || l.groups != (a.rows + kHsRowsPerGroup - 1u) / kHsRowsPerGroup || l.block != 256) return err = "hs bound shape", false;
            if (!chk(a.q, uint64_t(a.rows / 64u) * kHeadTile, "hs bounds") || !chk(a.a, a.rows * 4ull, "hs sums") || !chk(a.out, a.rows * 2ull * kLcRank, "hs out_proj") || !chk(a.low, kLcRank * 4u, "hs low") ||
                !chk(a.x, kDim * 4u, "hs hidden") || !chk(a.c, a.rows * 4ull, "hs correction") || !chk(a.hi, a.rows * 4ull, "hs upper") || !chk(a.thr, l.groups * 4ull, "hs thresholds")) return false;
        } else if (is("vj_hy41_draft_hs_pick")) {
            if (!size_ok(sizeof(HsPickKA))) return false;
            HsPickKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            const auto vr = vocab_range(card);
            if (a.rows != vr.count || a.first != vr.begin || l.groups != kHsPickGroups || l.block != 256) return err = "hs pick shape", false;
            if (!chk(a.w, uint64_t(a.rows) * kDim * 2u, "hs output") || !chk(a.x, kDim * 4u, "hs hidden") || !chk(a.c, a.rows * 4ull, "hs correction") || !chk(a.hi, a.rows * 4ull, "hs upper") ||
                !chk(a.thr, (a.rows + kHsRowsPerGroup - 1u) / kHsRowsPerGroup * 4ull, "hs thresholds") || !chk(a.part, kHsPickGroups * 8ull, "hs part")) return false;
        } else if (l.kernel.rfind("vj_hy41_draft_q8w", 0) == 0 && !is("vj_hy41_draft_q8w16_s")) {
            if (!size_ok(sizeof(RowsQ8sKA))) return false;
            RowsQ8sKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            std::string kn; uint32_t threads = 0, wg = 0;
            if (!q8_kernel(a, kn, threads) || kn != l.kernel || threads != l.block) return err = "Q8 kernel name", false;
            const uint32_t W = threads / 64u;
            if (!a.nseg || a.nseg > 4u || !a.recs || a.q != a.recs / W || a.rem != a.recs % W) return err = "Q8 shape", false;
            if (a.pad > 1u && a.x_step != a.recs * 64u) return err = "Q8 activation step", false;
            if (!chk(a.x, (uint64_t(a.pad - 1u) * a.x_step + a.recs * 64u) * 4u, "q8 x")) return false;
            for (uint32_t i = 0; i < 4u; ++i) {
                if (i >= a.nseg) { if (a.wg_end[i] != 0xffffffffu) return err = "Q8 segment end", false; continue; }
                if (a.wg_end[i] <= wg || a.wg_end[i] > l.groups) return err = "Q8 segment end", false;
                const uint32_t tiles = a.wg_end[i] - wg; wg = a.wg_end[i];
                if (a.y_step[i] < tiles * 64u) return err = "Q8 output step", false;
                if (!chk(a.w[i], uint64_t(tiles) * a.recs * kQ8sRec, "q8 w") || !chk(a.y[i], (uint64_t(a.pad - 1u) * a.y_step[i] + tiles * 64u) * 4u, "q8 y")) return false;
            }
            if (wg != l.groups) return err = "Q8 groups", false;
        } else if (is("vj_hy41_draft_append")) {
            if (!size_ok(sizeof(AppendKA))) return false;
            AppendKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            if (!a.M || a.M > kMaxDrafts) return err = "append M", false;
            if (a.anchor + a.M > kMirrored) return err = "append anchor beyond mirrored cache", false;
            if (!a.anchor || a.anchor + a.M > env.capacity) return err = "append anchor beyond cache capacity", false;
            const uint64_t last = sparse_at(a.anchor + a.M - 1u, kKvRow - 1u) + 1u;
            // sparse_at() is the physical tiled mask slot; the cache holds ceil(capacity/4)*4*KvRow halves.
            if (!chk(a.cache, last * 2u, "append cache") || !chk(a.kv, uint64_t(a.M) * kKvRow * 4u, "append kv") ||
                !chk(a.kv_norm, kKvRank * 4u, "append kv_norm") || !chk(a.rope, uint64_t(a.M) * kRot * 4u, "append rope")) return false;
        } else if (is("vj_hy41_draft_attn7") || is("vj_hy41_draft_q") || is("vj_hy41_draft_score") || is("vj_hy41_draft_scoreH") ||
                   is("vj_hy41_draft_softmax") || is("vj_hy41_draft_sum") || is("vj_hy41_draft_value") ||
                   is("vj_hy41_draft_score2") || is("vj_hy41_draft_sum2") || is("vj_hy41_draft_sum3") || is("vj_hy41_draft_sum4") || is("vj_hy41_draft_sum4H")) {
            if (!size_ok(sizeof(AttnDKA))) return false;
            AttnDKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            if (!a.M || a.M > kMaxDrafts || !a.nh || a.nh * kHeadDim > kMaxValueCols || !a.n_pools || a.n_pools > kSelWidth)
                return err = "attn shape", false;
            if (a.n_pools != env.np) return err = "attn n_pools differs from uploaded pool count", false;
            if (a.M != (few ? few : 7u)) return err = "attn rows", false;
            const uint32_t hsum = draft_hsum(a.M);
            if (is("vj_hy41_draft_scoreH")) {
                const uint64_t g = uint64_t((a.nh + kDraftAttnHScore - 1u) / kDraftAttnHScore) * ((a.n_pools + 3u) / 4u);
                if (l.block != 256 || l.groups != g) return err = "scoreH grid", false;
            } else if (is("vj_hy41_draft_sum4H")) {
                const uint64_t g = uint64_t((a.nh + hsum - 1u) / hsum) * 32u;
                if (l.block != 256 || l.groups != g) return err = "sum4H grid", false;
            }
            const uint64_t m = a.M, nh = a.nh, np = a.n_pools;
            if (!chk(a.cache, uint64_t(env.capacity) * kKvRow * 2u, "attn cache") ||
                !chk(a.pools, np * 4u, "attn pools") || !chk(a.q, m * nh * kHeadDim * 4u, "attn q") ||
                !chk(a.k_b, nh * kKvRank * kNope * 2u, "attn k_b") || !chk(a.v_b, nh * kHeadDim * kKvRank * 2u, "attn v_b") ||
                !chk(a.sinks, nh * 4u, "attn sinks") || !chk(a.rope, m * kRot * 4u, "attn rope") ||
                !chk(a.gate, m * nh * kHeadDim * 4u, "attn gate") ||
                !chk(a.scores, nh * m * (4u * np + kKvRow) * 4u, "attn scores") ||
                !chk(a.o, m * nh * kHeadDim * 4u, "attn o")) return false;
        } else if (is("vj_hy41_draft_shared2") || is("vj_hy41_draft_shared4") || is("vj_hy41_draft_dpp2") || is("vj_hy41_draft_dpp4") || is("vj_hy41_draft_shlds2")) {
            if (!size_ok(sizeof(DenseKA))) return false;
            DenseKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            if (a.fmt != kBF16 || !a.rows || !a.cols || !a.M || a.M > kMaxM || a.x_stride < a.cols || a.y_stride < a.rows)
                return err = "shared shape", false;
            if (is("vj_hy41_draft_shlds2") && a.M != (few ? few : 7u)) return err = "shared rows", false;
            if (!chk(a.w, uint64_t(a.rows) * a.cols * 2u, "shared w") || !chk(a.x, uint64_t(a.M) * a.x_stride * 4u, "shared x") ||
                !chk(a.y, uint64_t(a.M) * a.y_stride * 4u, "shared y")) return false;
        } else if (is("vj_hy41_draft_start") || is("vj_hy41_draft_qa_append") || is("vj_hy41_draft_bound_conf")) {
            LaunchPlan parts; std::vector<DraftLaunch>& w = parts.l[card]; uint32_t groups = 0;
            if (is("vj_hy41_draft_start")) {
                if (!size_ok(sizeof(DraftStartKA))) return false;
                DraftStartKA a; std::memcpy(&a, l.ka.data(), sizeof a); groups = (a.copy.words + 255u) / 256u + 3u;
                add_launch(w, "vj_hy41_draft_copy", groups - 3u, 256, a.copy); for (const NormKA& n : a.n) add_launch(w, "vj_hy41_draft_normv", n.M, 256, n);
            } else if (is("vj_hy41_draft_qa_append")) {
                if (!size_ok(sizeof(DraftQaAppendKA))) return false;
                DraftQaAppendKA a; std::memcpy(&a, l.ka.data(), sizeof a); groups = a.n.M + a.a.M;
                add_launch(w, "vj_hy41_draft_normv", a.n.M, 256, a.n), add_launch(w, "vj_hy41_draft_append", a.a.M, 256, a.a);
            } else {
                if (!size_ok(sizeof(DraftBoundConfKA))) return false;
                DraftBoundConfKA a; std::memcpy(&a, l.ka.data(), sizeof a); groups = (a.b.rows + kHsRowsPerGroup - 1u) / kHsRowsPerGroup + 1u;
                add_launch(w, "vj_hy41_draft_hs_bound", groups - 1u, 256, a.b), add_launch(w, "vj_hy41_draft_conf", 1, 256, a.c);
            }
            if (l.groups != groups || l.block != 256u) return err = "joined launch: grid", false;
            uint32_t none = 0; if (!check_launch_plan(card, parts, allocs, ibx, env, addresses, none, err)) return false;
        } else if (is("vj_hy41_draft_bound_stop") || is("vj_hy41_draft_bound_wide") || is("vj_hy41_draft_q8w16_s") || is("vj_hy41_draft_hs_pick_s") || is("vj_hy41_draft_ar_cell_s") || is("vj_hy41_draft_pick_cell_s")) {
            LaunchPlan parts; DraftLaunch w; uint64_t stop = 0; uint32_t slot = 0; w.groups = l.groups, w.block = l.block;      // checked as the launch that it stands for
            if (is("vj_hy41_draft_bound_stop") || is("vj_hy41_draft_bound_wide")) {
                if (!size_ok(sizeof(DraftStopKA))) return false;
                DraftStopKA a; std::memcpy(&a, l.ka.data(), sizeof a); stop = a.stop, slot = a.slot, w.kernel = "vj_hy41_draft_bound_conf", w.ka.assign(l.ka.begin(), l.ka.begin() + sizeof a.a);
                if (slot >= kDraftSlots || a.picked != env.picked || !(a.limit >= 0.0f && a.limit <= 1.0f)) return err = "skip: slot, tokens or limit", false;
                if (!chk(a.picked, kDraftSlots * 4u, "skip picked") || !chk(a.a.c.c - slot * 4ull, kDraftSlots * 4u, "skip confidences")) return false;
            } else {
                const size_t n = is("vj_hy41_draft_q8w16_s") ? sizeof(RowsQ8sKA) : is("vj_hy41_draft_hs_pick_s") ? sizeof(HsPickKA) : is("vj_hy41_draft_ar_cell_s") ? sizeof(DraftSumKA) : sizeof(DraftPickKA);
                if (!size_ok(n + 16u)) return false;
                std::memcpy(&stop, l.ka.data() + n, 8), std::memcpy(&slot, l.ka.data() + n + 8u, 4);
                w.kernel = is("vj_hy41_draft_q8w16_s") ? "vj_hy41_draft_q8w16_1" : l.kernel.substr(0, l.kernel.size() - 2u), w.ka.assign(l.ka.begin(), l.ka.begin() + n);
                if (!slot || slot >= kDraftSlots) return err = "skip: slot of a gated launch", false;
            }
            if (stop != env.status + kDraftStopAt || !chk(stop, 4u, "stop word")) return err = "skip: stop word lies elsewhere", false;
            parts.l[card].push_back(std::move(w));
            uint32_t none = 0; if (!check_launch_plan(card, parts, allocs, ibx, env, addresses, none, err)) return false;
        } else if (is("vj_hy41_draft_site")) {
            if (!size_ok(sizeof(DraftSiteKA))) return false;
            DraftSiteKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            const uint64_t all = uint64_t(kDraftSiteRows) * kDim * 4u;
            if (a.card != card || a.rows != kDraftSiteRows || !a.tag || a.tag >> 16 || l.groups != kDraftSiteGroups || l.block != kDraftSiteThreads) return err = "site shape", false;
            if ((a.x | a.residual | a.w_post | a.w_next | a.out | a.residual_out) & 15u) return err = "site alignment", false;
            if (a.residual_out && a.residual_out != a.residual) return err = "site residual", false;
            if (!chk(a.x, all, "site x") || !chk(a.residual, all, "site residual") || !opt(a.w_post, kDim * 4u, "site post norm") || !chk(a.w_next, kDim * 4u, "site next norm") || !chk(a.out, all, "site out") || !chk(a.status, 4u, "site status")) return false;
            for (uint32_t p = 0; p < kCards; ++p) {
                if (p == card) { if (a.tx[p] || a.rx[p]) return err = "site own lines", false; continue; }
                if (a.tx[p] != draft_site_addr(ibx[p].lo, card, a.tag & 1u) || a.rx[p] != draft_site_addr(ibx[card].lo, p, a.tag & 1u)) return err = "site lines lie elsewhere", false;
                if (!box(p, a.tx[p], kDraftSiteBytes, "site tx") || !box(card, a.rx[p], kDraftSiteBytes, "site rx")) return false;
            }
        } else if (is("vj_hy41_draft_ar") || is("vj_hy41_draft_ar_cell")) {
            if (!size_ok(sizeof(DraftSumKA))) return false;
            DraftSumKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            if (!a.n || a.n > kDraftSumValues || a.card != card) return err = "ar shape", false;
            const bool lines = is("vj_hy41_draft_ar");
            const uint32_t lines_n = (a.n + kDraftLineValues - 1u) / kDraftLineValues;
            const uint32_t cells = (a.n + 2u) / 3u;
            if (l.block != 256 || (lines ? uint64_t(l.groups) * 64u < lines_n : uint64_t(l.groups) * 256u < cells)) return err = "ar grid", false;
            if (!chk(a.values, uint64_t(a.n) * 4u, "ar values") || !opt(a.scale, 4u, "ar scale") || !chk(a.status, 4u, "ar status")) return false;
            for (uint32_t p = 0; p < kCards; ++p) {
                if (p == card) { if (a.tx[p] || a.rx[p]) return err = "ar own cell", false; continue; }
                if (lines ? ((a.tx[p] & 63u) || (a.rx[p] & 63u)) : ((a.tx[p] & 15u) || (a.rx[p] & 15u))) return err = "ar alignment", false;
                const uint64_t ext = lines ? uint64_t(lines_n) * kDraftLineBytes : uint64_t(cells) * 16u;
                if (!box(p, a.tx[p], ext, "ar tx") || !box(card, a.rx[p], ext, "ar rx")) return false;
            }
        } else if (is("vj_hy41_draft_pick") || is("vj_hy41_draft_pick_cell") || is("vj_hy41_draft_pickp")) {
            if (!size_ok(sizeof(DraftPickKA))) return false;
            DraftPickKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            if (!a.count || a.slot >= kMaxDrafts || a.card != card) return err = "pick shape", false;
            if (is("vj_hy41_draft_pickp") && (l.block != 256 || l.groups != 1)) return err = "pickp shape", false;
            if (!chk(a.parts, uint64_t(a.count) * sizeof(Best), "pick parts") ||
                !chk(a.picked + uint64_t(a.slot) * 4u, 4u, "pick picked") || !chk(a.picked, kMaxDrafts * 4u, "pick picked base") ||
                !chk(a.status, 4u, "pick status")) return false;
            // the picked buffer is a box of M words; check its full extent lies in the allocation
            if (!chk(a.picked, uint64_t(kMaxDrafts) * 4u, "pick picked")) return false;
            const bool lines = is("vj_hy41_draft_pick") || is("vj_hy41_draft_pickp");
            const uint64_t ext = lines ? kDraftLineBytes : 16u;
            for (uint32_t p = 0; p < kCards; ++p) {
                if (p == card) { if (a.tx[p] || a.rx[p]) return err = "pick own cell", false; continue; }
                if (lines ? ((a.tx[p] & 63u) || (a.rx[p] & 63u)) : ((a.tx[p] & 15u) || (a.rx[p] & 15u))) return err = "pick alignment", false;
                if (!box(p, a.tx[p], ext, "pick tx") || !box(card, a.rx[p], ext, "pick rx")) return false;
            }
        } else if (is("vj_hy41_draft_embed")) {
            if (!size_ok(sizeof(DraftEmbedKA))) return false;
            DraftEmbedKA a; std::memcpy(&a, l.ka.data(), sizeof a);
            if (a.slot >= kMaxDrafts) return err = "embed slot", false;
            if (!a.slot && a.tok >= kVocab) return err = "embed bonus token range", false;
            if (!chk(a.dst, kDim * 4u, "embed dst") || !chk(a.embd, uint64_t(kVocab) * kEmbRowBytes, "embed embd")) return false;
            if (a.slot && !chk(a.picked + uint64_t(a.slot - 1u) * 4u, 4u, "embed picked")) return false;
        } else {
            return err = "unknown kernel in launch list: " + l.kernel, false;
        }
        if (!err.empty()) return false;
    }
    return true;
}

}  // namespace vegajet::hy41::draft
