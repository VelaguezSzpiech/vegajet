// SPDX-License-Identifier: AGPL-3.0-only
// The DFly2.1 draft step beside a running target model (tools/hy41_engine.cpp): inputs are the target's own buffers on every card,
// the last hidden row (after output_norm), the sparse caches of layers 25, 29, 33, 37, 41 and the output matrix.
// Positions up to 2048: there the target's selection is every earlier pool, so the pool list is 0, 1, 2, ...
// Behind them the target leaves the 511 pools of a row and its own one side by side (core/hy41_far.hpp): the same list, on the region of the accepted row,
// with the anchor at far::near_anchor. The rotary factors are those of the true position, from a ring that refill() keeps ahead of the anchor.
#pragma once
#include "core/hy41_draft_check.hpp"
#include "core/hy41_draft_load.hpp"
#include "core/hy41_step.hpp"
#include "core/hy41_far.hpp"
#include <functional>
#include <memory>

namespace vegajet::hy41::draft {
constexpr uint32_t kDraftOf[kLayers] = {25, 29, 33, 37, 41};
struct DraftCard {                      // device addresses of one card
    uint64_t weights8 = 0, head_q = 0; uint64_t weights = 0, output = 0, scratch = 0, emb_init = 0, emb_work = 0, embd = 0, rope = 0, pools = 0, picked = 0, status = 0, stamp = 0, inbox = 0;
    uint64_t hidden[4] = {}, cache[kLayers] = {}, cache_bytes = 0, out_bytes = 0; uint64_t region[4][kLayers] = {};
    std::vector<DraftAlloc> allocs; DraftAlloc box;
};
struct DraftOut { uint32_t token[4]; float conf[4]; uint32_t status; };       // per card, written by the step's last launches into pinned memory

class EngineDraft {
public:
    static constexpr uint64_t kScratch = 4u << 20;
    static constexpr uint32_t kLast = 2048;             // last anchor position with the full pool list
    static constexpr uint32_t kRing = 4096;             // positions in the table of rotary factors of a far context
    ArmSw sw; std::string arm = "best6+s4+r3+normv+normf+headp", error;
    std::array<DraftCard, kCards> c;
    float limit = 0.0f;                               // skipped slots: set it before step() and take(), to the value by which the host then counts the rows; 0 = all slots are used
    uint32_t context = 0, tag = 1, positions = 0, filled = 0;      // context: rows of a cache as the draft step sees it; positions: of the model
    std::vector<uint32_t> pool_list;
    uint64_t checked = 0; bool started = false;        // set after start_rows() is on every card

    // get(card, name, bytes): zeroed place in the arena. known buffers of the target are given as they are.
    // both: also the Q8_0 weights. bf16 = false (only with both): no BF16 weights on the cards, use() and step() then refuse the form without q8.
    bool open(uint32_t ctx, const std::array<StepBuffers, kCards>& b, const std::array<uint64_t, kCards>& output, const std::array<uint64_t, kCards>& inbox,
              const std::function<uint64_t(uint32_t, const char*, uint64_t)>& get, bool both = false, bool bf16 = true, uint32_t all_positions = 0) {
        if (!arm_of(arm, sw, error)) return false;
        if (sw.q8 || sw.hs || sw.lines || sw.site || sw.duo || sw.skip) return fail("draft: Q8_0 weights and the head screen are chosen with use()");
        if (!sw.rows || ctx % kPool || ctx < 16u) return fail("draft: arm without a row count, or context");
        if (!bf16 && !both) return fail("draft: neither BF16 nor Q8_0 weights");
        context = ctx, positions = all_positions ? all_positions : ctx;
        for (uint32_t i = 0; i < std::min<uint32_t>(ctx / kPool, kSelWidth); ++i) pool_list.push_back(i);
        for (uint32_t k = 0; k < kCards; ++k) {
            DraftCard& x = c[k];
            const auto put = [&](uint64_t& va, const char* n, uint64_t bytes) { va = get(k, n, bytes); x.allocs.push_back({va, va + bytes, n}); };
            if (bf16) put(x.weights, "weights", card_plan(k).bytes);
            if (both) put(x.weights8, "weights Q8_0", card_plan(k, true).bytes);
            put(x.embd, "token_embd", uint64_t(kVocab) * kEmbRowBytes);
            put(x.scratch, "scratch", kScratch); put(x.emb_init, "emb_init", kMaxDrafts * kDim * 4u); put(x.emb_work, "emb_work", kMaxDrafts * kDim * 4u);
            put(x.rope, "rope", uint64_t(table_rows()) * kRot * 4u); put(x.pools, "pools", uint64_t(kSelWidth) * 4u);
            put(x.picked, "picked", kMaxDrafts * 4u); put(x.status, "status", kDraftStatusBytes); put(x.stamp, "stamps", 512u * 8u);
            x.output = output[k]; x.out_bytes = uint64_t(vocab_range(k).count) * kDim * 2u; x.allocs.push_back({x.output, x.output + x.out_bytes, "output"});
            x.hidden[0] = b[k].cur; x.allocs.push_back({x.hidden[0], x.hidden[0] + kDim * 4u, "head"});
            x.cache_bytes = uint64_t(ctx) * kKvRow * 2u;
            for (uint32_t i = 0; i < kLayers; ++i) {
                if (!(x.cache[i] = b[k].sparse[kDraftOf[i]])) return fail("draft: target cache missing");
                x.allocs.push_back({x.cache[i], x.cache[i] + x.cache_bytes, "cache[" + std::to_string(i) + "]"});
            }
            x.inbox = inbox[k]; x.box = {x.inbox, x.inbox + kDraftInboxBytes, "inbox"}; x.allocs.push_back(x.box);
        }
        return true;
    }
    // Table of the rotary factors for every position, theta 1e7, computed as in the checked reference (tools/hy41_draft_inputs.py).
    std::vector<float> rope_table() const {
        return rope_rows(0, table_rows());
    }
    static std::vector<float> rope_rows(uint32_t from, uint32_t n) {
        std::vector<float> t(size_t(n) * kRot); double inv[kRot / 2u];
        for (uint32_t i = 0; i < kRot / 2u; ++i) inv[i] = std::pow(1e7, -double(i) / double(kRot / 2u));
        for (uint32_t p = 0; p < n; ++p) for (uint32_t i = 0; i < kRot / 2u; ++i) {
            const uint32_t at = from + p; const double phi = at < kTopPositions ? double(at) * inv[i] : double(float(at) * (1.0f / float(std::pow(1e7, double(i) / double(kRot / 2u)))));      // far: rounded as the rows of the model's cache (fill_rope), at 1M that is 0.06 rad
            t[size_t(p) * kRot + 2u * i] = float(std::cos(phi)), t[size_t(p) * kRot + 2u * i + 1u] = float(std::sin(phi));
        }
        return t;
    }
    // Far context: slot = position % kRing, and the first rows once more behind the ring, so that a block never wraps. Ring rows filled - kRing .. filled - 1 are held.
    bool ring() const { return positions > context; }
    uint32_t table_rows() const { return ring() ? kRing + kMaxDrafts : context; }
    uint32_t rope_slot(uint32_t a) const { return ring() ? a % kRing : a; }
    // On idle cards, before a round at position pos: put(card, address, floats, count) writes card memory. Half a ring at a time, seldom.
    template <class Put> bool refill(uint32_t pos, Put put) {
        if (!ring()) return true;
        const uint32_t half = kRing / 2u;
        uint32_t base = pos / half * half;                                  // halves of the ring that hold pos and what follows
        if (filled >= base + kRing && pos + kRing >= filled) return true;      // the second: a chat may go back to a position before the first row held
        const uint32_t from = filled == base + half ? filled : base;        // going on by a half, or another place
        const std::vector<float> t = rope_rows(from, base + kRing - from);
        for (uint32_t k = 0; k < kCards; ++k) for (uint32_t p = from; p < base + kRing; p += half) {
            const float* v = t.data() + size_t(p - from) * kRot; const uint32_t slot = p % kRing;
            if (!put(k, c[k].rope + uint64_t(slot) * kRot * 4u, v, size_t(half) * kRot) || (!slot && !put(k, c[k].rope + uint64_t(kRing) * kRot * 4u, v, size_t(kMaxDrafts) * kRot))) return fail("draft: rotary factors");
        }
        filled = base + kRing; return true;
    }
    bool holds(uint32_t a) const { return !ring() || (filled >= a + kMaxDrafts && a + kRing >= filled); }
    // The regions of row r of a verify step from position 2048 on.
    void add_region(uint32_t k, uint32_t r, const uint64_t region[]) {
        for (uint32_t i = 0; i < kLayers; ++i) { c[k].region[r][i] = region[kDraftOf[i]]; c[k].allocs.push_back({region[kDraftOf[i]], region[kDraftOf[i]] + c[k].cache_bytes, "region"}); }
    }
    static bool far_at(uint32_t a) { return a > kLast; }                    // the row before it, whose choice is read, is a far one
    // Start values of the block: row 0 is written on the card, the others are the mask token's embedding. q8: its Q8_0 row of token_embd.
    static std::vector<float> start_rows(const uint8_t* q8) {
        std::vector<float> v(size_t(kMaxDrafts) * kDim, 0.f);
        for (uint32_t i = 1; i < kMaxDrafts; ++i) decode_q8_row(q8, kDim, v.data() + size_t(i) * kDim);
        return v;
    }
    // The int8 copy of the output matrix that the plain step's head screen has on card k (HeadSide::q).
    void add_screen(uint32_t k, uint64_t q) { c[k].head_q = q; c[k].allocs.push_back({q, q + uint64_t(vocab_range(k).count / 64u) * kHeadTile, "output int8"}); }
    // Same model, same buffers: from the next step on with the Q8_0 weights of the plain products, or BF16 again. Prepared steps must be dropped.
    // hs: tokens picked by the int8 screen of the output matrix, the same tokens with fewer bytes.
    // site: the ten large sums in one launch each with the norm behind them (core/hy41_draft_site.hpp); their lines have a place of their own in the inbox, nothing to clear.
    // lines: exchanges in 64-byte lines in the same inbox: clear it when the form changes, the tags stand at other places.
    bool use(bool q8, bool hs, bool lines = false, bool site = false, bool duo = false, bool skip = false, bool wide = false) {
        if (q8 && (!c[0].weights8 || sw.rows != 3u)) return fail("draft: no Q8_0 weights loaded, or not three rows");
        if (!q8 && (!c[0].weights || !c[1].weights || !c[2].weights)) return fail("draft: this form needs the BF16 weights, which are not loaded");
        if (hs && (!c[0].head_q || !c[1].head_q || !c[2].head_q || sw.rows != 3u || !sw.headp)) return fail("draft: no int8 copy of the output matrix (+screen), or not three rows");
        if (site && (lines || sw.rows != 3u || !sw.normv || !sw.normf)) return fail("draft: the sums with their norms need three rows and the small exchanges in cells");
        if (duo && (!hs || sw.rows != 3u || !sw.normv)) return fail("draft: the joined small launches need the head screen and three rows");
        if (wide && !skip) return fail("draft: the wide bounds belong to the skipped slots");
        if (skip && (!duo || !q8 || lines)) return fail("draft: skipped slots need the joined launches, Q8_0 weights and the small exchanges in cells");
        sw.q8 = q8, sw.hs = hs, sw.lines = sw.pickpar = lines, sw.site = site, sw.duo = duo, sw.skip = skip, sw.wide = wide, limit = 0.0f; return true;
    }
    static constexpr uint32_t kTagWrap = 64000u;
    bool can(uint32_t a) const { if (!ring()) return a >= 1u && a <= kLast && a + kMaxDrafts <= context && pools_of(a) <= pool_list.size(); return a >= 1u && a + kMaxDrafts <= positions; }
    uint32_t near(uint32_t a) const { return far_at(a) ? far::near_anchor(a) : a; }
    static uint32_t pools_of(uint32_t a) { return (a + kMaxDrafts - 1u) / kPool + 1u; }
    // The last hidden values of row r of a verify step, a buffer of its own on card k.
    void add_row(uint32_t k, uint32_t r, uint64_t cur) { c[k].hidden[r] = cur; c[k].allocs.push_back({cur, cur + kDim * 4u, "head"}); }
    // All launches of one step for the bonus token at position a, checked against the allocations of every card.
    bool step(uint32_t a, uint32_t bonus, bool stamped, LaunchPlan& out, uint32_t row = 0) {
        error.clear();                                   // check_launch_plan takes any text in it for a failure
        if (!started) return fail("draft: the block has no start rows");
        if (!can(a) || bonus >= kVocab || row >= 4u || !c[0].hidden[row] || !c[1].hidden[row] || !c[2].hidden[row]) return fail("draft: position or token");
        for (uint32_t k = 0; k < kCards; ++k) if (!(sw.q8 ? c[k].weights8 : c[k].weights)) return fail("draft: the weights of this form are not loaded");
        std::vector<DraftProgram> prog; std::array<DraftEnv, kCards> env{}; std::array<DraftAlloc, kCards> box;
        for (uint32_t k = 0; k < kCards; ++k) {
            const DraftCard& x = c[k]; DraftBinding b{};
            b.weights = sw.q8 ? x.weights8 : x.weights; b.output = x.output; b.scratch = x.scratch; b.scratch_bytes = kScratch; b.embeddings = x.emb_work; b.anchor_head = x.hidden[row];
            const bool far = far_at(a); const uint32_t at = near(a);
            if (!holds(a) || (far && !x.region[row][0])) return fail("draft: rotary factors or region of this position");
            b.rope = x.rope + uint64_t(rope_slot(a)) * kRot * 4u;
            for (uint32_t i = 0; i < kLayers; ++i) b.cache[i] = far ? x.region[row][i] : x.cache[i], b.pools[i] = x.pools, b.np[i] = pools_of(at);
            b.pos = at; b.capacity = context; b.card = k; b.normf = sw.normf; b.q8 = sw.q8; b.head_q = sw.hs ? x.head_q : 0; b.rows = sw.block_rows();
            prog.push_back(DraftProgram(b));
            if (prog.back().bytes > kScratch) return fail("draft: scratch");
            env[k] = DraftEnv{x.emb_init, x.emb_work, x.picked, x.embd, x.inbox, x.status, x.stamp, k, context, pools_of(near(a)), pool_list.data(), limit};
            box[k] = x.box;
        }
        // Tags have 16 bits: start again in time, odd after even as always (the two places of a line take turns). A line of the last cycle has the same tag only if its place was not written for all of about
        // 4,000 rounds between. Plans prepared from one tag start again alike. Before 2026-12-27 a server ended here after about 10,000 tokens.
        if (tag > kTagWrap) tag = 2u - (tag & 1u);
        if (!build_launches(prog, sw, env, bonus, tag, stamped, out, error)) return false;
        for (uint32_t k = 0; k < kCards; ++k) {                 // the bonus row of the block comes first
            const DraftEmbedKA e{c[k].emb_init, c[k].picked, c[k].embd, bonus, 0, 0, 0};
            DraftLaunch l; l.kernel = "vj_hy41_draft_embed"; l.groups = kDim / 256u; l.block = 256; l.ka.resize(sizeof e); std::memcpy(l.ka.data(), &e, sizeof e);
            out.l[k].insert(out.l[k].begin(), l);
        }
        for (uint32_t k = 0; k < kCards; ++k) {
            uint64_t ad = 0; uint32_t la = 0;
            if (!check_launch_plan(k, out, c[k].allocs, box, env[k], ad, la, error)) return false;
            checked += la;
        }
        conf_at = {prog[0].confidence, prog[1].confidence, prog[2].confidence}; hidden_at = prog[0].hidden;
        return true;
    }
    // A step built and checked before its bonus token is known, for example while the step before it runs. Plans for several positions may be
    // prepared from the same tag; the one that is used moves the tags on, the others are thrown away.
    struct Ready { bool ok = false; uint32_t a = 0, row = 0, tag_after = 0; LaunchPlan plan; std::array<uint64_t, kCards> conf{}; std::array<std::vector<uint32_t>, kCards> embeds; };      // embeds: launches that carry the bonus token
    bool prepare(uint32_t a, uint32_t row, Ready& r) {
        const uint32_t from = tag;
        r.ok = step(a, 0, false, r.plan, row);
        r.a = a, r.row = row, r.tag_after = tag, r.conf = conf_at, tag = from;
        for (uint32_t k = 0; r.ok && k < kCards; ++k) {         // looked for here, beside a running pass, and not in take(), for which the cards wait
            r.embeds[k].clear();
            for (uint32_t i = 0; i < r.plan.l[k].size(); ++i) {
                const DraftLaunch& l = r.plan.l[k][i]; DraftEmbedKA e;
                const bool embed = l.kernel == "vj_hy41_draft_embed" && l.ka.size() == sizeof e;
                if (embed) std::memcpy(&e, l.ka.data(), sizeof e), r.embeds[k].push_back(i);
                if (!i && (!embed || e.slot)) r.ok = fail("draft: the first launch is not the bonus row");
            }
            if (r.plan.l[k].empty()) r.ok = fail("draft: an empty list");
        }
        return r.ok;
    }
    bool take(Ready& r, uint32_t a, uint32_t bonus, uint32_t row) {
        if (!r.ok || r.a != a || r.row != row || bonus >= kVocab) return fail("draft: this step was not prepared");
        for (uint32_t k = 0; k < kCards; ++k) for (const uint32_t i : r.embeds[k]) std::memcpy(r.plan.l[k][i].ka.data() + offsetof(DraftEmbedKA, tok), &bonus, sizeof bonus);
        if (sw.skip) for (uint32_t k = 0; k < kCards; ++k) {     // the limit of this round is known only now, like the bonus token
            uint32_t n = 0;
            for (size_t i = r.plan.l[k].size(); i-- && n < kDraftSlots;) if (DraftLaunch& l = r.plan.l[k][i]; l.kernel == "vj_hy41_draft_bound_stop" || l.kernel == "vj_hy41_draft_bound_wide") std::memcpy(l.ka.data() + offsetof(DraftStopKA, limit), &limit, sizeof limit), ++n;
            if (n != kDraftSlots) return fail("draft: the launches that decide about skipped slots");
        }
        tag = r.tag_after, conf_at = r.conf, r.ok = false;
        return true;
    }
    // Launches that write the results into pinned memory (DraftOut at `to` of each card).
    std::vector<DraftLaunch> results(uint32_t k, uint64_t to) const {
        std::vector<DraftLaunch> r(sw.duo ? 1u : 3u); const uint32_t n = sw.drafts();
        const DraftCopyKA a[3] = {{to, c[k].picked, n, 0}, {to + 16u, conf_at[k], n, 0}, {to + 32u, c[k].status, 1, 0}};
        if (sw.duo) { r[0].kernel = "vj_hy41_draft_results"; r[0].groups = 3; r[0].block = 256; r[0].ka.resize(sizeof a); std::memcpy(r[0].ka.data(), a, sizeof a); static_assert(sizeof a == sizeof(DraftResultsKA)); return r; }
        for (int i = 0; i < 3; ++i) { r[i].kernel = "vj_hy41_draft_copy"; r[i].groups = 1; r[i].block = 256; r[i].ka.resize(sizeof a[i]); std::memcpy(r[i].ka.data(), &a[i], sizeof a[i]); }
        return r;
    }
    std::array<uint64_t, kCards> conf_at{}; uint64_t hidden_at = 0;
private:
    bool fail(const char* m) { error = m; return false; }
};
static_assert(offsetof(DraftOut, conf) == 16 && offsetof(DraftOut, status) == 32);
}  // namespace vegajet::hy41::draft
