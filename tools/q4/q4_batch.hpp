// SPDX-License-Identifier: AGPL-3.0-only
// Several chats at once with drafts. A round checks the drafts of all chats in one step, then makes the next drafts for all of them together.
// Between the two halves the step buffers are free: there a new prompt is read, chunk by chunk, while the other chats go on.
// Every chat gets the tokens plain decoding would give it.
#pragma once
#include <functional>
#include <list>
#include <memory>

#include "tools/q4/q4_cache.hpp"
#include "tools/q4/q4_lookup.hpp"
#include "tools/q4/q4_draft.hpp"

namespace vegajet::q4 {

class BatchChats {
public:
    // gets each new token, returns false to end the chat
    using Emit = std::function<bool(int32_t)>;
    struct Done { uint32_t sid; uint64_t drafted, held, copied_held; };
    struct Stats { uint64_t rounds = 0, rows = 0, draft_steps = 0, drafted = 0, held = 0, copied = 0, copied_held = 0;
        std::array<double, 5> ms{};  // check, its time on the cards, rollback, first draft step, further draft steps
    } st;
    double bold = 1.0;  // a draft is checked if its chance to hold is above bold times what its time would bring otherwise
    int drafts = int(kQ4MaxCheck) - 1, lookup = int(kQ4MaxCheck) - 1;
    // by_count: drafts follow the number of running chats. Up to 8: few_drafts. From 9: one. From plain_from: none, not even copies.
    // copies bounds the drafts copied from the text, which cost no draft step.
    bool by_count = false;
    int few_drafts = 3, copies = int(kQ4MaxCheck) - 1;
    size_t plain_from = 21;

    explicit BatchChats(Q4Instance& e) : eng(e) {
        for (uint32_t i = eng.max_seqs; i-- > 0;) free_.push_back(i);
    }
    size_t active() const { return chats.size(); }
    // A slot that no chat uses, for work between two rounds. It stays free: use it before the next add().
    bool borrow(uint32_t& sid) const {
        if (free_.empty()) return false;
        sid = free_.front();
        return true;
    }
    bool full() const { return free_.empty() || chats.size() + reading_ >= kMaxBatch; }

    // Reads the prompt; the other chats go on meanwhile. The first token is passed to emit before this returns.
    // limit: new tokens at most; prompt and limit must fit the context with kQ4MaxCheck to spare.
    void add(PrefixCache& cache, const std::vector<int32_t>& prompt, size_t limit, Emit emit, std::function<void(const Done&)> done = {}) {
        if (full()) vjhsa::die("too many chats");
        if (chats.empty()) speed = {};
        if (prompt.empty() || !limit || prompt.size() + limit + kQ4MaxCheck > eng.max_seq) vjhsa::die("chat does not fit the context");
        const uint32_t sid = free_.back();
        free_.pop_back();
        ++reading_;
        const bool with_mtp = !lk::enabled() && !copy_only && !speed.retired;
        const int32_t first = cache.prefill(sid, prompt, prefill_chunk, with_mtp, [this] { if (!chats.empty()) round(); });
        --reading_;
        Chat& c = chats.emplace_back();
        c.sid = sid, c.pos = uint32_t(prompt.size()), c.left = limit, c.emit = std::move(emit), c.done = std::move(done);
        if (!speed.retired) c.text.append(prompt);
        give(c, first);
        shape();
        if (with_mtp && !c.over && c.left > 1 && drafts > 0) {  // the drafts of the other chats are made already: the step buffers are free
            const BatchOut o = eng.mtp_step_batch({{sid, c.pos - 1u, first}}, false, nullptr, true, 1);
            c.all = {int32_t(o.tokens[0])}, c.margin = {o.margin[0]};
            if (!controlled() && odds.p(c.margin[0]) > bold * rate_tok / rate_ms * row_ms()) c.guess = c.all;
        } else if (with_mtp && !c.over) {
            eng.mtp_step_batch({{sid, c.pos - 1u, first}}, false, nullptr, false, 1);
        }
        sweep();
    }

    // One check of all chats and the drafts for the next one.
    void round() {
        if (chats.empty()) return;
        if (shape()) {  // too many chats for drafts
            for (Chat& c : chats) c.guess.clear(), c.all.clear(), c.margin.clear(), c.late.clear(), c.src.clear(), c.copied = false;
            plain_round();
            return;
        }
        if (speed.retired) { plain_round(); return; }
        const bool guard = compare_speed && !reading_ && chats.size() >= 9 && !eng.rs[0].q.profile;
        const bool sample = guard && speed.sample(unsigned(chats.size()));
        if (sample) for (Chat& c : chats) c.guess.clear();
        size_t rows = 0;
        for (const Chat& c : chats) rows += c.guess.size() + 1;
        for (; rows > draft_rows; --rows)  // a chat joined after the drafts were made
            std::max_element(chats.begin(), chats.end(), [](const Chat& x, const Chat& y) { return x.guess.size() < y.guess.size(); })->guess.pop_back();
        const double t0 = now();
        std::vector<BatchToken> b;
        for (Chat& c : chats) {
            c.row = uint32_t(b.size());
            for (size_t i = 0; i <= c.guess.size(); ++i) b.push_back({c.sid, c.pos + uint32_t(i), i ? c.guess[i - 1] : c.tok});
        }
        if (!copy_only && chats.size() == 1) {  // if all drafts hold, the next round starts like this
            const Chat& c = chats.front();
            const uint32_t n = uint32_t(b.size()), end = c.pos + n - 1u;
            if (n > 1) eng.expect = c.copied ? eng.refresh_shape(n, end) : eng.draft_shape(n, end, 0, 0);
        }
        const double cards = eng.phase_ms[2];
        // Engine phases start after HeatGuard and end before user callbacks.
        const bool fit = costs && controlled() && !eng.audit && !eng.rs[0].q.profile;
        auto phases = [&] { return eng.phase_ms[0]+eng.phase_ms[1]+eng.phase_ms[2]+eng.phase_ms[3]; };
        const double before = fit || guard ? phases() : 0;
        const BatchOut o = eng.step_batch(b, true, nullptr, !sample);
        const double elapsed = fit || guard ? phases()-before : 0;
        st.ms[0] += now() - t0, st.ms[1] += eng.phase_ms[2] - cards;
        std::vector<Q4Instance::Rollback> back;
        size_t made = 0;
        for (Chat& c : chats) {
            const size_t k = c.guess.size();
            size_t a = 0;
            while (a < k && uint32_t(c.guess[a]) == o.tokens[c.row + a]) ++a;
            back.push_back({c.sid, uint32_t(a) + 1u, uint32_t(k) + 1u, c.pos});
            for (size_t i = 0; i < std::min(c.margin.size(), a + 1); ++i)  // also the last draft when it was not checked
                if (i <= k) c.odds_learn(odds, i, i < c.all.size() && uint32_t(c.all[i]) == o.tokens[c.row + i]);
            if (fair16 || mid != DraftMid::off || balance)
                c.estimate.progress = (balance && drafts == 1 ? .98 : .94)*c.estimate.progress + double(a);
            if (adaptive && !c.copied) {
                // A failed check gives no information about later conditional probabilities.
                for (unsigned d = 0; d < c.all.size() && d <= a; ++d)
                    c.estimate.see(d, uint32_t(c.all[d]) == o.tokens[c.row+d]);
            }
            if (c.copied && (k || !controlled())) copy_p[SourceChoice::bucket(c.match)].see(a, k);
            st.drafted += k, st.held += a;
            if (c.copied) st.copied += k, st.copied_held += a, c.sum.copied_held += a;
            c.sum.drafted += k, c.sum.held += a;
            // The hidden rows of the kept tokens go to the draft layer together with the token that follows each of them.
            c.src.clear(), c.late.clear();
            for (size_t i = 0; i <= a; ++i) c.src.push_back(c.row + uint32_t(i));
            for (size_t i = 0; i < a; ++i) c.late.push_back(c.guess[i]);
            c.base = c.pos;
            c.pos += uint32_t(a) + 1u;
            for (size_t i = 0; i <= a && !c.over; ++i) give(c, int32_t(o.tokens[c.row + i]));
            made += a + 1;
        }
        const double tr = now();
        if (!sample) eng.rollback_seqs(back);
        const double t1 = now();
        st.ms[2] += t1 - tr;
        if (fit) {
            const unsigned size = unsigned(b.size()), n = unsigned(back.size());
            // Learn residual cost without charging the window transition twice.
            costs->observe(size, n, elapsed + (t1-tr) - draft_opening(mid, n, size));
        }
        if (guard) speed.finish(elapsed + (t1-tr), unsigned(made));
        rate_tok = rate_tok * 0.95 + double(made), rate_ms = rate_ms * 0.95 + (t1 - t0) + draft_ms;
        if (chats.size() == 1 && !chats.front().all.empty()) odds.time(int(chats.front().all.size()), draft_ms, int(b.size()), t1 - t0, int(made));
        ++st.rounds, st.rows += b.size();
        sweep();
        if (speed.retired) return;
        const double start = guard ? phases() : 0;
        draft();
        if (guard) speed.proposal_ms = phases()-start;
    }

private:
    struct Chat {
        uint32_t sid = 0, pos = 0, base = 0, row = 0;  // pos: place of the pending token
        int32_t tok = 0;
        size_t left = 0;
        bool over = false, copied = false;
        size_t match = 0;
        size_t last_k = 1;                      // drafts of the last round with the draft layer
        std::vector<int32_t> recent;            // the tokens before the next requested n-gram row
        std::vector<int32_t> late, guess, all;  // kept drafts the draft layer has not seen; drafts to check; all drafts made
        std::vector<uint32_t> src;              // where the hidden rows for `late` and the pending token are
        std::vector<float> margin;
        LookupIndex text;
        DraftEstimate estimate;
        Emit emit;
        std::function<void(const Done&)> done;
        Done sum{};
        void odds_learn(DraftOdds& o, size_t i, bool ok) { if (!copied) o.learn(margin[i], ok); }
    };
    struct Share {
        double hit, n;
        double p() const { return hit / n; }
        void see(size_t held, size_t made) { hit = hit * 0.97 + double(held), n = n * 0.97 + double(std::min(made, held + 1)); }
    };
    Q4Instance& eng;
    // Never skip MTP refresh and then resume from a hole in its cache.
    const bool copy_only = std::getenv("VJ_Q4_COPY_ONLY") != nullptr;
    const bool adaptive = std::getenv("VJ_Q4_DRAFT_LOAD") != nullptr;
    const bool fair16 = adaptive && std::getenv("VJ_Q4_DRAFT_FAIR16");
    const DraftMid mid = adaptive && !copy_only ? draft_mid_mode() : DraftMid::off;
    bool controlled() const { return copy_only || (adaptive && chats.size() >= 9); }
    const bool compare_speed = adaptive && !std::getenv("VJ_Q4_DRAFT_TRIAL"); // trial: force drafts for A/B
    DraftSpeedGuard speed;
    const bool tails = std::getenv("VJ_Q4_MTP_TAILS") && eng.rs[0].packed;
    const bool warm_ple = std::getenv("VJ_Q4_DRAFT_WARM") != nullptr;
    const unsigned ahead = draft_ahead_mode();
    const unsigned balance = adaptive && !copy_only && ahead == 2 ? draft_balance_width() : 0;
    const bool live16 = tails && std::getenv("VJ_Q4_MTP_LIVE16");
    unsigned forecasts = 0, matched = 0;
    const bool direct_ple = std::getenv("VJ_Q4_VERIFY_WARM") != nullptr;
    std::unique_ptr<DraftCostHistory> costs = (adaptive || copy_only) && std::getenv("VJ_Q4_DRAFT_FIT")
        ? std::make_unique<DraftCostHistory>() : nullptr;
    std::list<Chat> chats;
    std::vector<uint32_t> free_;
    uint32_t reading_ = 0;
    DraftOdds odds;
    std::array<Share, SourceChoice::kBuckets> copy_p{Share{3.5, 10}, Share{6, 10}, Share{8, 10}, Share{9.3, 10}};
    double rate_tok = 5, rate_ms = 10, draft_ms = 0;

    // Sets the drafts for the present number of chats. True: none at all.
    bool shape() {
        if (lk::enabled()) { drafts=lookup=0; return true; }
        if (!by_count) return false;
        const size_t n = chats.size();
        const bool plain = n >= plain_from;
        drafts = plain ? 0 : n >= 9 ? std::min(1, few_drafts) : few_drafts;
        lookup = plain ? 0 : copies;
        if (n < 9 && speed.retired) speed = {};  // what was too slow for a crowd says nothing about a few chats
        return plain;
    }
    static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    void give(Chat& c, int32_t t) {
        c.tok = t;
        if (!speed.retired) c.text.append(t);
        if (!c.left || !--c.left) c.over = true;
        if (!c.emit(t)) c.over = true;
    }
    void plain_round() {
        // A non-verify step replays any last kept linear-state updates, and
        // subsequent rounds can use the fused one-token path. No MTP traffic.
        const double t = now(), cards = eng.phase_ms[2];
        std::vector<BatchToken> b;
        b.reserve(chats.size());
        for (const Chat& c : chats) b.push_back({c.sid,c.pos,c.tok});
        eng.streams_needed = false;  // the draft layer is not used again before the next prompt
        const BatchOut out = eng.step_batch(b,true,nullptr,false);
        eng.streams_needed = true;
        st.ms[0] += now()-t, st.ms[1] += eng.phase_ms[2]-cards;
        ++st.rounds, st.rows += b.size();
        size_t i = 0;
        for (Chat& c : chats) {
            ++c.pos;
            give(c,int32_t(out.tokens[i++]));
        }
        sweep();
    }
    void sweep() {
        for (auto i = chats.begin(); i != chats.end();) {
            if (!i->over) { ++i; continue; }
            Done sum = i->sum;
            sum.sid = i->sid;
            const auto done = std::move(i->done);
            i = chats.erase(i);
            free_.push_back(sum.sid);
            if (done) done(sum);
        }
    }
    // ms for a check, measured with build59 for 1, 2, 4, 8, 16, 24 and 32 rows
    static double check_ms(size_t rows) {
        constexpr std::array<std::pair<double, double>, 7> t{{{1, 4.8}, {2, 6.4}, {4, 8.0}, {8, 10.8}, {16, 18.0}, {24, 24.7}, {32, 30.8}}};
        for (size_t i = 1; i < t.size(); ++i)
            if (double(rows) <= t[i].first) return t[i - 1].second + (t[i].second - t[i - 1].second) * (double(rows) - t[i - 1].first) / (t[i].first - t[i - 1].first);
        return t.back().second;
    }

    // The check needs the n-gram rows of the pending token and of every draft: request them as soon as the token is known.
    void request(Chat& c, int32_t t) {
        if (!eng.cfg.has_ple) return;
        const auto rows = eng.host.ple_rows(t, c.recent);
        eng.host.request_ple(rows);
        if (!copy_only && eng.stage_inputs && chats.size() == 1 && !c.copied) eng.draft_inputs.requested(t, rows);
        c.recent.push_back(t);
    }
    // With one chat the step after draft d can be recorded while that draft runs.
    void announce(const Chat& c, size_t d) {
        if (d + 1 < c.last_k) eng.expect = eng.draft_shape(1, c.pos + uint32_t(d), 2, d ? 0u : uint32_t(c.late.size()));
        else eng.expect = eng.verify_shape(uint32_t(d) + 2u, c.pos + uint32_t(d) + 1u);
    }

    void by_load() {
        const double start = now();
        const unsigned n = unsigned(chats.size());
        const DraftMid redistribute = draft_mid_load(n) ? mid : DraftMid::off;
        const unsigned target = drafts == 1 && (n == 16 || redistribute != DraftMid::off) ? balance : 0;
        const bool fair = target || (fair16 && n == 16 && !copy_only) || redistribute != DraftMid::off;
        const unsigned max_d = copy_only ? 0u : unsigned(std::clamp(drafts, 0, fair ? 1 : 3));
        std::vector<Chat*> group;
        std::vector<BatchToken> b;
        std::vector<uint32_t> rows;
        for (auto& c : chats) {
            group.push_back(&c);
            c.guess.clear(), c.all.clear(), c.margin.clear(), c.copied = false;
            if (!copy_only) {
                for (unsigned j = 0; j < c.late.size(); ++j) b.push_back({c.sid,c.base+j,c.late[j]});
                b.push_back({c.sid,c.pos-1,c.tok});
                rows.insert(rows.end(), c.src.begin(), c.src.end());
                c.row = uint32_t(b.size()-1);
            }
        }
        auto& inputs = eng.draft_inputs;
        if (direct_ple && n >= 9 && eng.stage_inputs && eng.cfg.has_ple) {
            inputs.direct = true;
            inputs.helpers = eng.share_host(n) ? &eng.pool : nullptr;
        }
        BatchOut out;
        unsigned predicted = 0;
        if (!copy_only) {
            unsigned active = tails && max_d ? pending_first(b, rows, chats) : 0;
            if (live16 && redistribute != DraftMid::off && max_d == 1) {
                // The first n rows are pending (also when there are no late rows).
                // Keep all MTP cache writes, but query only the 16 least advanced
                // chats. Exchange the token and its hidden source as a unit.
                auto order = group;
                std::stable_sort(order.begin(), order.end(), [](const Chat* a, const Chat* b) {
                    return a->estimate.progress < b->estimate.progress;
                });
                active = 16;
                unsigned tail = active;
                for (unsigned j = 0; j < active; ++j) if (order[j]->row >= active) {
                    while (order[tail]->row >= active) ++tail;
                    auto& x = order[j]->row;
                    auto& y = order[tail++]->row;
                    std::swap(b[x], b[y]);
                    std::swap(rows[x], rows[y]);
                    std::swap(x,y);
                }
            }
            // K1: no subsequent proposal launch can need the recording bank.
            // Only a shape match can submit it. Prompt reads and guard samples
            // have their own next-step policy and must not be overridden.
            if (ahead && max_d == 1 && !reading_ && !eng.expect && eng.plan_ahead && !eng.rs[0].q.profile &&
                (!compare_speed || (speed.chats == n && speed.sampled == speed.plain_steps()))) {
                predicted = target && n == 16 ? target : draft_ahead_rows(n);
                if (predicted) {
                    uint32_t last = 0;
                    for (const Chat* c : group) last = std::max(last, c->pos);
                    eng.expect = eng.verify_shape(predicted, last, n);
                }
            }
            out = eng.mtp_step_batch(b, false, nullptr, max_d != 0, 4, 0, rows.data(), active);
            if (!eng.prepared) predicted = 0;
            ++st.draft_steps;
        }
        const double first = now();
        st.ms[3] += first-start;
        std::vector<DraftBid> bids;
        std::vector<unsigned> open;
        std::vector<double> reach(n,1.0);
        for (unsigned i = 0; i < n; ++i) {
            Chat& c = *group[i];
            const auto hit = c.text.find();
            const double p = hit.match ? copy_p[SourceChoice::bucket(hit.match)].p() : 0;
            // Controlled mode treats lookup as an enable; cheap suffixes can fill a whole check.
            const size_t have = std::min({size_t(lookup > 0 ? kQ4MaxCheck-1 : 0), c.left-1, c.text.text().size()-hit.next});
            const bool queried = max_d && c.row < out.margin.size();
            const double learned = queried ? c.estimate.chance(0, odds.p(out.margin[c.row])) : 0;
            if (have && p >= .5 && (p >= learned || (have > max_d && p >= .90))) {
                c.copied = true, c.match = hit.match;
                const auto begin = c.text.text().begin() + std::ptrdiff_t(hit.next);
                c.guess.assign(begin, begin + std::ptrdiff_t(have));
                for (unsigned d = 1; d <= have; ++d) bids.push_back({i,d,reach[i] *= p,true});
            } else if (queried && c.left > 1) open.push_back(i);
        }
        std::array<double,24> progress;
        if (fair) for (unsigned i = 0; i < n; ++i) progress[i] = group[i]->estimate.progress;
        std::vector<unsigned> depth;
        for (unsigned d = 1;; ++d) {
            for (unsigned i : open) {
                Chat& c = *group[i];
                c.all.push_back(int32_t(out.tokens[c.row]));
                c.margin.push_back(out.margin[c.row]);
                reach[i] *= c.estimate.chance(d-1, odds.p(c.margin.back()));
                if (reach[i]) bids.push_back({i,d,reach[i],false});
            }
            auto projected = bids;
            for (unsigned i : open) {
                const Chat& c = *group[i];
                double r = reach[i];
                for (unsigned j = d+1; r && j <= max_d && j < c.left; ++j) {
                    r *= c.estimate.held[j-1];
                    projected.push_back({i,j,r,false});
                }
            }
            depth = draft_plan(projected, n, !copy_only, d, costs.get(), tails,
                               fair ? progress.data() : nullptr, redistribute, ahead == 2 ? predicted : 0, target);
            b.clear(), rows.clear();
            std::vector<unsigned> next;
            for (unsigned i : open) if (depth[i] > d) {
                Chat& c = *group[i];
                b.push_back({c.sid,c.pos+d-1,c.all.back()});
                rows.push_back(c.row);
                c.row = uint32_t(next.size());
                next.push_back(i);
            }
            if (next.empty()) break;
            out = eng.mtp_step_batch(b,false,nullptr,true,4,0,rows.data());
            ++st.draft_steps;
            open.swap(next);
        }
        for (unsigned i = 0; i < n; ++i) {
            Chat& c = *group[i];
            if (c.copied) c.guess.resize(depth[i]);
            else c.guess.assign(c.all.begin(), c.all.begin()+depth[i]);
            // All draft launches have finished; for resident tables, let the
            // next gather read the pages instead of issuing 16 hints per row.
            if (inputs.direct || (warm_ple && n >= 9)) continue;
            const auto& h = eng.seq_tok_hist[c.sid];
            c.recent.assign(h.end()-std::ptrdiff_t(std::min<size_t>(2,h.size())),h.end());
            request(c,c.tok);
            for (int32_t t : c.guess) request(c,t);
        }
        if (predicted && std::getenv("VJ_Q4_DRAFT_REPORT")) {
            unsigned width = n;
            for (auto k : depth) width += k;
            matched += width == predicted;
            if (++forecasts % 32 == 0)
                std::fprintf(stderr,"DRAFT_AHEAD chats=%u width=%u matched=%u/%u\n",n,predicted,matched,forecasts);
        }
        draft_ms = now()-start;
        st.ms[4] += now()-first;
    }

    void draft() {
        eng.draft_inputs.clear();
        draft_ms = 0;
        if (chats.empty() || shape()) return;
        if (controlled()) { by_load(); return; }
        const double t0 = now(), rate = bold * rate_tok / rate_ms;
        struct Pick { double reach; Chat* c; };
        size_t room = draft_rows - chats.size();  // rows left for drafts
        // Copied drafts first: they cost no draft step.
        std::vector<Pick> open;
        for (Chat& c : chats) {
            c.guess.clear(), c.all.clear(), c.margin.clear(), c.copied = false;
            const auto hit = c.text.find();
            const double p = hit.match ? copy_p[SourceChoice::bucket(hit.match)].p() : 0;
            const size_t have = hit.match ? std::min({c.text.text().size() - hit.next, size_t(lookup), c.left ? c.left - 1 : 0, room}) : 0;
            if (have && p > 0.75) {
                double reach = 1;
                for (size_t i = 0; i < have; ++i) {
                    reach *= p;
                    if (reach <= rate * row_ms()) break;
                    c.guess.push_back(c.text.text()[hit.next + i]);
                }
                if (c.guess.size() > 1) { c.copied = true, c.match = hit.match, room -= c.guess.size(); continue; }
                c.guess.clear();
            }
            open.push_back({1, &c});
        }
        // The draft layer must see every kept token, also of chats that copy. The pending token's row makes the first draft.
        std::vector<BatchToken> b;
        std::vector<uint32_t> rows;
        for (Chat& c : chats) {
            for (size_t i = 0; i < c.late.size(); ++i) b.push_back({c.sid, c.base + uint32_t(i), c.late[i]});
            b.push_back({c.sid, c.pos - 1u, c.tok});
            rows.insert(rows.end(), c.src.begin(), c.src.end());
            c.row = uint32_t(b.size() - 1);
            const auto& h = eng.seq_tok_hist[c.sid];
            c.recent.assign(h.end() - std::ptrdiff_t(std::min<size_t>(h.size(), 2u)), h.end());
            request(c, c.tok);
            for (const int32_t t : c.guess) request(c, t);
        }
        const bool want = !open.empty() && drafts > 0 && room > 0;
        const bool one = chats.size() == 1;
        if (one) {
            const Chat& c = chats.front();
            if (c.copied) eng.expect = eng.verify_shape(uint32_t(c.guess.size()) + 1u, c.pos + uint32_t(c.guess.size()));
            else if (want) announce(c, 0);
        }
        // One chat: its hidden rows are at the start of the last output already.
        const bool in_place = one && rows[0] == 0u;
        const unsigned active = tails && want ? pending_first(b, rows, chats) : 0;
        BatchOut o = eng.mtp_step_batch(b, false, nullptr, want, in_place ? 0 : 4, 0, in_place ? nullptr : rows.data(), active);
        const double t2 = now();
        st.ms[3] += t2 - t0;
        ++st.draft_steps;
        std::vector<std::pair<double, std::pair<Chat*, size_t>>> all;  // reach of every draft
        for (int d = 0; want; ++d) {
            std::vector<Pick> next;
            double gain = 0;
            for (Pick& x : open) {
                Chat& c = *x.c;
                c.all.push_back(int32_t(o.tokens[c.row]));
                c.margin.push_back(o.margin[c.row]);
                request(c, c.all.back());
                x.reach *= odds.p(c.margin.back());
                const double row = rate * row_ms();
                if ((one ? !odds.keep(x.reach, d + 1) : x.reach <= row) || c.left < size_t(d) + 2) continue;
                all.push_back({x.reach, {&c, size_t(d)}});
                const double g = one ? double(odds.more(x.reach, d + 2)) : x.reach * odds.next() - rate * row_ms();  // one chat: DraftOdds knows the time of every check
                if (d + 1 < drafts && c.left > size_t(d) + 2 && g > 0) next.push_back(x), gain += g;
            }
            if (next.empty() || all.size() >= room || (!one && gain <= rate * (0.35 + 0.03 * double(next.size())))) break;
            b.clear(), rows.clear();
            for (Pick& x : next) {
                b.push_back({x.c->sid, x.c->pos + uint32_t(d), x.c->all.back()});
                rows.push_back(x.c->row);
            }
            for (size_t i = 0; i < next.size(); ++i) next[i].c->row = uint32_t(i);
            if (one) announce(chats.front(), size_t(d) + 1);
            o = one ? eng.mtp_step_batch(b, false, nullptr, true, 2, rows[0]) : eng.mtp_step_batch(b, false, nullptr, true, 4, 0, rows.data());
            ++st.draft_steps;
            open = std::move(next);
        }
        // Too many: the likeliest first. Reach falls along a chat, so its drafts stay without gaps.
        std::stable_sort(all.begin(), all.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        for (size_t i = 0; i < std::min(all.size(), room); ++i) {
            auto [c, d] = all[i].second;
            if (c->guess.size() == d) c->guess.push_back(c->all[d]);
        }
        for (const Pick& x : open) x.c->last_k = std::max<size_t>(x.c->guess.size(), 1);
        if (one) eng.draft_inputs.trim(chats.front().guess.size() + 1);
        draft_ms = now() - t0;
        st.ms[4] += now() - t2;
    }
    // What one more row costs. A price for each further row was no better (build61, seven texts).
    double row_ms() const {
        const size_t n = std::min<size_t>(chats.size() * 2, kMaxBatch - 1);  // about where the next row is added
        return check_ms(n + 1) - check_ms(n);
    }
};

}  // namespace vegajet::q4
