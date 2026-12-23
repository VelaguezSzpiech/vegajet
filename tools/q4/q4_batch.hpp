// SPDX-License-Identifier: AGPL-3.0-only
// Several chats at once with drafts. A round checks the drafts of all chats in one step, then makes the next drafts for all of them together.
// Between the two halves the step buffers are free: there a new prompt is read, chunk by chunk, while the other chats go on.
// Every chat gets the tokens plain decoding would give it.
#pragma once
#include <functional>
#include <list>

#include "tools/q4/q4_cache.hpp"
#include "tools/q4/q4_lookup.hpp"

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

    explicit BatchChats(Q4Instance& e) : eng(e) {
        for (uint32_t i = eng.max_seqs; i-- > 0;) free_.push_back(i);
    }
    size_t active() const { return chats.size(); }
    bool full() const { return free_.empty() || chats.size() + reading_ >= kMaxBatch; }

    // Reads the prompt; the other chats go on meanwhile. The first token is passed to emit before this returns.
    // limit: new tokens at most; prompt and limit must fit the context with kQ4MaxCheck to spare.
    void add(PrefixCache& cache, const std::vector<int32_t>& prompt, size_t limit, Emit emit, std::function<void(const Done&)> done = {}) {
        if (full()) vjhsa::die("too many chats");
        if (prompt.empty() || !limit || prompt.size() + limit + kQ4MaxCheck > eng.max_seq) vjhsa::die("chat does not fit the context");
        const uint32_t sid = free_.back();
        free_.pop_back();
        ++reading_;
        const int32_t first = cache.prefill(sid, prompt, kMaxBatch, true, [this] { if (!chats.empty()) round(); });
        --reading_;
        Chat& c = chats.emplace_back();
        c.sid = sid, c.pos = uint32_t(prompt.size()), c.left = limit, c.emit = std::move(emit), c.done = std::move(done);
        c.text.append(prompt);
        give(c, first);
        if (!c.over && c.left > 1 && drafts > 0) {  // the drafts of the other chats are made already: the step buffers are free
            const BatchOut o = eng.mtp_step_batch({{sid, c.pos - 1u, first}}, false, nullptr, true, 1);
            c.all = {int32_t(o.tokens[0])}, c.margin = {o.margin[0]};
            if (odds.p(c.margin[0]) > bold * rate_tok / rate_ms * row_ms()) c.guess = c.all;
        } else if (!c.over) {
            eng.mtp_step_batch({{sid, c.pos - 1u, first}}, false, nullptr, false, 1);
        }
        sweep();
    }

    // One check of all chats and the drafts for the next one.
    void round() {
        if (chats.empty()) return;
        size_t rows = 0;
        for (const Chat& c : chats) rows += c.guess.size() + 1;
        for (; rows > kMaxBatch; --rows)  // a chat joined after the drafts were made
            std::max_element(chats.begin(), chats.end(), [](const Chat& x, const Chat& y) { return x.guess.size() < y.guess.size(); })->guess.pop_back();
        const double t0 = now();
        std::vector<BatchToken> b;
        for (Chat& c : chats) {
            c.row = uint32_t(b.size());
            for (size_t i = 0; i <= c.guess.size(); ++i) b.push_back({c.sid, c.pos + uint32_t(i), i ? c.guess[i - 1] : c.tok});
        }
        if (chats.size() == 1) {  // if all drafts hold, the next round starts like this
            const Chat& c = chats.front();
            const uint32_t n = uint32_t(b.size()), end = c.pos + n - 1u;
            if (n > 1) eng.expect = c.copied ? eng.refresh_shape(n, end) : eng.draft_shape(n, end, 0, 0);
        }
        const double cards = eng.phase_ms[2];
        const BatchOut o = eng.step_batch(b, true, nullptr, true);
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
            if (c.copied) copy_p[SourceChoice::bucket(c.match)].see(a, k);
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
        eng.rollback_seqs(back);
        const double t1 = now();
        st.ms[2] += t1 - tr;
        rate_tok = rate_tok * 0.95 + double(made), rate_ms = rate_ms * 0.95 + (t1 - t0) + draft_ms;
        if (chats.size() == 1 && !chats.front().all.empty()) odds.time(int(chats.front().all.size()), draft_ms, int(b.size()), t1 - t0, int(made));
        ++st.rounds, st.rows += b.size();
        sweep();
        draft();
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
    std::list<Chat> chats;
    std::vector<uint32_t> free_;
    uint32_t reading_ = 0;
    DraftOdds odds;
    std::array<Share, SourceChoice::kBuckets> copy_p{Share{3.5, 10}, Share{6, 10}, Share{8, 10}, Share{9.3, 10}};
    double rate_tok = 5, rate_ms = 10, draft_ms = 0;

    static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    void give(Chat& c, int32_t t) {
        c.tok = t;
        c.text.append(t);
        if (!c.left || !--c.left) c.over = true;
        if (!c.emit(t)) c.over = true;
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
        if (eng.stage_inputs && chats.size() == 1 && !c.copied) eng.draft_inputs.requested(t, rows);
        c.recent.push_back(t);
    }
    // With one chat the step after draft d can be recorded while that draft runs.
    void announce(const Chat& c, size_t d) {
        if (d + 1 < c.last_k) eng.expect = eng.draft_shape(1, c.pos + uint32_t(d), 2, d ? 0u : uint32_t(c.late.size()));
        else eng.expect = eng.verify_shape(uint32_t(d) + 2u, c.pos + uint32_t(d) + 1u);
    }

    void draft() {
        eng.draft_inputs.clear();
        draft_ms = 0;
        if (chats.empty()) return;
        const double t0 = now(), rate = bold * rate_tok / rate_ms;
        struct Pick { double reach; Chat* c; };
        size_t room = kMaxBatch - chats.size();  // rows left for drafts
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
        BatchOut o = eng.mtp_step_batch(b, false, nullptr, want, in_place ? 0 : 4, 0, in_place ? nullptr : rows.data());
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
