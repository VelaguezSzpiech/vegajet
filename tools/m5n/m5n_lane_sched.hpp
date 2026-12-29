// SPDX-License-Identifier: AGPL-3.0-only
// Free lanes take queued prompts. Only lanes with a first token advance together,
// by one greedy token per step (run_lanes) or by one plus the accepted drafts (run_lanes_spec). No device code here; the
// backend runs the prompts, drafts and steps (tests/test_m5n_lanes.cpp has a fake one).
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "core/m5n_spec.hpp"
#include "ops/kernels/m5n/vj_m5n_lanes_abi.hpp"

namespace vegajet::m5n {

struct LaneRequest { const std::vector<int>* ids; int max_new; };
struct LaneResult {
    std::vector<int> ids;
    uint32_t lane = 0;
    bool eos = false;
    double prefill_ms = 0, decode_ms = 0;               // decode: all decode steps while live, with their drafts
    std::array<uint32_t, kLaneMaxRows + 1> steps{};     // those steps by their number of rows
    uint32_t drafted = 0, accepted = 0;                 // drafts verified; drafts whose token went out
    std::array<uint32_t, kMtpDepth + 1> k_hist{};
    std::array<uint32_t, kMtpDepth> tried{}, hit{};
};
struct LaneStats {
    std::array<std::vector<float>, kLaneMaxRows + 1> ms;  // time of every step, by rows
    double prefill_ms = 0, decode_ms = 0, draft_ms = 0;   // decode_ms contains draft_ms
    uint64_t tokens = 0;        // made by steps; the first token of a request belongs to its prompt
    uint64_t lane_steps = 0;    // sum over the steps of their lanes
    uint64_t sparse_mixed = 0;  // steps with rows on both sides of the sparse threshold
    uint64_t moved = 0;         // steps whose rows sit at different positions
    uint64_t draft_runs = 0, drafts = 0, drafted = 0, accepted = 0;  // launches, their rows, verified, accepted
    void step(const std::vector<LaneRow>& rows, uint32_t topk, double took) {
        size_t sparse = 0;
        bool apart = false;
        for (const LaneRow& w : rows) sparse += w.pos + 1 > topk, apart |= w.lane != rows[0].lane && w.pos != rows[0].pos;
        if (ms[rows.size()].size() < 1u << 20) ms[rows.size()].push_back(float(took));  // a server runs for days
        decode_ms += took;
        sparse_mixed += sparse && sparse < rows.size();
        moved += apart;
    }
};

// The lanes and the queue behind them. Backend: int prefill(lane, request index, double& ms).
// done(request index, result) is called when a request ends.
template <class Backend, class Done>
struct LanePool {
    // A partial prompt holds its lane and rings exclusively. busy means
    // decode-ready, so no draft, step or commit can see an unfinished prompt.
    struct Lane {
        bool busy = false;
        size_t req = 0;
        uint32_t pos = 0;
        LaneResult r;
        bool prompting = false;
    };
    Backend& be;
    const std::vector<LaneRequest>& reqs;
    const std::vector<int>& eos;
    Done done;
    LaneStats& st;
    std::vector<Lane> at;
    size_t queued = 0;
    uint32_t cursor = 0;
    bool pending() const {
        return std::any_of(at.begin(), at.end(), [](const Lane& l) { return l.prompting; });
    }

    bool is_eos(int t) const { return std::find(eos.begin(), eos.end(), t) != eos.end(); }
    int left(const Lane& l) const { return reqs[l.req].max_new - int(l.r.ids.size()); }
    void finish(Lane& l) {  // if its last token ends it
        l.r.eos = is_eos(l.r.ids.back());
        if (!l.r.eos && left(l) > 0) return;
        done(l.req, l.r);
        l.busy = false;
    }
    // Requests that came in since the last step; waits for one when no lane has work.
    void arrivals() {
        if constexpr (requires { be.more(true); })
            be.more(queued == reqs.size() && std::none_of(at.begin(), at.end(), [](const Lane& l) { return l.busy || l.prompting; }));
    }
    // No lane has work left: is this the end, or can requests still come in?
    bool open() const {
        if (pending() || queued < reqs.size()) return true;
        if constexpr (requires { be.open(); }) return be.open();
        return false;
    }
    void ready(Lane& l, int first) {
        l.prompting = false;
        l.busy = true;
        l.r.ids.push_back(first);
        l.pos = uint32_t(reqs[l.req].ids->size());
        finish(l);
    }
    void fill() {
        if (at.empty()) throw std::invalid_argument("m5n: scheduler needs a lane");
        constexpr bool supports_slices = requires(uint32_t lane, size_t i, uint32_t& pos, double& ms) {
            be.interleave();
            be.prefill_slice(lane, i, pos, ms);
        };
        bool sliced = false;
        if constexpr (supports_slices) sliced = be.interleave();
        while (queued < reqs.size()) {
            uint32_t best = uint32_t(at.size());
            uint64_t score = 0;
            for (uint32_t i = 0; i < at.size(); ++i) if (!at[i].busy && !at[i].prompting) {
                uint64_t hit = 0;
                if constexpr (requires { be.affinity(i, queued); }) hit = be.affinity(i, queued);
                if (best == at.size() || hit > score) best = i, score = hit;
            }
            if (best == at.size()) break;
            Lane& l = at[best];
            l = Lane{false, queued++, 0, {}, true};
            l.r.lane = best;
            if (!sliced) {
                const int first = be.prefill(best, l.req, l.r.prefill_ms);
                st.prefill_ms += l.r.prefill_ms;
                ready(l, first);
            }
        }
        // One chunk total per decode round. Poll the input between slices
        // even at EOF or when all occupied lanes are still reading prompts.
        if constexpr (supports_slices) if (sliced) {
            for (uint32_t n = 0; n < at.size(); ++n) {
                const uint32_t i = (cursor + n) % at.size();
                Lane& l = at[i];
                if (!l.prompting) continue;
                cursor = (i + 1) % at.size();
                double ms = 0;
                const uint32_t before = l.pos;
                const int first = be.prefill_slice(i, l.req, l.pos, ms);
                l.r.prefill_ms += ms;
                st.prefill_ms += ms;
                if (first >= 0) ready(l, first);
                else if (first != -1 || l.pos <= before || l.pos >= reqs[l.req].ids->size())
                    throw std::logic_error("m5n: invalid prefill continuation");
                break;
            }
        }
    }
};

// Backend also: std::vector<int> step(rows, tokens, next rows, double& ms).
template <class Backend, class Done>
LaneStats run_lanes(Backend& be, const std::vector<LaneRequest>& reqs, uint32_t lanes, const std::vector<int>& eos,
                    uint32_t topk, Done done) {
    LaneStats st;
    LanePool<Backend, Done> pool{be, reqs, eos, done, st, {}};
    pool.at.resize(lanes);
    for (;;) {
        pool.arrivals();
        pool.fill();
        std::vector<LaneRow> rows, next;
        std::vector<int> toks;
        bool refill = false;
        for (uint32_t i = 0; i < lanes; ++i) {
            const auto& l = pool.at[i];
            if (!l.busy) continue;
            rows.push_back({i, l.pos});
            toks.push_back(l.r.ids.back());
            if (pool.left(l) > 1) next.push_back({i, l.pos + 1});
            else refill |= pool.queued < reqs.size();
        }
        if (rows.empty()) {
            if (pool.open()) continue;  // the new requests ended with their first token
            return st;
        }
        if (refill || pool.pending()) next.clear();  // a prompt runs before the next step
        double ms = 0;
        const std::vector<int> out = be.step(rows, toks, next, ms);
        st.step(rows, topk, ms);
        st.tokens += rows.size(), st.lane_steps += rows.size();
        for (size_t t = 0; t < rows.size(); ++t) {
            auto& l = pool.at[rows[t].lane];
            l.r.ids.push_back(out[t]);
            l.r.decode_ms += ms;
            ++l.r.steps[rows.size()];
            ++l.r.k_hist[0];
            ++l.pos;
            pool.finish(l);
        }
    }
}

// Which drafts of a shared step are worth making and verifying. Odds per (depth, margin) come from DraftGate; the price of a
// row is what one more row adds to the shared step, times the tokens per ms that all lanes make together.
class LaneGate {
public:
    LaneGate() {
        for (size_t m=9;m<prior_.size();++m) prior_[m]=prior_[m-1]+0.75, draft_ms_[m]=draft_ms_[m-1]+0.1;
        for (size_t m = 2; m < prior_.size(); ++m) add(prior_sum_, m, prior_[m], 4);
        data_ = {};
    }
    DraftGate odds{true};
    double row_ms() const {  // slope of a line through the step times of 2 rows and more
        const double n = prior_sum_[0] + data_[0], x = prior_sum_[1] + data_[1], y = prior_sum_[2] + data_[2],
                     xx = prior_sum_[3] + data_[3], xy = prior_sum_[4] + data_[4];
        return std::max(0.0, (n * xy - x * y) / (n * xx - x * x));
    }
    double row_cost() const { return rate() * row_ms(); }  // in tokens
    double rate() const { return tok_ / ms_; }
    bool worth_drafting(int depth, const std::vector<double>& reach, size_t room) const {
        std::vector<double> g;
        for (double p : reach) g.push_back(odds.gain(depth, p, row_cost()));
        std::sort(g.rbegin(), g.rend());
        double sum = 0;
        for (size_t i = 0; i < g.size() && i < room; ++i) sum += g[i];
        return sum > rate() * draft_ms_[std::min(reach.size(), draft_ms_.size() - 1)];
    }
    void drafted(size_t rows, double ms) { if (ms > 0) draft_ms_[rows] += 0.05 * (ms - draft_ms_[rows]); }
    void stepped(size_t rows, double ms, double draft_ms, size_t tokens) {
        if (!(ms > 0)) return;
        for (double& v : data_) v *= 0.99;
        if (rows > 1) add(data_, rows, ms, 1);
        tok_ = tok_ * 0.98 + double(tokens), ms_ = ms_ * 0.98 + ms + draft_ms;
    }

private:
    using Sums = std::array<double, 5>;  // weight, rows, ms, rows^2, rows ms
    static void add(Sums& s, size_t rows, double ms, double w) {
        const double m = double(rows);
        s[0] += w, s[1] += w * m, s[2] += w * ms, s[3] += w * m * m, s[4] += w * m * ms;
    }
    // Two to four rows as measured on the cards, more rows extrapolated; a draft launch over several chats is a guess.
    std::array<double, kLaneMaxRows + 1> prior_{0, 4.84, 6.07, 6.88, 7.58, 8.3, 9.05, 9.8, 10.55};
    Sums prior_sum_{}, data_{};
    std::array<double, kLaneMaxRows + 1> draft_ms_{0, 0.36, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1};
    double tok_ = 25, ms_ = 50;
};

struct LaneDraft { int token; float margin; };
// Rows of one chat in the last step: fed tokens, how many of them stay, and whether the draft launches wrote its first row.
struct LaneCommit { uint32_t lane, pos, first; std::vector<int> fed; uint32_t keep; bool drafted; };

// Backend also: std::vector<LaneDraft> draft(depth, rows, tokens, from, double& ms): the next draft of each row's chat; from[t] is
// the chat's row in the previous call for depth > 0. void commit(const std::vector<LaneCommit>&) after every step.
template <class Backend, class Done>
LaneStats run_lanes_spec(Backend& be, const std::vector<LaneRequest>& reqs, uint32_t lanes, const std::vector<int>& eos,
                         uint32_t topk, int max_k, LaneGate& gate, Done done) {
    LaneStats st;
    LanePool<Backend, Done> pool{be, reqs, eos, done, st, {}};
    pool.at.resize(lanes);
    struct Try { uint32_t lane; std::vector<int> in; std::vector<float> margin; double reach = 1; int limit = 0, k = 0; uint32_t from = 0; };
    std::array<bool, kLaneMaxLanes> deferred{};
    for (uint64_t n = 1;; ++n) {
        pool.arrivals();
        pool.fill();
        std::vector<Try> act;
        for (uint32_t i = 0; i < lanes; ++i) {
            const auto& l = pool.at[i];
            if (l.busy) act.push_back({i, {l.r.ids.back()}, {}, 1, std::min(max_k, pool.left(l) - 1), 0, 0});  // a step emits at most k + 1
        }
        if (act.empty()) {
            if (pool.open()) continue;
            return st;
        }
        // Rotate the four hardware draft slots. A high-confidence verification can
        // borrow a row only from a non-drafting lane that advanced last step.
        if (act.size() > 4) {
            std::rotate(act.begin(), act.begin() + (n - 1) % act.size(), act.end());
            std::stable_partition(act.begin(), act.end(), [&](const Try& a) { return deferred[a.lane]; });
        }
        const size_t borrow = std::min<size_t>(2, act.size() > 4 ? act.size() - 4 : 0);
        const size_t budget = kLaneMaxRows + borrow;
        size_t total = act.size();  // rows of the step so far
        double draft_ms = 0;
        for (int d = 0; d < max_k && total < budget; ++d) {
            std::vector<Try*> go;
            std::vector<double> reach;
            for (Try& a : act) if (&a - act.data() < 4 && a.k == d && a.limit > d) go.push_back(&a), reach.push_back(a.reach);
            const size_t room = budget - total;
            // Now and then a first draft is made anyway, so that its odds and its price stay known.
            if (go.empty() || !(gate.worth_drafting(d, reach, room) || (d == 0 && (act.size() == kLaneMaxRows || n % 32 == 0)))) break;
            std::vector<LaneRow> rows;
            std::vector<int> toks;
            std::vector<uint32_t> from;
            for (Try* a : go) rows.push_back({a->lane, pool.at[a->lane].pos + uint32_t(d)}), toks.push_back(a->in.back()), from.push_back(a->from);
            double ms = 0;
            const std::vector<LaneDraft> out = be.draft(d, rows, toks, from, ms);
            gate.drafted(go.size(), ms);
            draft_ms += ms, ++st.draft_runs, st.drafts += go.size();
            for (size_t t = 0; t < go.size(); ++t) {
                Try& a = *go[t];
                a.in.push_back(out[t].token), a.margin.push_back(out[t].margin);
                a.reach *= gate.odds.p(d, out[t].margin);
                a.from = uint32_t(t);
            }
            std::stable_sort(go.begin(), go.end(), [](const Try* a, const Try* b) { return a->reach > b->reach; });
            for (size_t t = 0; t < go.size() && t < room && go[t]->reach > gate.row_cost(); ++t) {
                if (total >= kLaneMaxRows && go[t]->reach < 0.90) break;
                ++go[t]->k, ++total;
            }
        }
        std::vector<LaneRow> rows;
        std::vector<int> toks;
        deferred.fill(false);
        while (total > kLaneMaxRows) {
            deferred[act.back().lane] = true;
            act.pop_back();
            --total;
        }
        std::vector<LaneCommit> keep;
        for (const Try& a : act) {
            const uint32_t pos = pool.at[a.lane].pos;
            keep.push_back({a.lane, pos, uint32_t(rows.size()), {a.in.begin(), a.in.begin() + a.k + 1}, 0, a.in.size() > 1});
            for (int i = 0; i <= a.k; ++i) rows.push_back({a.lane, pos + uint32_t(i)}), toks.push_back(a.in[size_t(i)]);
        }
        double ms = 0;
        const std::vector<int> pred = be.step(rows, toks, {}, ms);
        for (auto& l : pool.at) if (l.busy) l.r.decode_ms += ms + draft_ms;
        st.step(rows, topk, ms + draft_ms);
        st.draft_ms += draft_ms;
        size_t made = 0;
        std::vector<LaneCommit> live;
        for (size_t j = 0; j < act.size(); ++j) {
            const Try& a = act[j];
            auto& l = pool.at[a.lane];
            const int* p = pred.data() + keep[j].first;
            int hit = 0;
            while (hit < a.k && a.in[size_t(hit) + 1] == p[hit]) ++hit;
            for (int i = 0; i < int(a.margin.size()) && i <= hit; ++i) gate.odds.learn(i, a.margin[size_t(i)], a.in[size_t(i) + 1] == p[i]);
            for (int i = 0; i < a.k && i <= hit; ++i) ++l.r.tried[size_t(i)], l.r.hit[size_t(i)] += i < hit;
            int out = 0;
            do l.r.ids.push_back(p[out]); while (!pool.is_eos(p[out++]) && out <= hit);
            made += size_t(out);
            l.r.drafted += uint32_t(a.k), l.r.accepted += uint32_t(out - 1);
            st.drafted += uint64_t(a.k), st.accepted += uint64_t(out - 1);
            ++l.r.k_hist[size_t(a.k)];
            ++l.r.steps[rows.size()];
            l.pos += uint32_t(out);
            keep[j].keep = uint32_t(out);
            pool.finish(l);
            if (l.busy) live.push_back(keep[j]);
        }
        st.tokens += made, st.lane_steps += act.size() + std::count(deferred.begin(), deferred.end(), true);
        gate.stepped(rows.size(), ms, draft_ms, made);
        be.commit(live);
    }
}

}  // namespace vegajet::m5n
