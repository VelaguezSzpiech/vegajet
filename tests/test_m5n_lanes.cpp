// SPDX-License-Identifier: AGPL-3.0-only
// The scheduler of steps over several chats, with a fake model whose next token depends on the whole history of its lane.
#include "tools/m5n/m5n_lane_sched.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>

using namespace vegajet::m5n;

static void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}
static int next_of(uint64_t& h, int token) {
    h = (h ^ uint64_t(token)) * 0x100000001B3ull;
    return int((h >> 20) % 50);
}
static std::vector<int> alone(const LaneRequest& q, const std::vector<int>& eos) {
    uint64_t h = 7;
    int t = 0;
    for (int x : *q.ids) t = next_of(h, x);
    std::vector<int> out{t};
    while (int(out.size()) < q.max_new && std::find(eos.begin(), eos.end(), out.back()) == eos.end()) out.push_back(next_of(h, out.back()));
    return out;
}
struct Fake {
    const std::vector<LaneRequest>& reqs;
    std::map<uint32_t, uint64_t> state;
    std::map<uint32_t, uint32_t> pos;
    std::vector<LaneRow> want;
    size_t right = 0, wrong = 0, early = 0, widest = 0;
    int prefill(uint32_t lane, size_t req, double& ms) {
        check(want.empty(), "a step was announced but a prompt came");
        ms = 1;
        uint64_t h = 7;
        int t = 0;
        for (int x : *reqs[req].ids) t = next_of(h, x);
        state[lane] = h, pos[lane] = uint32_t(reqs[req].ids->size());
        return t;
    }
    std::vector<int> step(const std::vector<LaneRow>& rows, const std::vector<int>& toks, const std::vector<LaneRow>& next, double& ms) {
        ms = 1;
        if (!want.empty()) (want == rows ? right : wrong)++;
        std::vector<int> out;
        for (size_t t = 0; t < rows.size(); ++t) {
            check(!t || rows[t].lane > rows[t - 1].lane, "one row per lane, ascending");
            check(rows[t].pos == pos[rows[t].lane]++, "position of a row");
            out.push_back(next_of(state[rows[t].lane], toks[t]));
        }
        widest = std::max(widest, rows.size());
        want = next;
        early += !next.empty();
        return out;
    }
};

// The same model with drafts. State advances only in commit(), so a wrong keep, position or `from` shows in the ids.
struct FakeSpec {
    const std::vector<LaneRequest>& reqs;
    int mode;  // 0: random timing-free drafts, 1: always right, 2: always wrong
    std::map<uint32_t, uint64_t> state;
    std::map<uint32_t, uint32_t> pos;
    std::map<uint32_t, std::vector<uint64_t>> chain;  // draft states of a lane, by depth
    std::vector<uint32_t> last;                        // lanes of the previous draft call
    std::vector<uint64_t> after;                       // state after each row of the last step
    uint64_t rng = 9, dropped = 0;
    size_t deepest = 0, widest = 0, undrafted = 0;
    int prefill(uint32_t lane, size_t req, double& ms) {
        ms = 1;
        uint64_t h = 7;
        int t = 0;
        for (int x : *reqs[req].ids) t = next_of(h, x);
        state[lane] = h, pos[lane] = uint32_t(reqs[req].ids->size());
        return t;
    }
    std::vector<LaneDraft> draft(int depth, const std::vector<LaneRow>& rows, const std::vector<int>& toks, const std::vector<uint32_t>& from, double& ms) {
        ms = 0.3 + 0.1 * double(rows.size());
        std::vector<LaneDraft> out;
        std::vector<uint32_t> now;
        for (size_t t = 0; t < rows.size(); ++t) {
            const uint32_t l = rows[t].lane;
            check(rows[t].pos == pos[l] + uint32_t(depth), "draft position");
            check(!depth || (from[t] < last.size() && last[from[t]] == l), "row of the previous draft");
            uint64_t h = depth ? chain[l].back() : state[l];
            if (!depth) chain[l].clear();
            int d = next_of(h, toks[t]);
            chain[l].push_back(h);
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            const uint32_t u = uint32_t(rng >> 40) % 100;
            const bool wrong = mode == 2 || (mode == 0 && u < 40);
            if (wrong) d = (d + 1) % 50;
            out.push_back({d, wrong ? 0.3f + float(u % 7) * 0.3f : 1.0f + float(u % 9)});
            now.push_back(l);
        }
        last = now;
        deepest = std::max(deepest, size_t(depth) + 1);
        return out;
    }
    std::vector<int> step(const std::vector<LaneRow>& rows, const std::vector<int>& toks, const std::vector<LaneRow>& next, double& ms) {
        check(next.empty() && rows.size() <= kLaneMaxRows, "rows of a step");
        ms = 5 + 0.7 * double(rows.size());
        std::vector<int> out;
        after.clear();
        for (size_t t = 0; t < rows.size(); ++t) {
            const bool follows = t && rows[t].lane == rows[t - 1].lane;
            uint64_t h = follows ? after.back() : state[rows[t].lane];
            check(rows[t].pos == (follows ? rows[t - 1].pos + 1 : pos[rows[t].lane]), "position of a row");
            out.push_back(next_of(h, toks[t]));
            after.push_back(h);
        }
        widest = std::max(widest, rows.size());
        return out;
    }
    void commit(const std::vector<LaneCommit>& done) {
        for (const LaneCommit& c : done) {
            check(c.keep && c.keep <= c.fed.size() && c.pos == pos[c.lane], "commit");
            state[c.lane] = after[c.first + c.keep - 1], pos[c.lane] += c.keep;
            dropped += c.fed.size() - c.keep, undrafted += !c.drafted;
        }
    }
};

// Requests of a server: a new one only when all lanes are idle, or now and then while they work.
template <class Base> struct Arrive : Base {
    const std::vector<std::vector<int>>* text = nullptr;
    std::vector<LaneRequest>* reqs2 = nullptr;
    int calls = 0;
    bool open() const { return reqs2->size() < text->size(); }
    void more(bool idle) {
        if (open() && (idle || ++calls % 7 == 0)) {
            const size_t i = reqs2->size();
            reqs2->push_back({&(*text)[i], i % 2 ? int(3 + i) : 1});
        }
    }
    int prefill(uint32_t l, size_t q, double& ms) {
        if constexpr (requires { this->want.clear(); }) this->want.clear();
        return Base::prefill(l, q, ms);
    }
};

int main() {
    std::vector<std::vector<int>> prompts;
    std::vector<LaneRequest> reqs;
    for (int i = 0; i < 23; ++i) {
        prompts.emplace_back();
        for (int j = 0; j < 1 + i * 7 % 40; ++j) prompts.back().push_back(i * 31 + j);
    }
    for (int i = 0; i < 23; ++i) reqs.push_back({&prompts[size_t(i)], i % 6 == 5 ? 1 : 3 + i * 5 % 29});
    for (uint32_t lanes : {1u, 2u, 3u, 4u, 8u}) {
        std::map<size_t, LaneResult> got;
        const auto keep = [&](size_t q, const LaneResult& r) { check(got.emplace(q, r).second, "a request ends once"); };
        Fake be{reqs, {}, {}, {}};
        const LaneStats st = run_lanes(be, reqs, lanes, {}, 20, keep);
        check(got.size() == reqs.size(), "every request ends");
        uint64_t tokens = 0, by_rows = 0, steps = 0;
        for (size_t n = 1; n <= kLaneMaxRows; ++n) by_rows += n * st.ms[n].size(), steps += st.ms[n].size();
        for (const auto& [q, r] : got) {
            check(r.ids == alone(reqs[q], {}), "ids as alone");
            uint32_t took = 0;
            for (uint32_t s : r.steps) took += s;
            check(took + 1 == r.ids.size() && !r.eos, "steps of a request");
            tokens += took;
        }
        check(tokens == st.tokens && tokens == by_rows, "token count");
        check(be.widest == lanes, "all lanes in use");
        check(!be.wrong && be.right, "without an EOS the announced rows always come");
        check(lanes == 1 || (st.sparse_mixed && st.moved), "mixed steps");
        // An EOS ends a lane early and is kept in the ids; the announced step is then wrong and must be dropped.
        const std::vector<int> eos{3, 17};
        got.clear();
        struct Lenient : Fake { int prefill(uint32_t l, size_t q, double& ms) { want.clear(); return Fake::prefill(l, q, ms); } } be2{{reqs, {}, {}, {}}};
        run_lanes(be2, reqs, lanes, eos, 20, keep);
        size_t ended = 0;
        for (const auto& [q, r] : got) check(r.ids == alone(reqs[q], eos), "ids as alone with EOS"), ended += r.eos;
        check(got.size() == reqs.size() && ended, "EOS seen");
        if (lanes > 4) continue;
        for (int mode : {0, 1, 2})
            for (const auto& stop : {std::vector<int>{}, eos}) {
                got.clear();
                FakeSpec sp{reqs, mode, {}, {}, {}, {}, {}};
                LaneGate gate;
                const LaneStats s2 = run_lanes_spec(sp, reqs, lanes, stop, 20, 3, gate, keep);
                uint64_t made = 0, fed = 0, accepted = 0, on_card = 0;
                for (const auto& [q, r] : got) {
                    check(r.ids == alone(reqs[q], stop), "ids as alone with drafts");
                    uint32_t took = 0, ks = 0;
                    for (uint32_t s : r.steps) took += s;
                    for (uint32_t s : r.k_hist) ks += s;
                    check(took == ks && took + r.accepted + 1 == r.ids.size(), "steps and accepted drafts of a request");
                    made += r.ids.size() - 1, fed += took + r.drafted, accepted += r.accepted;
                }
                for (size_t n = 1; n <= kLaneMaxRows; ++n) on_card += n * s2.ms[n].size();
                check(got.size() == reqs.size() && made == s2.tokens && accepted == s2.accepted && fed == on_card, "totals with drafts");
                check(s2.draft_runs && (mode != 2 || !stop.empty() || sp.undrafted), "drafts are made, and left out when they never hold");
                if (mode == 1) check(s2.accepted > s2.tokens / 4 && !sp.dropped && sp.deepest > 1, "right drafts are used");
                if (mode == 0) check(sp.dropped && s2.accepted, "some drafts fail");
                if (mode == 2) check(!s2.accepted && s2.drafted < s2.lane_steps / 2, "wrong drafts are given up");
                if (lanes == 4 && mode == 1) check(sp.widest == kLaneMaxRows, "full steps");
            }
    }
    {   // --serve: requests arrive one by one; some end with their first token while no other lane works
        std::vector<std::vector<int>> text;
        for (int i = 0; i < 12; ++i) text.push_back({i + 1, 5, i % 3});
        const auto drive = [&](auto& be, std::vector<LaneRequest>& reqs, const std::vector<int>& eos, auto run) {
            std::map<size_t, LaneResult> got;
            be.text = &text, be.reqs2 = &reqs;
            run([&](size_t q, const LaneResult& r) { got[q] = r; });
            check(got.size() == text.size(), "every request that arrives is answered");
            for (const auto& [q, r] : got) check(r.ids == alone(reqs[q], eos), "ids of a request that arrives late");
        };
        for (const auto& eos : {std::vector<int>{}, std::vector<int>{3, 17, 20, 30, 40}}) {
            for (uint32_t lanes : {1u, 2u, 4u}) {
                std::vector<LaneRequest> a, b;
                Arrive<Fake> raw{{a, {}, {}, {}}};
                drive(raw, a, eos, [&](auto done) { run_lanes(raw, a, lanes, eos, 20, done); });
                LaneGate gate;
                Arrive<FakeSpec> spec{{b}};
                drive(spec, b, eos, [&](auto done) { run_lanes_spec(spec, b, lanes, eos, 20, 3, gate, done); });
            }
        }
    }
    std::puts("m5n lanes: all checks passed");
}
