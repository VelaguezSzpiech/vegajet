// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in split verification. Each physical launch respects the compiled row ABI.
#pragma once
#include <cstdio>
#ifdef M5N_SUFFIX
#include "core/suffix_governor.hpp"
#include "core/suffix_trie.hpp"
inline bool nano_suffix=false, nano_force=false;
#endif
#include "m5n_lane_sched.hpp"

namespace vegajet::m5n {

struct WideStats {
    uint64_t rounds = 0, split = 0, probes = 0, backoffs = 0;
    size_t max_rows = 0;
};

namespace wide {
#ifdef M5N_PACKED
// A sparse second batch costs almost as much as a full draft. Smaller
// cohorts keep the per-round cost estimate in LaneGate.
constexpr bool second_batch(size_t active, size_t eligible) {
    return active < 9 || eligible * 5 >= active * 4;
}
#endif

struct Candidate {
    uint32_t lane;
    int limit;
    std::array<int, kMtpDepth + 1> in{};
    std::array<float, kMtpDepth> margin{};
    std::array<double, kMtpDepth + 1> reach{1};
    int depth = 0;
    uint32_t from = 0;
    bool suffix=false;
};

struct Plan {
    double tokens = -1;
    // Signed run length per lane, negative denotes the second launch.
    std::array<int, kLaneMaxLanes> runs{};
    size_t rows = 0;
    double rate = -1;
};

struct Curve {
    std::array<double, kLaneMaxRows + 1> ms{0, 4.84, 6.07, 6.88, 7.58, 8.3, 9.05, 9.8, 10.55};
    std::array<bool, kLaneMaxRows + 1> measured{};
    Curve() {
#if defined(M5N_PACKED) && defined(M5N_WIDE30)
        // Warm start from the three-card 250K sweep. Avoid extrapolating across tile boundaries.
        ms = {0, 6.6, 8.2, 9.1, 10, 11.8, 12.6, 13.4, 13.6, 16, 16.1, 16.6, 17.4, 18.3, 19.1, 20.2,
              21, 23, 25.3, 25.9, 26.6, 27.5, 28.4, 29.4, 30.5, 34.4, 34.9, 35, 36, 37.2, 37.4};
#else
        for (size_t n = 9; n < ms.size(); ++n) ms[n] = ms[n - 1] + 0.75;
#endif
    }
    void observe(size_t n, double t) {
        if (t <= 0) return;
#ifdef M5N_PACKED
        ms[n] += 0.12 * (t - ms[n]);
#else
        ms[n] += (measured[n] ? 0.1 : 1.0) * (t - ms[n]);
#endif
        measured[n] = true;
    }
};

// Exact prefix-constrained D-cut. A lane is indivisible across launches. For
// each pair of launch sizes, maximize sum of prefix survival probabilities,
// then compare expected throughput using the observed physical cost curve.
inline Plan select(const std::vector<Candidate>& active, const Curve& cost, double draft_ms, bool probe) {
    constexpr size_t m = kLaneMaxRows;
#ifdef M5N_SUFFIX
    if(nano_force){
        Plan p; p.tokens=0;
        for(auto& c:active){p.runs[c.lane]=1+c.depth;p.rows+=1+c.depth;p.tokens+=1+c.depth;}
        if(p.rows<=m)return p;
    }
#endif
    if (active.size()<=m && std::none_of(active.begin(), active.end(), [](const Candidate& c) { return c.depth; })) {
        Plan direct;
        direct.rows = active.size();
        direct.tokens = double(direct.rows);
        direct.rate = direct.tokens / (cost.ms[direct.rows] + draft_ms);
        for (const auto& c : active) direct.runs[c.lane] = 1;
        return direct;
    }
    using Grid = std::array<std::array<Plan, m + 1>, m + 1>;
    Grid prev{}, next{};
    prev[0][0].tokens = 0;
    const bool split = m==8 && active.size() > 4;
    for (const auto& c : active) {
        for (auto& row : next) for (auto& p : row) p.tokens = -1;
        for (size_t a = 0; a <= m; ++a) for (size_t b = 0; b <= m; ++b) {
            const Plan& src = prev[a][b];
            if (src.tokens < 0) continue;
            double gain = src.tokens;
            for (int d = 0; d <= c.depth; ++d) {
                gain += c.reach[d];
                const auto offer = [&](Plan& dst, int run) {
                    if (gain <= dst.tokens) return;
                    dst = src;
                    dst.tokens = gain;
                    dst.runs[c.lane] = run;
                };
                const size_t n = size_t(d + 1);
                if (a + n <= m) offer(next[a+n][b], d + 1);
                if (split && a && b + n <= m) offer(next[a][b+n], -(d + 1));
            }
        }
        prev.swap(next);
    }
    Plan best, broad;
    for (size_t a = 1; a <= m; ++a) for (size_t b = 0; b <= m; ++b) {
        Plan p = prev[a][b];
        if (p.tokens < 0 || (b && a + b <= m)) continue;
        p.rows = a + b;
        p.rate = p.tokens / (cost.ms[a] + cost.ms[b] + draft_ms);
        if (p.rate > best.rate) best = p;
        if (b && p.rate > broad.rate) broad = p;
#if defined(M5N_PACKED) && defined(M5N_WIDE30)
        // Sample an unseen wider tile once when almost every proposed token should survive.
        if (active.size() >= 9 && !b && a > 16 && !cost.measured[a] && p.tokens >= 0.98 * a)
            broad = p;
#endif
    }
#if defined(M5N_PACKED) && defined(M5N_WIDE30)
    if (broad.rows > best.rows && broad.rate >= 0.9 * best.rate) return broad;
#endif
    return probe && broad.tokens > 0 ? broad : best;
}
}  // namespace wide

// probe_every counts full rounds. Set to 1 to stress split verification on
// every eligible full round, or 0 to disable forced exploration.
template <class Backend, class Done>
LaneStats run_lanes_wide(Backend& be, const std::vector<LaneRequest>& reqs, uint32_t lanes,
                         const std::vector<int>& eos, uint32_t topk, int max_k, LaneGate& gate,
                         Done done, WideStats* report = nullptr, uint32_t probe_every = 32) {
    if (!lanes || lanes > kLaneMaxLanes || max_k < 1 || max_k > kMtpDepth)
        throw std::invalid_argument("m5n: wide scheduler requires valid lanes and depth 1..3");
    LaneStats st;
    WideStats counts;
    wide::Curve curve;
#ifdef M5N_PACKED
    curve.ms = {0,    6.6,  8.2,  9.1,  10,   10.7, 11.3, 11.7, 12.4, 13.0, 13.9, 14.7, 15.7, 16,   16.3, 16.8,
                17.8, 18.6, 19.2, 20.6, 20.3, 22,   23.4, 24,   23.8, 25.3, 26.1, 26.6, 27.1, 27.4, 27.7};
#endif
    LanePool<Backend, Done> pool{be, reqs, eos, done, st, {}};
    pool.at.resize(lanes);
    uint64_t full_rounds = 0;
    bool backoff = false;
    size_t peak_active=0;
#ifdef M5N_SUFFIX
    std::vector<sfx::SuffixIndex> tries(lanes);
    std::vector<spec::SuffixGovernor> gov(lanes);
    uint64_t offers=0,hits=0,tried=0;
#endif
    for (;;) {
        pool.arrivals();
        pool.fill();
        std::vector<wide::Candidate> active;
        for (uint32_t i = 0; i < lanes; ++i) {
            const auto& l = pool.at[i];
            if (l.busy) active.push_back({i, std::min(max_k, pool.left(l) - 1), {l.r.ids.back()}});
        }
        if (active.empty()) {
            peak_active=0;
            if (pool.open()) continue;
#ifdef M5N_SUFFIX
            if(nano_suffix)fprintf(stderr,"suffix offers %llu tried %llu accepted %llu\n",(unsigned long long)offers,(unsigned long long)tried,(unsigned long long)hits);
#endif
            if (report) *report = counts;
            return st;
        }
        if (active.size()>peak_active) {
            peak_active=active.size();
            std::fprintf(stderr,"active decode lanes %zu\n",peak_active);
        }
        ++counts.rounds;
        const bool full = active.size() == kLaneMaxRows;
        const bool probe = full && probe_every && full_rounds % probe_every == 0;
        full_rounds += full;
        const bool skip = full && backoff && !probe;
        counts.backoffs += skip;
        double draft_ms = 0;
#ifdef M5N_SUFFIX
        if(nano_suffix && !skip)for(auto& c:active){
            const auto& lane=pool.at[c.lane];
            const auto& ids=lane.r.ids;
            auto& t=tries[c.lane];
            auto& g=gov[c.lane];
            if(ids.size()==1){
                t=sfx::SuffixIndex{};g=spec::SuffixGovernor{};
                const auto& prompt=*reqs[lane.req].ids;
                t.reserve(6144);
                for(size_t i=prompt.size()>4096?prompt.size()-4096:0;i<prompt.size();++i)t.push(prompt[i]);
            }
            size_t seed=std::min<size_t>(4096,reqs[lane.req].ids->size());
            for(size_t j=t.history().size()-seed;j<ids.size();++j)t.push(ids[j]);
            auto dec=g.decide();
            if(c.limit<=0 || !dec.enabled || t.longest_match().length<5)continue;
            auto chain=t.draft(std::min<int>(dec.k,c.limit));
            if(chain.empty())continue;
            c.suffix=true;++offers;
            for(int token:chain){
                ++c.depth;c.in[c.depth]=token;c.reach[c.depth]=c.reach[c.depth-1]*0.92;
                if(pool.is_eos(token))break;
            }
            c.limit=c.depth;
        }
#endif
        // Finish a group's entire draft chain while its Rank::h remains
        // valid. All live lanes needing a previous hidden row are drafted
        // before either verify launch spills any of the three hb slots.
        for (size_t start = 0; !skip && start < active.size(); start += kDraftBatch) {
            for (int d = 0; d < max_k; ++d) {
                std::vector<wide::Candidate*> go;
                std::vector<LaneRow> rows;
                std::vector<int> toks;
                std::vector<uint32_t> from;
                std::vector<double> reach;
#ifdef M5N_PACKED
                const double confidence = active.size() >= 9 ? 0.80 : 0;
#else
                constexpr double confidence = 0;
#endif
                for (size_t j = start; j < std::min(start + size_t(kDraftBatch), active.size()); ++j) {
                    auto& c = active[j];
                    if (c.suffix || c.limit <= d || c.depth != d ||
                        (d && c.reach[d] <= (confidence > 0 ? confidence : gate.row_cost())))
                        continue;
                    go.push_back(&c);
                    reach.push_back(c.reach[d]);
                    rows.push_back({c.lane, pool.at[c.lane].pos + uint32_t(d)});
                    toks.push_back(c.in[d]);
                    from.push_back(c.from);
                }
#ifdef M5N_PACKED
                if (d == 1 && !wide::second_batch(active.size(), go.size())) break;
#endif
                if (go.empty() ||
                    (d && confidence == 0 && !gate.worth_drafting(d, reach, 2 * kLaneMaxRows - active.size())))
                    break;
                double ms = 0;
                const auto out = be.draft(d, rows, toks, from, ms);
                gate.drafted(go.size(), ms);
                draft_ms += ms;
                ++st.draft_runs;
                st.drafts += go.size();
                for (size_t j = 0; j < go.size(); ++j) {
                    auto& c = *go[j];
                    c.in[d+1] = out[j].token;
                    c.margin[d] = out[j].margin;
                    c.reach[d+1] = c.reach[d] * gate.odds.p(d, c.margin[d]);
                    c.from = uint32_t(j);
                    ++c.depth;
                    if (pool.is_eos(c.in[d+1])) c.limit = d + 1;
                }
            }
        }
#ifdef M5N_PACKED
        // A lane losing successive draft slots should get the next marginal slot.
        // Four virtual rounds at 1.6 tokens smooth the first few decisions.
        if (active.size() >= 9) {
            auto rate = [&](uint32_t i) {
                const auto& a = pool.at[i].r;
                return (double(a.ids.size() - 1) + 6.4) / (4 + a.k_hist[0] + a.k_hist[1] + a.k_hist[2] + a.k_hist[3]);
            };
            double avg = 0;
            for (const auto& c : active) avg += rate(c.lane);
            avg /= active.size();
            for (auto& c : active)
                for (int j = 1; j <= c.depth; ++j)
                    c.reach[j] *= std::clamp(1.0 + 0.65 * (avg - rate(c.lane)), 0.60, 1.4);
        }
#endif
        const auto plan = wide::select(active, curve, draft_ms, probe);
        const bool split = plan.rows > kLaneMaxRows;
        double verify_ms = 0;
        counts.split += split;
        counts.probes += probe && split;
        counts.max_rows = std::max(counts.max_rows, plan.rows);
        st.draft_ms += draft_ms;
        for (int pass = 0; pass <= int(split); ++pass) {
            std::vector<LaneRow> rows;
            std::vector<int> toks;
            std::vector<LaneCommit> commits;
            std::vector<const wide::Candidate*> group;
            for (const auto& c : active) {
                const int n = (pass ? -1 : 1) * plan.runs[c.lane];
                if (n <= 0) continue;
                const auto pos = pool.at[c.lane].pos;
                commits.push_back({c.lane, pos, uint32_t(rows.size()), {c.in.begin(), c.in.begin()+n}, 0, c.depth > 0 && !c.suffix});
                group.push_back(&c);
                for (int i = 0; i < n; ++i) {
                    rows.push_back({c.lane, pos + uint32_t(i)});
                    toks.push_back(c.in[i]);
                }
            }
            double ms = 0;
            const auto pred = be.step(rows, toks, {}, ms);
            curve.observe(rows.size(), ms);
            verify_ms += ms;
            const double overhead = pass ? 0 : draft_ms;
            st.step(rows, topk, ms + overhead);
            for (auto& l : pool.at) if (l.busy) {
                l.r.decode_ms += ms + overhead;
                ++st.lane_steps;
            }
            size_t made = 0;
            std::vector<LaneCommit> live;
            for (size_t j = 0; j < group.size(); ++j) {
                const auto& c = *group[j];
                auto& l = pool.at[c.lane];
                auto& cm = commits[j];
                const int k = int(cm.fed.size()) - 1;
                for (int i = 0; i <= k; ++i) {
                    const int token = pred[cm.first + size_t(i)];
                    const bool match = i < c.depth && c.in[i+1] == token;
                    if (!c.suffix && i < c.depth) gate.odds.learn(i, c.margin[i], match);
                    if (i < k) ++l.r.tried[i], l.r.hit[i] += match;
                    l.r.ids.push_back(token);
                    ++cm.keep;
                    if (pool.is_eos(token) || !match) break;
                }
#ifdef M5N_SUFFIX
                if(nano_suffix){
                    if(c.suffix){tried+=k;hits+=cm.keep-1;gov[c.lane].observe(k,cm.keep-1,ms);}
                    else if(!k)gov[c.lane].observe_plain(ms);
                }
#endif
                made += cm.keep;
                l.pos += cm.keep;
                l.r.drafted += uint32_t(k);
                l.r.accepted += cm.keep - 1;
                st.drafted += uint64_t(k);
                st.accepted += cm.keep - 1;
                ++l.r.k_hist[k];
                ++l.r.steps[rows.size()];
                pool.finish(l);
                if (l.busy) live.push_back(cm);
            }
            st.tokens += made;
            gate.stepped(rows.size(), ms, overhead, made);
            // cm.first refers to this physical launch only.
            be.commit(live);
        }
        // Compare predicted yield against a single full launch using actual
        // time paid, including all drafts. Zero timing means an untimed backend.
        if (full && !skip && verify_ms > 0)
            backoff = plan.tokens * curve.ms[active.size()] <= double(active.size()) * (verify_ms + draft_ms);
    }
}
}  // namespace vegajet::m5n
