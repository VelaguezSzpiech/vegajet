// SPDX-License-Identifier: AGPL-3.0-only
// Request-local greedy DSpark policy. The selector never commits tokens: only
// the existing target verifier decides which prefix (and bonus) is valid.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace vegajet::ds41round {

constexpr uint32_t max_m = 12;
enum class Source { RawSeed, Root, Suffix, Neural, Splice, Probe };

struct Config {
    // Indexed by physical M, not K. No promotion of unmeasured wide rows.
    std::array<double, max_m + 1> verify_ms{{0, 18.0, 13.5, 19.8, 21.6, 24.3, 25.4}};
    double raw_seed_ms = 9.37, draft_ms = 2.66;
    double hysteresis = 0.05, ema = 0.25;
    uint32_t reprobe = 8;
    bool fixed = false;
};

struct Draft {
    std::array<int32_t, max_m - 1> ids{};
    std::array<float, max_m - 1> p{}; // conditional, NOT cumulative
    uint32_t n = 0, neural = 0, match = 0;
    bool adaptive_short = false;
};

struct Options {
    uint32_t room = 0;     // min(common verify M-1, remaining tokens, context-1)
    uint32_t slots = 0;    // available neural predictions, not suffix capacity
    uint32_t pos = 0;
    bool raw_seed = false; // numerically distinct: requires caller opt-in
    bool root_m1 = true;   // otherwise root uses the existing M=2 guess path
    Draft suffix;
};

struct Choice {
    Source source = Source::Root;
    uint32_t k = 0, m = 0;
    double expected = 1, cost_ms = 0;
    Draft draft;
    double rate() const { return cost_ms > 0 ? expected / cost_ms : 0; }
};

struct Trial { uint32_t reached = 0, passed = 0; };

class Policy {
public:
    explicit Policy(Config config = {}) : cfg_(config) {}

    // Free alternatives pay no D here. Use only previously observed confidence
    // to forecast a launch; a probe is NOT a commitment to verify any draft.
    Choice prelaunch(const Options& o) const {
        Choice free = baseline(o, 0);
        const uint32_t n = std::min({o.room, o.slots, max_m - 1});
        if (!n) return free;
        const bool due = zeros_ >= std::max(1u, cfg_.reprobe);
        Draft forecast = forecast_;
        for (uint32_t j = forecast.n; j < n; ++j) forecast.p[j] = 0.5f;
        forecast.neural = forecast.n = n;
        Choice probe;
        score(o, Source::Neural, forecast, cfg_.draft_ms, probe);
        const double margin = last_paid_ ? 1.0 / (1 + cfg_.hysteresis) : 1 + cfg_.hysteresis;
        // Never time out a winning free suffix. Reprobe after a run of
        // zero-depth rounds even if the cached prose forecast is still poor.
        if ((free.k == 0 && (!forecast_.n || due)) || probe.rate() > free.rate() * margin) {
            probe.source = Source::Probe;
            return probe;
        }
        return free;
    }

    // One denominator convention for EVERY option after launch, including
    // raw, root, and a switch back to a CPU suffix. Never re-cut the winner.
    Choice postlaunch(const Options& o, const Draft& neural, const std::vector<Draft>& splices, double measured_d) {
        const double paid = !cfg_.fixed && valid(measured_d) ? measured_d : cfg_.draft_ms;
        forecast_.p = neural.p;
        forecast_.n = neural.n;
        Choice best = baseline(o, paid);
        score(o, Source::Neural, neural, paid, best);
        for (const auto& splice : splices) score(o, Source::Splice, splice, paid, best);
        return best;
    }

    // A rejection tests exactly one additional conditional; a truncated run
    // (length/stop/guard) tests none beyond A. Never populate unvisited bins.
    void observe(const Options& o, const Choice& c, bool paid, uint32_t a, bool censored,
                 uint32_t actual_m, double draft_ms, double target_ms) {
        last_paid_ = paid;
        zeros_ = c.k ? 0u : (paid ? 1u : zeros_ + 1u);
        if (cfg_.fixed) return;
        if (paid) update(cfg_.draft_ms, draft_ms);
        if (!actual_m || actual_m != c.m || actual_m > max_m) return;
        update(c.source == Source::RawSeed ? cfg_.raw_seed_ms : cfg_.verify_ms[actual_m], target_ms);
        for (uint32_t j = 0; j < c.k && (j < a || (j == a && !censored)); ++j) {
            auto& t = trials_[bin(o, c.source, c.draft, c.m, j)];
            ++t.reached;
            t.passed += j < a;
        }
    }

    Trial trial(const Options& o, Source src, const Draft& d, uint32_t m, uint32_t j) const {
        if (j >= d.n || j >= max_m - 1) return {};
        const auto it = trials_.find(bin(o, src, d, m, j));
        return it == trials_.end() ? Trial{} : it->second;
    }

private:
    static bool valid(double ms) { return ms > 0 && std::isfinite(ms); }
    static double prob(float p) { return std::isfinite(p) ? std::clamp(double(p), 0., 1.) : 0.; }
    void update(double& v, double ms) {
        if (valid(ms)) v = valid(v) ? v + cfg_.ema * (ms - v) : ms;
    }
    static uint32_t bin(const Options& o, Source src, const Draft& d, uint32_t m, uint32_t j) {
        const auto confidence = std::min(3u, uint32_t(prob(d.p[j]) * 4));
        const auto match = d.match >= 8 ? 2u : d.match >= 4 ? 1u : 0u;
        return (uint32_t(src) << 16) | (uint32_t(o.pos >= 8192) << 15) | (match << 12) |
               (confidence << 8) | (m << 4) | j;
    }
    Choice baseline(const Options& o, double paid) const {
        const uint32_t m = o.root_m1 ? 1u : 2u;
        Choice best;
        if (o.root_m1 || o.room) best = {Source::Root, 0, m, 1, paid + cfg_.verify_ms[m], {}};
        if (o.raw_seed || !best.m) {
            Choice raw{Source::RawSeed, 0, 1, 1, paid + cfg_.raw_seed_ms, {}};
            if (raw.rate() > best.rate()) best = raw;
        }
        score(o, Source::Suffix, o.suffix, paid, best);
        return best;
    }
    void score(const Options& o, Source src, const Draft& d, double paid, Choice& best) const {
        uint32_t cap = std::min({max_m - 1, o.room, d.n});
        if (src == Source::Neural) cap = std::min(cap, o.slots);
        if (src == Source::Splice && (!d.neural || d.neural >= cap || d.neural > o.slots)) return;
        const uint32_t first = src == Source::Splice ? d.neural + 1 : 1;
        for (uint32_t k = first; k <= cap; ++k) {
            const uint32_t m = k + 1;
            if (!valid(cfg_.verify_ms[m])) continue;
            double survival = 1, expected = 1;
            for (uint32_t j = 0; j < k; ++j) {
                // Four prior observations smooth sparse reach buckets. Each
                // conditional is multiplied once: E[U] = 1 + sum P(A >= j).
                const Trial t = trial(o, src, d, m, j);
                survival *= (4 * prob(d.p[j]) + t.passed) / (4 + double(t.reached));
                expected += survival;
            }
            const double cost = paid + cfg_.verify_ms[m];
            if (expected / cost > best.rate()) best = {src, k, m, expected, cost, d};
        }
    }
    Config cfg_;
    Draft forecast_;
    bool last_paid_ = false;
    uint32_t zeros_ = 0;
    std::unordered_map<uint32_t, Trial> trials_;
};

// Aggregate only; do not dump prompt or predicted IDs. M=0 denotes serial
// fallback, not a cheap sample for the requested batch's timing bucket.
struct Stats {
    using Count = unsigned long long;
    Count launches = 0, before = 0, after = 0, accepted = 0, bonuses = 0;
    Count idle = 0, capped = 0, serial = 0;
    std::array<Count, 5> sources{};
    std::array<Count, max_m + 1> rows{}, useful{};
    double d = 0, v = 0;
    void add(const Choice& c, uint32_t k_before, bool paid, uint32_t m, uint32_t a,
             double draft_ms, double target_ms) {
        launches += paid;
        before += k_before;
        after += c.k;
        accepted += a;
        ++sources.at(static_cast<size_t>(c.source));
        ++rows.at(m);
        ++useful.at(1 + a);
        serial += !m;
        d += draft_ms;
        v += target_ms;
    }
    void log(double wall_ms) const {
        std::string hist;
        for (uint32_t i = 0; i <= max_m; ++i) if (rows[i]) hist += " M" + std::to_string(i) + ":" + std::to_string(rows[i]);
        for (uint32_t i = 1; i <= max_m; ++i) if (useful[i]) hist += " U" + std::to_string(i) + ":" + std::to_string(useful[i]);
        // H is residual wall time, including the sink. Emit a single line even with concurrent requests.
        std::fprintf(stderr, "[ds41-round-v2] paid=%llu K_before=%llu K_after=%llu A=%llu bonus=%llu "
                     "raw+seed/root/suffix/neural/splice=%llu/%llu/%llu/%llu/%llu D_ms=%.2f V_ms=%.2f H_ms=%.2f "
                     "fallback=no_seed:%llu,cap:%llu,serial:%llu,cost_zero:%llu%s\n",
                     launches, before, after, accepted, bonuses, sources[0], sources[1], sources[2], sources[3], sources[4],
                     d, v, wall_ms - d - v, idle, capped, serial, sources[0] + sources[1] - idle - capped, hist.c_str());
    }
};

} // namespace vegajet::ds41round
