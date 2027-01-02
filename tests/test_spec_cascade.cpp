// SPDX-License-Identifier: AGPL-3.0-only
// core/spec_cascade: suffix continuation degrees vs brute force, the confidence-gated SUFFIX_ONLY / NEURAL_DRAFTER
// decision and its env toggle, EVICT expert-union dedup + exact budget truncation (hand example and brute force at
// Ornith shapes: 48 MoE layers, 256 experts, top-8), a lossless greedy verify loop on repetitive code / prose /
// math streams (and a random control), and the CPU budget of < 100 us per step at a 16K-token history (-O3).
#include "core/spec_cascade.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>

using namespace vegajet;
using namespace vegajet::spec_cascade;

namespace {

#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
constexpr bool kTimingBuild = true;
#else
constexpr bool kTimingBuild = false;  // sanitizers / -O0: latency is reported, not enforced
#endif

// Longest L such that the last L tokens also occur ending at an earlier index; returns (L, first such end).
std::pair<uint32_t, int64_t> brute_match(const std::vector<int32_t>& h) {
    const int64_t n = static_cast<int64_t>(h.size());
    for (int64_t L = n - 1; L >= 1; --L)
        for (int64_t e = L - 1; e < n - 1; ++e) {
            bool ok = true;
            for (int64_t k = 0; k < L && ok; ++k) ok = h[e - k] == h[n - 1 - k];
            if (ok) return {static_cast<uint32_t>(L), e};
        }
    return {0, -1};
}

// Brute-force longest suffix of history + tail that already occurred in history, with its first earlier end.
std::pair<uint32_t, int64_t> brute_match_after(const std::vector<int32_t>& h, const std::vector<int32_t>& tail) {
    if (tail.empty()) return brute_match(h);
    std::vector<int32_t> q = h;
    q.insert(q.end(), tail.begin(), tail.end());
    const int64_t hs = static_cast<int64_t>(h.size());
    const int64_t qs = static_cast<int64_t>(q.size());
    const int64_t max_l = std::min(hs, qs);
    for (int64_t L = max_l; L >= 1; --L)
        for (int64_t e = L - 1; e < hs; ++e) {
            bool ok = true;
            for (int64_t k = 0; k < L && ok; ++k) ok = h[static_cast<size_t>(e - k)] == q[static_cast<size_t>(qs - 1 - k)];
            if (ok) return {static_cast<uint32_t>(L), e};
        }
    return {0, -1};
}

// Distinct tokens that followed an occurrence of s (ending before the last history position); optionally the
// number of such occurrences and how many of them were followed by `tok`.
uint32_t brute_degree(const std::vector<int32_t>& h, const std::vector<int32_t>& s, int32_t tok = -1,
                      uint32_t* occ = nullptr, uint32_t* hits = nullptr) {
    std::set<int32_t> f;
    uint32_t o = 0, c = 0;
    const size_t L = s.size(), n = h.size();
    for (size_t e = L - 1; e + 1 < n; ++e)
        if (std::equal(s.begin(), s.end(), h.begin() + static_cast<std::ptrdiff_t>(e + 1 - L))) {
            f.insert(h[e + 1]);
            ++o;
            if (h[e + 1] == tok) ++c;
        }
    if (occ) *occ = o;
    if (hits) *hits = c;
    return static_cast<uint32_t>(f.size());
}

double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size())))];
}

// --- synthetic token streams -------------------------------------------------------------------------------
std::vector<int32_t> code_stream(size_t n, std::mt19937& rng) {
    // Templated statements over a keyword range with varying identifiers / literals.
    const std::vector<std::vector<int32_t>> tmpl = {
        {101, 102, 103, 900, 104, 105, 106, 900, 107, 901, 108, 900, 109, 110},  // for (int i = 0; i < N; ++i) {
        {111, 900, 112, 902, 113, 114, 903, 112, 902, 113, 115, 904, 116},        //   a[i] = b[i] + c;
        {117, 118, 119, 902, 120, 121, 122, 123},                                 //   if (x) return y;
        {124, 116},                                                               // }
    };
    std::vector<int32_t> s;
    while (s.size() < n) {
        const int32_t i_var = 1000 + static_cast<int32_t>(rng() % 6u), lit = 2000 + static_cast<int32_t>(rng() % 40u);
        const int32_t a = 1100 + static_cast<int32_t>(rng() % 30u), b = 1200 + static_cast<int32_t>(rng() % 30u);
        for (int32_t t : tmpl[0]) s.push_back(t == 900 ? i_var : t == 901 ? lit : t);
        for (uint32_t k = 0, nb = 1u + rng() % 3u; k < nb; ++k) {
            const auto& body = tmpl[1u + rng() % 2u];
            for (int32_t t : body) s.push_back(t == 900 ? a : t == 902 ? i_var : t == 903 ? b : t == 904 ? lit : t);
        }
        for (int32_t t : tmpl[3]) s.push_back(t);
    }
    s.resize(n);
    return s;
}

std::vector<int32_t> prose_stream(size_t n, std::mt19937& rng) {
    // Zipf words with recurring multi-word phrases (names, idioms, repeated clauses).
    std::vector<double> w(5000);
    for (size_t i = 0; i < w.size(); ++i) w[i] = 1.0 / static_cast<double>(i + 1);
    std::discrete_distribution<int32_t> zipf(w.begin(), w.end());
    std::vector<std::vector<int32_t>> phrases(40);
    for (auto& p : phrases) {
        p.resize(6u + rng() % 7u);
        for (auto& t : p) t = 3000 + zipf(rng);
    }
    std::vector<int32_t> s;
    while (s.size() < n) {
        if (rng() % 10u < 4u) {
            const auto& p = phrases[rng() % phrases.size()];
            s.insert(s.end(), p.begin(), p.end());
        } else {
            for (uint32_t k = 0, nw = 1u + rng() % 4u; k < nw; ++k) s.push_back(3000 + zipf(rng));
        }
    }
    s.resize(n);
    return s;
}

std::vector<int32_t> math_stream(size_t n, std::mt19937& rng) {
    // Step-by-step arithmetic: "x_k = x_{k-1} + d ;" with digit tokens, restating the same expression shape.
    std::vector<int32_t> s;
    auto digits = [&](uint32_t v) {
        std::vector<int32_t> d;
        do { d.push_back(10 + static_cast<int32_t>(v % 10u)); v /= 10u; } while (v);
        s.insert(s.end(), d.rbegin(), d.rend());
    };
    uint32_t x = rng() % 50u;
    while (s.size() < n) {
        const uint32_t d = 1u + rng() % 9u;
        s.push_back(40); s.push_back(41);  // "x" "="
        digits(x); s.push_back(42); digits(d); s.push_back(41); digits(x + d); s.push_back(43);
        x = (x + d) % 1000u;
        if (rng() % 16u == 0) { s.push_back(44); s.push_back(45); s.push_back(46); s.push_back(43); }  // "so we get ;"
    }
    s.resize(n);
    return s;
}

std::vector<int32_t> random_stream(size_t n, std::mt19937& rng) {
    std::vector<int32_t> s(n);
    for (auto& t : s) t = static_cast<int32_t>(rng() % 50000u);
    return s;
}

Routing routing_of(int32_t tok) {
    Routing r(48);
    uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(tok)) * 0x9E3779B97F4A7C15ull + 1;
    for (uint32_t l = 0; l < 48; ++l)
        for (uint32_t k = 0; k < 8; ++k) {
            h ^= h >> 31; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 27;
            r[l].push_back(static_cast<uint16_t>(h % 256u));
        }
    return r;
}

struct LoopStats {
    uint64_t cycles = 0, suffix_cycles = 0, suffix_proposed = 0, suffix_accepted = 0;
    uint64_t neural_proposed = 0, neural_accepted = 0, evicted = 0;
};

// Greedy speculative decoding of `target` (the target model's own greedy stream) from a prompt prefix.
LoopStats run_loop(const std::vector<int32_t>& target, size_t prompt, CascadeConfig cfg, std::mt19937& rng,
                   std::vector<int32_t>* out) {
    ZeroTaxCascade c(cfg);
    c.reserve(target.size() + 16);
    out->assign(target.begin(), target.begin() + static_cast<std::ptrdiff_t>(prompt));
    c.commit(*out);
    UnionBudget budget;
    budget.max_unique_per_layer = 40;  // ~5 tokens of top-8 fan-out per MoE layer
    LoopStats st;
    while (out->size() < target.size()) {
        const size_t pos = out->size();
        CascadeStep step = c.decide();
        std::vector<int32_t> draft;
        const bool sfx = step.source == DraftSource::SUFFIX_ONLY;
        if (sfx) {
            draft = step.draft;
        } else {
            for (size_t j = 0; j < 4 && pos + j < target.size(); ++j)  // mock neural drafter: ~65% per token
                draft.push_back(rng() % 100u < 65u ? target[pos + j] : -5);
        }
        std::vector<Routing> cand = {routing_of(out->back())};
        for (int32_t t : draft) cand.push_back(routing_of(t));
        ExpertUnion u;
        std::string err;
        VJ_CHECK(expert_union_truncate(cand, 48, 256, budget, &u, &err));
        const auto kept = truncate_draft(draft, u);
        VJ_CHECK(kept.size() + 1u == u.keep && u.max_layer_after[u.keep - 1u] <= 40u);
        st.evicted += draft.size() - kept.size();
        size_t acc = 0;
        while (acc < kept.size() && pos + acc < target.size() && kept[acc] == target[pos + acc]) ++acc;
        std::vector<int32_t> commit(target.begin() + static_cast<std::ptrdiff_t>(pos),
                                    target.begin() + static_cast<std::ptrdiff_t>(std::min(target.size(), pos + acc + 1u)));
        out->insert(out->end(), commit.begin(), commit.end());  // accepted drafts + the verifier's own token
        c.commit(commit);
        ++st.cycles;
        (sfx ? st.suffix_proposed : st.neural_proposed) += kept.size();
        (sfx ? st.suffix_accepted : st.neural_accepted) += acc;
        if (sfx) ++st.suffix_cycles;
    }
    VJ_CHECK(c.stats().steps == st.cycles && c.stats().suffix_only == st.suffix_cycles);
    return st;
}

std::vector<int32_t> repeat_stream(size_t n) {
    static const std::vector<int32_t> period = {501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512};
    std::vector<int32_t> s;
    s.reserve(n);
    while (s.size() < n) s.insert(s.end(), period.begin(), period.end());
    s.resize(n);
    return s;
}

// Cost model from the calibrated verify table (same seeds as CostAwareDepthGovernor): suffix-only cycles pay
// no DSpark draft launch; neural cycles pay verify(M) + draft (raw M=1 fallback pays raw_ms).
double sim_verify_ms(uint32_t rows) {
    if (rows <= 1u) return 9.37;
    if (rows == 2u) return 0.5 * (9.37 + 19.8);
    if (rows == 3u) return 19.8;
    if (rows == 4u) return 21.6;
    if (rows == 5u) return 24.3;
    if (rows == 6u) return 25.4;
    return 25.4 + static_cast<double>(rows - 6u) * 1.1;
}

struct SpliceSimStats {
    uint64_t cycles = 0, suffix_cycles = 0, neural_cycles = 0;
    uint64_t proposed = 0, accepted = 0, suffix_proposed = 0, suffix_accepted = 0;
    uint64_t splices = 0, splice_tokens = 0, adaptive_steps = 0, short_backoffs = 0;
    int32_t max_draft = 0;
    double time_ms = 0.0;
    double e_accepted() const { return cycles ? static_cast<double>(accepted) / static_cast<double>(cycles) : 0.0; }
    double tokens_per_cycle() const { return cycles ? 1.0 + e_accepted() : 0.0; }
    double tok_s() const { return time_ms > 0.0 ? static_cast<double>(accepted + cycles) / time_ms * 1000.0 : 0.0; }
};

// Greedy speculative simulation over `target`: the mock neural drafter proposes up to 3 tokens (72% correct per
// token); suffix drafts/splices follow the cascade config. Output is always the target stream (100% lossless).
SpliceSimStats run_splice_sim(const std::vector<int32_t>& target, size_t prompt, CascadeConfig cfg,
                              uint32_t verify_max_drafts, std::vector<int32_t>* out) {
    ZeroTaxCascade c(cfg);
    c.reserve(target.size() + 16u);
    out->assign(target.begin(), target.begin() + static_cast<std::ptrdiff_t>(prompt));
    c.commit(*out);
    SpliceSimStats st;
    const uint32_t neural_max_drafts = verify_max_drafts > 5u ? 5u : verify_max_drafts;
    while (out->size() < target.size()) {
        const size_t pos = out->size();
        const CascadeStep step = c.decide();
        const bool sfx = step.source == DraftSource::SUFFIX_ONLY && !step.draft.empty();
        std::vector<int32_t> draft;
        if (sfx) {
            draft = step.draft;
            draft.resize(std::min<size_t>(draft.size(), verify_max_drafts));
            ++st.suffix_cycles;
            if (step.suffix.adaptive_short) ++st.adaptive_steps;
        } else {
            ++st.neural_cycles;
            const size_t kd = std::min<size_t>({size_t(3), size_t(verify_max_drafts), target.size() - pos});
            for (size_t j = 0; j < kd; ++j) {
                const bool ok = ((pos * 7u + j * 13u + 11u) % 100u) < 72u;
                draft.push_back(ok ? target[pos + j] : -7 - static_cast<int32_t>(j));
            }
            if (cfg.splice && !draft.empty()) {
                const uint32_t cap = std::min<uint32_t>(
                    verify_max_drafts, static_cast<uint32_t>(c.effective_max_draft()));
                const uint32_t add = c.splice_after_neural(draft, cap);
                if (add) { ++st.splices; st.splice_tokens += add; }
            } else if (!cfg.splice && !draft.empty()) {
                const size_t cap = std::min<size_t>(neural_max_drafts, verify_max_drafts);
                if (draft.size() < cap) {
                    const size_t extra_max = std::min<size_t>(cap - draft.size(), cfg.max_draft);
                    const SuffixExtension ext = c.extension_after(draft, static_cast<uint32_t>(extra_max));
                    if (!ext.tokens.empty() && ext.match_length >= cfg.min_match) {
                        const size_t add = std::min<size_t>(ext.tokens.size(), extra_max);
                        draft.insert(draft.end(), ext.tokens.begin(), ext.tokens.begin() + static_cast<std::ptrdiff_t>(add));
                    }
                }
            }
        }
        if (static_cast<int32_t>(draft.size()) > st.max_draft) st.max_draft = static_cast<int32_t>(draft.size());
        size_t acc = 0;
        while (acc < draft.size() && pos + acc < target.size() && draft[acc] == target[pos + acc]) ++acc;
        const size_t take = std::min(target.size() - pos, acc + 1u);
        std::vector<int32_t> commit(target.begin() + static_cast<std::ptrdiff_t>(pos),
                                    target.begin() + static_cast<std::ptrdiff_t>(pos + take));
        out->insert(out->end(), commit.begin(), commit.end());
        c.commit(commit);
        c.observe_cycle(sfx, static_cast<uint32_t>(draft.size()), static_cast<uint32_t>(acc));
        ++st.cycles;
        st.proposed += draft.size();
        st.accepted += acc;
        if (sfx) { st.suffix_proposed += draft.size(); st.suffix_accepted += acc; }
        const uint32_t rows = static_cast<uint32_t>(draft.size()) + 1u;
        st.time_ms += sfx ? sim_verify_ms(rows) : (draft.empty() ? 9.37 : sim_verify_ms(rows) + 2.7);
    }
    st.short_backoffs = c.stats().short_match_backoffs;
    return st;
}

} // namespace

int main() {
    {
        CascadeConfig cfg;
        cfg.enabled = true;
        cfg.min_match = 4;
        cfg.max_draft = 5;
        ZeroTaxCascade c(cfg);
        c.commit(std::vector<int32_t>{8,9,10,11,12,13,14,77,8,9,10});
        VJ_CHECK(c.peek().source == DraftSource::NEURAL_DRAFTER);
        const float strong[] = {.9f,.9f,.9f,.9f};
        const float weak[] = {.9f,.1f,.2f,.2f};
        std::vector<int32_t> draft{11,99,98,97};
        VJ_CHECK(c.splice_weak_tail(draft, strong) == 4 && draft[1] == 99);
        VJ_CHECK(c.splice_weak_tail(draft, weak) == 1);
        VJ_CHECK((draft == std::vector<int32_t>{11,12,13,14}));
        draft[0] = 88;
        VJ_CHECK(c.splice_weak_tail(draft, weak) == 4 && draft[0] == 88);
        VJ_CHECK(c.peek().source == DraftSource::NEURAL_DRAFTER && c.stats().steps == 0);
    }
    {
        // Adaptive SuffixGovernor: high-confidence suffix hits stay SUFFIX_ONLY (0 ms draft), a failing
        // prose streak backs off to the neural DSpark drafter, and a lean probe re-arms on acceptance while
        // a failed probe starts a fresh cool-down.
        CascadeConfig cfg;
        cfg.enabled = true;
        cfg.max_draft = 5;
        cfg.min_match = 4;
        cfg.min_confidence = 0.0;
        cfg.min_confident = 1;
        const std::vector<int32_t> period = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
        ZeroTaxCascade c(cfg);
        for (int k = 0; k < 3; ++k) c.commit(period);
        c.commit({10, 11, 12, 13});
        const CascadeStep cold = c.decide();
        VJ_CHECK(cold.source == DraftSource::SUFFIX_ONLY && cold.governor_enabled && !cold.governor_probe &&
                 cold.governor_k == 5 && cold.draft.size() == 5);
        c.observe_cycle(DraftSource::SUFFIX_ONLY, 5, 0);
        VJ_CHECK(c.peek().source == DraftSource::SUFFIX_ONLY);   // one miss is tolerated
        c.observe_cycle(DraftSource::SUFFIX_ONLY, 5, 0);         // second consecutive miss -> backoff
        const CascadeStep off = c.decide();
        VJ_CHECK(off.source == DraftSource::NEURAL_DRAFTER && !off.governor_enabled && off.governor_k == 0);
        VJ_CHECK(off.suffix.confident >= 1 && c.stats().governor_backoffs == 1);
        c.observe_cycle(DraftSource::NEURAL_DRAFTER, 5, 2);     // neural cycles feed the cool-down (DSpark + splice)
        for (int i = 0; i < 6; ++i) c.observe_cycle(DraftSource::NEURAL_DRAFTER, 0, 0);
        const CascadeStep still_off = c.peek();
        VJ_CHECK(still_off.source == DraftSource::NEURAL_DRAFTER && !still_off.governor_enabled);
        c.observe_cycle(DraftSource::NEURAL_DRAFTER, 0, 0);     // final cool-down cycle arms the probe
        const CascadeStep probe = c.decide();
        VJ_CHECK(probe.source == DraftSource::SUFFIX_ONLY && probe.governor_probe && probe.governor_k == 1 &&
                 probe.draft.size() == 1);
        c.observe_cycle(DraftSource::SUFFIX_ONLY, 1, 1);         // accepted probe re-arms the full suffix draft
        const CascadeStep back_on = c.peek();
        VJ_CHECK(back_on.source == DraftSource::SUFFIX_ONLY && !back_on.governor_probe && back_on.governor_k == 5 &&
                 back_on.draft.size() == 5 && c.governor().enabled() && c.governor().probes() == 1);
        VJ_CHECK(c.governor().suffix_cycles() == 2 && c.governor().backoffs() == 1);

        // Rolling acceptance floor and failed-probe cool-down on the standalone governor.
        SuffixGovernorConfig gc;
        gc.fail_streak = 1;
        gc.backoff_cycles = 2;
        gc.probe_k = 1;
        AdaptiveSuffixGovernor gov(gc);
        gov.observe_cycle(true, 4, 0);
        SuffixGovernorDecision d = gov.decide(5);
        VJ_CHECK(!d.enabled && d.k == 0 && d.backoffs == 1 && d.backoff_left == 2);
        gov.observe_cycle(false, 0, 0);
        gov.observe_cycle(false, 0, 0);
        d = gov.decide(5);
        VJ_CHECK(d.enabled && d.probe && d.k == 1);
        gov.observe_cycle(true, 1, 0);                          // failed probe -> another cool-down
        d = gov.decide(5);
        VJ_CHECK(!d.enabled && d.k == 0 && d.backoffs == 2 && d.probes == 1);
        SuffixGovernorConfig floor_cfg;
        floor_cfg.fail_streak = 0;                              // disable streak rule; test window floor only
        floor_cfg.backoff_cycles = 4;
        AdaptiveSuffixGovernor floor_gov(floor_cfg);
        floor_gov.observe_cycle(true, 5, 1);
        VJ_CHECK(floor_gov.decide(5).enabled);                  // 0.20 < 0.25 but only 1 sample (< min_attempts 2)
        floor_gov.observe_cycle(true, 5, 1);                    // 2 samples at 0.20 -> below rolling floor
        d = floor_gov.decide(5);
        VJ_CHECK(!d.enabled && d.acceptance < 0.25 && d.backoffs == 1);
    }
    std::mt19937 rng(20261125);
    uint64_t checks = 0;

    // --- continuation degrees and confidences vs brute force ---
    for (int alpha : {2, 3, 5}) {
        for (int rep = 0; rep < 3; ++rep) {
            CascadeConfig cfg;
            cfg.enabled = true;
            cfg.max_draft = 6;
            cfg.min_match = 1;
            cfg.min_confident = 1;
            ZeroTaxCascade c(cfg);
            std::vector<int32_t> h;
            for (int i = 0; i < 160; ++i) {
                const int32_t t = static_cast<int32_t>(rng() % static_cast<uint32_t>(alpha));
                c.commit(t);
                h.push_back(t);
                const auto ref = brute_match(h);
                const SuffixDraft d = c.suffix_draft();
                VJ_CHECK(d.match_length == ref.first);
                if (!ref.first) { VJ_CHECK(d.tokens.empty()); continue; }
                std::vector<int32_t> ctx(h.end() - ref.first, h.end());
                std::vector<int32_t> seq = h;  // history + chain, for the order-N support context
                VJ_CHECK(d.tokens.size() == std::min<size_t>(6, h.size() - 1 - static_cast<size_t>(ref.second)));
                double conf = 1.0;
                for (size_t j = 0; j < d.tokens.size(); ++j) {
                    VJ_CHECK(d.tokens[j] == h[static_cast<size_t>(ref.second) + 1 + j]);
                    const uint32_t deg = brute_degree(h, ctx);
                    VJ_CHECK(d.degree[j] == deg && deg >= 1);
                    uint32_t occ = 0, hits = 0;
                    if (seq.size() >= 4) brute_degree(h, std::vector<int32_t>(seq.end() - 4, seq.end()), d.tokens[j], &occ, &hits);
                    VJ_CHECK(d.support[j] == occ);
                    const double p = static_cast<double>(hits) / (occ + 1.0);
                    VJ_CHECK(std::fabs(d.prob[j] - p) < 1e-6);
                    conf *= std::min(1.0 / deg, p);
                    VJ_CHECK(std::fabs(d.confidence[j] - conf) < 1e-6);
                    VJ_CHECK(j == 0 || d.confidence[j] <= d.confidence[j - 1]);
                    ctx.push_back(d.tokens[j]);
                    seq.push_back(d.tokens[j]);
                }
                ++checks;
            }
        }
    }

    // --- decision gate ---
    {
        CascadeConfig cfg;
        cfg.enabled = true;
        const std::vector<int32_t> period = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
        // Seen once: the long match is unambiguous (degree 1) but carries no evidence -> neural.
        ZeroTaxCascade once(cfg);
        once.commit(period);
        once.commit({10, 11, 12, 13});
        const CascadeStep s1 = once.decide();
        VJ_CHECK(s1.suffix.match_length == 4 && s1.suffix.degree[0] == 1 && s1.suffix.support[0] == 1);
        VJ_CHECK(s1.suffix.confidence[0] == 0.5f && s1.suffix.confidence[1] == 0.25f && s1.suffix.confident == 1);
        VJ_CHECK(s1.source == DraftSource::NEURAL_DRAFTER && s1.draft.empty());
        sfx::CascadeHybrid legacy;  // match + chain length only: takes the seen-once draft
        legacy.commit(period);
        legacy.commit({10, 11, 12, 13});
        VJ_CHECK(legacy.decide().source == sfx::DraftSource::kSuffix);
        // Seen three times: 3 / 4 per token -> 0.75, 0.56, 0.42, 0.32 >= 0.3 -> four confident tokens.
        ZeroTaxCascade rep(cfg);
        for (int k = 0; k < 3; ++k) rep.commit(period);
        rep.commit({10, 11, 12, 13});
        const CascadeStep s3 = rep.decide();
        VJ_CHECK(s3.source == DraftSource::SUFFIX_ONLY && (s3.draft == std::vector<int32_t>{14, 15, 16, 17}));
        VJ_CHECK(s3.suffix.support[0] == 3 && s3.suffix.prob[0] == 0.75f && s3.suffix.confident == 4);
        VJ_CHECK(rep.stats().suffix_only == 1 && rep.stats().suffix_tokens == 4);
        // Ambiguous long context: "1 2 3 4" (preceded by 23, unique) was followed by 5 twice and by 9 once.
        ZeroTaxCascade amb(cfg);
        amb.commit({20, 1, 2, 3, 4, 5, 6, 7, 8, 21, 1, 2, 3, 4, 5, 6, 7, 8, 22, 1, 2, 3, 4, 9, 6, 7, 8, 23, 1, 2, 3, 4});
        const CascadeStep sa = amb.decide();
        VJ_CHECK(sa.suffix.match_length == 4 && sa.suffix.tokens[0] == 5 && sa.suffix.degree[0] == 2);
        VJ_CHECK(sa.suffix.support[0] == 3 && sa.suffix.prob[0] == 0.5f && sa.suffix.confidence[0] == 0.5f);
        VJ_CHECK(sa.source == DraftSource::NEURAL_DRAFTER);  // 0.5 * 2/3 * 2/3 * 2/3 drops below 0.3 after 2 tokens
        // Chain of only 3 continuation tokens (earlier occurrence ends 3 tokens before the history) -> neural,
        // even with the confidence gate off.
        CascadeConfig loose = cfg;
        loose.min_confidence = 0.0;
        ZeroTaxCascade e(loose);
        e.commit({5, 1, 2, 3, 1, 2, 3, 1});
        const CascadeStep se = e.peek();
        VJ_CHECK(se.suffix.match_length == 4 && (se.suffix.tokens == std::vector<int32_t>{2, 3, 1}));
        VJ_CHECK(se.suffix.confident == 3 && se.source == DraftSource::NEURAL_DRAFTER);
        CascadeConfig three = loose;
        three.min_confident = 3;  // the threshold is configurable
        ZeroTaxCascade e3(three);
        e3.commit({5, 1, 2, 3, 1, 2, 3, 1});
        VJ_CHECK(e3.peek().source == DraftSource::SUFFIX_ONLY && e3.peek().draft.size() == 3);
        // Disabled: always neural, index not queried.
        ZeroTaxCascade off;
        for (int k = 0; k < 3; ++k) off.commit(period);
        off.commit({10, 11, 12, 13});
        const CascadeStep so = off.decide();
        VJ_CHECK(so.source == DraftSource::NEURAL_DRAFTER && so.suffix.tokens.empty() && off.stats().neural == 1);
        VJ_CHECK(std::string(draft_source_name(DraftSource::SUFFIX_ONLY)) == "SUFFIX_ONLY");
        VJ_CHECK(std::string(draft_source_name(DraftSource::NEURAL_DRAFTER)) == "NEURAL_DRAFTER");
        checks += 6;
    }

    // --- env toggle ---
    {
        std::string note;
        VJ_CHECK(unsetenv(kCascadeEnv) == 0 && unsetenv(kCascadeMinEnv) == 0);
        VJ_CHECK(!config_from_env({}, &note).enabled && note.empty());
        VJ_CHECK(setenv(kCascadeEnv, "1", 1) == 0 && config_from_env({}, &note).enabled && note.empty());
        VJ_CHECK(setenv(kCascadeMinEnv, "6", 1) == 0 && config_from_env().min_confident == 6);
        VJ_CHECK(setenv(kCascadeMinEnv, "0", 1) == 0 && config_from_env({}, &note).min_confident == 4 && !note.empty());
        VJ_CHECK(setenv(kCascadeEnv, "yes", 1) == 0 && !config_from_env({}, &note).enabled && !note.empty());
        CascadeConfig on;
        on.enabled = true;
        VJ_CHECK(setenv(kCascadeEnv, "0", 1) == 0 && !config_from_env(on).enabled);
        VJ_CHECK(unsetenv(kCascadeEnv) == 0 && unsetenv(kCascadeMinEnv) == 0);
        // M<=6 cascade width / min_match / adaptive-K env overrides.
        VJ_CHECK(unsetenv(kCascadeMaxEnv) == 0 && unsetenv(kMinMatchEnv) == 0 && unsetenv(kMtpPMinEnv) == 0);
        VJ_CHECK(config_from_env({}, &note).max_draft == 8 && config_from_env().min_match == 4 && note.empty());
        VJ_CHECK(setenv(kCascadeMaxEnv, "5", 1) == 0 && config_from_env({}, &note).max_draft == 5 && note.empty());
        VJ_CHECK(setenv(kCascadeMaxEnv, "0", 1) == 0 && config_from_env({}, &note).max_draft == 8 && !note.empty());
        VJ_CHECK(unsetenv(kCascadeMaxEnv) == 0);
        VJ_CHECK(setenv(kMinMatchEnv, "3", 1) == 0 && config_from_env({}, &note).min_match == 3 && note.empty());
        VJ_CHECK(setenv(kMinMatchEnv, "999", 1) == 0 && config_from_env({}, &note).min_match == 4 && !note.empty());
        VJ_CHECK(unsetenv(kCascadeMaxEnv) == 0 && unsetenv(kMinMatchEnv) == 0);
        VJ_CHECK(unsetenv("VEGAJET_LING_VERIFY") == 0);
        VJ_CHECK(config_from_env({}, &note).max_draft == 8 && note.empty());
        VJ_CHECK(setenv("VEGAJET_LING_VERIFY", "6", 1) == 0 && config_from_env({}, &note).max_draft == 5 && note.empty());
        VJ_CHECK(setenv(kCascadeMaxEnv, "4", 1) == 0 && config_from_env({}, &note).max_draft == 4 && note.empty());
        VJ_CHECK(unsetenv("VEGAJET_LING_VERIFY") == 0 && unsetenv(kCascadeMaxEnv) == 0);
        VJ_CHECK(unsetenv(kSpliceEnv) == 0 && !config_from_env({}, &note).splice && note.empty());
        VJ_CHECK(setenv(kSpliceEnv, "1", 1) == 0 && config_from_env({}, &note).splice && note.empty());
        VJ_CHECK(setenv(kSpliceEnv, "0", 1) == 0 && !config_from_env({}, &note).splice && note.empty());
        VJ_CHECK(setenv(kSpliceEnv, "maybe", 1) == 0 && !config_from_env({}, &note).splice && !note.empty());
        VJ_CHECK(unsetenv(kSpliceEnv) == 0);
        VJ_CHECK(adaptive_k_from_env().p_min == 0.0);
        VJ_CHECK(setenv(kMtpPMinEnv, "0.5", 1) == 0 && std::fabs(adaptive_k_from_env().p_min - 0.5) < 1e-9);
        VJ_CHECK(setenv(kMtpPMinEnv, "0", 1) == 0 && adaptive_k_from_env().p_min == 0.0);
        VJ_CHECK(setenv(kMtpPMinEnv, "2", 1) == 0 && adaptive_k_from_env({}, &note).p_min == 0.0 && !note.empty());
        VJ_CHECK(unsetenv(kMtpPMinEnv) == 0);
        VJ_CHECK(std::fabs(top1_pair_probability(2.0f, 0.0f) - 1.0 / (1.0 + std::exp(-2.0))) < 1e-9);
        VJ_CHECK(top1_pair_probability(std::nanf(""), 0.0f) < 0.0);
        checks += 1;
    }

    // --- DSpark confidence-gated dynamic draft depth (raw logit -> sigmoid -> cumulative survival) ---
    {
        const auto logit_of = [](double p) {
            return static_cast<float>(std::log(p / (1.0 - p)));
        };
        auto clear_ds_env = [] {
            unsetenv("VJ_DS41_DSPARK");
            unsetenv(kDsparkDynDepthEnv);
            unsetenv(kDsparkKMinEnv);
            unsetenv(kDsparkPMinEnv);
        };
        std::string note;
        clear_ds_env();
        // Legacy/no-env: disabled, K floor stays 1 so old explicit-p_min callers do not regress.
        auto legacy = dspark_confidence_from_env({}, &note);
        VJ_CHECK(legacy.p_min == 0.0 && legacy.min_keep == 1u && !legacy.dyn_depth && note.empty());
        // VJ_DS41_DSPARK=1 promotes dynamic depth ON by default: p_min=0.20, K_min=2, K_max=5.
        VJ_CHECK(setenv("VJ_DS41_DSPARK", "1", 1) == 0);
        auto def = dspark_confidence_from_env({}, &note);
        VJ_CHECK(def.dyn_depth && def.p_min == kDsparkDefaultPMin &&
                 std::fabs(def.p_min - 0.20) < 1e-12 && def.min_keep == 2u && def.max_keep == 5u && note.empty());
        // Explicit K_MIN/P_MIN override; explicit P_MIN=0 disables truncation without turning off the policy marker.
        VJ_CHECK(setenv(kDsparkKMinEnv, "3", 1) == 0 && setenv(kDsparkPMinEnv, "0.15", 1) == 0);
        auto tuned = dspark_confidence_from_env({}, &note);
        VJ_CHECK(tuned.dyn_depth && tuned.min_keep == 3u &&
                 std::fabs(tuned.p_min - 0.15) < 1e-12 && note.empty());
        VJ_CHECK(setenv(kDsparkPMinEnv, "0", 1) == 0);
        auto off = dspark_confidence_from_env({}, &note);
        VJ_CHECK(off.p_min == 0.0 && off.min_keep == 3u && note.empty());
        // DYN_DEPTH=0 is a hard kill switch even with an inherited/defaulted p_min.
        VJ_CHECK(setenv(kDsparkDynDepthEnv, "0", 1) == 0 && setenv(kDsparkPMinEnv, "0.90", 1) == 0);
        auto killed = dspark_confidence_from_env({}, &note);
        VJ_CHECK(!killed.dyn_depth && killed.p_min == 0.0 && note.empty());
        // Invalid values are ignored/reported; with dyn depth still active defaults apply.
        clear_ds_env();
        VJ_CHECK(setenv("VJ_DS41_DSPARK", "1", 1) == 0);
        VJ_CHECK(setenv(kDsparkKMinEnv, "9", 1) == 0 && setenv(kDsparkPMinEnv, "2", 1) == 0);
        auto bad = dspark_confidence_from_env({}, &note);
        VJ_CHECK(bad.min_keep == 2u && std::fabs(bad.p_min - kDsparkDefaultPMin) < 1e-12 && !note.empty());
        clear_ds_env();
        // Explicit DYN_DEPTH=1 alone also enables the dynamic defaults.
        VJ_CHECK(setenv(kDsparkDynDepthEnv, "1", 1) == 0);
        auto d_only = dspark_confidence_from_env({}, &note);
        VJ_CHECK(d_only.dyn_depth && d_only.min_keep == 2u &&
                 std::fabs(d_only.p_min - kDsparkDefaultPMin) < 1e-12 && note.empty());
        clear_ds_env();

        // Confidence formula: raw confidence logit -> stable sigmoid p_i, cumulative survival prod(p_i).
        VJ_CHECK(std::fabs(dspark_confidence_probability(0.0f) - 0.5) < 1e-12);
        VJ_CHECK(std::fabs(dspark_confidence_probability(4.0f) - (1.0 / (1.0 + std::exp(-4.0)))) < 1e-12);
        VJ_CHECK(dspark_confidence_probability(std::nanf("")) == 0.0);
        DsparkConfidenceConfig cfg;
        cfg.dyn_depth = true;
        cfg.p_min = kDsparkDefaultPMin;
        cfg.min_keep = 2u;
        cfg.max_keep = 5u;
        // High-confidence code stretch (~0.98 per slot, cumulative 0.913 at K=5): keep full K=5 (M=6).
        const float hi_logits[5] = {4.0f, 4.0f, 4.0f, 4.0f, 4.0f};
        VJ_CHECK(dspark_confidence_keep_logits(hi_logits, 5, cfg) == 5u);
        // Prose tail: .55 * .35 = .1925 < .20 -> cut at slot 2, clamped to K_min=2 (M=3).
        const float prose_logits[5] = {logit_of(0.55), logit_of(0.35), logit_of(0.80), logit_of(0.80), logit_of(0.80)};
        VJ_CHECK(dspark_confidence_keep_logits(prose_logits, 5, cfg) == 2u);
        const std::vector<int32_t> draft5 = {101, 102, 103, 104, 105};
        VJ_CHECK(dspark_truncate_draft(draft5, prose_logits, cfg) == std::vector<int32_t>({101, 102}));
        // K_min floor enforcement: all-tail confidence never cuts below K_min (2 or explicit 3).
        const float tail_logits[5] = {-4.0f, -4.0f, -4.0f, -4.0f, -4.0f};
        VJ_CHECK(dspark_confidence_keep_logits(tail_logits, 5, cfg) == 2u);
        auto cfg3 = cfg;
        cfg3.min_keep = 3u;
        VJ_CHECK(dspark_confidence_keep_logits(tail_logits, 5, cfg3) == 3u);
        VJ_CHECK(dspark_truncate_draft(draft5, tail_logits, cfg3) == std::vector<int32_t>({101, 102, 103}));
        // Floor is also clamped to the number of available slots (never invents tokens past the draft).
        const std::vector<int32_t> draft2 = {201, 202};
        VJ_CHECK(dspark_truncate_draft(draft2, tail_logits, cfg3).size() == 2u);
        // Mid-confidence stretch (.75 per slot) demonstrates calibrated truncation at p_min sweep points:
        // cumulative .75,.5625,.4219,.3164,.2373 -> p_min .45 => K=2, .30 => K=4, .20 => K=5.
        const float mid_logits[5] = {logit_of(0.75), logit_of(0.75), logit_of(0.75), logit_of(0.75), logit_of(0.75)};
        auto mid45 = cfg;
        mid45.p_min = 0.45;
        auto mid30 = cfg;
        mid30.p_min = 0.30;
        VJ_CHECK(dspark_confidence_keep_logits(mid_logits, 5, mid45) == 2u);
        VJ_CHECK(dspark_confidence_keep_logits(mid_logits, 5, mid30) == 4u);
        VJ_CHECK(dspark_confidence_keep_logits(mid_logits, 5, cfg) == 5u);
        // p_min <= 0 and NaN confidence behavior remain well-defined.
        auto no_floor = cfg;
        no_floor.p_min = 0.0;
        VJ_CHECK(dspark_confidence_keep_logits(tail_logits, 5, no_floor) == 5u);
        const float nan_logits[5] = {std::nanf(""), 4.0f, 4.0f, 4.0f, 4.0f};
        VJ_CHECK(dspark_confidence_keep_logits(nan_logits, 5, cfg) == 2u);

        // Lossless greedy simulation: shorter K on low-confidence prose vs full K=5 on code both commit the
        // exact same target stream. The mock drafter proposes up to 5 oracle prefix tokens every cycle.
        std::vector<int32_t> target;
        for (int32_t t = 0; t < 90; ++t) target.push_back(9000 + t);
        const auto sim_stream = [&](const float* logits, const DsparkConfidenceConfig& dc, uint32_t* max_k) {
            std::vector<int32_t> out;
            size_t pos = 0;
            *max_k = 0;
            while (pos < target.size()) {
                std::vector<int32_t> draft;
                for (size_t j = 0; j < 5u && pos + j < target.size(); ++j) draft.push_back(target[pos + j]);
                draft = dspark_truncate_draft(draft, logits, dc);
                *max_k = std::max(*max_k, static_cast<uint32_t>(draft.size()));
                size_t acc = 0;
                while (acc < draft.size() && pos + acc < target.size() && draft[acc] == target[pos + acc]) ++acc;
                const size_t take = std::min(target.size() - pos, acc + 1u);
                for (size_t j = 0; j < take; ++j) {
                    out.push_back(target[pos]);
                    ++pos;
                }
            }
            return out;
        };
        uint32_t max_low = 0, max_high = 0, max_kill = 0;
        const auto low_out = sim_stream(prose_logits, cfg, &max_low);
        const auto high_out = sim_stream(hi_logits, cfg, &max_high);
        auto killed_cfg = cfg;
        killed_cfg.p_min = 0.0;
        const auto kill_out = sim_stream(prose_logits, killed_cfg, &max_kill);
        VJ_CHECK(max_low == 2u && max_high == 5u && max_kill == 5u);
        VJ_CHECK(low_out == target && high_out == target && kill_out == target);
        VJ_CHECK(low_out == high_out && high_out == kill_out);
        checks += 8;
    }

    // --- suffix-only drafts uncapped to max_draft=5 + extension after a hypothetical neural tail ---
    {
        CascadeConfig cfg;
        cfg.enabled = true;
        cfg.max_draft = 5;
        cfg.min_match = 4;
        cfg.min_confidence = 0.0;
        cfg.min_confident = 1;
        ZeroTaxCascade c(cfg);
        const std::vector<int32_t> period = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
        c.commit(period);
        c.commit(period);
        c.commit({10, 11, 12, 13});
        const CascadeStep s5 = c.decide();
        VJ_CHECK(s5.source == DraftSource::SUFFIX_ONLY && s5.draft.size() == 5);
        VJ_CHECK((s5.draft == std::vector<int32_t>{14, 15, 16, 17, 18}));
        VJ_CHECK(c.stats().suffix_tokens == 5);
        checks += 2;
    }
    for (int alpha : {2, 3, 5}) {
        for (int rep = 0; rep < 3; ++rep) {
            CascadeConfig cfg;
            cfg.enabled = true;
            cfg.max_draft = 5;
            cfg.min_match = 4;
            ZeroTaxCascade c(cfg);
            std::vector<int32_t> h;
            for (int i = 0; i < 120; ++i) {
                const int32_t t = static_cast<int32_t>(rng() % static_cast<uint32_t>(alpha));
                c.commit(t);
                h.push_back(t);
                std::vector<int32_t> tail;
                const size_t tl = 1u + rng() % 3u;
                for (size_t j = 0; j < tl; ++j) tail.push_back(static_cast<int32_t>(rng() % static_cast<uint32_t>(alpha)));
                const auto ref = brute_match_after(h, tail);
                const SuffixExtension ext = c.extension_after(tail, 5);
                VJ_CHECK(ext.match_length == ref.first);
                if (ref.first < cfg.min_match) {
                    VJ_CHECK(ext.tokens.empty());
                } else {
                    const size_t want = std::min<size_t>(5, h.size() - 1 - static_cast<size_t>(ref.second));
                    VJ_CHECK(ext.tokens.size() == want);
                    for (size_t j = 0; j < want; ++j) VJ_CHECK(ext.tokens[j] == h[static_cast<size_t>(ref.second) + 1 + j]);
                }
                ++checks;
            }
        }
    }

    // --- EVICT expert union: hand example ---
    {
        const std::vector<Routing> c = {
            {{0, 1}, {2, 3}},
            {{1, 4}, {3}},
            {{5, 6}, {2, 7, 7}},
            {{0}, {2}},
        };
        ExpertUnion u;
        std::string err;
        VJ_CHECK(expert_union_truncate(c, 2, 8, {}, &u, &err));
        VJ_CHECK((u.unique_after == std::vector<uint64_t>{4, 5, 8, 8}) && (u.max_layer_after == std::vector<uint32_t>{2, 3, 5, 5}));
        VJ_CHECK(u.keep == 4 && !u.truncated && u.unique_kept == 8 && u.fan_out == 2.0);
        VJ_CHECK((u.experts[0] == std::vector<uint16_t>{0, 1, 4, 5, 6}) && (u.experts[1] == std::vector<uint16_t>{2, 3, 7}));
        UnionBudget b;
        b.max_unique_total = 6;
        VJ_CHECK(expert_union_truncate(c, 2, 8, b, &u, &err) && u.keep == 2 && u.truncated && u.unique_kept == 5);
        VJ_CHECK((u.experts[0] == std::vector<uint16_t>{0, 1, 4}) && (u.experts[1] == std::vector<uint16_t>{2, 3}) && u.fan_out == 1.25);
        VJ_CHECK((truncate_draft({10, 11, 12}, u) == std::vector<int32_t>{10}));
        b.max_unique_total = 8;
        VJ_CHECK(expert_union_truncate(c, 2, 8, b, &u, &err) && u.keep == 4 && !u.truncated);
        b = {};
        b.max_unique_per_layer = 3;
        VJ_CHECK(expert_union_truncate(c, 2, 8, b, &u, &err) && u.keep == 2);
        b = {};
        b.max_unique_total = 3;  // even the root alone is over budget: keep min_keep = 1
        VJ_CHECK(expert_union_truncate(c, 2, 8, b, &u, &err) && u.keep == 1 && u.unique_kept == 4 && truncate_draft({10, 11, 12}, u).empty());
        b.min_keep = 3;
        VJ_CHECK(expert_union_truncate(c, 2, 8, b, &u, &err) && u.keep == 3);
        VJ_CHECK(expert_union_truncate({}, 2, 8, b, &u, &err) && u.keep == 0 && u.unique_kept == 0);
        VJ_CHECK(!expert_union_truncate({{{0}, {8}}}, 2, 8, {}, &u, &err) && !err.empty());
        VJ_CHECK(!expert_union_truncate({{{0}}}, 2, 8, {}, &u, &err));
        VJ_CHECK(!expert_union_truncate(c, 2, 0, {}, &u, &err));
        checks += 5;
    }

    // --- EVICT expert union vs brute force at Ornith shapes ---
    {
        for (int it = 0; it < 150; ++it) {
            const uint32_t M = 1u + rng() % 9u;
            std::vector<Routing> c(M, Routing(48));
            for (auto& r : c)
                for (auto& l : r)
                    for (int k = 0; k < 8; ++k) l.push_back(static_cast<uint16_t>(rng() % (it % 3 == 0 ? 24u : 256u)));
            UnionBudget b;
            b.max_unique_total = it % 2 ? 384u + rng() % 2000u : 0u;
            b.max_unique_per_layer = it % 5 == 0 ? 8u + rng() % 40u : 0u;
            ExpertUnion u;
            std::string err;
            VJ_CHECK(expert_union_truncate(c, 48, 256, b, &u, &err));
            std::vector<std::set<uint16_t>> sets(48);
            uint32_t want_keep = M;
            bool cut = false;
            for (uint32_t i = 0; i < M; ++i) {
                uint64_t tot = 0;
                uint32_t mx = 0;
                for (uint32_t l = 0; l < 48; ++l) {
                    sets[l].insert(c[i][l].begin(), c[i][l].end());
                    tot += sets[l].size();
                    mx = std::max<uint32_t>(mx, static_cast<uint32_t>(sets[l].size()));
                }
                VJ_CHECK(u.unique_after[i] == tot && u.max_layer_after[i] == mx);
                if (!cut && ((b.max_unique_total && tot > b.max_unique_total) || (b.max_unique_per_layer && mx > b.max_unique_per_layer))) {
                    cut = true;
                    want_keep = std::max(i, 1u);
                }
            }
            VJ_CHECK(u.keep == want_keep && u.truncated == (want_keep < M));
            std::vector<std::set<uint16_t>> kept(48);
            for (uint32_t i = 0; i < u.keep; ++i)
                for (uint32_t l = 0; l < 48; ++l) kept[l].insert(c[i][l].begin(), c[i][l].end());
            for (uint32_t l = 0; l < 48; ++l) VJ_CHECK(std::vector<uint16_t>(kept[l].begin(), kept[l].end()) == u.experts[l]);
            ++checks;
        }
    }

    // --- lossless greedy verify loop on code / prose / math streams + random control ---
    struct Named { const char* name; std::vector<int32_t> s; };
    std::vector<Named> streams = {
        {"code", code_stream(16384, rng)}, {"prose", prose_stream(16384, rng)},
        {"math", math_stream(16384, rng)}, {"random", random_stream(16384, rng)},
    };
    {
        CascadeConfig cfg;
        cfg.enabled = true;
        for (const auto& st : streams) {
            const std::vector<int32_t> target(st.s.begin(), st.s.begin() + 6000);
            std::vector<int32_t> out;
            const LoopStats ls = run_loop(target, 512, cfg, rng, &out);
            VJ_CHECK(out == target);
            const double share = static_cast<double>(ls.suffix_cycles) / static_cast<double>(ls.cycles);
            const double sacc = ls.suffix_proposed ? static_cast<double>(ls.suffix_accepted) / static_cast<double>(ls.suffix_proposed) : 0.0;
            const double tpc = static_cast<double>(target.size() - 512) / static_cast<double>(ls.cycles);
            std::printf("[spec_cascade] %-6s: %llu cycles, SUFFIX_ONLY %.1f%% (GPU drafter skipped), suffix acceptance %.1f%%, "
                        "neural acceptance %.1f%%, %.2f tokens/cycle, %llu drafts evicted by the expert budget\n",
                        st.name, static_cast<unsigned long long>(ls.cycles), 100.0 * share, 100.0 * sacc,
                        ls.neural_proposed ? 100.0 * static_cast<double>(ls.neural_accepted) / static_cast<double>(ls.neural_proposed) : 0.0,
                        tpc, static_cast<unsigned long long>(ls.evicted));
            if (std::string(st.name) == "random") VJ_CHECK(ls.suffix_cycles == 0);
            else VJ_CHECK(ls.suffix_cycles > 0 && sacc > 0.5);
            ++checks;
        }
    }

    // --- hybrid neural + suffix extension greedy loop (lossless, total drafts <= verify_max - 1 = 5) ---
    {
        CascadeConfig cfg;
        cfg.enabled = true;
        cfg.max_draft = 5;
        cfg.min_match = 4;
        for (const char* want : {"code", "prose"}) {
            const auto it = std::find_if(streams.begin(), streams.end(), [&](const Named& x) {
                return std::string(x.name) == want;
            });
            VJ_CHECK(it != streams.end());
            const std::vector<int32_t> target(it->s.begin(), it->s.begin() + 3000);
            ZeroTaxCascade c(cfg);
            c.reserve(target.size() + 16);
            std::vector<int32_t> out(target.begin(), target.begin() + 512);
            c.commit(out);
            size_t cycles = 0, ext_tokens = 0;
            while (out.size() < target.size()) {
                const size_t pos = out.size();
                const CascadeStep step = c.decide();
                std::vector<int32_t> draft;
                if (step.source == DraftSource::SUFFIX_ONLY) {
                    draft = step.draft;
                    if (draft.size() > 5) draft.resize(5);
                } else {
                    for (size_t j = 0; j < 2 && pos + j < target.size(); ++j)
                        draft.push_back(rng() % 100u < 75u ? target[pos + j] : -5);
                    if (!draft.empty() && draft.size() < 5) {
                        const SuffixExtension ext = c.extension_after(draft, static_cast<uint32_t>(5 - draft.size()));
                        if (!ext.tokens.empty() && ext.match_length >= cfg.min_match) {
                            const size_t add = std::min(ext.tokens.size(), 5 - draft.size());
                            draft.insert(draft.end(), ext.tokens.begin(), ext.tokens.begin() + static_cast<std::ptrdiff_t>(add));
                            ext_tokens += add;
                        }
                    }
                }
                VJ_CHECK(draft.size() <= 5);
                size_t acc = 0;
                while (acc < draft.size() && pos + acc < target.size() && draft[acc] == target[pos + acc]) ++acc;
                std::vector<int32_t> commit(target.begin() + static_cast<std::ptrdiff_t>(pos),
                                            target.begin() + static_cast<std::ptrdiff_t>(std::min(target.size(), pos + acc + 1u)));
                out.insert(out.end(), commit.begin(), commit.end());
                c.commit(commit);
                ++cycles;
            }
            VJ_CHECK(out == target);
            VJ_CHECK(ext_tokens > 0);
            std::printf("[spec_cascade] hybrid %-6s: %zu cycles, %zu extension tokens, %.2f tokens/cycle\n",
                        want, cycles, ext_tokens, static_cast<double>(target.size() - 512) / static_cast<double>(cycles));
            ++checks;
        }
    }

    // --- Adaptive SuffixGovernor lossless loop: low-entropy prose where suffix continuations often miss ---
    {
        std::mt19937 grng(0x5f3759dfu);
        std::vector<int32_t> target(400);
        for (auto& t : target) t = static_cast<int32_t>(grng() % 4u);
        CascadeConfig cfg;
        cfg.enabled = true;
        cfg.max_draft = 5;
        cfg.min_match = 4;
        cfg.min_confidence = 0.0;
        cfg.min_confident = 1;
        cfg.governor.fail_streak = 1;
        cfg.governor.min_accept_rate = 0.6;
        ZeroTaxCascade c(cfg);
        c.reserve(target.size() + 16);
        std::vector<int32_t> out(target.begin(), target.begin() + 64);
        c.commit(out);
        uint64_t neural_cycles = 0;
        while (out.size() < target.size()) {
            const size_t pos = out.size();
            const CascadeStep step = c.decide();
            const bool sfx = step.source == DraftSource::SUFFIX_ONLY && !step.draft.empty();
            std::vector<int32_t> draft;
            if (sfx) {
                draft = step.draft;
            } else {
                ++neural_cycles;
                for (size_t j = 0; j < 4 && pos + j < target.size(); ++j)  // 75% neural mock
                    draft.push_back(grng() % 100u < 75u ? target[pos + j] : -5);
            }
            size_t acc = 0;
            while (acc < draft.size() && pos + acc < target.size() && draft[acc] == target[pos + acc]) ++acc;
            const size_t take = std::min(target.size() - pos, acc + 1u);
            std::vector<int32_t> commit(target.begin() + static_cast<std::ptrdiff_t>(pos),
                                        target.begin() + static_cast<std::ptrdiff_t>(pos + take));
            out.insert(out.end(), commit.begin(), commit.end());
            c.observe_cycle(sfx, static_cast<uint32_t>(draft.size()), static_cast<uint32_t>(acc));
            c.commit(commit);
        }
        VJ_CHECK(out == target);
        VJ_CHECK(c.governor().backoffs() > 0 && neural_cycles > 0);
        std::printf("[spec_cascade] adaptive SuffixGovernor lossless: %llu backoffs, %llu probes, %.1f%% suffix-only\n",
                    static_cast<unsigned long long>(c.governor().backoffs()),
                    static_cast<unsigned long long>(c.governor().probes()),
                    c.stats().steps ? 100.0 * static_cast<double>(c.stats().suffix_only) / static_cast<double>(c.stats().steps) : 0.0);
        ++checks;
    }

    // --- Hybrid splice + adaptive min_match: recency/unique/EMA gate, immediate backoff, M=12 extension ---
    {
        // Unique recent 2-token suffix: legacy min_match=4 ignores it; splice=true admits it via the adaptive gate.
        CascadeConfig base;
        base.enabled = true;
        base.max_draft = 5;
        base.min_match = 4;
        base.min_confidence = 0.0;
        base.min_confident = 1;
        const std::vector<int32_t> hist = {90, 91, 11, 12, 13, 14, 15, 50, 51, 52, 11, 12};
        {
            ZeroTaxCascade legacy(base);
            legacy.commit(hist);
            const CascadeStep st = legacy.decide();
            VJ_CHECK(st.source == DraftSource::NEURAL_DRAFTER && st.suffix.tokens.empty());
            VJ_CHECK(st.suffix.match_length == 2u && !st.suffix.adaptive_short);
        }
        CascadeConfig sp = base;
        sp.splice = true;
        ZeroTaxCascade c(sp);
        c.commit(hist);
        const CascadeStep a0 = c.decide();
        VJ_CHECK(a0.source == DraftSource::SUFFIX_ONLY && a0.suffix.adaptive_short);
        VJ_CHECK(a0.suffix.match_length == 2u && a0.suffix.effective_min_match == 2u);
        VJ_CHECK((a0.draft == std::vector<int32_t>{13, 14, 15, 50, 51}));
        VJ_CHECK(c.stats().adaptive_short_steps == 1u);
        // A short-match miss backs off to min_match=4 immediately.
        c.observe_cycle(DraftSource::SUFFIX_ONLY, static_cast<uint32_t>(a0.draft.size()), 0u);
        VJ_CHECK(c.short_match_backoff() && c.stats().short_match_backoffs == 1u);
        const CascadeStep backed_off = c.decide();
        VJ_CHECK(backed_off.source == DraftSource::NEURAL_DRAFTER && !backed_off.suffix.adaptive_short &&
                 backed_off.suffix.tokens.empty());
        // Four accepted cycles re-arm the adaptive gate.
        for (int i = 0; i < 4; ++i) c.observe_cycle(DraftSource::NEURAL_DRAFTER, 5, 5);
        VJ_CHECK(!c.short_match_backoff());
        const CascadeStep rearmed = c.decide();
        VJ_CHECK(rearmed.source == DraftSource::SUFFIX_ONLY && rearmed.suffix.adaptive_short);

        // EMA acceptance floor: after misses the EMA drops below 0.50 and the adaptive gate stays off.
        ZeroTaxCascade low_ema(sp);
        low_ema.commit(hist);
        for (int i = 0; i < 4; ++i) low_ema.observe_cycle(DraftSource::NEURAL_DRAFTER, 5, 0);
        VJ_CHECK(low_ema.ema_acceptance() < sp.adaptive_min_ema);
        const CascadeStep low = low_ema.decide();
        VJ_CHECK(low.source == DraftSource::NEURAL_DRAFTER && !low.suffix.adaptive_short);

        // Repeated 2-token suffix in the 256-token window is not unique -> rejected; 3-token suffix is admitted.
        ZeroTaxCascade nonunique(sp);
        nonunique.commit({70, 11, 12, 80, 81, 71, 11, 12, 82, 83, 90, 11, 12});
        const CascadeStep nu = nonunique.decide();
        VJ_CHECK(nu.suffix.match_length == 2u && nu.source == DraftSource::NEURAL_DRAFTER);
        ZeroTaxCascade three(sp);
        three.commit({70, 21, 22, 23, 80, 81, 71, 21, 22, 23, 82, 83, 90, 21, 22, 23});
        const CascadeStep th = three.decide();
        VJ_CHECK(th.suffix.match_length == 3u && th.suffix.adaptive_short &&
                 th.source == DraftSource::SUFFIX_ONLY);

        // Recency weighting: the recent (last 256 tokens) occurrence's continuation wins over the oldest one.
        ZeroTaxCascade rec(sp);
        rec.commit({11, 12, 13});
        for (int32_t t = 0; t < 300; ++t) rec.commit(1000 + t);
        rec.commit({11, 12, 14, 90, 11, 12});
        const SuffixDraft rd = rec.suffix_draft();
        VJ_CHECK(rd.match_length == 2u && rd.adaptive_short && rd.tokens.size() >= 1u && rd.tokens[0] == 14);
        VJ_CHECK(rd.recent_end > 300);
        checks += 4;
    }
    {
        // Suffix-after-neural splice: 2-token neural tail extends up to M=6 (5 drafts) or M=12 (11 drafts).
        CascadeConfig cfg;
        cfg.enabled = true;
        cfg.max_draft = 5;
        cfg.max_burst_rows = 6;
        cfg.min_match = 4;
        cfg.min_confidence = 0.0;
        cfg.min_confident = 1;
        cfg.splice = true;
        ZeroTaxCascade c(cfg);
        c.commit({11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 77, 78});
        const CascadeStep nstep = c.decide();
        VJ_CHECK(nstep.source == DraftSource::NEURAL_DRAFTER);
        std::vector<int32_t> d6 = {11, 12};
        VJ_CHECK(c.splice_after_neural(d6, 5u) == 3u && d6.size() == 5u);
        VJ_CHECK((d6 == std::vector<int32_t>{11, 12, 13, 14, 15}));
        VJ_CHECK(c.stats().splice_steps == 1u && c.stats().splice_tokens == 3u);
        // Wide verify_max=12: max_burst_rows=12 with max_draft=5 is not throttled -> 11 total drafts.
        CascadeConfig wide = cfg;
        wide.max_burst_rows = 12;
        wide.single_pass_rows = 12;
        ZeroTaxCascade cw(wide);
        cw.commit({11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 77, 78});
        VJ_CHECK(cw.effective_max_draft() == 11u);
        std::vector<int32_t> d11 = {11, 12};
        VJ_CHECK(cw.splice_after_neural(d11, 11u) == 9u && d11.size() == 11u);
        VJ_CHECK((d11 == std::vector<int32_t>{11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21}));
        // Adaptive short extension miss also backs off to min_match=4.
        std::vector<int32_t> dtest = {11, 12};
        cw.decide();
        const uint32_t add = cw.splice_after_neural(dtest, 5u);
        VJ_CHECK(add == 3u && dtest.size() == 5u);
        cw.observe_cycle(DraftSource::NEURAL_DRAFTER, static_cast<uint32_t>(dtest.size()), 2u);
        VJ_CHECK(cw.short_match_backoff() && cw.stats().short_match_backoffs == 1u);
        const SuffixExtension blocked = cw.extension_after({11, 12}, 5u);
        VJ_CHECK(blocked.match_length == 2u && blocked.tokens.empty());
        // Pure suffix-only burst on a repeat pattern uses the full M=12 draft budget (11).
        CascadeConfig rep = wide;
        rep.max_draft = 5;
        ZeroTaxCascade cr(rep);
        const std::vector<int32_t> period = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
        for (int k = 0; k < 4; ++k) cr.commit(period);
        cr.commit({10, 11, 12, 13});
        const CascadeStep rs = cr.decide();
        VJ_CHECK(rs.source == DraftSource::SUFFIX_ONLY && rs.draft.size() == 11u);
        VJ_CHECK(rs.burst.rows == 12u && rs.burst.max_pass_rows() <= 12u);
        checks += 6;
    }

    // --- splice lossless greedy simulation: higher E and tok/s on prose, code, and repeat traces ---
    {
        struct TraceCase { const char* name; std::vector<int32_t> stream; uint32_t verify_rows; };
        const auto slice_stream = [&](const char* name) {
            const auto it = std::find_if(streams.begin(), streams.end(), [&](const Named& x) {
                return std::string(x.name) == name;
            });
            VJ_CHECK(it != streams.end());
            return std::vector<int32_t>(it->s.begin(), it->s.begin() + 6000);
        };
        const std::vector<int32_t> prose_s = slice_stream("prose");
        const std::vector<int32_t> code_s = slice_stream("code");
        std::vector<TraceCase> cases;
        cases.push_back({"prose", prose_s, 6u});
        cases.push_back({"code", code_s, 6u});
        cases.push_back({"prose", prose_s, 12u});
        cases.push_back({"code", code_s, 12u});
        cases.push_back({"repeat", repeat_stream(6000), 12u});
        for (const auto& tc : cases) {
            const size_t prompt = 512;
            CascadeConfig bcfg;
            bcfg.enabled = true; bcfg.min_match = 4; bcfg.min_confidence = 0.0; bcfg.min_confident = 1;
            bcfg.max_draft = 5;
            bcfg.max_burst_rows = tc.verify_rows;
            bcfg.single_pass_rows = tc.verify_rows;
            CascadeConfig scfg = bcfg;
            scfg.splice = true;
            std::vector<int32_t> out_b, out_s;
            const uint32_t vdrafts = tc.verify_rows - 1u;
            const SpliceSimStats sb = run_splice_sim(tc.stream, prompt, bcfg, vdrafts, &out_b);
            const SpliceSimStats ss = run_splice_sim(tc.stream, prompt, scfg, vdrafts, &out_s);
            VJ_CHECK(out_b == tc.stream && out_s == tc.stream);
            VJ_CHECK(ss.e_accepted() > sb.e_accepted() && ss.tok_s() > sb.tok_s());
            VJ_CHECK(ss.max_draft >= sb.max_draft);
            std::printf("[spec_cascade] splice %-6s (M=%u): baseline E=%.3f %.1f tok/s (maxK=%d) -> splice E=%.3f %.1f tok/s "
                        "(maxK=%d, splices=%llu, adaptive=%llu)\n",
                        tc.name, tc.verify_rows, sb.e_accepted(), sb.tok_s(), sb.max_draft,
                        ss.e_accepted(), ss.tok_s(), ss.max_draft,
                        static_cast<unsigned long long>(ss.splices),
                        static_cast<unsigned long long>(ss.adaptive_steps));
            ++checks;
        }
    }

    // --- confidence threshold sweep (report only; every run must stay lossless) ---
    for (const auto& st : streams) {
        if (std::string(st.name) == "random") continue;
        const std::vector<int32_t> target(st.s.begin(), st.s.begin() + 6000);
        std::string line;
        for (double thr : {0.0, 0.15, 0.3, 0.5}) {
            CascadeConfig cfg;
            cfg.enabled = true;
            cfg.min_confidence = thr;
            std::vector<int32_t> out;
            const LoopStats ls = run_loop(target, 512, cfg, rng, &out);
            VJ_CHECK(out == target);
            char buf[128];
            std::snprintf(buf, sizeof(buf), "  thr %.2f: %4.1f%% suffix-only @ %5.1f%% acc", thr,
                          100.0 * static_cast<double>(ls.suffix_cycles) / static_cast<double>(ls.cycles),
                          ls.suffix_proposed ? 100.0 * static_cast<double>(ls.suffix_accepted) / static_cast<double>(ls.suffix_proposed) : 0.0);
            line += buf;
            ++checks;
        }
        std::printf("[spec_cascade] %-6s sweep:%s\n", st.name, line.c_str());
    }

    // Measured smart-v2 must recover from a stale slow-verify table without
    // repeatedly forcing expensive probes when the slow regime is genuine.
    {
        DepthCostConfig cfg;
        cfg.enabled = cfg.k0_verify_row = cfg.k0_m1 = cfg.smart_v2 = true;
        cfg.reprobe_every = 8;
        cfg.probe_k = 1;
        const float high[5] = {.95f, .90f, .85f, .80f, .75f};
        const float low[5] = {.30f, .20f, .10f, .05f, .01f};
        auto poison = [](CostAwareDepthGovernor& gov) {
            gov.observe_verify(1, 10.0);
            for (unsigned m = 2; m <= 6; ++m) gov.observe_verify(m, 600.0);
            gov.observe_accept(5, 0);
            gov.observe_accept(5, 0);
        };
        auto tick = [&](CostAwareDepthGovernor& gov, const float* p, bool slow) {
            const auto d = gov.wants_dspark_proposal() ? gov.choose(5, p, 5) : gov.choose_raw();
            if (d.k) gov.observe_cycle(false, d.k, slow ? 0u : d.k, slow ? 600.0 : 11.0, 2.0);
            else gov.observe_verify(1, 10.0);
            return d;
        };
        CostAwareDepthGovernor disabled(cfg);
        poison(disabled);
        for (int i = 0; i < 128; ++i) VJ_CHECK(tick(disabled, high, false).k == 0u);
        cfg.recover_stale = true;
        CostAwareDepthGovernor warm(cfg);
        poison(warm);
        unsigned first = 0, profitable = 0;
        for (unsigned i = 1; i <= 128; ++i) {
            const auto d = tick(warm, high, false);
            if (d.k) { if (!first) first = i; ++profitable; }
        }
        VJ_CHECK(first >= 8u && first <= 12u && profitable > 100u);
        VJ_CHECK(warm.verify_ms(2) < 12.0);
        CostAwareDepthGovernor sustained(cfg);
        poison(sustained);
        unsigned probes = 0;
        for (unsigned i = 0; i < 128; ++i) {
            const auto d = tick(sustained, high, true);
            if (d.k) { VJ_CHECK(d.k == 1u && d.probe); ++probes; }
        }
        VJ_CHECK(probes > 0u && probes <= 4u);
        // After the slow phase actually ends, a bounded real probe refreshes
        // the stale cost even though the earlier high estimates stayed high.
        first = 0;
        for (unsigned i = 1; i <= 256; ++i) {
            if (tick(sustained, high, false).k && !first) first = i;
        }
        VJ_CHECK(first > 0u && first <= 256u && sustained.verify_ms(2) < 12.0);
        CostAwareDepthGovernor uncertain(cfg);
        poison(uncertain);
        for (int i = 0; i < 128; ++i) VJ_CHECK(tick(uncertain, low, false).k == 0u);
        // An ordinary paid probe must not count as a recovery. A shortened prefix, serial
        // fallback or missing draft clock may commit tokens, but cannot refresh either cost bin.
        VJ_CHECK(!disabled.recovery_attempts() && !disabled.recovery_measured());
        VJ_CHECK(warm.recovery_measured() > 0 && warm.recovery_profitable() == warm.recovery_measured());
        for (unsigned mode = 0; mode != 5; ++mode) {
            auto wide = cfg; wide.probe_k = mode == 0 ? 3 : 1;
            CostAwareDepthGovernor g(wide);
            poison(g);
            for (unsigned n = 0; n < 128; ++n) {
                auto d = g.wants_dspark_proposal() ? g.choose(5, high, 5) : g.choose_raw();
                if (d.recovery) {
                    VJ_CHECK(d.probe && d.k == wide.probe_k);
                    g.observe_cycle(false, mode == 0 ? 1u : d.k, 0, mode == 4 ? NAN : 11.0,
                                    mode == 2 ? 0.0 : mode == 3 ? NAN : 2.0, 0u, mode != 1);
                } else if (!d.k) { g.observe_verify(1, 10.0); }
            }
            VJ_CHECK(g.recovery_attempts() > 0 && g.recovery_attempts() <= 4 && !g.recovery_measured());
            VJ_CHECK(!g.recovery_profitable() && g.verify_ms(2) == 600.0 && g.verify_ms(4) == 600.0);
            g.reset(); VJ_CHECK(!g.recovery_attempts() && !g.recovery_measured() && !g.recovery_profitable());
        }
        cfg.fixed_cost = true;
        VJ_CHECK(!CostAwareDepthGovernor(cfg).config().recover_stale);
        cfg.fixed_cost = false;
        cfg.smart_v2 = false;
        VJ_CHECK(!CostAwareDepthGovernor(cfg).config().recover_stale);
        cfg.smart_v2 = true;
        CostAwareDepthGovernor capped(cfg);
        poison(capped);
        for (int i = 0; i < 16; ++i) VJ_CHECK(capped.choose(0, high, 5).k == 0u);
        checks += 30;
    }

    // --- throughput-aware dynamic draft depth (cost-aware k*, k=0 raw M=1 fallback, hysteresis/re-probe) ---
    {
        // Seed table: C(0)=9.37 ms raw M=1 (no DSpark launch), ver(3..6) = 19.8/21.6/24.3/25.4, ds=2.7 ms.
        DepthCostConfig cfg;
        cfg.enabled = true;
        CostAwareDepthGovernor gov(cfg);
        VJ_CHECK(std::fabs(gov.raw_ms() - 9.37) < 1e-12);
        VJ_CHECK(std::fabs(gov.verify_ms(3) - 19.8) < 1e-12);
        VJ_CHECK(std::fabs(gov.verify_ms(4) - 21.6) < 1e-12);
        VJ_CHECK(std::fabs(gov.verify_ms(5) - 24.3) < 1e-12);
        VJ_CHECK(std::fabs(gov.verify_ms(6) - 25.4) < 1e-12);
        VJ_CHECK(std::fabs(gov.verify_ms(2) - 0.5 * (9.37 + 19.8)) < 1e-12);
        VJ_CHECK(std::fabs(gov.cycle_cost_ms(0) - 9.37) < 1e-12);
        VJ_CHECK(std::fabs(gov.cycle_cost_ms(2) - 22.5) < 1e-12);
        VJ_CHECK(std::fabs(gov.cycle_cost_ms(3) - 24.3) < 1e-12);
        VJ_CHECK(std::fabs(gov.cycle_cost_ms(5) - 28.1) < 1e-12);

        // E(k) = 1 + sum_{j<=k} prod_{i<=j} p_i, brute-force checked.
        const float probs[5] = {0.93f, 0.91f, 0.89f, 0.86f, 0.72f};
        double prod = 1.0, sum = 1.0;
        for (uint32_t k = 1; k <= 5u; ++k) {
            prod *= probs[k - 1u];
            sum += prod;
            VJ_CHECK(std::fabs(gov.expected_tokens(k, probs, 5) - sum) < 1e-12);
            VJ_CHECK(std::fabs(gov.cycle_rate(k, probs, 5) - sum / gov.cycle_cost_ms(k)) < 1e-12);
        }
        VJ_CHECK(gov.expected_tokens(0, probs, 5) == 1.0);

        // E~1 P_RAW-like trace: k*=0 (raw M=1 step, NO DSpark launch) at 1/9.37 ms = 106.7 tok/s.
        const float e1[5] = {0.65f, 0.50f, 0.35f, 0.20f, 0.10f};
        const DepthGovDecision d1 = gov.evaluate(5, e1, 5);
        VJ_CHECK(d1.k == 0u && d1.raw_step && d1.table.size() == 6u);
        VJ_CHECK(d1.table[0].cost_ms == 9.37 && d1.table[0].expected == 1.0);
        VJ_CHECK(d1.rate * 1000.0 >= 106.71);
        for (uint32_t k = 1; k < d1.table.size(); ++k) VJ_CHECK(d1.table[k].rate < d1.table[0].rate);

        // E=3.57 P_CODE-like trace (E+1 = 4.57 tokens/step): k*=5, >= 157 tok/s.
        CostAwareDepthGovernor gov2(cfg);
        const DepthGovDecision d2 = gov2.evaluate(5, probs, 5);
        VJ_CHECK(d2.k == 5u && !d2.raw_step);
        VJ_CHECK(std::fabs(d2.expected - sum) < 1e-12);
        VJ_CHECK(d2.rate * 1000.0 >= 157.0);
        // Cap clamps the k* table to the available slots.
        VJ_CHECK(gov2.evaluate(2, probs, 5).table.size() == 3u);
        VJ_CHECK(gov2.evaluate(5, nullptr, 0).k == 0u);

        // Online per-M EMA: observe_verify updates C(k) for the chosen width (0.25 blend from the seed).
        DepthCostConfig ema_cfg = cfg;
        ema_cfg.ema = 0.25;
        CostAwareDepthGovernor gov3(ema_cfg);
        gov3.observe_verify(6, 20.0);
        VJ_CHECK(std::fabs(gov3.verify_ms(6) - (0.75 * 25.4 + 0.25 * 20.0)) < 1e-12);
        VJ_CHECK(std::fabs(gov3.cycle_cost_ms(5) - ((0.75 * 25.4 + 0.25 * 20.0) + 2.7)) < 1e-12);
        gov3.observe_cycle(false, 5, 4, 20.0, 2.4);
        VJ_CHECK(std::fabs(gov3.draft_ms() - (0.75 * 2.7 + 0.25 * 2.4)) < 1e-12);

        // Hysteresis keeps the current depth until the candidate beats it by > margin; the periodic
        // re-probe (every N=4 steps) clears hysteresis and re-argmaxes, so a turning-easy prompt re-arms.
        DepthCostConfig hcfg = cfg;
        hcfg.hysteresis = 0.05;
        hcfg.reprobe_every = 4;
        CostAwareDepthGovernor hgov(hcfg);
        const float e1_first[5] = {0.65f, 0.50f, 0.35f, 0.20f, 0.10f};
        auto rejected = [](CostAwareDepthGovernor& g) { g.observe_accept(5, 0); g.observe_accept(5, 0); };
        rejected(hgov);
        VJ_CHECK(hgov.choose(5, e1_first, 5).k == 0u);
        VJ_CHECK(hgov.zero_pinned());
        // Borderline probs: k=1 beats raw by only ~2% (< 5% hysteresis) -> stays at k=0.
        const float border[5] = {0.88f, 0.20f, 0.10f, 0.05f, 0.02f};
        const DepthGovDecision bd = hgov.choose(5, border, 5);
        VJ_CHECK(bd.k == 0u && hgov.current_k() == 0u);
        // Periodic re-probe (4th decision) ignores hysteresis and unlocks the profitable k=1.
        uint32_t unlocked = 0;
        for (int i = 0; i < 4; ++i) unlocked = hgov.choose(5, border, 5).k;
        VJ_CHECK(unlocked == 1u && hgov.current_k() == 1u);

        // k=0 raw fallback: zero-pinned steps choose_raw (no DSpark launch). A periodic/easy signal arms one
        // neural probe; the probe then picks k=5 and clears zero_pinned.
        CostAwareDepthGovernor zgov(cfg);
        VJ_CHECK(zgov.wants_dspark_proposal());  // cold start runs one confidence sample
        VJ_CHECK(zgov.choose(5, e1, 5).k == 5u);
        zgov.observe_accept(5, 0);
        VJ_CHECK(zgov.choose(5, e1, 5).k != 0u);
        zgov.observe_accept(5, 0);
        VJ_CHECK(zgov.choose(5, e1, 5).k == 0u && zgov.zero_pinned());
        for (int i = 0; i < 7; ++i) {
            VJ_CHECK(!zgov.wants_dspark_proposal());
            const DepthGovDecision r = zgov.choose_raw();
            VJ_CHECK(r.k == 0u && r.raw_step && !zgov.wants_dspark_proposal());
        }
        zgov.note_suffix_match(8);
        VJ_CHECK(zgov.wants_dspark_proposal());
        const DepthGovDecision rec = zgov.choose(5, probs, 5);
        VJ_CHECK(rec.k == 5u && !rec.raw_step && !zgov.zero_pinned());
        // An accepted suffix cycle is the turn-easy signal too.
        CostAwareDepthGovernor sgov(cfg);
        rejected(sgov);
        sgov.choose(5, e1, 5);
        sgov.choose_raw();
        VJ_CHECK(!sgov.wants_dspark_proposal());
        sgov.note_easy_cycle(1);
        VJ_CHECK(sgov.wants_dspark_proposal());
        // Forced DSpark probe every N zero steps (opt-in VJ_DS41_DEPTH_GOV_PROBE=1).
        DepthCostConfig pcfg = cfg;
        pcfg.force_probe = true;
        pcfg.reprobe_every = 3;
        CostAwareDepthGovernor pgov(pcfg);
        rejected(pgov);
        pgov.choose(5, e1, 5);
        for (int i = 0; i < 2; ++i) pgov.choose_raw();
        VJ_CHECK(!pgov.wants_dspark_proposal());
        pgov.choose_raw();
        VJ_CHECK(pgov.wants_dspark_proposal());

        // k0_verify_row (engine k=0 = row 0 of an M=2 verify, bit-exact with DEPTH_GOV=0): C(0) is the M=2 verify
        // cost without a DSpark launch, tracks its online EMA, and k=0 only wins when p1 < ds / ver(2).
        DepthCostConfig vcfg = cfg;
        vcfg.k0_verify_row = true;
        CostAwareDepthGovernor vgov(vcfg);
        CostAwareDepthGovernor rgov(cfg);
        VJ_CHECK(rgov.cycle_cost_ms(0) == cfg.raw_ms);
        VJ_CHECK(vgov.cycle_cost_ms(0) == vgov.verify_ms(2) && vgov.cycle_cost_ms(1) == vgov.verify_ms(2) + vgov.draft_ms());
        vgov.observe_verify(2, 40.0);
        VJ_CHECK(vgov.cycle_cost_ms(0) == vgov.verify_ms(2) && vgov.verify_ms(2) > vcfg.raw_ms);
        const double cut = vgov.draft_ms() / vgov.verify_ms(2);
        const float lo1[1] = {static_cast<float>(cut * 0.5)}, hi1[1] = {static_cast<float>(cut * 2.0)};
        VJ_CHECK(vgov.evaluate(1, lo1, 1).k == 0u && vgov.evaluate(1, hi1, 1).k == 1u);
        const DepthGovDecision vr = vgov.choose_raw();
        VJ_CHECK(vr.raw_step && vr.cost_ms == vgov.verify_ms(2));
        vcfg.k0_m1 = true;
        CostAwareDepthGovernor one(vcfg);
        const double two = one.verify_ms(2);
        one.observe_verify(1, 11.0);
        VJ_CHECK(one.choose_raw().cost_ms == 11.0 && one.verify_ms(2) == two);
        one.reset();
        VJ_CHECK(one.cycle_cost_ms(0) == vcfg.raw_ms);
        checks += 8;

        // Lossless greedy simulation: k=0 raw fallback and k=5 neural cycles commit the exact target stream.
        std::vector<int32_t> target(120);
        for (int j = 0; j < 120; ++j) target[j] = 4000 + j;
        auto greedy_sim = [&](const float* p, CostAwareDepthGovernor& g, uint32_t* raw_steps, uint32_t* neural_steps) {
            std::vector<int32_t> out;
            size_t pos = 0;
            *raw_steps = *neural_steps = 0;
            while (pos < target.size()) {
                DepthGovDecision d;
                if (!g.wants_dspark_proposal()) {
                    d = g.choose_raw();
                } else {
                    // Mock DSpark: draft up to 5 oracle tokens; the confidence logits are the scripted probs.
                    std::array<float, 5> live{};
                    for (int j = 0; j < 5; ++j) live[j] = p[j];
                    d = g.choose(5, live.data(), 5);
                }
                if (d.k == 0u) {
                    ++*raw_steps;
                    out.push_back(target[pos++]);  // raw M=1 commits the target's own greedy token
                } else {
                    ++*neural_steps;
                    std::vector<int32_t> draft;
                    for (uint32_t j = 0; j < d.k && pos + j < target.size(); ++j) draft.push_back(target[pos + j]);
                    if (p == e1) ++draft.front();  // real rejection, not just low confidence
                    size_t acc = 0;
                    while (acc < draft.size() && pos + acc < target.size() && draft[acc] == target[pos + acc]) ++acc;
                    const size_t take = std::min(target.size() - pos, acc + 1u);
                    for (size_t j = 0; j < take; ++j) out.push_back(target[pos++]);
                    g.observe_cycle(false, static_cast<uint32_t>(draft.size()), static_cast<uint32_t>(acc),
                                    d.cost_ms - g.draft_ms(), g.draft_ms());
                }
            }
            return out;
        };
        CostAwareDepthGovernor g_lo(cfg), g_hi(cfg);
        uint32_t rlo = 0, nlo = 0, rhi = 0, nhi = 0;
        const auto out_lo = greedy_sim(e1, g_lo, &rlo, &nlo);
        const auto out_hi = greedy_sim(probs, g_hi, &rhi, &nhi);
        VJ_CHECK(out_lo == target && out_hi == target);
        VJ_CHECK(rlo == 118u && nlo == 2u);   // E~1 trace pins k=0 (no periodic DSpark launch)
        VJ_CHECK(rhi == 0u && nhi > 0u);   // E=3.57 trace keeps k=5

        // Env parsing: default off without VJ_DS41_DSPARK, default ON under VJ_DS41_DSPARK=1, explicit 0 wins.
        auto clear_dg = [] {
            unsetenv(kDepthGovEnv);
            unsetenv(kDepthGovReprobeEnv);
            unsetenv(kDepthGovHystEnv);
            unsetenv(kDepthGovProbeEnv);
            unsetenv(kDepthGovProbeKEnv);
            unsetenv(kDepthGovRecoveryEnv);
            unsetenv(kDepthGovRawMsEnv);
            unsetenv("VJ_DS41_DSPARK");
        };
        std::string dgnote;
        clear_dg();
        VJ_CHECK(!depth_gov_from_env({}, &dgnote).enabled && dgnote.empty());
        // Off by default; VJ_DS41_DSPARK=1 alone does not implicitly arm it (the promoted DS4.1 defaults export
        // VJ_DS41_DEPTH_GOV=1 via core/ds41_defaults.hpp).
        VJ_CHECK(setenv("VJ_DS41_DSPARK", "1", 1) == 0 && !depth_gov_from_env({}, &dgnote).enabled && dgnote.empty());
        VJ_CHECK(setenv(kDepthGovEnv, "1", 1) == 0 && depth_gov_from_env({}, &dgnote).enabled && dgnote.empty());
        VJ_CHECK(setenv(kDepthGovEnv, "0", 1) == 0 && !depth_gov_from_env({}, &dgnote).enabled && dgnote.empty());
        clear_dg();
        VJ_CHECK(setenv(kDepthGovEnv, "1", 1) == 0);
        VJ_CHECK(setenv(kDepthGovReprobeEnv, "16", 1) == 0 && depth_gov_from_env().reprobe_every == 16u);
        VJ_CHECK(setenv(kDepthGovHystEnv, "0.10", 1) == 0 && std::fabs(depth_gov_from_env().hysteresis - 0.10) < 1e-12);
        VJ_CHECK(setenv(kDepthGovProbeEnv, "1", 1) == 0 && depth_gov_from_env().force_probe);
        VJ_CHECK(setenv(kDepthGovProbeKEnv, "3", 1) == 0 && depth_gov_from_env().probe_k == 3u);
        VJ_CHECK(!depth_gov_from_env().recover_stale);
        VJ_CHECK(setenv(kDepthGovRecoveryEnv, "1", 1) == 0 && depth_gov_from_env().recover_stale);
        VJ_CHECK(setenv(kDepthGovRecoveryEnv, "0", 1) == 0 && !depth_gov_from_env().recover_stale);
        VJ_CHECK(setenv(kDepthGovRecoveryEnv, "bad", 1) == 0 && !depth_gov_from_env({}, &dgnote).recover_stale && !dgnote.empty());
        VJ_CHECK(unsetenv(kDepthGovRecoveryEnv) == 0);
        VJ_CHECK(setenv(kDepthGovRawMsEnv, "9.5", 1) == 0 && std::fabs(depth_gov_from_env().raw_ms - 9.5) < 1e-12);
        VJ_CHECK(setenv(kDepthGovProbeKEnv, "99", 1) == 0 && depth_gov_from_env({}, &dgnote).probe_k == 1u && !dgnote.empty());
        clear_dg();
        checks += 8;
    }

    // --- CPU latency per step (commit + decision) at a 16K-token history ---
    {
        CascadeConfig cfg;
        cfg.enabled = true;
        for (const auto& st : streams) {
            ZeroTaxCascade c(cfg);
            c.reserve(st.s.size());
            std::vector<double> us;
            us.reserve(st.s.size());
            uint64_t sink = 0;
            for (int32_t t : st.s) {
                const auto t0 = std::chrono::steady_clock::now();
                c.commit(t);
                const CascadeStep s = c.decide();
                const auto t1 = std::chrono::steady_clock::now();
                sink += s.draft.size();
                us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            double mean = 0.0;
            for (double v : us) mean += v;
            mean /= static_cast<double>(us.size());
            const double p99 = pct(us, 0.99), mx = pct(us, 1.0);
            std::printf("[spec_cascade] %-6s 16K history: mean %.2f us, p99 %.2f us, max %.2f us per step (%llu draft tokens)%s\n",
                        st.name, mean, p99, mx, static_cast<unsigned long long>(sink),
                        kTimingBuild ? "" : " [not enforced: sanitizer / unoptimized build]");
            if (kTimingBuild) VJ_CHECK(mean < 100.0 && p99 < 100.0);
            ++checks;
        }
    }

    std::printf("test_spec_cascade: all %llu checks passed\n", static_cast<unsigned long long>(checks));
    return 0;
}
