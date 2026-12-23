// Standalone CPU oracle: compile with core/{spec_cascade,suffix_trie}.cpp, -std=c++17 -I.
#include "core/ds41_dspark_smart_exit.hpp"
#include "core/spec_cascade.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <limits>

using vegajet::dspark_smart::Policy;
namespace sc = vegajet::spec_cascade;

// A deterministic causal target. Each row consumes an input token, changes
// state, then predicts the next token. No target state comes from the drafter.
static int32_t target(uint64_t& state, int32_t token) {
    state = state * 6364136223846793005ull + uint32_t(token) + 1;
    return int32_t(state >> 57);
}

static bool matches(uint32_t n, unsigned mask, uint32_t cut, bool corrupt) {
    std::array<float, 11> p{};
    p.fill(float(sc::dspark_confidence_probability(5.f)));
    if (cut < n) p[cut] = float(sc::dspark_confidence_probability(-5.f));
    const auto k = Policy{}.keep(p.data(), n);
    assert(k == cut);
    std::array<int32_t, 12> greedy{}, draft{}, preds{}, emitted{};
    std::array<uint64_t, 12> states{};
    const uint64_t seed = 123456789u + mask;
    uint64_t scalar = seed, batch = seed;
    for (unsigned j = 0; j <= n; ++j) {
        greedy[j] = target(scalar, j ? greedy[j-1] : 42);
        draft[j] = greedy[j] ^ ((mask >> j) & 1u);
    }
    for (unsigned j = 0; j <= k; ++j) {
        preds[j] = target(batch, j ? draft[j-1] : 42);
        states[j] = batch;
    }
    // Mirror step_batch's strict prefix, commit row and bonus rule.
    unsigned a = 0;
    while (a < k && draft[a] == preds[a]) { emitted[a] = draft[a]; ++a; }
    emitted[a] = preds[a] ^ int(corrupt);
    scalar = seed;
    for (unsigned j = 0; j <= a; ++j) target(scalar, j ? greedy[j-1] : 42);
    return states[a] == scalar && !std::memcmp(emitted.data(), greedy.data(), (a+1)*sizeof(int32_t));
}

static void check_depth_backoff() {
    vegajet::dspark_smart::DepthBackoff policy;
    auto cycle = [&](unsigned offered, unsigned accepted, unsigned want) {
        assert(policy.keep(offered) == want && accepted <= want && want <= offered);
        policy.observe(offered, accepted);
    };
    cycle(4, 1, 4);
    cycle(2, 0, 2);
    cycle(0, 0, 0); // root-only steps don't supply fresh evidence
    cycle(3, 1, 1);
    cycle(5, 5, 5); // one trial, never pinned
    cycle(1, 1, 1);
    cycle(2, 0, 2);
    cycle(5, 3, 5);
    cycle(11, 5, 11);
    cycle(2, 2, 2); // narrow steps don't measure the wide tail
    cycle(11, 5, 11);
    cycle(11, 5, 5);
    cycle(10, 6, 10);
    cycle(11, 0, 11);
    cycle(11, 9, 11); // productive wide tail clears the strike
    for (unsigned j = 0; j < 8; ++j) cycle(11, 11, 11);
    // Prose recovery after two shorter misses: do not truncate the new chain.
    cycle(1, 0, 1); cycle(2, 1, 2); cycle(3, 3, 3);
    cycle(1, 0, 1); cycle(1, 0, 1); cycle(3, 3, 3);
    // Two intervening narrow offers age out a dry tail.
    cycle(11, 5, 11); cycle(3, 2, 3); cycle(1, 1, 1);
    cycle(11, 2, 11); cycle(11, 6, 11);
    for (unsigned k = 1; k <= 11; ++k) {
        vegajet::dspark_smart::DepthBackoff fresh;
        assert(fresh.keep(k) == k);
        fresh.observe(5, 0);
        fresh.observe(5, 0);
        assert(fresh.keep(k) == (k <= 5 ? 1 : k));
    }
}

int main() {
    check_depth_backoff();
    Policy policy;
    float p[11] = {.8f,.7f,.1f,.99f,.99f};
    assert(policy.keep(p, 5) == 2 && policy.keep(p, 0) == 0);
    p[1] = std::numeric_limits<float>::quiet_NaN();
    assert(policy.keep(p, 5) == 1 && !policy.extend(p, 2));
    assert(sc::dspark_confidence_probability(std::numeric_limits<float>::infinity()) == 0);
    p[0] = .6f; p[1] = .6f;
    assert(policy.keep(p, 2) == 2 && !policy.extend(p, 2));
    policy.neural(.1f, 0);
    assert(!policy.take_cooldown() && policy.keep(p, 2) == 1);
    policy.neural(.1f, 0);
    assert(policy.take_cooldown() && policy.take_cooldown() && !policy.take_cooldown());
    policy.neural(.1f, 0); policy.suffix(1);
    assert(!policy.take_cooldown() && policy.keep(p, 2) == 2);
    for (float& x : p) x = .86f;
    assert(policy.keep(p, 11) == 11 && policy.extend(p, 11));
    p[6] = .2f;
    assert(policy.keep(p, 10) == 6);
    sc::CascadeConfig cfg;
    cfg.enabled = true;
    sc::ZeroTaxCascade baseline(cfg);
    cfg.min_confident = 1;
    sc::ZeroTaxCascade smart(cfg);
    for (int t : {1,2,3,4,5,6,1,2,3,4}) { baseline.commit(t); smart.commit(t); }
    assert(baseline.decide().source == sc::DraftSource::NEURAL_DRAFTER);
    const auto s = smart.decide();
    assert(s.source == sc::DraftSource::SUFFIX_ONLY && s.draft.front() == 5);
    assert(smart.index().draft(1).front() == 5);
    cfg.max_burst_rows = cfg.single_pass_rows = 12;
    cfg.max_draft = 11;
    sc::ZeroTaxCascade repeat(cfg);
    for (unsigned i = 0; i < 128; ++i) repeat.commit(int32_t(i % 12));
    const auto long_hit = repeat.decide();
    assert(long_hit.source == sc::DraftSource::SUFFIX_ONLY && long_hit.draft.size() == 11);
    Policy hard;
    unsigned launches = 0;
    for (unsigned i = 0; i < 64; ++i) {
        if (hard.take_cooldown()) hard.suffix(0);
        else { ++launches; hard.neural(.1f, 0); }
    }
    assert(launches == 22);
    unsigned cases = 0;
    for (unsigned n = 1; n <= 11; ++n)
        for (unsigned mask = 0; mask < (1u << n); ++mask)
            for (unsigned cut = 1; cut <= n; ++cut) {
                assert(matches(n, mask, cut, false));
                assert(!matches(n, mask, cut, true));
                ++cases;
            }
    std::printf("PASS: %u exact token/state prefix cases; %u corrupt bonuses rejected; policy and suffix OK\n", cases, cases);
}
