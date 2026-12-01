// SPDX-License-Identifier: AGPL-3.0-only
// VJ-303 C303-3: the DSpark / D-Loop draft-loop policy is a pure function of the acceptance
// window and the cycle cost model. These checks pin the contract the drafter relies on:
//   * no measurements -> the warm width (one parallel pass), never a narrow guess;
//   * a measured rate sets the tree width, and a rate below `seq_below` adds the DSpark tail;
//   * a second pass (D-Loop) only when the modelled tokens/ms beat the shorter plan;
//   * the keep mask is always a prefix, so a dropped position never leaves a hole;
//   * same snapshot, same schedule (the governor calls this every cycle).
#include "core/draft_schedule.hpp"
#include "tests/test_common.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace vegajet;
using namespace vegajet::draft;

namespace {

Acceptance window(double proposed, double accepted, uint32_t cycles = 4) {
    Acceptance a;
    a.proposed = proposed;
    a.accepted = accepted;
    a.cycles = cycles;
    return a;
}

bool same(const Schedule& a, const Schedule& b) {
    return a.n_par == b.n_par && a.n_seq == b.n_seq && a.loops == b.loops &&
           a.stop_on_confidence == b.stop_on_confidence && a.p_min == b.p_min;
}

void test_counts() {
    VJ_CHECK(acceptance_rate(window(0, 0, 0)) == 0.0); // no cycles
    VJ_CHECK(acceptance_rate(window(0, 5)) == 0.0);    // no proposals
    VJ_CHECK(std::fabs(acceptance_rate(window(100, 25)) - 0.25) < 1e-12);
    VJ_CHECK(acceptance_rate(window(10, 20)) == 1.0); // clamped

    VJ_CHECK(expected_tokens(0.5, 0) == 0.0);
    VJ_CHECK(std::fabs(expected_tokens(0.5, 4) - 0.9375) < 1e-12);
    VJ_CHECK(std::fabs(expected_tokens(1.0, 8) - 8.0) < 1e-12);
    VJ_CHECK(expected_tokens(0.0, 8) == 0.0);
    VJ_CHECK(std::fabs(expected_tokens(1.5, 2) - 2.0) < 1e-12); // alpha clamped to 1

    Schedule s;
    s.n_par = 4;
    CycleCost cost;
    VJ_CHECK(cycle_rate(0.5, Schedule{}, cost) == 0.0); // no drafted positions -> no gain
    VJ_CHECK(cycle_rate(0.5, s, cost) > 0.0);
    CycleCost free_cost;
    free_cost.draft_ms = 0;
    free_cost.verify_ms = 0;
    free_cost.verify_per_token_ms = 0;
    VJ_CHECK(cycle_rate(0.5, s, free_cost) == 0.0); // a zero-cost cycle is not a signal
    std::printf("  counts:    acceptance accepts/rejects clamp, expected tokens, zero-cost guard\n");
}

void test_warm_start_is_wide() {
    const ScheduleCfg cfg;
    const Schedule d = default_schedule(cfg);
    VJ_CHECK(d.n_par == 8 && d.n_seq == 0 && d.loops == 1);
    VJ_CHECK(d.width() == 8 && d.depth() == 8 && d.max_tokens() == 8);

    // cycles < min_samples: the warm width, whatever the (meaningless) rate says.
    for (double alpha : {0.0, 0.25, 0.75, 1.0}) {
        const Schedule w = plan_schedule(window(100, 100 * alpha, 1), cfg, CycleCost{});
        VJ_CHECK(w.n_par == 8 && w.n_seq == 0);
    }
    VJ_CHECK(same(plan_schedule(window(0, 0, 0), cfg, CycleCost{}), plan_schedule(window(0, 0, 0), cfg, CycleCost{})));
    std::printf("  warm:      cycles < min_samples keeps width %u, depth %u\n",
                plan_schedule(window(0, 0, 0), cfg, CycleCost{}).n_par,
                plan_schedule(window(0, 0, 0), cfg, CycleCost{}).depth());
}

void test_width_follows_acceptance() {
    ScheduleCfg cfg;
    cfg.loops_max = 1; // isolate the width policy; the gain gate has its own check
    const CycleCost cost;
    const Schedule low = plan_schedule(window(100, 25), cfg, cost); // 0.25
    VJ_CHECK(low.n_par == 2);                                       // round(0.25 * 8)
    VJ_CHECK(low.n_seq == 4);                                       // 0.25 < seq_below 0.5
    VJ_CHECK(low.depth() == 6);
    VJ_CHECK(low.loops == 1); // a second pass does not pay at 0.25

    const Schedule mid = plan_schedule(window(100, 55), cfg, cost); // 0.55
    VJ_CHECK(mid.n_par == 4);                                       // round(4.4)
    VJ_CHECK(mid.n_seq == 0);                                       // at/above seq_below
    VJ_CHECK(mid.depth() == 4);

    const Schedule full = plan_schedule(window(100, 100), cfg, cost);
    VJ_CHECK(full.n_par == 8 && full.n_seq == 0 && full.depth() == 8);

    // Width is non-decreasing in acceptance: the governor must not oscillate.
    uint32_t prev = 0;
    for (int i = 0; i <= 20; ++i) {
        const Schedule s = plan_schedule(window(100, i * 5), cfg, cost);
        VJ_CHECK(s.n_par >= prev);
        VJ_CHECK(s.n_par >= 1 && s.n_par <= cfg.k_max);
        VJ_CHECK(s.depth() <= cfg.k_max + cfg.n_seq_max);
        prev = s.n_par;
    }
    std::printf("  width:     a=0.25 -> %u+%u, a=0.55 -> %u+%u, a=1.0 -> %u+%u (par+seq)\n", low.n_par, low.n_seq,
                mid.n_par, mid.n_seq, full.n_par, full.n_seq);
}

void test_caps() {
    ScheduleCfg cfg;
    cfg.k_max = 3;
    const Schedule warm = plan_schedule(window(0, 0, 0), cfg, CycleCost{});
    VJ_CHECK(warm.n_par == 3 && warm.depth() == 3);
    const Schedule best = plan_schedule(window(100, 100), cfg, CycleCost{});
    VJ_CHECK(best.n_par == 3 && best.n_seq == 0);
    cfg.n_par_max = 5; // k_max still wins
    VJ_CHECK(plan_schedule(window(100, 100), cfg, CycleCost{}).n_par == 3);
    cfg.n_par_max = 1; // narrower than the cap: the tail fills the rest
    const Schedule tail = plan_schedule(window(100, 0), cfg, CycleCost{});
    VJ_CHECK(tail.n_par == 1 && tail.n_seq == 2 && tail.depth() == 3);

    ScheduleCfg off;
    off.k_max = 0;
    const Schedule none = plan_schedule(window(100, 100), off, CycleCost{});
    VJ_CHECK(none.n_par == 0 && none.n_seq == 0 && none.loops == 1 && none.max_tokens() == 0);
    std::printf("  caps:      k_max caps width, n_par_max=0/k_max=0 disables drafting\n");
}

void test_dloop_gain_gate() {
    ScheduleCfg cfg;
    cfg.n_par_max = 8;
    cfg.k_max = 8;
    const Acceptance a = window(100, 90); // alpha = 0.9

    CycleCost cheap; // a second pass is cheap next to verification
    cheap.draft_ms = 0.5;
    cheap.verify_ms = 6.0;
    cheap.verify_per_token_ms = 0.5;
    const Schedule two = plan_schedule(a, cfg, cheap);
    VJ_CHECK(two.loops == 2);
    VJ_CHECK(two.depth() == 2 * (two.n_par + two.n_seq));

    CycleCost expensive; // a second pass costs more than it can earn
    expensive.draft_ms = 20.0;
    expensive.verify_ms = 6.0;
    expensive.verify_per_token_ms = 0.5;
    const Schedule one = plan_schedule(a, cfg, expensive);
    VJ_CHECK(one.loops == 1);

    // loops_max = 1 never loops, however cheap the pass.
    cfg.loops_max = 1;
    VJ_CHECK(plan_schedule(a, cfg, cheap).loops == 1);
    std::printf("  dloop:     cheap pass -> loops=%u, expensive pass -> loops=%u, loops_max=1 -> loops=1\n", two.loops,
                one.loops);
}

void test_keep_mask() {
    Schedule s;
    s.n_par = 4;
    s.p_min = 0.35f;
    const float conf[] = {0.99f, 0.55f, 0.34f, 0.99f};
    const std::vector<uint8_t> keep = plan_cycle(conf, 4, s);
    VJ_CHECK(keep == std::vector<uint8_t>({1, 1, 0, 0})); // prefix, never a hole

    const float boundary[] = {0.35f, 0.3501f};
    VJ_CHECK(plan_cycle(boundary, 2, s) == std::vector<uint8_t>({1, 1})); // p_min is inclusive

    const float nan_conf[] = {0.9f, std::nanf(""), 0.9f};
    VJ_CHECK(plan_cycle(nan_conf, 3, s) == std::vector<uint8_t>({1, 0, 0}));

    Schedule all;
    all.stop_on_confidence = false;
    const std::vector<uint8_t> every = plan_cycle(conf, 4, all);
    VJ_CHECK(every == std::vector<uint8_t>({1, 1, 1, 1}));
    VJ_CHECK(plan_cycle(conf, 0, s).empty());
    std::printf("  mask:      confidence gate cuts a prefix, p_min inclusive, NaN stops, gate-off keeps all\n");
}

void test_deterministic() {
    const ScheduleCfg cfg;
    const CycleCost cost;
    for (int i = 0; i < 5; ++i) {
        const Acceptance a = window(1000, 100 * i);
        VJ_CHECK(same(plan_schedule(a, cfg, cost), plan_schedule(a, cfg, cost)));
    }
    std::printf("  pure:      plan_schedule is a pure function of (acceptance, cfg, cost)\n");
}

} // namespace

int main() {
    std::printf("test_draft_schedule: DSpark/D-Loop width-depth policy (VJ-303 C303-3)\n");
    test_counts();
    test_warm_start_is_wide();
    test_width_follows_acceptance();
    test_caps();
    test_dloop_gain_gate();
    test_keep_mask();
    test_deterministic();
    std::printf("[PASS] test_draft_schedule\n");
    return 0;
}
