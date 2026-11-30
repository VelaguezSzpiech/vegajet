// SPDX-License-Identifier: AGPL-3.0-only
// VJ-302 adaptive SuffixDecoding governor: MAX_SPEC sizing, measured-cost on/off hysteresis, prose cool-down,
// tau clamp, and the default-OFF drafter adapter.
#include "core/suffix_governor.hpp"
#include "tests/test_common.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace vegajet::spec;
using vegajet::sfx::DraftTree;

namespace {

void test_max_spec_tracks_acceptance() {
    GovernorConfig low;
    low.window = 32;
    low.min_cycles = 4;
    SuffixGovernor g_low(low);
    for (int i = 0; i < 32; ++i) g_low.observe(4, (i % 5 != 0) ? 1u : 0u, 6.0, 0.05);
    VJ_CHECK(g_low.acceptance() > 0.15 && g_low.acceptance() < 0.25);
    VJ_CHECK(g_low.max_spec() <= 2);
    VJ_CHECK(g_low.alpha() >= 1.0 && g_low.alpha() <= 4.0);

    GovernorConfig high;
    high.window = 32;
    high.min_cycles = 4;
    SuffixGovernor g_high(high);
    for (int i = 0; i < 32; ++i) {
        g_high.observe(4, 4, 6.0, 0.05);
        VJ_CHECK(g_high.alpha() >= 1.0 && g_high.alpha() <= 4.0);
    }
    VJ_CHECK(g_high.acceptance() > 0.99);
    VJ_CHECK(g_high.max_spec() >= 6);
    VJ_CHECK(g_high.max_spec() <= high.k_max);
    // Monotone in acceptance: a higher acceptance rate never shrinks MAX_SPEC.
    VJ_CHECK(g_high.max_spec() >= g_low.max_spec());
    std::printf("[PASS] MAX_SPEC: low acceptance k=%u, high acceptance k=%u (alpha %.2f)\n", g_low.max_spec(),
                g_high.max_spec(), g_high.alpha());
}

void test_on_off_hysteresis() {
    GovernorConfig cfg;
    cfg.window = 4;
    cfg.min_cycles = 2;
    cfg.probe_every = 4;
    SuffixGovernor g(cfg);
    for (int i = 0; i < 4; ++i) g.observe(4, 4, 100.0, 0.0);  // verify far more expensive than a plain step
    const double low_eff = g.efficiency();
    VJ_CHECK(low_eff < cfg.disable_ratio);
    VJ_CHECK(!g.enabled());
    VJ_CHECK(g.decide().k == 0);
    // Probe: a disabled governor still offers one small proposal every probe_every cycles.
    bool saw_probe = false;
    for (int i = 0; i < 8 && !saw_probe; ++i) {
        const GovernorDecision d = g.decide();
        saw_probe = d.probe && d.enabled && d.k == cfg.k_min;
        g.observe(4, 4, 100.0, 0.0);
    }
    VJ_CHECK(saw_probe);
    // Cheap verification with the same acceptance re-enables speculation.
    for (int i = 0; i < 8; ++i) g.observe(4, 4, 1.0, 0.0);
    VJ_CHECK(g.efficiency() >= cfg.enable_ratio);
    VJ_CHECK(g.enabled());
    VJ_CHECK(g.decide().k > 0);
    std::printf("[PASS] on/off hysteresis: disabled at efficiency %.2f, re-enabled at %.2f\n", low_eff,
                g.efficiency());
}

void test_prose_cooldown() {
    GovernorConfig cfg;
    cfg.window = 8;
    cfg.min_cycles = 2;
    cfg.w_off = 4;
    cfg.w_cool = 6;
    SuffixGovernor g(cfg);
    for (uint32_t i = 0; i < cfg.w_off; ++i) g.observe(4, 0, 6.0, 0.05);
    VJ_CHECK(g.prose_events() == 1);
    VJ_CHECK(g.cooling_remaining() == cfg.w_cool);
    GovernorDecision d = g.decide();
    VJ_CHECK(d.cooling);
    VJ_CHECK(std::fabs(d.alpha - 1.0) < 1e-12);
    VJ_CHECK(d.k <= 2);
    // Continued prose during the cool-down must not re-trigger the counter.
    for (int i = 0; i < 4; ++i) {
        g.observe(4, 0, 6.0, 0.05);
        VJ_CHECK(g.prose_events() == 1);
    }
    // High acceptance ends the cool-down; the next streak is a new event.
    for (int i = 0; i < 6; ++i) g.observe(4, 4, 1.0, 0.0);
    VJ_CHECK(g.cooling_remaining() == 0);
    VJ_CHECK(g.prose_events() == 1);
    for (uint32_t i = 0; i < cfg.w_off; ++i) g.observe(4, 0, 6.0, 0.05);
    VJ_CHECK(g.prose_events() == 2);
    std::printf("[PASS] prose cool-down: one event per streak, alpha=1 for %u cycles\n", cfg.w_cool);
}

void test_tau_and_score_gate() {
    GovernorConfig cfg;
    cfg.window = 8;
    SuffixGovernor g(cfg);
    VJ_CHECK(std::fabs(g.tau() - cfg.tau_min) < 1e-12);
    g.set_neural_mean_tokens(3.5);
    VJ_CHECK(std::fabs(g.tau() - 3.5) < 1e-12);
    g.set_neural_mean_tokens(100.0);
    VJ_CHECK(std::fabs(g.tau() - cfg.tau_max) < 1e-12);
    GovernorConfig override_cfg;
    override_cfg.tau_override = 2.5;
    SuffixGovernor g2(override_cfg);
    VJ_CHECK(std::fabs(g2.tau() - 2.5) < 1e-12);

    DraftTree tree;
    tree.nodes.push_back({1, -1, 1, 0.6, 0.6});
    tree.nodes.push_back({2, 0, 2, 0.5, 0.3});
    tree.score = 0.9;
    VJ_CHECK(std::fabs(SuffixGovernor::tree_score(tree) - 0.9) < 1e-12);
    std::printf("[PASS] tau clamp and SCORE(T) helper\n");
}

void test_router_default_off_and_adapter() {
    RouterConfig cfg;  // enabled == false in code
    VJ_CHECK(!cfg.enabled);
    SuffixDraftRouter router(cfg);
    for (int rep = 0; rep < 20; ++rep)
        for (int32_t t : {7, 8, 9}) router.commit(t);
    RouterStep step = router.decide();
    VJ_CHECK(!step.enabled && step.draft.empty() && step.source == SuffixSource::kNone);

    router.set_enabled(true);
    step = router.decide();
    VJ_CHECK(step.enabled);
    VJ_CHECK(step.source == SuffixSource::kPerRequest);
    VJ_CHECK(step.draft.size() == 1 && step.draft[0] == 7);  // k_min before any acceptance evidence
    VJ_CHECK(step.max_spec == 1);

    for (int i = 0; i < 10; ++i) router.observe_cycle(4, 4, 1.0, 0.05);
    step = router.decide();
    VJ_CHECK(step.max_spec >= 6);
    VJ_CHECK(step.draft.size() >= 2);
    VJ_CHECK(step.draft[0] == 7 && step.draft[1] == 8);

    // Global tree carries across requests; the per-request tree does not.
    router.begin_request();
    step = router.decide({7, 8, 9});
    VJ_CHECK(step.source == SuffixSource::kGlobal);
    VJ_CHECK(!step.draft.empty());
    const size_t global_before = router.pool().global_history().size();
    router.on_cycle_end({7, 8, 9}, 2, 2, 1.0, 0.05);
    VJ_CHECK(router.pool().global_history().size() == global_before + 3);
    VJ_CHECK(std::string(suffix_source_name(SuffixSource::kPerRequest)) == "per_request");
    VJ_CHECK(std::string(suffix_source_name(SuffixSource::kGlobal)) == "global");
    std::printf("[PASS] adapter: default OFF, per-request draft, global fallback, on_cycle_end\n");
}

}  // namespace

int main() {
    test_max_spec_tracks_acceptance();
    test_on_off_hysteresis();
    test_prose_cooldown();
    test_tau_and_score_gate();
    test_router_default_off_and_adapter();
    std::printf("[PASS] test_suffix_governor\n");
    return 0;
}