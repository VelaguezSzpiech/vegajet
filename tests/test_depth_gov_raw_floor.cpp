// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only replay of the DS41 hybrid governor and committed-window/cache contract.
#include "core/ds41_defaults.hpp"
#include "core/spec_cascade.hpp"
#include "core/vm_engine.hpp"
#include "tests/test_common.hpp"

#include <array>
#include <cstring>
#include <vector>

using namespace vegajet;
using namespace vegajet::spec_cascade;

namespace {
constexpr float weak[] = {.58f, .18f, .09f, .05f, .01f};
constexpr float strong[] = {.99f, .98f, .97f, .96f, .95f};

// Perturb both timing entry points, not the proposals. Keep the samples identical
// until the first divergent decision, including for the adaptive negative control.
std::vector<uint32_t> replay(DepthCostConfig cfg, unsigned run) {
    CostAwareDepthGovernor gov(cfg);
    std::vector<uint32_t> ks;
    for (unsigned i = 0; i < 80; ++i) {
        const bool hard = i >= 10 && i < 50;
        const bool launch = gov.wants_dspark_proposal();
        const auto d = launch ? gov.choose(5, hard ? weak : strong, 5) : gov.choose_raw();
        ks.push_back(d.k);
        const double ms = run == 0 ? 25.4 : run == 1 ? 300. : (i % 3 + 1) * .01;
        gov.observe_verify(6, ms);
        gov.observe_cycle(d.raw_step, d.k, hard ? 0 : d.k, ms, launch ? ms / 10 : 0.);
    }
    if (cfg.fixed_cost) {
        VJ_CHECK(ks.front() == 5 && ks[30] == 0 && ks.back() == 5);
        VJ_CHECK(gov.draft_ms() == 2.66 && gov.cycle_cost_ms(0) == 9.37);
        constexpr double verify[] = {13.5, 19.8, 21.6, 24.3, 25.4};
        for (unsigned m = 2; m <= 6; ++m) VJ_CHECK(gov.verify_ms(m) == verify[m - 2]);
    }
    return ks;
}

void traces(DepthCostConfig cfg) {
    CostAwareDepthGovernor gov(cfg);
    // Ten completed verifies, seven accepted tokens. Raw steps are not rejects.
    const float one[] = {.95f, .1f, .05f, .02f, .01f};
    for (unsigned i = 0; i < 10; ++i) {
        const auto d = gov.choose(5, one, 5);
        VJ_CHECK(d.k == 1);
        gov.observe_cycle(false, d.k, i % 3 != 2, 13.5, 2.66);
    }
    for (unsigned i = 0; i < 64; ++i) {
        const bool launch = gov.wants_dspark_proposal();
        VJ_CHECK(launch == (i % 8 == 0));
        const auto d = launch ? gov.choose(5, weak, 5) : gov.choose_raw();
        VJ_CHECK(d.k == 0 && d.raw_step && d.cost_ms == 9.37 && d.probe == (launch && i != 0));
        gov.observe_cycle(true, 0, 0, 0., launch ? 2.66 : 0.);
    }
    VJ_CHECK(gov.raw_steps() == 64 && gov.probe_due());
    const auto easy = gov.choose(5, strong, 5);
    VJ_CHECK(easy.probe && easy.k == 5 && !gov.zero_pinned());
    std::puts("prose 0.70: 64 scalar steps, 8 proposals including entry; next probe recovered K=5");

    // An acceptance EMA of .75 is below the scalar .90 entry threshold, but
    // not below the legacy verify-row .75 threshold. N=1 must not skip a probe.
    auto every = cfg;
    every.reprobe_every = 1;
    CostAwareDepthGovernor eager(every);
    eager.observe_accept(1, 1);
    eager.observe_accept(1, 0);
    VJ_CHECK(eager.choose(5, weak, 5).raw_step && eager.probe_due());
    VJ_CHECK(eager.choose(5, strong, 5).k == 5);

    for (bool repeat : {false, true}) {
        gov.reset();
        unsigned total = 0;
        for (unsigned i = 0; i < 100; ++i) {
            // >5 accepts are possible only via suffix/splice, never a 10-slot DSpark block.
            if (repeat && i % 25 >= 2) {
                gov.note_suffix_match(12);
                gov.note_easy_cycle(10);
                total += 10;
            } else {
                VJ_CHECK(gov.wants_dspark_proposal());
                const auto d = gov.choose(5, strong, 5);
                VJ_CHECK(d.k == 5 && !d.raw_step);
                const unsigned acc = repeat || i % 10 < 3 ? 5 : 4;
                gov.observe_cycle(false, d.k, acc, 25.4, 2.66);
                total += acc;
            }
        }
        VJ_CHECK(total == (repeat ? 960u : 430u) && gov.raw_steps() == 0);
        VJ_CHECK(gov.evaluate(5, weak, 5).k == 0 && gov.choose(5, weak, 5).k != 0);
        std::printf("%s %.2f: zero raw steps; pessimistic confidence vetoed\n", repeat ? "repeat" : "code", total / 100.);
    }
}

void smart_verify_floor(DepthCostConfig cfg) {
    cfg.k0_m1 = cfg.k0_verify_row = true;
    cfg.draft_ms = kDsparkDraftMs;
    cfg.seed_ver_ms[2] = kLeanM2VerifyMs;
    CostAwareDepthGovernor legacy(cfg);
    VJ_CHECK(legacy.cycle_cost_ms(0) == 9.37 && legacy.draft_ms() == 2.0);
    cfg.smart_v2 = true;
    CostAwareDepthGovernor gov(cfg);
    VJ_CHECK(gov.cycle_cost_ms(0) == kFixedM1VerifyMs && gov.draft_ms() == kFixedDraftMs);
    VJ_CHECK(gov.verify_ms(2) == .5 * (kFixedM1VerifyMs + 19.8));
    const float borderline[] = {.15f};
    VJ_CHECK(gov.evaluate(1, borderline, 1).k == 0); // before paying D
    VJ_CHECK(gov.evaluate(1, borderline, 1, true).k == 1); // after paying D
    const float cold[] = {.02f, .01f, .01f, .01f, .01f};
    for (unsigned j = 0; j < 2; ++j) {
        VJ_CHECK(gov.wants_dspark_proposal() && gov.choose(5, cold, 5).k == 1);
        gov.observe_cycle(false, 1, 0, 20., 2.8);
        VJ_CHECK(gov.verify_ms(2) == 20. && gov.verify_ms(3) > 20.);
        gov.note_weak_misses();
    }
    for (unsigned j = 0; j < 2; ++j) {
        VJ_CHECK(!gov.wants_dspark_proposal() && gov.choose_raw().k == 0);
        gov.observe_verify(1, 17.);
        VJ_CHECK(gov.cycle_cost_ms(0) == 17.);
    }
    VJ_CHECK(gov.probe_due() && gov.choose(5, strong, 5).k == 5);
    gov.reset();
    gov.observe_accept(1, 0);
    gov.observe_accept(1, 0);
    gov.note_weak_misses();
    gov.note_suffix_match(9);
    VJ_CHECK(gov.wants_dspark_proposal());
    gov.reset();
    gov.observe_verify(1, 18.0);
    const double seeds[] = {0, 0, gov.verify_ms(2), gov.verify_ms(3), gov.verify_ms(4)};
    for (unsigned m = 2; m <= 4; ++m) {
        const double fast = seeds[m] * (0.75 - 0.05 * m); // 35..45% cut
        gov.observe_cycle(false, m - 1, 0, fast, 2.25);
        VJ_CHECK(gov.verify_ms(m) == fast && gov.draft_ms() == 2.25);
        VJ_CHECK(gov.cycle_cost_ms(0) == 18.0);
        gov.observe_verify(m, fast + 1);
        VJ_CHECK(std::abs(gov.verify_ms(m) - fast - cfg.ema) < 1e-10);
    }
    gov.note_weak_misses();
    VJ_CHECK(gov.wants_dspark_proposal()); // faster even if all drafts miss
    gov.observe_verify(1, 14.0);
    VJ_CHECK(gov.cycle_cost_ms(0) == 18.0 - 4.0 * cfg.ema);
    cfg.fixed_cost = true;
    VJ_CHECK(!CostAwareDepthGovernor(cfg).config().smart_v2);
    cfg.fixed_cost = false;
    cfg.k0_m1 = false;
    VJ_CHECK(!CostAwareDepthGovernor(cfg).config().smart_v2);
    setenv(kDepthGovRawMsEnv, "18.5", 1);
    cfg = depth_gov_from_env();
    cfg.k0_m1 = cfg.k0_verify_row = cfg.smart_v2 = true;
    VJ_CHECK(CostAwareDepthGovernor(cfg).cycle_cost_ms(0) == 18.5);
    unsetenv(kDepthGovRawMsEnv);
    std::puts("smart M=1: sunk draft, narrow cold start, bounded two-skip recovery and explicit override PASS");
}

void lineage() {
    using namespace prefix12g;
    using Window = vmengine::Replica::DsparkWindow;
    // One synthetic tap word per ring slot. Use the real RAM-only cache and
    // resume contract, crossing 128 in scalar mode and 256 in a late verify.
    std::array<int32_t, kChunkTokens> ring{};
    Layout layout;
    layout.regions.push_back({RegionKind::Window, 0, 1, 4, kChunkTokens, sizeof ring});
    PrefixCache cache(layout, 1u << 20);
    StateIO io;
    io.read = [&](size_t, uint64_t off, uint8_t* dst, size_t n, std::string*) {
        VJ_CHECK(!off && n == sizeof ring);
        std::memcpy(dst, ring.data(), n);
        return true;
    };
    io.write = [&](size_t, uint64_t off, const uint8_t* src, size_t n, std::string*) {
        VJ_CHECK(!off && n == sizeof ring);
        std::memcpy(ring.data(), src, n);
        return true;
    };
    Window win;
    std::vector<int32_t> seq;
    std::string why;
    auto commit = [&](unsigned rows) {
        const uint32_t pos = uint32_t(seq.size());
        if (pos) VJ_CHECK(win.ready(pos) && win.predicted == int32_t(1000 + pos));
        for (unsigned j = 0; j < rows; ++j) {
            seq.push_back(1000 + int32_t(pos + j));
            ring[(pos + j) % kChunkTokens] = seq.back();
        }
        win = win.committed(pos, rows, seq.back(), seq.back() + 1);
        VJ_CHECK(win.ready(uint32_t(seq.size())) && win.consumed == seq.back());
        if (!decode_capture_due(pos, win.end)) return;
        VJ_CHECK(cache.save_committed(seq.data(), win.end, io, win.anchor_flags(win.end), &why));
        const auto expected = ring;
        ring.fill(-1);
        auto prompt = seq;
        prompt.push_back(win.predicted);
        RestorePlan plan;
        VJ_CHECK(cache.restore(prompt.data(), uint32_t(prompt.size()), io, {}, &plan, &why));
        auto rp = resume_after_restore(plan, prompt.data(), uint32_t(prompt.size()), true);
        VJ_CHECK(ring == expected && rp.seed_dspark && rp.dspark_end == win.end && rp.dspark_consumed == seq.back());
        VJ_CHECK(!win.anchor_flags(win.end - 1));
        // A wrong token in either the full chunk or the late tail cannot hit this anchor.
        prompt[win.end - 1] ^= 1;
        VJ_CHECK(cache.restore(prompt.data(), uint32_t(prompt.size()), io, {}, &plan, &why));
        VJ_CHECK(plan.anchor_tokens < win.end);
        ring = expected;
    };
    commit(120);
    commit(4);
    for (unsigned i = 0; i < 8; ++i) commit(1);
    for (unsigned i = 0; i < 21; ++i) commit(6);
    VJ_CHECK(win.end == 258 && cache.stats().saved_late_anchors == 1 && cache.check_invariants());
    VJ_CHECK(!win.committed(259, 1, 7, 8).ready(260)); // discontinuous seed
    std::puts("spec -> scalar x8 -> spec: committed window and prefix restores at 128/258 PASS");
}
} // namespace

int main() {
    for (auto key : {kDepthGovEnv, kDepthGovRawStepEnv, kDepthGovFixedCostEnv, kDepthGovProbeEnv,
                     kDepthGovReprobeEnv, kDepthGovHystEnv, kDepthGovRawMsEnv, "VJ_DS41_NO_DEFAULTS"}) unsetenv(key);
    setenv("VJ_DS41_DSPARK", "1", 1);
    setenv("VEGAJET_DS41_VERIFY", "12", 1);
    apply_ds41_promoted_defaults();
    auto cfg = depth_gov_from_env();
    VJ_CHECK(cfg.enabled && !cfg.raw_step && !cfg.fixed_cost && !cfg.force_probe);
    smart_verify_floor(cfg);
    setenv(kDepthGovFixedCostEnv, "1", 1);
    cfg = depth_gov_from_env();
    VJ_CHECK(!cfg.raw_step && cfg.fixed_cost);
    cfg.k0_m1 = cfg.k0_verify_row = true;
    CostAwareDepthGovernor row(cfg);
    row.observe_verify(1, 99.);
    VJ_CHECK(row.cycle_cost_ms(0) == kFixedM1VerifyMs);
    unsetenv(kDepthGovFixedCostEnv);
    setenv(kDepthGovRawStepEnv, "1", 1);
    cfg = depth_gov_from_env();
    VJ_CHECK(cfg.raw_step && cfg.fixed_cost && cfg.force_probe);
    const auto ref = replay(cfg, 0);
    VJ_CHECK(ref == replay(cfg, 1) && ref == replay(cfg, 2));
    traces(cfg);
    setenv(kDepthGovFixedCostEnv, "0", 1);
    cfg = depth_gov_from_env();
    VJ_CHECK(cfg.raw_step && !cfg.fixed_cost && cfg.force_probe);
    VJ_CHECK(replay(cfg, 0) != replay(cfg, 1));
    setenv(kDepthGovProbeEnv, "0", 1);
    VJ_CHECK(!depth_gov_from_env().force_probe);
    std::puts("three identical 80-step fixed-cost traces; adaptive timing negative control diverged");
    lineage();
}
