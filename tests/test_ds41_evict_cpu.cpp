// SPDX-License-Identifier: AGPL-3.0-only
// CPU unit test for VJ_DS41_EVICT adaptive verify length (core/ds41_evict.hpp).
// Proves the EVICT K* = argmax E[accepted(K)] / T_verify(K) selector across high-, medium- and low-confidence
// draft curves, the bonus-token expected-accepted formula, the self-sizing cost table, and opt-in env parsing.
#include "core/ds41_evict.hpp"
#include "tests/test_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::ds41evict;

namespace {

float logit_of(double p) { return static_cast<float>(std::log(p / (1.0 - p))); }

void test_env_and_defaults() {
    static const char* name = nullptr;
    static const char* val = nullptr;
    const auto gv = [](const char* n) -> const char* {
        return (name && std::strcmp(n, name) == 0) ? val : nullptr;
    };
    name = nullptr; val = nullptr;
    Config c = config_from_env(gv);
    VJ_CHECK(!c.enabled);
    VJ_CHECK(c.k_max == 5u);
    VJ_CHECK(c.cost.draft_ms > 0.0);
    for (uint32_t i = 0; i < 6; ++i) VJ_CHECK(c.cost.verify_ms[i] > 0.0);
    name = kEnv;
    const char* offs[] = {nullptr, "", "0", "off", "false", "no"};
    for (const char* off : offs) {
        val = off;
        VJ_CHECK(!config_from_env(gv).enabled);
    }
    for (const char* on : {"1", "on", "true", "yes"}) {
        val = on;
        VJ_CHECK(config_from_env(gv).enabled);
    }
    name = "VJ_DS41_EVICT_MAX_K"; val = "4";
    VJ_CHECK(config_from_env(gv).k_max == 4u);
    val = "9";
    VJ_CHECK(config_from_env(gv).k_max == 5u);
    name = "VJ_DS41_EVICT_VERIFY_MS"; val = "10,11,12,13,14,15";
    {
        const Config x = config_from_env(gv);
        VJ_CHECK(x.cost.verify_ms[0] == 10.0 && x.cost.verify_ms[5] == 15.0);
    }
    name = "VJ_DS41_EVICT_M1_MS"; val = "10";
    {
        const Config x = config_from_env(gv);
        VJ_CHECK(std::fabs(x.cost.verify_ms[0] - 10.0) < 1e-12);
        VJ_CHECK(std::fabs(x.cost.verify_ms[5] - kDefaultLiveVerifyMs[5]) < 1e-12);
    }
    std::printf("  env: opt-in default OFF, MAX_K / VERIFY_MS / endpoint calibration parse OK\n");
}

void test_expected_formula_and_brute_force() {
    const CostCurve cost;  // default calibrated live curve + draft time
    const float probs[5] = {0.9f, 0.8f, 0.7f, 0.6f, 0.5f};
    const Selection sel = choose(probs, 5, 5, cost);
    VJ_CHECK(sel.ok && sel.table.size() == 5u);
    double surv = 1.0, expected = 1.0;
    double best_rate = -1.0;
    uint32_t best_k = 0;
    for (uint32_t k = 1; k <= 5; ++k) {
        surv *= probs[k - 1];
        expected += surv;
        const double t = cost.verify_ms[k] + cost.draft_ms;
        const double rate = expected / t;
        VJ_CHECK(sel.table[k - 1].k == k);
        VJ_CHECK(std::fabs(sel.table[k - 1].expected - expected) < 1e-12);
        VJ_CHECK(std::fabs(sel.table[k - 1].t_ms - t) < 1e-12);
        VJ_CHECK(std::fabs(sel.table[k - 1].rate - rate) < 1e-12);
        if (rate > best_rate) { best_rate = rate; best_k = k; }
    }
    VJ_CHECK(sel.k == best_k && std::fabs(sel.rate - best_rate) < 1e-12);
    // E[accepted(1)] = 1 + p0 (the bonus token is always committed).
    const float one[1] = {0.25f};
    const Selection s1 = choose(one, 1, 5, cost);
    VJ_CHECK(s1.ok && s1.k == 1u && std::fabs(s1.expected - 1.25) < 1e-12);
    // K loop must clamp to available drafts and k_max; empty/no-draft schedules fail soft.
    const Selection capped = choose(probs, 5, 3, cost);
    VJ_CHECK(capped.ok && capped.k <= 3u && capped.table.size() == 3u);
    const Selection clamped = choose(probs, 2, 5, cost);
    VJ_CHECK(clamped.ok && clamped.k <= 2u && clamped.table.size() == 2u);
    VJ_CHECK(!choose(nullptr, 5, 5, cost).ok);
    VJ_CHECK(!choose(probs, 0, 5, cost).ok);
    std::printf("  formula: E=1+sum prod p, table matches brute force, K* = %u\n", sel.k);
}

void test_confidence_curves() {
    const CostCurve cost;
    // High confidence: all slots ~0.95 -> deepest K*.
    const float high[5] = {logit_of(0.95), logit_of(0.96), logit_of(0.97), logit_of(0.98), logit_of(0.99)};
    // Medium confidence: ~0.62 -> interior K*.
    const float medium[5] = {logit_of(0.62), logit_of(0.62), logit_of(0.62), logit_of(0.62), logit_of(0.62)};
    // Low confidence: ~0.2 -> K=1 (further verification does not pay for its cost).
    const float low[5] = {logit_of(0.20), logit_of(0.20), logit_of(0.20), logit_of(0.20), logit_of(0.20)};
    const Selection hi = choose_logits(high, 5, 5, cost);
    const Selection md = choose_logits(medium, 5, 5, cost);
    const Selection lo = choose_logits(low, 5, 5, cost);
    VJ_CHECK(hi.ok && hi.k == 5u);
    VJ_CHECK(md.ok && md.k > 1u && md.k < 5u);
    VJ_CHECK(lo.ok && lo.k == 1u);
    VJ_CHECK(hi.k > md.k && md.k > lo.k);
    // A costlier verifier shortens the medium-confidence choice; a cheaper one lengthens it.
    CostCurve expensive = cost;
    for (double& v : expensive.verify_ms) v *= 2.0;
    const Selection md_exp = choose_logits(medium, 5, 5, expensive);
    VJ_CHECK(md_exp.k <= md.k);
    CostCurve cheap = cost;
    cheap.draft_ms = 0.1;
    for (double& v : cheap.verify_ms) v *= 0.25;
    const Selection md_cheap = choose_logits(medium, 5, 5, cheap);
    VJ_CHECK(md_cheap.k >= md.k);
    // Monotone survivor / NaN robustness: NaN probability truncates exactly (K=1).
    const float nanp[3] = {0.9f, std::nanf(""), 0.9f};
    const Selection sn = choose(nanp, 3, 5, cost);
    VJ_CHECK(sn.ok && sn.k == 1u);
    std::printf("  curves: high K*=%u, medium K*=%u (expensive %u, cheap %u), low K*=%u\n",
                hi.k, md.k, md_exp.k, md_cheap.k, lo.k);
}

}  // namespace

int main() {
    std::puts("test_ds41_evict_cpu: EVICT adaptive verify length (VJ_DS41_EVICT=1)");
    test_env_and_defaults();
    test_expected_formula_and_brute_force();
    test_confidence_curves();
    std::puts("[PASS] test_ds41_evict_cpu");
    return 0;
}
