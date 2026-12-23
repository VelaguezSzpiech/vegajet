// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_verify_driftguard.hpp"
#include "ops/kernels/vj_ds41_verify_m.hip"
#include "tests/test_common.hpp"

#include <cstring>
#include <limits>

namespace dg = ds41::driftguard;

namespace {
const char* knob = nullptr;
const char* value = nullptr;
const char* fake_env(const char* key) { return knob && !std::strcmp(key, knob) ? value : nullptr; }
constexpr dg::Probe kGood{0.25, 0.30, 2};

void defaults_and_env() {
    knob = nullptr;
    auto cfg = dg::config_from_env(fake_env);
    VJ_CHECK(!cfg.enabled && !cfg.adaptive_coprune && cfg.budget_ppm == dg::kDefaultBudget);
    knob = "VJ_DS41_VERIFY_DRIFTGUARD";
    value = "0";
    cfg = dg::config_from_env(fake_env);
    VJ_CHECK(!cfg.enabled);
    const int32_t tokens[] = {7, 8};
    const auto never = [](int32_t) { VJ_CHECK(false); return true; };
    VJ_CHECK(dg::can_prune(cfg, true, tokens, 2, never));  // opt-out never evaluates the mask
    VJ_CHECK(!dg::can_prune(cfg, false, tokens, 1, never));
    value = "1";
    VJ_CHECK(dg::config_from_env(fake_env).enabled);
    knob = "VJ_DS41_ADAPTIVE_COPRUNE";
    VJ_CHECK(dg::config_from_env(fake_env).adaptive_coprune);
    knob = "VJ_DS41_DRIFTGUARD_BUDGET";
    for (const char* invalid : {"nan", "inf", "-0.1", "0.01garbage", ""}) {
        value = invalid;
        VJ_CHECK(dg::config_from_env(fake_env).budget_ppm == 50'000);
    }
    value = "0.2";
    VJ_CHECK(dg::config_from_env(fake_env).budget_ppm == 50'000);
    value = "0.0125\t";
    VJ_CHECK(dg::config_from_env(fake_env).budget_ppm == 12'500);
    value = "0";
    VJ_CHECK(dg::config_from_env(fake_env).budget_ppm == 0);
}

void protected_vocab_and_transaction() {
    const std::string_view pieces[] = {"warm", " windy", "stormy", "clear", "{\"", " ]", "```", "x++)", "\\frac{",
                                       "=", "≤", "\n", "  indented", "\t", "12", "true", " null", "", "<tool_call>"};
    dg::ProtectedVocab mask;
    uint32_t decodes = 0;
    const auto red = [&](int32_t id) {
        return mask.contains(id, std::size(pieces), [&](int32_t i) { ++decodes; return pieces[i]; });
    };
    for (int32_t i = 0; i < int32_t(std::size(pieces)); ++i) VJ_CHECK(red(i) == (i >= 4));
    VJ_CHECK(red(-1) && red(200));
    VJ_CHECK(red(4) && !red(1) && decodes == std::size(pieces));

    dg::Config cfg;
    cfg.enabled = true;
    int32_t tok[] = {0, 1, 2, 3};
    VJ_CHECK(dg::can_prune(cfg, false, tok, 4, red));
    VJ_CHECK(!dg::can_prune(cfg, true, tok, 4, red));
    VJ_CHECK(!dg::can_prune(cfg, false, tok, 1, red));
    cfg.budget_ppm = 0;
    VJ_CHECK(!dg::can_prune(cfg, false, tok, 4, red));
    cfg.budget_ppm = dg::kDefaultBudget;

    dg::Ledger ledger;
    for (int j = 0; j < 20; ++j) ledger.anchor();
    int calls = 0;
    const auto probe = [&](uint32_t row, int32_t draft, dg::Probe* p) {
        VJ_CHECK(row == 0 && draft == 1);
        ++calls;
        *p = kGood;
        return true;
    };
    for (int32_t i = 4; i < int32_t(std::size(pieces)); ++i) {
        tok[0] = i;  // protected input/root: do not launch a pruned pass
        VJ_CHECK(!dg::can_prune(cfg, false, tok, 4, red));
        tok[0] = 0;
        int32_t preds[] = {i, 2, 3, 0};  // verifier side of a mismatch
        VJ_CHECK(!dg::commit_window(ledger, tok, preds, 4, red, probe));
        preds[0] = 0;
        tok[1] = i;  // draft side of a mismatch
        VJ_CHECK(!dg::can_prune(cfg, false, tok, 4, red));
        VJ_CHECK(!dg::commit_window(ledger, tok, preds, 4, red, probe));
        preds[0] = i;  // exact match on a protected ID is also replayed unpruned
        VJ_CHECK(!dg::commit_window(ledger, tok, preds, 4, red, probe));
        tok[1] = 1;
        preds[0] = 0;
        preds[3] = i;  // never publish a protected bonus from a pruned pass
        VJ_CHECK(!dg::commit_window(ledger, tok, preds, 4, red, probe));
    }
    VJ_CHECK(calls == 0 && ledger.can_relax() && ledger.deficit() == 0.0);
    const int32_t two_mismatches[] = {0, 0, 3, 0};
    VJ_CHECK(!dg::commit_window(ledger, tok, two_mismatches, 4, red, probe));
    VJ_CHECK(calls == 1 && ledger.can_relax() && ledger.deficit() == 0.0); // whole trial rolled back
    const int32_t one_mismatch[] = {0, 2, 3, 0};
    const auto unavailable = [](uint32_t, int32_t, dg::Probe*) { return false; };
    VJ_CHECK(!dg::commit_window(ledger, tok, one_mismatch, 4, red, unavailable));
    VJ_CHECK(dg::commit_window(ledger, tok, one_mismatch, 4, red, probe));
    VJ_CHECK(calls == 2 && !ledger.can_relax());
    VJ_CHECK(std::abs(ledger.deficit() - std::log(0.30 / 0.25) * std::pow(dg::Ledger::kGamma, 3)) < 1e-12);
    const int32_t matching[] = {1, 2, 3, 0};
    VJ_CHECK(dg::commit_window(ledger, tok, matching, 4, red, probe));
    VJ_CHECK(calls == 2);
}

void rate_and_gates() {
    for (uint32_t ppm : {50'000u, 37'000u, 10'000u, 0u}) {
        dg::Ledger ledger(ppm);
        uint64_t relaxed = 0, last = 0;
        for (uint64_t t = 1; t <= 10'000; ++t) {
            if (ledger.relax(kGood)) {
                ++relaxed;
                VJ_CHECK((t - last) * ppm > dg::kRateScale);  // max-rate stream and cross-window spacing
                last = t;
            } else {
                ledger.anchor();
            }
            VJ_CHECK(ppm ? relaxed * dg::kRateScale < t * ppm : relaxed == 0);
            VJ_CHECK(ledger.deficit() <= dg::Ledger::kMaxDeficit);
        }
        VJ_CHECK(ppm == 0 || relaxed == 10'000 / (dg::kRateScale / ppm + 1u));
    }
    dg::Ledger ledger;
    for (int i = 0; i < 19; ++i) ledger.anchor();
    VJ_CHECK(!ledger.relax(kGood));  // 1/20 is exactly 5%, not strictly under
    ledger.anchor();
    VJ_CHECK(ledger.can_relax());
    for (const auto& bad : {dg::Probe{0.4, 0.5, 2}, dg::Probe{0.25, 0.3, 5}, dg::Probe{0.25, 0.3, 1},
                           dg::Probe{0.009, 0.012, 2}, dg::Probe{0.13, 0.30, 2}, dg::Probe{0.15, 0.3, 2},
                           dg::Probe{std::numeric_limits<double>::quiet_NaN(), 0.30, 2}})
        VJ_CHECK(!ledger.relax(bad));
    VJ_CHECK(ledger.can_relax() && ledger.deficit() == 0.0);
    VJ_CHECK(ledger.relax({0.18, 0.30, 2}));
    VJ_CHECK(!ledger.relax(kGood));
    for (int i = 0; i < 20; ++i) ledger.anchor();
    VJ_CHECK(ledger.can_relax() && !ledger.relax({0.18, 0.30, 2})); // accumulated deficit, not rate
    VJ_CHECK(ledger.relax(kGood));
}

void probe_reduction() {
    VJ_CHECK(dg::probe_rank_count(3, false) == 0);
    VJ_CHECK(dg::probe_rank_count(3, true) == 3);
    VJ_CHECK(dg::probe_rank_count(1, false) == 1);
    VJ_CHECK(dg::probe_rank_count(0, true) == 0);
    // CPU oracle: two shards covering logits [3, 2, 2, -1]. Draft id 2 ties with
    // id 1 and loses that tie. A corrupted winner/invalid row must not relax.
    dg::ProbeReduction r;
    r.add({1.0f + std::exp(-1.0f), 2, 1, 0});
    r.add({std::exp(-1.0f) + std::exp(-4.0f), 0, 0, 0});
    dg::Probe p{};
    VJ_CHECK(r.finish(2.0f, 3.0f, &p));
    const double z = std::exp(3.0) + 2 * std::exp(2.0) + std::exp(-1.0);
    VJ_CHECK(p.rank == 3 && std::abs(p.p_y - std::exp(3.0) / z) < 1e-7 &&
             std::abs(p.p_d - std::exp(2.0) / z) < 1e-7);
    VJ_CHECK(!r.finish(4.0f, 3.0f, &p));
    r.add({1.0f, 0, 1, 0});
    VJ_CHECK(!r.finish(2.0f, 3.0f, &p));
    dg::ProbeReduction invalid;
    invalid.add({1.0f, 1, 1, 1});
    VJ_CHECK(!invalid.finish(2.0f, 3.0f, &p));
}

void coprune_integration() {
    constexpr uint32_t E = 384, K = 6, L = 40;
    static_assert(vjverify::verify_gu_lds_bytes(4) + vjverify::verify_coprune_lds_bytes(4) <= 12288);
    static_assert(vjverify::verify_down_total_lds_bytes(4) + vjverify::verify_coprune_lds_bytes(4) <= 12288);
    static_assert(vjverify::verify_gu_lds_bytes(6) + vjverify::verify_coprune_lds_bytes(6) < 16128);
    static_assert(vjverify::verify_down_total_lds_bytes(6) + vjverify::verify_coprune_lds_bytes(6) < 16128);
    for (uint32_t M : {4u, 6u}) {
        std::vector<int32_t> ids(M * K);
        std::vector<float> weights(M * K);
        for (uint32_t t = 0; t < M; ++t) for (uint32_t j = 0; j < K; ++j) {
            ids[t * K + j] = j < 2 ? j : 2 + t * K + j;
            weights[t * K + j] = (6 - j) * 0.03125f;
        }
        vjcoprune::Config cp;
        vjcoprune::HostOutput out;
        for (const char* off : {static_cast<const char*>(nullptr), "0"}) {
            knob = "VJ_DS41_VERIFY_COPRUNE";
            value = off;
            cp = vjcoprune::config_from_env(fake_env);
            VJ_CHECK(!cp.enabled && !dg::routing(cp, false, M, 20, L, E, K).flags);
            VJ_CHECK(!dg::routing(cp, true, M, 20, L, E, K).flags);
            VJ_CHECK(vjcoprune::select_host(ids.data(), weights.data(), E, K, M, cp, out));
            VJ_CHECK(!std::memcmp(weights.data(), out.w_hat.data(), weights.size() * sizeof(float)));
            for (const auto admitted : out.admitted) VJ_CHECK(admitted);
        }
        knob = "VJ_DS41_VERIFY_COPRUNE";
        value = "1";
        cp = vjcoprune::config_from_env(fake_env);
        cp.max_unique = 8;
        VJ_CHECK(dg::routing(cp, false, M, 20, L, E, K).cap == 8);  // Phase 1 is unchanged
        VJ_CHECK(!dg::routing(cp, true, 1, 20, L, E, K).flags);
        for (int layer : {-1, 0, 39, 40}) VJ_CHECK(!dg::routing(cp, true, M, layer, L, E, K).flags);
        const auto middle = dg::routing(cp, true, M, 20, L, E, K);
        const auto flank = dg::routing(cp, true, M, 35, L, E, K);
        VJ_CHECK(middle.flags && middle.cap == (M == 4 ? 8u : 9u));
        VJ_CHECK(flank.flags && flank.cap == middle.cap + 1);
        cp.max_unique = flank.cap;
        VJ_CHECK(vjcoprune::select_host(ids.data(), weights.data(), E, K, M, cp, out));
        VJ_CHECK(out.stats.unique_after == flank.cap && out.stats.dropped_pairs > 0);
        for (uint32_t t = 0; t < M; ++t) {
            VJ_CHECK(out.admitted[t * K] && out.admitted[t * K + 1]);
            float w = 0.0f;
            for (uint32_t j = 0; j < K; ++j) w += out.w_hat[t * K + j];
            VJ_CHECK(std::abs(w - 21.0f / 32.0f) < 1e-5f);
        }
        cp.max_unique = 0;  // derive a base cap from non-DS41 metadata too
        VJ_CHECK(dg::routing(cp, true, M, 20, L, 512, 16).cap == (M == 4 ? 18u : 19u));
    }
}
}  // namespace

int main() {
    defaults_and_env();
    protected_vocab_and_transaction();
    rate_and_gates();
    probe_reduction();
    coprune_integration();
    return 0;
}
