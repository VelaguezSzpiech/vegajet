// SPDX-License-Identifier: AGPL-3.0-only
// VJ-302 C302-4/C302-5 CPU wiring tests (no GPU):
//   * the suffix adapter installed on the serving engine's real drafter seam (`sched::Drafter`) produces the
//     IDENTICAL token stream with speculation on and off, on repetitive and on random text;
//   * a repetitive prompt yields accepted drafts (> 0), a random prompt does not;
//   * the governor gates speculation off on random text (auto mode) while it stays on for repetitive text;
//   * the shared cross-request tree serves drafts for a request whose own tree has no match;
//   * `--spec` / `VJ_SPEC` / file precedence and value validation go through core/config.
#include "core/config.hpp"
#include "core/evict_controller.hpp"
#include "core/request_scheduler.hpp"
#include "core/spec_suffix_wire.hpp"
#include "core/vj_error.hpp"
#include "tests/test_common.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::sched;

namespace {

enum class TargetKind { kCycle, kHash, kMarkov };

uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}

// Deterministic targets. kCycle and kMarkov depend only on the previous token, so a suffix tree recovers the
// continuation exactly. kHash depends on the position too, so historical continuations do not predict it.
struct Target final : BatchEngine {
    TargetKind kind = TargetKind::kCycle;
    int32_t next(int32_t prev, uint32_t p) const {
        switch (kind) {
            case TargetKind::kCycle: return static_cast<int32_t>(1 + (static_cast<uint32_t>(prev) % 8u));
            case TargetKind::kMarkov: return static_cast<int32_t>(1 + ((static_cast<uint32_t>(prev) * 5u + 3u) % 8u));
            case TargetKind::kHash:
                return static_cast<int32_t>(20 + mix(static_cast<uint32_t>(prev) * 1000003u + p) % 40u);
        }
        return 0;
    }
    std::vector<StepOutput> step(const StepPlan& plan) override {
        std::vector<StepOutput> out;
        for (const auto& w : plan.items) {
            if (!w.sample || w.tokens.empty()) continue;
            StepOutput o;
            o.req = w.req;
            const size_t base = w.tokens.size() - 1 - w.n_draft;
            int32_t prev = w.tokens[base];
            uint32_t p = w.pos0 + static_cast<uint32_t>(base) + 1;
            for (size_t i = 0;; ++i, ++p) {  // accept matching drafts left to right, then the bonus token
                const int32_t t = next(prev, p);
                o.tokens.push_back(t);
                if (i >= w.n_draft || w.tokens[base + 1 + i] != t) break;
                prev = t;
            }
            out.push_back(std::move(o));
        }
        return out;
    }
};

struct Driver {
    Target& target;
    spec::SuffixSpecDrafter* drafter;
    std::unique_ptr<evict::EvictController> ctl;
    std::unique_ptr<RequestScheduler> sched;
    SchedulerStats last;

    Driver(Target& t, spec::SuffixSpecDrafter* d, uint32_t slots) : target(t), drafter(d) {
        SchedulerConfig cfg;
        cfg.max_slots = slots;
        cfg.step_token_budget = 256;
        cfg.speculative = d != nullptr;
        if (d) ctl = std::make_unique<evict::EvictController>(evict::ControllerConfig{}, evict::CostModel{});
        sched = std::make_unique<RequestScheduler>(cfg, ctl.get());
    }

    std::vector<int32_t> generate(const std::vector<int32_t>& prompt, uint32_t max_tokens) {
        const uint64_t id = sched->submit(prompt, max_tokens, -1);
        Drafter cb;
        if (drafter) cb = [this](uint64_t req, const std::vector<int32_t>& ctx, uint32_t k) {
            return drafter->propose(req, ctx, k);
        };
        std::vector<int32_t> out;
        bool done = false;
        auto apply = [&](const std::vector<Delivery>& dv) {
            for (const auto& x : dv) {
                if (x.req != id) continue;
                out.insert(out.end(), x.tokens.begin(), x.tokens.end());
                if (x.end != EndReason::None) done = true;
            }
        };
        for (int guard = 0; guard < 100000 && !done; ++guard) {
            std::vector<Delivery> dv;
            const StepPlan plan = sched->schedule(cb, dv);
            apply(dv);
            if (done) break;
            if (plan.items.empty()) continue;
            std::vector<StepOutput> res = target.step(plan);
            std::vector<Delivery> dv2;
            sched->commit(plan, res, dv2);
            apply(dv2);
        }
        VJ_CHECK(done);  // every test prompt finishes well inside max_tokens
        if (drafter) drafter->finish(id);  // what ServeLoop's request_finished hook calls
        last = sched->stats();
        return out;
    }
};

std::vector<int32_t> make_prompt(int32_t base, size_t n) {
    std::vector<int32_t> p;
    for (size_t i = 0; i < n; ++i) p.push_back(static_cast<int32_t>(base + static_cast<int32_t>(i % 8)));
    return p;
}

std::vector<int32_t> make_random_prompt(size_t n, uint32_t seed) {
    std::vector<int32_t> p;
    uint64_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = mix(x + 0x9e3779b97f4a7c15ull + i);
        p.push_back(static_cast<int32_t>(20 + x % 40));
    }
    return p;
}

spec::SuffixSpecDrafter make_drafter(spec::SpecMode mode) {
    spec::SuffixWireConfig cfg;
    cfg.mode = mode;
    return spec::SuffixSpecDrafter(cfg);
}

// ---- losslessness ---------------------------------------------------------------------------------------

void test_lossless_repetitive() {
    Target t;
    t.kind = TargetKind::kCycle;
    const std::vector<int32_t> prompt = make_prompt(1, 40);
    const uint32_t n = 72;

    std::vector<int32_t> off;
    {
        Driver d(t, nullptr, 1);
        off = d.generate(prompt, n);
    }
    spec::SuffixSpecDrafter drafter = make_drafter(spec::SpecMode::kSuffix);
    std::vector<int32_t> on;
    {
        Driver d(t, &drafter, 1);
        on = d.generate(prompt, n);
    }
    const auto st = drafter.stats();
    VJ_CHECK(on == off);                 // speculation is lossless
    VJ_CHECK(on.size() == n);            // ran to max_tokens
    VJ_CHECK(st.drafted > 0);            // the tree proposed drafts
    VJ_CHECK(st.accepted > 0);           // and the target accepted some
    VJ_CHECK(st.acceptance > 0.5);       // repetitive text is highly predictable
    VJ_CHECK(st.requests_started == 1 && st.requests_finished == 1);
    std::printf("  repetitive: drafted=%llu accepted=%llu rate=%.2f\n",
                static_cast<unsigned long long>(st.drafted), static_cast<unsigned long long>(st.accepted),
                st.acceptance);
}

void test_lossless_random() {
    Target t;
    t.kind = TargetKind::kHash;
    const std::vector<int32_t> prompt = make_random_prompt(24, 7);
    const uint32_t n = 72;

    std::vector<int32_t> off;
    {
        Driver d(t, nullptr, 1);
        off = d.generate(prompt, n);
    }
    spec::SuffixSpecDrafter drafter = make_drafter(spec::SpecMode::kSuffix);
    std::vector<int32_t> on;
    {
        Driver d(t, &drafter, 1);
        on = d.generate(prompt, n);
    }
    VJ_CHECK(on == off);
    VJ_CHECK(on.size() == n);
    VJ_CHECK(drafter.stats().acceptance < 0.25);
    std::printf("  random:     drafted=%llu accepted=%llu rate=%.2f\n",
                static_cast<unsigned long long>(drafter.stats().drafted),
                static_cast<unsigned long long>(drafter.stats().accepted), drafter.stats().acceptance);
}

// ---- shared cross-request tree --------------------------------------------------------------------------

void test_global_pool_across_requests() {
    Target t;
    t.kind = TargetKind::kMarkov;
    spec::SuffixSpecDrafter drafter = make_drafter(spec::SpecMode::kSuffix);
    Driver d(t, &drafter, 1);

    std::vector<int32_t> a = d.generate(make_prompt(1, 8), 48);
    VJ_CHECK(a.size() == 48);
    // A one-token prompt has no continuation of its own in a fresh per-request tree; the shared tree still
    // remembers what followed that token in request A.
    const std::vector<int32_t> b_prompt{a.back()};
    std::vector<int32_t> b = d.generate(b_prompt, 24);

    Driver ref(t, nullptr, 1);
    const std::vector<int32_t> b_ref = ref.generate(b_prompt, 24);
    VJ_CHECK(b == b_ref);                       // still lossless with a global draft
    const auto st = drafter.stats();
    VJ_CHECK(st.global_proposals > 0);          // at least one draft came from the shared tree
    VJ_CHECK(st.global_tokens >= a.size());     // request A fed the shared tree
    VJ_CHECK(st.accepted > 0);
    std::printf("  global:     proposals=%llu from_global=%llu global_tokens=%llu\n",
                static_cast<unsigned long long>(st.proposals), static_cast<unsigned long long>(st.global_proposals),
                static_cast<unsigned long long>(st.global_tokens));
}

// ---- governor gating (explicit synthetic timings, so the cost gate is deterministic) ---------------------

// Models one verify pass: a plain decode costs 6 ms; each verified draft adds 0.5 ms.
double verify_ms_model(uint32_t proposed) { return 6.0 + 0.5 * static_cast<double>(proposed); }

std::vector<int32_t> simulate(spec::SuffixSpecDrafter& d, const Target& t, std::vector<int32_t> ctx, size_t steps) {
    uint32_t last = 0;
    for (size_t i = 0; i < steps; ++i) {
        std::vector<int32_t> draft = d.propose(1, ctx, 8, verify_ms_model(last), 0.05);
        int32_t prev = ctx.back();
        uint32_t p = static_cast<uint32_t>(ctx.size());
        std::vector<int32_t> seq;
        for (size_t j = 0; j < draft.size(); ++j) {
            prev = t.next(prev, p++);
            seq.push_back(prev);
        }
        uint32_t accepted = 0;
        while (accepted < draft.size() && draft[accepted] == seq[accepted]) ++accepted;
        if (seq.empty()) {
            const int32_t tn = t.next(ctx.back(), static_cast<uint32_t>(ctx.size()));
            ctx.push_back(tn);
        } else {
            for (size_t j = 0; j <= accepted && j < seq.size(); ++j) ctx.push_back(seq[j]);
            if (accepted == draft.size()) {  // all drafts accepted: append the bonus token
                const int32_t tn = t.next(ctx.back(), static_cast<uint32_t>(ctx.size()));
                ctx.push_back(tn);
            }
        }
        last = static_cast<uint32_t>(draft.size());
    }
    return ctx;
}

void test_governor_stays_on_repetitive() {
    Target t;
    t.kind = TargetKind::kCycle;
    spec::SuffixSpecDrafter d = make_drafter(spec::SpecMode::kAuto);
    simulate(d, t, make_prompt(1, 32), 80);
    const auto st = d.stats();
    VJ_CHECK(st.proposals > 60);        // speculative cycles dominate
    VJ_CHECK(st.governor_off_steps < 20);
    VJ_CHECK(st.governor_enabled);
    VJ_CHECK(st.acceptance > 0.5);
    std::printf("  governor repetitive: proposals=%llu off=%llu rate=%.2f eff=%.2f\n",
                static_cast<unsigned long long>(st.proposals), static_cast<unsigned long long>(st.governor_off_steps),
                st.acceptance, st.efficiency);
}

void test_governor_turns_off_random() {
    Target t;
    t.kind = TargetKind::kHash;
    spec::SuffixSpecDrafter d = make_drafter(spec::SpecMode::kAuto);
    simulate(d, t, make_random_prompt(24, 11), 80);
    const auto st = d.stats();
    VJ_CHECK(st.governor_off_steps > 50);  // the measured-cost gate turned speculation off
    VJ_CHECK(st.acceptance < 0.25);
    VJ_CHECK(st.proposals < 30);
    std::printf("  governor random:     proposals=%llu off=%llu rate=%.2f eff=%.2f\n",
                static_cast<unsigned long long>(st.proposals), static_cast<unsigned long long>(st.governor_off_steps),
                st.acceptance, st.efficiency);
}

// ---- configuration precedence ----------------------------------------------------------------------------

void test_config_precedence() {
    spec::SpecMode m = spec::SpecMode::kOff;
    VJ_CHECK(spec::parse_spec_mode("suffix", m) && m == spec::SpecMode::kSuffix);
    VJ_CHECK(spec::parse_spec_mode("auto", m) && m == spec::SpecMode::kAuto);
    VJ_CHECK(spec::parse_spec_mode("off", m) && m == spec::SpecMode::kOff);
    VJ_CHECK(!spec::parse_spec_mode("legacy", m));

    {  // default off
        std::vector<std::string> a;
        const Config c = load_config(a);
        VJ_CHECK(c.spec == "off");
    }
    {  // CLI
        std::vector<std::string> a = {"--spec", "suffix"};
        const Config c = load_config(a);
        VJ_CHECK(c.spec == "suffix");
    }
    {  // environment beats CLI
        ConfigEnv env = [](const char* k) -> const char* { return std::string(k) == "VJ_SPEC" ? "auto" : nullptr; };
        std::vector<std::string> a = {"--spec", "suffix"};
        const Config c = load_config(a, env);
        VJ_CHECK(c.spec == "auto");
    }
    {  // invalid value is a config error
        bool threw = false;
        try {
            std::vector<std::string> a = {"--spec", "bogus"};
            (void)load_config(a);
        } catch (const Error& e) {
            threw = e.code() == ErrorCode::Config;
        }
        VJ_CHECK(threw);
    }
    std::printf("  config: default off, CLI suffix, VJ_SPEC auto wins, invalid rejected\n");
}

}  // namespace

int main() {
    std::printf("test_spec_suffix_wire: CPU speculation seam (C302-4/C302-5)\n");
    test_lossless_repetitive();
    test_lossless_random();
    test_global_pool_across_requests();
    test_governor_stays_on_repetitive();
    test_governor_turns_off_random();
    test_config_precedence();
    std::printf("[PASS] test_spec_suffix_wire\n");
    return 0;
}
