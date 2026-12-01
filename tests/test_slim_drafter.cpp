// SPDX-License-Identifier: AGPL-3.0-only
// VJ-303 C303-2/C303-5: the SlimSpec drafter driven through the engine's real speculation
// seam (`sched::Drafter` in core/request_scheduler.hpp) with a deterministic CPU target.
//   * the token stream is IDENTICAL with the drafter on and off, in every loop policy and
//     with the opt-in AcceptMoE budget, because the target verifies every draft;
//   * a hand-set copy head (no training run) yields accepted drafts > 0 on a cyclical
//     target, so the IR graph really is being used, not bypassed;
//   * a flat head drafts nothing (the p_min confidence gate), and the reply is unchanged;
//   * `--spec slimspec` resolves its head file with flag > env > file precedence and stays
//     off when nothing resolves.
#include "core/evict_controller.hpp"
#include "core/request_scheduler.hpp"
#include "core/slim_drafter.hpp"
#include "core/slim_spec_config.hpp"
#include "tests/slim_head_fixture.hpp"
#include "tests/test_common.hpp"

#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::sched;
using namespace vegajet::draft;

namespace {

// The same 8-cycle target the fixture head was built for: next(prev) = 1 + prev % 8.
struct Target final : BatchEngine {
    static int32_t next(int32_t prev) { return static_cast<int32_t>(1 + (static_cast<uint32_t>(prev) % 8u)); }
    std::vector<StepOutput> step(const StepPlan& plan) override {
        std::vector<StepOutput> out;
        for (const auto& w : plan.items) {
            if (!w.sample || w.tokens.empty()) continue;
            StepOutput o;
            o.req = w.req;
            const size_t base = w.tokens.size() - 1 - w.n_draft;
            int32_t prev = w.tokens[base];
            for (size_t i = 0;; ++i) { // accept matching drafts left to right, then the bonus token
                const int32_t t = next(prev);
                o.tokens.push_back(t);
                if (i >= w.n_draft || w.tokens[base + 1 + i] != t) break;
                prev = t;
            }
            out.push_back(std::move(o));
        }
        return out;
    }
};

// The hidden state the frozen engine's draft hook will hand over: row p is the one-hot of
// the token preceding position p (ctx.back(), or the in-cycle draft tail after a pass).
std::vector<float> cycle_hidden(uint64_t, const std::vector<int32_t>& ctx, const std::vector<int32_t>& draft,
                                uint32_t rows) {
    return vj303::cycle_hidden(ctx, draft, rows);
}

std::unique_ptr<SlimDrafter> make_drafter(const Sidecar& head, HeadMode mode,
                                          const acceptmoe::DraftBudgetCfg& moe = {}) {
    SlimDraftConfig cfg;
    cfg.head = SlimHead(head);
    cfg.hidden = cycle_hidden;
    cfg.mode = mode;
    cfg.moe = moe;
    return std::make_unique<SlimDrafter>(cfg);
}

struct Driver {
    Target& target;
    SlimDrafter* drafter;
    std::unique_ptr<evict::EvictController> ctl;
    std::unique_ptr<RequestScheduler> sched;

    Driver(Target& t, SlimDrafter* d, uint32_t slots) : target(t), drafter(d) {
        SchedulerConfig cfg;
        cfg.max_slots = slots;
        cfg.step_token_budget = 256;
        cfg.speculative = d != nullptr;
        if (d) ctl = std::make_unique<evict::EvictController>(evict::ControllerConfig{}, evict::CostModel{});
        sched = std::make_unique<RequestScheduler>(cfg, ctl.get());
    }

    std::map<uint64_t, std::vector<int32_t>> generate(const std::vector<std::vector<int32_t>>& prompts,
                                                      uint32_t max_tokens) {
        std::map<uint64_t, std::vector<int32_t>> out;
        std::map<uint64_t, bool> done;
        std::vector<uint64_t> ids;
        for (const auto& p : prompts) {
            const uint64_t id = sched->submit(p, max_tokens, -1);
            ids.push_back(id);
            out[id];
            done[id] = false;
        }
        Drafter cb;
        if (drafter)
            cb = [this](uint64_t req, const std::vector<int32_t>& ctx, uint32_t k) {
                return drafter->propose(req, ctx, k);
            };
        auto apply = [&](const std::vector<Delivery>& dv) {
            for (const auto& x : dv) {
                if (!out.count(x.req)) continue;
                out[x.req].insert(out[x.req].end(), x.tokens.begin(), x.tokens.end());
                if (x.end != EndReason::None) done[x.req] = true;
            }
        };
        bool all_done = false;
        for (int guard = 0; guard < 100000 && !all_done; ++guard) {
            std::vector<Delivery> dv;
            const StepPlan plan = sched->schedule(cb, dv);
            apply(dv);
            if (!plan.items.empty()) {
                std::vector<Delivery> dv2;
                sched->commit(plan, target.step(plan), dv2);
                apply(dv2);
            }
            all_done = true;
            for (uint64_t id : ids)
                all_done = all_done && done[id];
        }
        VJ_CHECK(all_done);
        if (drafter)
            for (uint64_t id : ids)
                drafter->finish(id); // ServeLoop's request_finished hook
        return out;
    }
};

std::vector<int32_t> cycle_prompt(size_t n, int32_t start = 1) {
    std::vector<int32_t> p;
    int32_t t = start;
    for (size_t i = 0; i < n; ++i) {
        p.push_back(t);
        t = Target::next(t);
    }
    return p;
}

constexpr uint32_t kMaxTokens = 48;

void test_lossless_every_mode() {
    Target target;
    const std::vector<std::vector<int32_t>> prompts = {
        cycle_prompt(5), cycle_prompt(17, 3), cycle_prompt(9, 8), {4, 2, 7}};
    Driver plain(target, nullptr, 1);
    const auto want = plain.generate(prompts, kMaxTokens);

    for (HeadMode mode : {HeadMode::kSlim, HeadMode::kSlimDspark, HeadMode::kSlimDloop}) {
        SlimDrafter d(*make_drafter(vj303::copy_head(), mode));
        Driver spec(target, &d, 1);
        const auto got = spec.generate(prompts, kMaxTokens);
        VJ_CHECK(got.size() == want.size());
        for (const auto& kv : want) {
            VJ_CHECK(got.at(kv.first) == kv.second);
            VJ_CHECK(kv.second.size() == kMaxTokens);
        }
        const SchedulerStats st = spec.sched->stats();
        VJ_CHECK(st.drafts_proposed > 0);
        VJ_CHECK(st.drafts_accepted > 0);
        VJ_CHECK(st.drafts_accepted <= st.drafts_proposed);
        VJ_CHECK(d.stats().drafted > 0 && d.stats().passes > 0);
        VJ_CHECK(d.stats().acceptance > 0.5);
        VJ_CHECK(d.stats().mean_confidence > 0.5);
        std::printf("  %-12s tokens identical on %zu prompts; proposed=%llu accepted=%llu acceptance=%.2f\n",
                    head_mode_name(mode), prompts.size(), static_cast<unsigned long long>(st.drafts_proposed),
                    static_cast<unsigned long long>(st.drafts_accepted), d.stats().acceptance);
    }
}

void test_moe_budget_is_lossless() {
    Target target;
    const std::vector<std::vector<int32_t>> prompts = {cycle_prompt(6), cycle_prompt(11, 5)};
    Driver plain(target, nullptr, 1);
    const auto want = plain.generate(prompts, kMaxTokens);

    acceptmoe::DraftBudgetCfg moe;
    moe.mode = acceptmoe::DraftMode::kBudget;
    moe.commitment = 1.0f;
    moe.top_k = 8;
    VJ_CHECK(moe.enabled());
    VJ_CHECK(acceptmoe::lossy_banner(moe.mode) != nullptr);
    SlimDrafter d(*make_drafter(vj303::copy_head(), HeadMode::kSlim, moe));
    Driver spec(target, &d, 1);
    const auto got = spec.generate(prompts, kMaxTokens);
    for (const auto& kv : want)
        VJ_CHECK(got.at(kv.first) == kv.second);
    // The drafts are greedy either way, and the budget only picks how many experts a draft row may use.
    VJ_CHECK(d.stats().drafted > 0);
    VJ_CHECK(d.stats().mean_expert_budget > 0.0);
    VJ_CHECK(d.stats().mean_expert_budget <= static_cast<double>(moe.top_k));
    VJ_CHECK(spec.sched->stats().drafts_accepted > 0);
    std::printf("  acceptmoe: [lossy] budget mode, mean %.2f of %u experts/row -> tokens identical\n",
                d.stats().mean_expert_budget, moe.top_k);
}

void test_flat_head_drafts_nothing() {
    Target target;
    const std::vector<std::vector<int32_t>> prompts = {cycle_prompt(7)};
    Driver plain(target, nullptr, 1);
    const auto want = plain.generate(prompts, kMaxTokens);

    acceptmoe::DraftBudgetCfg off;
    SlimDrafter d(*make_drafter(vj303::flat_head(), HeadMode::kSlim, off));
    Driver spec(target, &d, 1);
    const auto got = spec.generate(prompts, kMaxTokens);
    for (const auto& kv : want)
        VJ_CHECK(got.at(kv.first) == kv.second);
    VJ_CHECK(spec.sched->stats().drafts_proposed == 0); // every row fell below p_min
    VJ_CHECK(d.stats().truncations > 0);
    std::printf("  flat head:  p_min gate keeps 0 drafts, tokens identical\n");
}

void test_two_requests_share_the_drafter() {
    Target target;
    const std::vector<std::vector<int32_t>> prompts = {cycle_prompt(4), cycle_prompt(13, 6)};
    Driver plain(target, nullptr, 2);
    const auto want = plain.generate(prompts, kMaxTokens);

    SlimDrafter d(*make_drafter(vj303::copy_head(), HeadMode::kSlimDspark));
    Driver spec(target, &d, 2);
    const auto got = spec.generate(prompts, kMaxTokens);
    VJ_CHECK(got.size() == 2);
    for (const auto& kv : want)
        VJ_CHECK(got.at(kv.first) == kv.second);
    VJ_CHECK(spec.sched->stats().drafts_accepted > 0);
    VJ_CHECK(spec.sched->check_invariants());
    std::printf("  2 requests: interleaved drafts, per-request acceptance tracked, tokens identical\n");
}

void test_config_precedence() {
    SlimSpecLayers layers;
    SlimSpecConfig cfg;
    std::string err;

    // Nothing anywhere: off, and selecting slimspec without a head is an error, not a guess.
    VJ_CHECK(!resolve_slim_spec(layers, cfg, &err));
    VJ_CHECK(err.find("--spec-slimspec") != std::string::npos);
    VJ_CHECK(!cfg.enabled);

    layers.file.weights = "file.vjslimh";
    layers.file.mode = "slim_dloop";
    VJ_CHECK(resolve_slim_spec(layers, cfg, &err));
    VJ_CHECK(cfg.enabled && cfg.weights == "file.vjslimh");
    VJ_CHECK(cfg.mode == HeadMode::kSlimDloop);
    VJ_CHECK(cfg.weights_source == SlimSpecSource::kFile && cfg.mode_source == SlimSpecSource::kFile);

    layers.env.weights = "env.vjslimh";
    VJ_CHECK(resolve_slim_spec(layers, cfg, &err));
    VJ_CHECK(cfg.weights == "env.vjslimh" && cfg.weights_source == SlimSpecSource::kEnv);
    VJ_CHECK(cfg.mode == HeadMode::kSlimDloop && cfg.mode_source == SlimSpecSource::kFile); // per field

    layers.flag.weights = "flag.vjslimh";
    layers.flag.mode = "slim_dspark";
    VJ_CHECK(resolve_slim_spec(layers, cfg, &err));
    VJ_CHECK(cfg.weights == "flag.vjslimh" && cfg.weights_source == SlimSpecSource::kFlag);
    VJ_CHECK(cfg.mode == HeadMode::kSlimDspark && cfg.mode_source == SlimSpecSource::kFlag);

    // An unknown mode is rejected at the layer that carries it.
    layers.flag.mode = "slim_fast";
    VJ_CHECK(!resolve_slim_spec(layers, cfg, &err));
    VJ_CHECK(err.find("slim_dspark") != std::string::npos);
    std::printf("  precedence: flag > env > file per field, unknown mode and missing head rejected\n");
}

} // namespace

int main() {
    std::printf("test_slim_drafter: SlimSpec on the sched::Drafter seam (VJ-303 C303-2/C303-5)\n");
    test_lossless_every_mode();
    test_moe_budget_is_lossless();
    test_flat_head_drafts_nothing();
    test_two_requests_share_the_drafter();
    test_config_precedence();
    std::printf("[PASS] test_slim_drafter\n");
    return 0;
}
