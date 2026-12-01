// SPDX-License-Identifier: AGPL-3.0-only
// VJ-303 C303-4: the opt-in AcceptMoE draft budget.
//   * the default (`DraftMode::kOff`) and `commitment == 0` are exactly the plain union:
//     every draft row keeps `top_k` experts at weight 1.0, i.e. acceptmoe::plain_equivalent;
//   * `kBudget`/`kCommit` shrink the budget monotonically as the row's reach probability
//     falls, bounded by `min_experts` and `top_k`, so no value can widen the union;
//   * the kernel's coldness rule applies on top (a position not reached for `cold_window`
//     steps takes `cold_penalty`);
//   * every opt-in value carries the `[lossy]` banner, because a smaller expert set is a
//     different routing, not a cheaper encoding of the same one.
#include "core/acceptmoe_budget.hpp"
#include "tests/test_common.hpp"

#include <cstdio>
#include <cstring>
#include <string>

using namespace vegajet;
using namespace vegajet::acceptmoe;

namespace {

DraftBudgetCfg budget_cfg(DraftMode mode = DraftMode::kBudget, float commitment = 1.0f) {
    DraftBudgetCfg cfg;
    cfg.mode = mode;
    cfg.commitment = commitment;
    cfg.top_k = 8;
    cfg.min_experts = 2;
    cfg.penalty = 0.5f;
    return cfg;
}

void test_default_is_plain() {
    const DraftBudgetCfg off; // the flag default
    VJ_CHECK(off.mode == DraftMode::kOff);
    VJ_CHECK(!off.enabled());
    VJ_CHECK(draft_expert_budget(1.0f, off) == off.top_k);
    VJ_CHECK(draft_expert_budget(0.0f, off) == off.top_k);
    VJ_CHECK(draft_expert_budget(0.0f, 0u, 100u, off) == off.top_k);
    VJ_CHECK(draft_weight(true, 0.0f, off) == 1.0f);
    VJ_CHECK(draft_weight(false, 0.0f, off) == 1.0f);
    VJ_CHECK(lossy_banner(DraftMode::kOff) == nullptr);

    // commitment 0 with a mode selected is still the plain union (the dial at zero).
    DraftBudgetCfg dialed = budget_cfg(DraftMode::kCommit, 0.0f);
    VJ_CHECK(!dialed.enabled());
    for (float p : {0.0f, 0.25f, 0.5f, 1.0f}) {
        VJ_CHECK(draft_expert_budget(p, dialed) == dialed.top_k);
        VJ_CHECK(draft_weight(false, p, dialed) == 1.0f);
    }
    // The kernel-side definition of "same as plain" agrees with that.
    VJ_CHECK(plain_equivalent(1.0f, 1.0f, 0u));
    VJ_CHECK(!plain_equivalent(0.9f, 1.0f, 0u));
    std::printf("  default:   off and commitment 0 keep top_k=%u experts at weight 1.0\n", off.top_k);
}

void test_budget_shrinks_with_reach() {
    const DraftBudgetCfg cfg = budget_cfg();
    VJ_CHECK(cfg.enabled());
    VJ_CHECK(draft_expert_budget(1.0f, cfg) == 8);  // certain row: no shrink needed
    VJ_CHECK(draft_expert_budget(0.75f, cfg) == 7); // w = 1 - 0.25*0.5 = 0.875 -> 7
    VJ_CHECK(draft_expert_budget(0.5f, cfg) == 6);  // w = 0.75 -> 6
    VJ_CHECK(draft_expert_budget(0.0f, cfg) == 4);  // w = penalty = 0.5 -> 4

    uint32_t prev = 0;
    for (int i = 0; i <= 20; ++i) { // p rising: budget must not fall
        const uint32_t b = draft_expert_budget(static_cast<float>(i) / 20.f, cfg);
        VJ_CHECK(b >= prev);
        VJ_CHECK(b <= cfg.top_k && b >= cfg.min_experts);
        prev = b;
    }
    // penalty 1.0 disables the shrink even with commitment 1.
    DraftBudgetCfg no_penalty = budget_cfg();
    no_penalty.penalty = 1.0f;
    for (float p : {0.0f, 0.4f, 1.0f})
        VJ_CHECK(draft_expert_budget(p, no_penalty) == 8);
    // The floor wins over arithmetic, and min_experts above top_k clamps to top_k.
    DraftBudgetCfg floored = budget_cfg();
    floored.min_experts = 6;
    VJ_CHECK(draft_expert_budget(0.0f, floored) == 6);
    DraftBudgetCfg tiny = budget_cfg();
    tiny.top_k = 1;
    tiny.min_experts = 2;
    VJ_CHECK(draft_expert_budget(0.0f, tiny) == 1);
    std::printf("  budget:    p=1.0 -> 8, p=0.5 -> 6, p=0.0 -> 4 experts; monotone, floored, capped\n");
}

void test_commit_mode_weights() {
    const DraftBudgetCfg cfg = budget_cfg(DraftMode::kCommit);
    VJ_CHECK(draft_weight(true, 0.0f, cfg) == 1.0f);  // in-union experts keep weight 1
    VJ_CHECK(draft_weight(false, 1.0f, cfg) == 1.0f); // certain row: plain weight
    VJ_CHECK(draft_weight(false, 0.0f, cfg) == 0.5f); // never reached: the penalty floor
    const float mid = draft_weight(false, 0.5f, cfg);
    VJ_CHECK(mid > 0.5f && mid < 1.0f);
    std::printf("  commit:    out-of-union weight falls from 1.0 to penalty=0.5 with reach\n");
}

void test_cold_rule() {
    DraftBudgetCfg cfg = budget_cfg();
    cfg.cold_window = 4;
    cfg.cold_penalty = 0.5f;
    VJ_CHECK(draft_expert_budget(0.0f, 0u, 100u, cfg) == 2);  // never reached: cold
    VJ_CHECK(draft_expert_budget(0.0f, 99u, 100u, cfg) == 4); // reached last step: warm
    VJ_CHECK(draft_expert_budget(0.0f, 90u, 100u, cfg) == 2); // 10 > window 4: cold
    VJ_CHECK(draft_expert_budget(0.0f, 97u, 100u, cfg) == 4); // 3 <= window 4: warm
    VJ_CHECK(cold(0u, 5u, 4u));
    VJ_CHECK(!cold(5u, 5u, 0u)); // window 0 disables the rule
    std::printf("  cold:      window 4 + penalty 0.5 halves the budget of an unreached position\n");
}

void test_banner_and_parse() {
    VJ_CHECK(std::strncmp(lossy_banner(DraftMode::kBudget), "[lossy]", 7) == 0);
    VJ_CHECK(std::strncmp(lossy_banner(DraftMode::kCommit), "[lossy]", 7) == 0);
    DraftMode m = DraftMode::kCommit;
    VJ_CHECK(parse_draft_mode("off", m) && m == DraftMode::kOff);
    VJ_CHECK(parse_draft_mode("budget", m) && m == DraftMode::kBudget);
    VJ_CHECK(parse_draft_mode("commit", m) && m == DraftMode::kCommit);
    VJ_CHECK(!parse_draft_mode("lossy", m));
    VJ_CHECK(!parse_draft_mode(nullptr, m));
    VJ_CHECK(std::string(draft_mode_name(DraftMode::kBudget)) == "budget");
    std::printf("  banner:    every opt-in mode prints [lossy]; off|budget|commit parse strictly\n");
}

} // namespace

int main() {
    std::printf("test_acceptmoe_budget: opt-in AcceptMoE draft budget (VJ-303 C303-4)\n");
    test_default_is_plain();
    test_budget_shrinks_with_reach();
    test_commit_mode_weights();
    test_cold_rule();
    test_banner_and_parse();
    std::printf("[PASS] test_acceptmoe_budget\n");
    return 0;
}
