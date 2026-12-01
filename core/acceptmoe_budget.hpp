// SPDX-License-Identifier: AGPL-3.0-only
// AcceptMoE opt-in for drafts: an accept-rate-aware expert budget.
//
// core/acceptmoe.hpp owns the routing policy the Ornith kernel applies (multiplier,
// plain_equivalent, cold). This header owns the draft-side decision: how many experts
// a *draft* row may touch, given the probability p that the row is ever verified and
// accepted. It is opt-in and lossy by construction:
//
//   * default `DraftMode::kOff` and `commitment == 0` both return the plain union
//     (`top_k`) and weight 1.0 for every expert, i.e. `acceptmoe::plain_equivalent`
//     routing, bit-identical to no AcceptMoE at all;
//   * `kBudget` / `kCommit` shrink the budget for positions with low reach probability
//     (`commitment` is the dial, `penalty` the floor weight), so a draft that is
//     normally discarded costs fewer experts. Fewer experts is a *different* expert set,
//     so any opt-in value is lossy and must print the `[lossy]` banner.
//
// The engine wiring (models/ornith/ornith_gpu.cpp) is the frozen oracle; this lane
// provides the pure policy, the value parsing and the banner so the flag can be
// documented and tested on the CPU.
#pragma once

#include "core/acceptmoe.hpp"

#include <cstdint>
#include <cstdlib>

namespace vegajet::acceptmoe {

enum class DraftMode : uint8_t { kOff = 0, kBudget = 1, kCommit = 2 };

inline const char* draft_mode_name(DraftMode m) {
    switch (m) {
    case DraftMode::kOff:
        return "off";
    case DraftMode::kBudget:
        return "budget";
    case DraftMode::kCommit:
        return "commit";
    }
    return "off";
}

// "off" | "budget" | "commit"; false leaves `out` untouched.
inline bool parse_draft_mode(const char* text, DraftMode& out) {
    if (!text) return false;
    if (std::strcmp(text, "off") == 0) {
        out = DraftMode::kOff;
        return true;
    }
    if (std::strcmp(text, "budget") == 0) {
        out = DraftMode::kBudget;
        return true;
    }
    if (std::strcmp(text, "commit") == 0) {
        out = DraftMode::kCommit;
        return true;
    }
    return false;
}

struct DraftBudgetCfg {
    DraftMode mode = DraftMode::kOff; // flag default off
    uint32_t top_k = 8;               // plain union size (the engine's top_k)
    uint32_t min_experts = 2;         // never shrink below this
    float commitment = 0.0f;          // 0 = plain-equivalent, 1 = full shrink with reach probability
    float penalty = 0.5f;             // expert weight at zero reach probability and commitment 1
    float cold_penalty = 1.0f;        // acceptmoe::cold multiplier, 1 = off
    uint32_t cold_window = 0;         // 0 = coldness disabled

    bool enabled() const { return mode != DraftMode::kOff && commitment > 0.0f; }
};

inline float clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

// Expert budget for one draft position whose reach probability is `p` (the head's
// per-position confidence, or the measured acceptance of that depth). Non-increasing
// in the deficit (1-p), never above `top_k`, never below `min_experts`.
inline uint32_t draft_expert_budget(float p, const DraftBudgetCfg& cfg) {
    if (!cfg.enabled()) return cfg.top_k;
    const float commitment = clamp01(cfg.commitment) * (1.0f - clamp01(p));
    const float w = multiplier(false, false, commitment, clamp01(cfg.penalty), 1.0f);
    const float scaled = static_cast<float>(cfg.top_k) * w;
    uint32_t budget = static_cast<uint32_t>(scaled + 0.5f);
    const uint32_t floor_k = cfg.min_experts < cfg.top_k ? cfg.min_experts : cfg.top_k;
    if (budget < floor_k) budget = floor_k;
    if (budget > cfg.top_k) budget = cfg.top_k;
    return budget;
}

// Same, with the kernel's coldness rule (a position that has not been reached for
// `cold_window` steps takes `cold_penalty`). `last == 0` means "never reached".
inline uint32_t draft_expert_budget(float p, uint32_t last, uint32_t tick, const DraftBudgetCfg& cfg) {
    if (!cfg.enabled()) return cfg.top_k;
    const bool is_cold = cold(last, tick, cfg.cold_window);
    const float commitment = clamp01(cfg.commitment) * (1.0f - clamp01(p));
    const float w = multiplier(false, is_cold, commitment, clamp01(cfg.penalty), clamp01(cfg.cold_penalty));
    const float scaled = static_cast<float>(cfg.top_k) * w;
    uint32_t budget = static_cast<uint32_t>(scaled + 0.5f);
    const uint32_t floor_k = cfg.min_experts < cfg.top_k ? cfg.min_experts : cfg.top_k;
    if (budget < floor_k) budget = floor_k;
    if (budget > cfg.top_k) budget = cfg.top_k;
    return budget;
}

// Expert weight a draft row applies inside its union: 1.0 for an in-union expert,
// the acceptmoe::multiplier preference otherwise. With commitment 0 every expert is
// 1.0, so the routing equals the plain dispatch.
inline float draft_weight(bool in_union, float p, const DraftBudgetCfg& cfg) {
    if (!cfg.enabled()) return 1.0f;
    return multiplier(in_union, false, clamp01(cfg.commitment) * (1.0f - clamp01(p)), clamp01(cfg.penalty), 1.0f);
}

// Text the CLI must print when an opt-in mode is selected; nullptr when off.
inline const char* lossy_banner(DraftMode m) {
    switch (m) {
    case DraftMode::kOff:
        return nullptr;
    case DraftMode::kBudget:
        return "[lossy] acceptmoe=budget: draft rows use an accept-rate-aware expert budget; "
               "expert sets differ from the plain dispatch";
    case DraftMode::kCommit:
        return "[lossy] acceptmoe=commit: draft rows route with a shrunk union preference; "
               "expert sets differ from the plain dispatch";
    }
    return nullptr;
}

} // namespace vegajet::acceptmoe
