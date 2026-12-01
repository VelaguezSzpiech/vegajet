// SPDX-License-Identifier: AGPL-3.0-only
// SlimSpec drafter on the serving engine's speculation seam (`sched::Drafter` in
// core/request_scheduler.hpp: `vector<int32_t>(req, ctx, k)` — up to k tokens
// continuing `ctx`, every one verified by the target).
//
//   hidden provider --(rows x d)--> SlimHead IR graph --logits--> confidence gate
//                    argmax per kept row --> draft tokens
//
// The hidden provider is the seam to the target: in production the frozen engine's
// draft hook hands over the last accepted hidden states; on the CPU tests it is a
// deterministic function of `ctx` and the in-cycle draft prefix (DSpark tail, D-Loop
// passes). Nothing here samples: drafts are greedy, and the target's verification is
// unchanged, so the emitted token stream is identical with the drafter on and off.
#pragma once

#include "core/acceptmoe_budget.hpp"
#include "core/draft_schedule.hpp"
#include "core/slim_head.hpp"

#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace vegajet::draft {

// Which loop policy the drafter runs. `slim` is one parallel pass (today's shape),
// `slim_dspark` adds the confidence-gated sequential tail, `slim_dloop` may repeat the
// pass when the cost model says it pays.
enum class HeadMode : uint8_t { kSlim = 0, kSlimDspark = 1, kSlimDloop = 2 };

const char* head_mode_name(HeadMode);
bool parse_head_mode(const char* text, HeadMode& out); // slim|slim_dspark|slim_dloop

// rows x head.spec().hidden floats; row p conditions on ctx followed by `draft`.
using HiddenFn = std::function<std::vector<float>(uint64_t req, const std::vector<int32_t>& ctx,
                                                  const std::vector<int32_t>& draft, uint32_t rows)>;

struct SlimDraftConfig {
    SlimHead head;
    HiddenFn hidden;
    HeadMode mode = HeadMode::kSlim;
    ScheduleCfg schedule{};          // DSpark/D-Loop knobs; defaults = one 8-row pass
    CycleCost cost{};                // only read by the D-Loop gain gate
    acceptmoe::DraftBudgetCfg moe{}; // default off
    uint32_t window = 32;            // verification cycles behind the acceptance rate
};

struct SlimDrafterStats {
    uint64_t cycles = 0;      // propose() calls that returned drafts
    uint64_t drafted = 0;     // tokens proposed
    uint64_t accepted = 0;    // tokens the target accepted (from the next ctx growth)
    uint64_t passes = 0;      // IR graph executions
    uint64_t truncations = 0; // confidence gates that cut a pass short
    double acceptance = 0;    // accepted / drafted
    double mean_confidence = 0;
    double mean_expert_budget = 0; // acceptmoe budget of the drafted rows (top_k when off)
};

class SlimDrafter {
  public:
    explicit SlimDrafter(SlimDraftConfig cfg);
    // Installs on ServeLoop: h.drafter = [d](req, ctx, k) { return d->propose(req, ctx, k); }
    std::vector<int32_t> propose(uint64_t req, const std::vector<int32_t>& ctx, uint32_t k);
    // What ServeLoop's request_finished hook calls.
    void finish(uint64_t req);

    const SlimDrafterStats& stats() const { return stats_; }
    Acceptance acceptance() const; // window the next plan_schedule() reads
    Schedule schedule() const;     // what plan_schedule() answers right now

  private:
    struct Req {
        std::vector<int32_t> seen;
        uint32_t proposed = 0;
        bool drafted_before = false;
    };
    void charge(Req& r, const std::vector<int32_t>& ctx);

    SlimDraftConfig cfg_;
    std::map<uint64_t, Req> reqs_;
    std::deque<std::pair<uint32_t, uint32_t>> win_; // (proposed, accepted) per cycle
    SlimDrafterStats stats_;
    double conf_sum_ = 0;
    uint64_t conf_rows_ = 0;
    double budget_sum_ = 0;
};

} // namespace vegajet::draft
