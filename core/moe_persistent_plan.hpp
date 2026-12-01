// SPDX-License-Identifier: AGPL-3.0-only
// VJ-305 MonoMoE: host-built weight-major (union) MoE schedule and its CPU reference executor.
//
// The measured baseline (docs/plan/TECH_PHASE_C.md §4.1) is token-major: every routed token re-streams the
// weights of each of its top-k experts, so a batch of M tokens streams M*k expert weight sets even when the
// routing trace covers far fewer distinct experts. A verification batch is routed-token sparse, so the
// weight-major schedule iterates the union of selected experts ONCE per batch and applies each expert to all
// tokens routed to it; each expert's weights are streamed once instead of once per routed token.
//
// Reduction order (this is the exactness contract):
//   * Each route is one independent expert FFN pass, with the same float order as ir/cpu.cpp's Linear /
//     ExpertLinear nodes: y[r] = sum over the input columns in ASCENDING order, float accumulator, no
//     contraction (this file is compiled with -ffp-contract=off).
//   * The output of a token is sum over its slots j = 0..k-1 of p[t][j] * partial[t][j], accumulated in
//     ASCENDING j (ir/cpu.cpp ExpertCombine). A weight-major schedule visits routes grouped by expert, so
//     the partials are buffered and combined in slot order by `combine` — that replays the token-major
//     addition chain exactly, hence bit-exact output. `combine_deviations` counts the tokens whose experts
//     are not ascending in slot order, i.e. the tokens where an expert-arrival accumulation would have a
//     different rounding; Combine::ExpertAscending models that alternative and is NOT bit-exact.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet {
namespace moe {

// Persistent-path cap: the contract in §4.2 refuses M > 16 and falls back to the per-op path.
constexpr uint32_t kMaxPersistentBatch = 16u;
// LDS the persistent kernel reserves for the double-buffered Gate+Up weight stage (2 x 16 KiB).
constexpr uint64_t kLdsWeightStageBytes = 2u * 16u * 1024u;
// VGPR estimate of the staging loop (24 addressing + 2 x 16 staged dwords + 16 arithmetic); the ELF audit
// of the real kernel is the authority, this only lets the planner reject a shape before a build.
constexpr uint32_t kPlanVregEstimate = 56u;

// Shape of one MoE layer plus the cost model inputs. `expert_bytes` is the bytes streamed for one expert's
// whole FFN (the quant format's Gate+Up+Down payload); `route_units` prices the per-token FFN work in the
// same units, so a load-balance decision can weigh a wide expert against a hot one.
struct LayerShape {
    uint32_t experts = 0;      // routed experts in the layer (256 on the reference model)
    uint32_t top_k = 0;        // routes per token (8)
    uint32_t dim = 0;          // residual width: Down rows, Gate/Up columns
    uint32_t hidden = 0;       // expert width: Gate/Up rows, Down columns
    uint64_t expert_bytes = 0; // bytes of one expert's Gate+Up+Down payload
    uint32_t workgroups = 0;   // persistent workgroups to spread the union over (60 CUs on MI50)
    uint64_t route_units = 0;  // extra cost units per routed token (0 = stream weights only)
};

// Hard limits the plan must fit. Defaults are the §4.2 contract (M <= 16, 64 KiB LDS, 64 VGPR).
struct PlanBudget {
    uint32_t max_batch = kMaxPersistentBatch;
    uint64_t lds_bytes = 64u * 1024u;
    uint32_t vregs = 64u;
};

// One selected expert and its slice of `order`. `first`/`count` index the grouped route list.
struct PlanExpert {
    uint32_t expert = 0;
    uint32_t first = 0;
    uint32_t count = 0;
    uint64_t cost = 0; // expert_bytes + count * route_units
};

// One persistent workgroup's contiguous expert slice (monotone weight addresses, so the stream stays
// sequential inside a group).
struct PlanGroup {
    uint32_t first = 0; // index into PersistentPlan::experts
    uint32_t count = 0;
    uint64_t cost = 0;
    uint64_t bytes = 0; // expert weight bytes streamed by this group
};

struct PlanCheck {
    bool ok = false;
    std::string why;
};

struct PersistentPlan {
    LayerShape shape;
    PlanBudget budget;
    uint32_t tokens = 0;
    uint32_t routes = 0;
    // route_expert[r] for r = token*top_k + slot (token-major echo of the router output).
    std::vector<uint32_t> route_expert;
    // Ascending union of the selected experts.
    std::vector<uint32_t> experts;
    // exp_first[i] .. exp_first[i + 1] is expert i's slice of `order`; size == experts.size() + 1.
    std::vector<uint32_t> exp_first;
    // Route ids grouped by expert (ascending expert, ascending route id inside an expert).
    std::vector<uint32_t> order;
    // Work list: <= workgroups contiguous slices covering `experts` in order.
    std::vector<PlanGroup> groups;
    // Route ids in combine order: token ascending, slot ascending (the bit-exact order).
    std::vector<uint32_t> combine;
    // Tokens whose experts are not ascending in slot order (expert-arrival combine would reorder them).
    uint32_t combine_deviations = 0;
    // Bytes streamed by the two schedules for this batch.
    uint64_t token_major_bytes = 0;  // routes * expert_bytes
    uint64_t weight_major_bytes = 0; // union * expert_bytes
    uint64_t max_group_cost = 0;
    uint64_t sum_group_cost = 0;
    uint64_t lds_bytes = 0; // route table + expert offsets + the double-buffered weight stage
    PlanCheck check;
};

// Builds the schedule. `top_ids` is the router output [tokens * top_k], token-major, low 8 bits used by the
// device path. On invalid input the returned plan is empty and `plan.check.why` says why.
PersistentPlan build_persistent_plan(const int32_t* top_ids, uint32_t tokens, const LayerShape& shape,
                                     const PlanBudget& budget);
// Structural + budget validation of a built plan (also re-run inside build).
PlanCheck validate_plan(const PersistentPlan& plan);
// max_group_cost / mean_group_cost; 0 when there is no work.
double plan_imbalance(const PersistentPlan& plan);
// Guaranteed ceiling: ceil(sum_group_cost / workgroups) + the largest single expert cost.
uint64_t plan_cost_bound(const PersistentPlan& plan);

// Dense fp32 expert FFN weights, ir/cpu.cpp ExpertLinear layout: gate/up [experts][hidden][dim],
// down [experts][dim][hidden].
struct FfnWeights {
    const float* gate = nullptr;
    const float* up = nullptr;
    const float* down = nullptr;
};

enum class Combine {
    SlotAscending,  // ir/cpu.cpp ExpertCombine order: bit-exact vs the token-major reference
    ExpertAscending // weight-major arrival order: same value up to fp32 rounding, NOT bit-exact
};

// CPU reference executor of the schedule: one expert FFN pass per expert over its token list, then the
// ordered combine into out[tokens][dim]. x is [tokens][dim], top_w is [tokens][top_k].
void execute_plan_ref(const PersistentPlan& plan, const float* x, const float* top_w, const FfnWeights& w, float* out);
// The token-major baseline: same math, slot-major visiting order, no schedule (ir/cpu.cpp semantics).
void execute_token_major_ref(uint32_t tokens, uint32_t top_k, uint32_t dim, uint32_t hidden, const float* x,
                             const int32_t* top_ids, const float* top_w, const FfnWeights& w, float* out);
// Final sum of the per-route partials ([routes][dim]) in the requested order.
void combine_routes(const PersistentPlan& plan, const float* partial, const float* top_w, Combine order, float* out);

} // namespace moe
} // namespace vegajet
