// SPDX-License-Identifier: AGPL-3.0-only
// VJ-305 MonoMoE: host-side weight-major (union) schedule and its CPU reference.
//
// The schedule is a counting sort of the routed tokens by expert, then a contiguous partition of the
// ascending expert union over the persistent workgroups. Reduction order is fixed by the header contract:
// each route is one expert FFN pass with ascending-column float accumulation, and the per-route outputs are
// combined in token-major, slot-ascending order (ir/cpu.cpp ExpertCombine), so the weight-major executor
// replays the token-major addition chain bit for bit. This file is compiled with -ffp-contract=off.
#include "core/moe_persistent_plan.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace vegajet {
namespace moe {
namespace {

constexpr uint32_t kExpertMask = 0xffu; // the device reads the low byte of the router table

// ir/cpu.cpp `silu`, verbatim: the reference executor must round like the token-major CPU path.
float silu(float x) {
    return x >= 0 ? x / (1 + std::exp(-x)) : x * std::exp(x) / (1 + std::exp(x));
}

// Ascending-column float dot: the same order as ir/cpu.cpp ExpertLinear (`sum += x[c] * w[c]`, c ascending).
float dot_ascending(const float* a, const float* b, uint32_t n) {
    float sum = 0.0f;
    for (uint32_t c = 0; c < n; ++c)
        sum += a[c] * b[c];
    return sum;
}

// One routed expert FFN pass: SwiGLU(silu(gate*x) * (up*x)) then Down. Weight rows are read in ascending
// order and each expert's matrices are addressed once per pass; in the persistent kernel the same pointers
// are streamed once and reused for every token of the expert.
void expert_ffn(const FfnWeights& w, const LayerShape& s, uint32_t e, const float* x, float* hidden, float* y) {
    const uint64_t gu_base = static_cast<uint64_t>(e) * s.hidden * s.dim;
    const uint64_t down_base = static_cast<uint64_t>(e) * s.dim * s.hidden;
    for (uint32_t r = 0; r < s.hidden; ++r) {
        const uint64_t off = gu_base + static_cast<uint64_t>(r) * s.dim;
        const float g = dot_ascending(w.gate + off, x, s.dim);
        const float u = dot_ascending(w.up + off, x, s.dim);
        hidden[r] = silu(g) * u;
    }
    for (uint32_t c = 0; c < s.dim; ++c) {
        y[c] = dot_ascending(hidden, w.down + down_base + static_cast<uint64_t>(c) * s.hidden, s.hidden);
    }
}

PersistentPlan failed_plan(const LayerShape& shape, const PlanBudget& budget, uint32_t tokens, std::string why) {
    PersistentPlan p;
    p.shape = shape;
    p.budget = budget;
    p.tokens = tokens;
    p.check = PlanCheck{false, std::move(why)};
    return p;
}

} // namespace

PersistentPlan build_persistent_plan(const int32_t* top_ids, uint32_t tokens, const LayerShape& shape,
                                     const PlanBudget& budget) {
    using std::to_string;
    if (top_ids == nullptr) return failed_plan(shape, budget, tokens, "null router ids");
    if (tokens == 0) return failed_plan(shape, budget, tokens, "empty batch");
    if (shape.experts == 0) return failed_plan(shape, budget, tokens, "layer has no routed experts");
    if (shape.top_k == 0) return failed_plan(shape, budget, tokens, "top_k is zero");
    if (shape.dim == 0 || shape.hidden == 0) return failed_plan(shape, budget, tokens, "expert FFN shape is empty");
    if (shape.workgroups == 0) return failed_plan(shape, budget, tokens, "no persistent workgroups");
    if (tokens > budget.max_batch)
        return failed_plan(shape, budget, tokens,
                           "batch of " + to_string(tokens) + " exceeds the persistent cap of " +
                               to_string(budget.max_batch));
    const uint64_t routes64 = static_cast<uint64_t>(tokens) * shape.top_k;
    if (routes64 > std::numeric_limits<uint32_t>::max())
        return failed_plan(shape, budget, tokens, "route count overflows");

    PersistentPlan p;
    p.shape = shape;
    p.budget = budget;
    p.tokens = tokens;
    p.routes = static_cast<uint32_t>(routes64);

    // Router output -> route table. The device path keeps the low byte of each id, so the host does too.
    p.route_expert.resize(p.routes);
    for (uint32_t r = 0; r < p.routes; ++r) {
        const int32_t raw = top_ids[r];
        if (raw < 0) return failed_plan(shape, budget, tokens, "negative route id");
        const uint32_t e = static_cast<uint32_t>(raw) & kExpertMask;
        if (e >= shape.experts)
            return failed_plan(shape, budget, tokens, "route id " + to_string(e) + " outside the layer's expert range");
        p.route_expert[r] = e;
    }

    // Counting sort by expert: stable in route id, so a token's slots stay in slot order inside its expert.
    std::vector<uint32_t> count(shape.experts, 0u);
    for (uint32_t e : p.route_expert)
        ++count[e];
    p.experts.reserve(p.routes);
    for (uint32_t e = 0; e < shape.experts; ++e)
        if (count[e] != 0u) p.experts.push_back(e);

    p.exp_first.assign(p.experts.size() + 1u, 0u);
    for (size_t i = 0; i < p.experts.size(); ++i)
        p.exp_first[i + 1u] = p.exp_first[i] + count[p.experts[i]];
    p.order.assign(p.routes, 0u);
    // `cursor` is indexed by expert id (not union index): each inserted route advances its expert's slot.
    std::vector<uint32_t> cursor(shape.experts, 0u);
    for (size_t i = 0; i < p.experts.size(); ++i)
        cursor[p.experts[i]] = p.exp_first[i];
    for (uint32_t r = 0; r < p.routes; ++r)
        p.order[cursor[p.route_expert[r]]++] = r;

    // Combine order: token ascending, slot ascending. `combine_deviations` counts the tokens whose slot
    // experts strictly descend, i.e. the tokens an expert-arrival accumulation would reorder.
    p.combine.resize(p.routes);
    for (uint32_t r = 0; r < p.routes; ++r)
        p.combine[r] = r;
    for (uint32_t t = 0; t < tokens; ++t)
        for (uint32_t j = 1; j < shape.top_k; ++j)
            if (p.route_expert[t * shape.top_k + j] < p.route_expert[t * shape.top_k + j - 1]) ++p.combine_deviations;

    // Cost per expert: weights streamed once plus the per-token work. route_units = 0 prices bytes only.
    std::vector<uint64_t> cost(p.experts.size(), 0u);
    std::vector<uint64_t> prefix(p.experts.size() + 1u, 0u);
    for (size_t i = 0; i < p.experts.size(); ++i) {
        const uint32_t n = p.exp_first[i + 1u] - p.exp_first[i];
        cost[i] = shape.expert_bytes + static_cast<uint64_t>(n) * shape.route_units;
        prefix[i + 1u] = prefix[i] + cost[i];
    }
    const uint64_t total_cost = prefix.back();

    // Contiguous partition of the ascending union, at most one group per workgroup. Boundaries sit on the
    // cumulative k*target thresholds, so every group is within target + one expert of the mean; that is the
    // plan_cost_bound() ceiling. Empty experts are never in the union, so no group is empty and weight
    // addresses stay monotone inside a group.
    const uint32_t groups_wanted = std::min<uint32_t>(shape.workgroups, static_cast<uint32_t>(p.experts.size()));
    uint32_t start = 0;
    for (uint32_t g = 0; g < groups_wanted; ++g) {
        uint32_t end = static_cast<uint32_t>(p.experts.size());
        if (g + 1u < groups_wanted) {
            const uint64_t target = (total_cost + shape.workgroups - 1u) / shape.workgroups;
            const uint64_t bound = target * (g + 1u);
            end = start;
            while (end < p.experts.size() && prefix[end] < bound)
                ++end;
            const uint32_t leave = groups_wanted - (g + 1u); // one expert per remaining group
            const uint32_t max_end = static_cast<uint32_t>(p.experts.size()) - leave;
            if (end > max_end) end = max_end;
            if (end <= start) end = start + 1u;
        }
        PlanGroup grp;
        grp.first = start;
        grp.count = end - start;
        for (uint32_t i = start; i < end; ++i) {
            grp.cost += cost[i];
            grp.bytes += shape.expert_bytes;
        }
        p.max_group_cost = std::max(p.max_group_cost, grp.cost);
        p.sum_group_cost += grp.cost;
        p.groups.push_back(grp);
        start = end;
    }

    p.token_major_bytes = static_cast<uint64_t>(p.routes) * shape.expert_bytes;
    p.weight_major_bytes = static_cast<uint64_t>(p.experts.size()) * shape.expert_bytes;
    // LDS: double-buffered Gate+Up stage, one dword per route (expert id + token slot), expert offsets.
    p.lds_bytes = kLdsWeightStageBytes + 4u * static_cast<uint64_t>(p.routes) +
                  4u * (static_cast<uint64_t>(p.experts.size()) + 1u);
    if (p.lds_bytes > budget.lds_bytes)
        return failed_plan(shape, budget, tokens,
                           "LDS budget exceeded: " + to_string(p.lds_bytes) + " > " + to_string(budget.lds_bytes));
    if (kPlanVregEstimate > budget.vregs)
        return failed_plan(shape, budget, tokens,
                           "VGPR budget exceeded: " + to_string(kPlanVregEstimate) + " > " + to_string(budget.vregs));

    p.check = validate_plan(p);
    return p;
}

PlanCheck validate_plan(const PersistentPlan& p) {
    using std::to_string;
    auto bad = [](std::string why) { return PlanCheck{false, std::move(why)}; };
    const LayerShape& s = p.shape;
    if (s.experts == 0) return bad("layer has no routed experts");
    if (s.top_k == 0) return bad("top_k is zero");
    if (s.dim == 0 || s.hidden == 0) return bad("expert FFN shape is empty");
    if (s.workgroups == 0) return bad("no persistent workgroups");
    if (p.tokens == 0) return bad("empty batch");
    if (p.tokens > p.budget.max_batch) return bad("batch exceeds the persistent cap");
    const uint64_t routes64 = static_cast<uint64_t>(p.tokens) * s.top_k;
    if (routes64 != p.routes) return bad("route count does not match tokens * top_k");
    if (p.route_expert.size() != p.routes) return bad("route table size");

    for (uint32_t e : p.route_expert)
        if (e >= s.experts) return bad("route expert outside the layer");
    if (p.experts.size() > s.experts) return bad("union larger than the expert count");
    for (size_t i = 0; i < p.experts.size(); ++i) {
        if (p.experts[i] >= s.experts) return bad("union expert outside the layer");
        if (i != 0 && p.experts[i] <= p.experts[i - 1]) return bad("union is not strictly ascending");
    }
    if (p.exp_first.size() != p.experts.size() + 1u) return bad("expert offset table size");
    if (p.exp_first.empty() || p.exp_first.front() != 0u || p.exp_first.back() != p.routes)
        return bad("expert offsets do not cover the routes");
    for (size_t i = 0; i < p.experts.size(); ++i)
        if (p.exp_first[i + 1u] < p.exp_first[i]) return bad("expert offsets not monotone");
    if (p.order.size() != p.routes) return bad("grouped route list size");

    std::vector<char> seen(p.routes, 0);
    for (size_t i = 0; i < p.experts.size(); ++i) {
        uint32_t prev = 0;
        for (uint32_t oi = p.exp_first[i]; oi < p.exp_first[i + 1u]; ++oi) {
            const uint32_t r = p.order[oi];
            if (r >= p.routes) return bad("grouped route id out of range");
            if (seen[r]) return bad("route appears twice in the grouped list");
            if (p.route_expert[r] != p.experts[i]) return bad("grouped route has the wrong expert");
            if (oi != p.exp_first[i] && r <= prev) return bad("routes inside an expert are not ascending");
            seen[r] = 1;
            prev = r;
        }
    }

    if (p.combine.size() != p.routes) return bad("combine list size");
    for (uint32_t r = 0; r < p.routes; ++r) {
        const uint32_t c = p.combine[r];
        if (c >= p.routes) return bad("combine route id out of range");
        if (r != 0 && c <= p.combine[r - 1]) return bad("combine order is not token-major slot-ascending");
    }
    uint32_t deviations = 0;
    for (uint32_t t = 0; t < p.tokens; ++t)
        for (uint32_t j = 1; j < s.top_k; ++j)
            if (p.route_expert[t * s.top_k + j] < p.route_expert[t * s.top_k + j - 1]) ++deviations;
    if (deviations != p.combine_deviations) return bad("combine deviation count");

    if (p.groups.empty()) return bad("no work list");
    if (p.groups.size() > s.workgroups) return bad("more groups than persistent workgroups");
    uint32_t next = 0;
    uint64_t sum = 0;
    uint64_t max = 0;
    for (const PlanGroup& g : p.groups) {
        if (g.count == 0u) return bad("empty work group");
        if (g.first != next) return bad("work list is not a contiguous partition");
        if (g.first + g.count > p.experts.size()) return bad("work group past the union");
        uint64_t want_cost = 0;
        for (uint32_t i = g.first; i < g.first + g.count; ++i) {
            const uint32_t n = p.exp_first[i + 1u] - p.exp_first[i];
            want_cost += s.expert_bytes + static_cast<uint64_t>(n) * s.route_units;
        }
        if (g.cost != want_cost) return bad("work group cost mismatch");
        if (g.bytes != static_cast<uint64_t>(g.count) * s.expert_bytes) return bad("work group byte mismatch");
        sum += g.cost;
        max = std::max(max, g.cost);
        next += g.count;
    }
    if (next != p.experts.size()) return bad("work list does not cover the union");
    if (sum != p.sum_group_cost) return bad("sum of group cost mismatch");
    if (max != p.max_group_cost) return bad("max group cost mismatch");

    if (p.token_major_bytes != static_cast<uint64_t>(p.routes) * s.expert_bytes)
        return bad("token-major byte count mismatch");
    if (p.weight_major_bytes != static_cast<uint64_t>(p.experts.size()) * s.expert_bytes)
        return bad("weight-major byte count mismatch");

    const uint64_t lds = kLdsWeightStageBytes + 4u * static_cast<uint64_t>(p.routes) +
                         4u * (static_cast<uint64_t>(p.experts.size()) + 1u);
    if (p.lds_bytes != lds) return bad("LDS accounting mismatch");
    if (lds > p.budget.lds_bytes) return bad("LDS budget exceeded: " + to_string(lds));
    if (kPlanVregEstimate > p.budget.vregs) return bad("VGPR budget exceeded");

    return PlanCheck{true, {}};
}

double plan_imbalance(const PersistentPlan& p) {
    if (p.groups.empty()) return 0.0;
    const double mean = static_cast<double>(p.sum_group_cost) / static_cast<double>(p.groups.size());
    if (mean <= 0.0) return 0.0;
    return static_cast<double>(p.max_group_cost) / mean;
}

uint64_t plan_cost_bound(const PersistentPlan& p) {
    if (p.experts.empty()) return 0u;
    uint64_t heaviest = 0;
    for (size_t i = 0; i < p.experts.size(); ++i) {
        const uint32_t n = p.exp_first[i + 1u] - p.exp_first[i];
        heaviest = std::max(heaviest, p.shape.expert_bytes + static_cast<uint64_t>(n) * p.shape.route_units);
    }
    const uint64_t w = std::max<uint32_t>(1u, p.shape.workgroups);
    return (p.sum_group_cost + w - 1u) / w + heaviest;
}

void combine_routes(const PersistentPlan& plan, const float* partial, const float* top_w, Combine order, float* out) {
    const LayerShape& s = plan.shape;
    std::fill(out, out + static_cast<size_t>(plan.tokens) * s.dim, 0.0f);
    auto add_route = [&](uint32_t r) {
        const float p = top_w[r];
        const float* src = partial + static_cast<size_t>(r) * s.dim;
        float* dst = out + static_cast<size_t>(r / s.top_k) * s.dim;
        for (uint32_t c = 0; c < s.dim; ++c)
            dst[c] += src[c] * p;
    };
    if (order == Combine::SlotAscending) {
        // Token-major, slot-ascending: replays ir/cpu.cpp ExpertCombine exactly.
        for (uint32_t r : plan.combine)
            add_route(r);
    } else {
        // Expert arrival order: the same summands added in weight-major visit order (not bit-exact).
        for (size_t i = 0; i < plan.experts.size(); ++i)
            for (uint32_t oi = plan.exp_first[i]; oi < plan.exp_first[i + 1u]; ++oi)
                add_route(plan.order[oi]);
    }
}

void execute_plan_ref(const PersistentPlan& plan, const float* x, const float* top_w, const FfnWeights& w, float* out) {
    const LayerShape& s = plan.shape;
    std::vector<float> partial(static_cast<size_t>(plan.routes) * s.dim);
    std::vector<float> hidden(s.hidden);
    for (size_t i = 0; i < plan.experts.size(); ++i) {
        const uint32_t e = plan.experts[i];
        for (uint32_t oi = plan.exp_first[i]; oi < plan.exp_first[i + 1u]; ++oi) {
            const uint32_t r = plan.order[oi];
            const uint32_t t = r / s.top_k;
            expert_ffn(w, s, e, x + static_cast<size_t>(t) * s.dim, hidden.data(),
                       partial.data() + static_cast<size_t>(r) * s.dim);
        }
    }
    combine_routes(plan, partial.data(), top_w, Combine::SlotAscending, out);
}

void execute_token_major_ref(uint32_t tokens, uint32_t top_k, uint32_t dim, uint32_t hidden, const float* x,
                             const int32_t* top_ids, const float* top_w, const FfnWeights& w, float* out) {
    LayerShape s;
    s.dim = dim;
    s.hidden = hidden;
    std::fill(out, out + static_cast<size_t>(tokens) * dim, 0.0f);
    std::vector<float> mid(hidden);
    std::vector<float> part(dim);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t j = 0; j < top_k; ++j) {
            const uint32_t r = t * top_k + j;
            const uint32_t e = static_cast<uint32_t>(top_ids[r]) & kExpertMask;
            expert_ffn(w, s, e, x + static_cast<size_t>(t) * dim, mid.data(), part.data());
            const float p = top_w[r];
            float* dst = out + static_cast<size_t>(t) * dim;
            for (uint32_t c = 0; c < dim; ++c)
                dst[c] += part[c] * p; // ir/cpu.cpp ExpertCombine
        }
    }
}

} // namespace moe
} // namespace vegajet
