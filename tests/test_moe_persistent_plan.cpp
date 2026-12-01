// SPDX-License-Identifier: AGPL-3.0-only
// VJ-305 MonoMoE CPU part: the weight-major (union) schedule, its accounting, and the reference executor.
// The executor is checked against the token-major reference bit for bit (fixed combine order) and the
// expert-arrival alternative only within fp32 tolerance.
#include "core/moe_persistent_plan.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

using namespace vegajet::moe;

namespace {

LayerShape small_shape(uint32_t experts = 8, uint32_t top_k = 3, uint32_t workgroups = 3) {
    LayerShape s;
    s.experts = experts;
    s.top_k = top_k;
    s.dim = 4;
    s.hidden = 3;
    s.expert_bytes = 4096;
    s.workgroups = workgroups;
    s.route_units = 64;
    return s;
}

PlanBudget budget() {
    return PlanBudget{};
}

std::vector<int32_t> ids(std::initializer_list<int32_t> v) {
    return std::vector<int32_t>(v);
}

struct Rng {
    std::mt19937 g{20261201u};
    uint32_t below(uint32_t n) { return std::uniform_int_distribution<uint32_t>(0u, n - 1u)(g); }
    float unit() { return std::uniform_real_distribution<float>(-1.0f, 1.0f)(g); }
};

bool same_plan(const PersistentPlan& a, const PersistentPlan& b) {
    return a.tokens == b.tokens && a.routes == b.routes && a.route_expert == b.route_expert && a.experts == b.experts &&
           a.exp_first == b.exp_first && a.order == b.order && a.combine == b.combine &&
           a.combine_deviations == b.combine_deviations && a.token_major_bytes == b.token_major_bytes &&
           a.weight_major_bytes == b.weight_major_bytes && a.lds_bytes == b.lds_bytes &&
           a.max_group_cost == b.max_group_cost && a.sum_group_cost == b.sum_group_cost &&
           a.groups.size() == b.groups.size() && a.check.ok == b.check.ok;
}

void expect_rejected(const PersistentPlan& p) {
    VJ_CHECK(!p.check.ok);
    VJ_CHECK(!p.check.why.empty());
}

// Independent token-major FFN reference for the test (ir/cpu.cpp order: ascending column, float add).
float dot(const std::vector<float>& a, size_t ao, const std::vector<float>& b, size_t bo, uint32_t n) {
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i)
        sum += a[ao + i] * b[bo + i];
    return sum;
}

float silu(float x) {
    return x >= 0 ? x / (1 + std::exp(-x)) : x * std::exp(x) / (1 + std::exp(x));
}

void test_ffn(uint32_t e, uint32_t dim, uint32_t hidden, const std::vector<float>& x, size_t xo,
              const std::vector<float>& gate, const std::vector<float>& up, const std::vector<float>& down,
              std::vector<float>* out) {
    std::vector<float> mid(hidden);
    for (uint32_t r = 0; r < hidden; ++r) {
        const size_t row = (static_cast<size_t>(e) * hidden + r) * dim;
        mid[r] = silu(dot(gate, row, x, xo, dim)) * dot(up, row, x, xo, dim);
    }
    for (uint32_t c = 0; c < dim; ++c)
        (*out)[c] = dot(down, (static_cast<size_t>(e) * dim + c) * hidden, mid, 0, hidden);
}

} // namespace

int main() {
    // ---- counting sort by expert: stable in route id, ascending union, contiguous work list -------------
    {
        const std::vector<int32_t> t = ids({5, 1, 3, 1, 5, 7, 3, 3, 2, 7, 0, 1});
        const LayerShape s = small_shape();
        const PersistentPlan p = build_persistent_plan(t.data(), 4, s, budget());
        VJ_CHECK(p.check.ok);
        VJ_CHECK(p.routes == 12u);
        const std::vector<uint32_t> want_union = {0, 1, 2, 3, 5, 7};
        VJ_CHECK(p.experts == want_union);
        const size_t e1 = 1; // union index of expert 1
        VJ_CHECK(p.experts[e1] == 1u);
        const std::vector<uint32_t> want_e1 = {1, 3, 11}; // token-major route ids, ascending
        VJ_CHECK(std::vector<uint32_t>(p.order.begin() + p.exp_first[e1], p.order.begin() + p.exp_first[e1 + 1]) ==
                 want_e1);
        VJ_CHECK(p.exp_first.back() == p.routes);
        VJ_CHECK(p.combine.size() == p.routes);
        for (uint32_t r = 0; r < p.routes; ++r)
            VJ_CHECK(p.combine[r] == r);
        VJ_CHECK(p.groups.size() <= s.workgroups);
        VJ_CHECK(p.groups.front().first == 0u);
        VJ_CHECK(p.groups.back().first + p.groups.back().count == p.experts.size());
        VJ_CHECK(plan_imbalance(p) >= 1.0);
    }

    // ---- union accounting against a brute-force set on a long random trace, and rebuild determinism -----
    {
        Rng rng;
        const LayerShape s = small_shape(256, 8, 60);
        const uint32_t tokens = 16;
        std::vector<int32_t> t(tokens * s.top_k);
        for (auto& id : t)
            id = static_cast<int32_t>(rng.below(s.experts));
        const PersistentPlan p = build_persistent_plan(t.data(), tokens, s, budget());
        VJ_CHECK(p.check.ok);
        std::vector<uint32_t> brute;
        for (int32_t id : t)
            brute.push_back(static_cast<uint32_t>(id) & 0xffu);
        std::sort(brute.begin(), brute.end());
        brute.erase(std::unique(brute.begin(), brute.end()), brute.end());
        VJ_CHECK(p.experts == brute);
        VJ_CHECK(p.weight_major_bytes == brute.size() * s.expert_bytes);
        VJ_CHECK(p.token_major_bytes == p.routes * s.expert_bytes);
        VJ_CHECK(p.weight_major_bytes < p.token_major_bytes); // a random 16x8 trace repeats experts
        VJ_CHECK(p.lds_bytes == kLdsWeightStageBytes + 4ull * p.routes + 4ull * (brute.size() + 1u));
        VJ_CHECK(p.lds_bytes <= budget().lds_bytes);
        VJ_CHECK(p.sum_group_cost == brute.size() * s.expert_bytes + p.routes * uint64_t(s.route_units));
        const PersistentPlan again = build_persistent_plan(t.data(), tokens, s, budget());
        VJ_CHECK(same_plan(p, again));
        VJ_CHECK(p.check.why.empty());
    }

    // ---- balance bound over random shapes and cost mixes ------------------------------------------------
    {
        Rng rng;
        for (uint32_t trial = 0; trial < 200; ++trial) {
            LayerShape s = small_shape(2u + rng.below(254u), 1u + rng.below(8u), 1u + rng.below(60u));
            s.expert_bytes = 1u + rng.below(1u << 20);
            s.route_units = rng.below(4096u);
            const uint32_t tokens = 1u + rng.below(kMaxPersistentBatch);
            std::vector<int32_t> t(tokens * s.top_k);
            for (auto& id : t)
                id = static_cast<int32_t>(rng.below(s.experts));
            const PersistentPlan p = build_persistent_plan(t.data(), tokens, s, budget());
            VJ_CHECK(p.check.ok);
            VJ_CHECK(p.max_group_cost <= plan_cost_bound(p));
            VJ_CHECK(p.groups.size() == std::min<uint32_t>(s.workgroups, p.experts.size()));
            uint64_t covered = 0;
            for (const PlanGroup& g : p.groups)
                covered += g.count;
            VJ_CHECK(covered == p.experts.size());
            if (!p.experts.empty()) VJ_CHECK(plan_imbalance(p) <= static_cast<double>(p.experts.size()));
        }
    }

    // ---- reference executor: bit-exact vs token-major, alternative combine within fp32 tolerance --------
    {
        Rng rng;
        const uint32_t tokens = 5, top_k = 3, dim = 4, hidden = 3, experts = 6;
        LayerShape s = small_shape(experts, top_k, 4);
        s.dim = dim;
        s.hidden = hidden;
        s.expert_bytes = 1024;
        std::vector<int32_t> t(tokens * top_k);
        for (auto& id : t)
            id = static_cast<int32_t>(rng.below(experts));
        // One token with a descending expert sequence: the expert-arrival combine must reorder it.
        t[1 * top_k + 0] = 5;
        t[1 * top_k + 1] = 4;
        t[1 * top_k + 2] = 2;

        std::vector<float> x(tokens * dim), top_w(tokens * top_k);
        std::vector<float> gate(experts * hidden * dim), up(experts * hidden * dim), down(experts * dim * hidden);
        for (auto& v : x)
            v = rng.unit();
        for (auto& v : top_w)
            v = 0.05f + std::fabs(rng.unit());
        for (auto& v : gate)
            v = rng.unit();
        for (auto& v : up)
            v = rng.unit();
        for (auto& v : down)
            v = rng.unit();
        FfnWeights w;
        w.gate = gate.data();
        w.up = up.data();
        w.down = down.data();

        const PersistentPlan p = build_persistent_plan(t.data(), tokens, s, budget());
        VJ_CHECK(p.check.ok);
        VJ_CHECK(p.combine_deviations >= 1u);

        std::vector<float> out_plan(tokens * dim), out_token(tokens * dim), out_alt(tokens * dim);
        execute_plan_ref(p, x.data(), top_w.data(), w, out_plan.data());
        execute_token_major_ref(tokens, top_k, dim, hidden, x.data(), t.data(), top_w.data(), w, out_token.data());
        VJ_CHECK(std::memcmp(out_plan.data(), out_token.data(), out_plan.size() * sizeof(float)) == 0);

        // Independent partials -> both combine orders. SlotAscending must reproduce both executors;
        // ExpertAscending is the same summands in arrival order, so it may differ only by rounding.
        std::vector<float> partial(p.routes * dim), slot_out(tokens * dim);
        for (uint32_t r = 0; r < p.routes; ++r) {
            std::vector<float> one(dim);
            test_ffn(static_cast<uint32_t>(t[r]), dim, hidden, x, static_cast<size_t>(r / top_k) * dim, gate, up, down,
                     &one);
            std::copy(one.begin(), one.end(), partial.begin() + static_cast<size_t>(r) * dim);
        }
        combine_routes(p, partial.data(), top_w.data(), Combine::SlotAscending, slot_out.data());
        VJ_CHECK(std::memcmp(slot_out.data(), out_plan.data(), slot_out.size() * sizeof(float)) == 0);
        combine_routes(p, partial.data(), top_w.data(), Combine::ExpertAscending, out_alt.data());
        for (uint32_t c = 0; c < tokens * dim; ++c)
            VJ_CHECK(std::fabs(out_alt[c] - out_plan[c]) <= 1e-5f * std::max(1.0f, std::fabs(out_plan[c])));
    }

    // ---- hand-checked single-slot FFN (dim != hidden) ---------------------------------------------------
    {
        const uint32_t tokens = 2, top_k = 1, dim = 5, hidden = 2, experts = 4;
        LayerShape s = small_shape(experts, top_k, 2);
        s.dim = dim;
        s.hidden = hidden;
        s.expert_bytes = 64;
        const std::vector<int32_t> t = {2, 0};
        std::vector<float> x(tokens * dim, 0.0f), top_w(tokens * top_k, 0.0f);
        std::vector<float> gate(experts * hidden * dim), up(experts * hidden * dim), down(experts * dim * hidden);
        for (uint32_t m = 0; m < tokens; ++m)
            x[m * dim + (m % dim)] = 1.0f;
        for (auto& v : top_w)
            v = 0.5f;
        for (size_t i = 0; i < gate.size(); ++i)
            gate[i] = static_cast<float>(i % 7) * 0.25f - 0.5f;
        for (size_t i = 0; i < up.size(); ++i)
            up[i] = static_cast<float>(i % 5) * 0.125f + 0.25f;
        for (size_t i = 0; i < down.size(); ++i)
            down[i] = static_cast<float>(i % 3) * 0.5f - 0.25f;
        FfnWeights w;
        w.gate = gate.data();
        w.up = up.data();
        w.down = down.data();

        const PersistentPlan p = build_persistent_plan(t.data(), tokens, s, budget());
        VJ_CHECK(p.check.ok);
        std::vector<float> out_plan(tokens * dim);
        execute_plan_ref(p, x.data(), top_w.data(), w, out_plan.data());
        for (uint32_t m = 0; m < tokens; ++m) {
            std::vector<float> want(dim);
            test_ffn(static_cast<uint32_t>(t[m]), dim, hidden, x, static_cast<size_t>(m) * dim, gate, up, down, &want);
            for (uint32_t c = 0; c < dim; ++c) {
                const float expect = top_w[m] * want[c];
                VJ_CHECK(std::fabs(out_plan[m * dim + c] - expect) <= 1e-6f * std::max(1.0f, std::fabs(expect)));
            }
        }
    }

    // ---- edge cases: all tokens on one expert, M=1, empty experts, duplicate slots ----------------------
    {
        {
            LayerShape s = small_shape(16, 2, 8);
            std::vector<int32_t> t(8, 3);
            const PersistentPlan p = build_persistent_plan(t.data(), 4, s, budget());
            VJ_CHECK(p.check.ok);
            VJ_CHECK(p.experts.size() == 1u && p.experts[0] == 3u);
            VJ_CHECK(p.groups.size() == 1u);
            VJ_CHECK(p.groups[0].count == 1u);
            VJ_CHECK(p.groups[0].cost == s.expert_bytes + uint64_t(p.routes) * s.route_units);
            VJ_CHECK(p.weight_major_bytes == s.expert_bytes);
            VJ_CHECK(plan_imbalance(p) == 1.0);
        }
        {
            LayerShape s = small_shape(64, 8, 60);
            const std::vector<int32_t> t = {0, 1, 2, 3, 4, 5, 6, 7};
            const PersistentPlan p = build_persistent_plan(t.data(), 1, s, budget());
            VJ_CHECK(p.check.ok);
            VJ_CHECK(p.tokens == 1u && p.routes == 8u);
            VJ_CHECK(p.experts.size() == 8u);
            VJ_CHECK(p.weight_major_bytes == p.token_major_bytes);
            VJ_CHECK(p.groups.size() == 8u);
        }
        {
            LayerShape s = small_shape(256, 8, 60);
            const uint32_t tokens = 16;
            std::vector<int32_t> t(tokens * 8);
            for (size_t i = 0; i < t.size(); ++i)
                t[i] = static_cast<int32_t>(i % 2);
            const PersistentPlan p = build_persistent_plan(t.data(), tokens, s, budget());
            VJ_CHECK(p.check.ok);
            VJ_CHECK(p.experts.size() == 2u); // 254 experts receive no token
            VJ_CHECK(p.experts[0] == 0u && p.experts[1] == 1u);
            VJ_CHECK(p.groups.size() == 2u);
            VJ_CHECK(p.max_group_cost <= plan_cost_bound(p));
        }
        {
            LayerShape s = small_shape(8, 3, 2);
            const std::vector<int32_t> t = {2, 2, 2, 2, 2, 2};
            const PersistentPlan p = build_persistent_plan(t.data(), 2, s, budget());
            VJ_CHECK(p.check.ok);
            VJ_CHECK(p.experts.size() == 1u);
            VJ_CHECK(p.combine_deviations == 0u); // equal slots are not a reorder
            VJ_CHECK(p.exp_first[1] == 6u);
        }
    }

    // ---- rejection reasons ------------------------------------------------------------------------------
    {
        const LayerShape s = small_shape(); // top_k = 3, so 2 tokens need 6 route ids
        const std::vector<int32_t> good = {0, 1, 2, 3, 4, 5};
        expect_rejected(build_persistent_plan(nullptr, 2, s, budget()));
        expect_rejected(build_persistent_plan(good.data(), 0, s, budget()));

        LayerShape bad = s;
        bad.top_k = 0;
        expect_rejected(build_persistent_plan(good.data(), 2, bad, budget()));
        bad = s;
        bad.experts = 0;
        expect_rejected(build_persistent_plan(good.data(), 2, bad, budget()));
        bad = s;
        bad.workgroups = 0;
        expect_rejected(build_persistent_plan(good.data(), 2, bad, budget()));
        bad = s;
        bad.dim = 0;
        expect_rejected(build_persistent_plan(good.data(), 2, bad, budget()));

        PlanBudget tight = budget();
        tight.max_batch = 1;
        expect_rejected(build_persistent_plan(good.data(), 2, s, tight));
        tight = budget();
        tight.lds_bytes = 1024;
        expect_rejected(build_persistent_plan(good.data(), 2, s, tight));
        tight = budget();
        tight.vregs = 32;
        expect_rejected(build_persistent_plan(good.data(), 2, s, tight));

        const std::vector<int32_t> neg = {-1, 0, 1, 2, 3, 4};
        expect_rejected(build_persistent_plan(neg.data(), 2, s, budget()));
        const std::vector<int32_t> oob = {0, 1, 2, 3, 4, 9}; // experts = 8
        expect_rejected(build_persistent_plan(oob.data(), 2, s, budget()));
    }

    // ---- validate_plan re-checks a corrupted plan instead of trusting its headers -----------------------
    {
        const LayerShape s = small_shape(8, 3, 3);
        const std::vector<int32_t> t = {5, 1, 3, 1, 5, 7, 3, 3, 2, 7, 0, 1};
        const PersistentPlan good = build_persistent_plan(t.data(), 4, s, budget());
        VJ_CHECK(good.check.ok);

        PersistentPlan p = good;
        p.order[0] = p.order[1];
        VJ_CHECK(!validate_plan(p).ok);

        p = good;
        std::swap(p.experts[0], p.experts[1]);
        VJ_CHECK(!validate_plan(p).ok);

        p = good;
        p.lds_bytes += 4;
        VJ_CHECK(!validate_plan(p).ok);

        p = good;
        p.combine[1] = p.combine[0];
        VJ_CHECK(!validate_plan(p).ok);

        p = good;
        p.groups[0].count = 0;
        VJ_CHECK(!validate_plan(p).ok);

        p = good;
        p.routes -= 1;
        VJ_CHECK(!validate_plan(p).ok);
    }

    // ---- cost model: route_units weighs tokens, expert_bytes weighs one stream --------------------------
    {
        LayerShape s = small_shape(8, 3, 2);
        s.expert_bytes = 1000;
        s.route_units = 7;
        const std::vector<int32_t> t = {5, 1, 3, 1, 5, 7, 3, 3, 2, 7, 0, 1};
        const PersistentPlan p = build_persistent_plan(t.data(), 4, s, budget());
        VJ_CHECK(p.check.ok);
        VJ_CHECK(p.sum_group_cost == p.experts.size() * 1000ull + p.routes * 7ull);
        VJ_CHECK(p.max_group_cost <= plan_cost_bound(p));
    }

    std::printf("VJ-305 persistent plan: all checks passed\n");
    return 0;
}
