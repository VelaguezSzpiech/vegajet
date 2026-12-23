// SPDX-License-Identifier: AGPL-3.0-only
#include "tests/ds41_plan_fixture.hpp"
#include "ops/kernels/vj_router_math.h"
#define VJ_DS41_ROUTER_CPU_EMU
#include "ops/kernels/vj_ds41_router_dpp.hip"
#include "ops/kernels/vj_ds41_verify_router_onepass.hip"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace {
// Independent fp64 oracle: a large positive correction forces the weakest
// expert into first place; it must still receive the SMALLEST weight.
template<int R>
void check(int n) {
    std::vector<float> logits(2 * 384, 500.f), bias(n);
    float* row = logits.data() + 384;  // second token, poisoned unused capacity
    std::vector<double> raw(n);
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    for (int i = 0; i < n; ++i) {
        row[i] = i == n - 1 ? -5.f : 3.f - i * .125f;
        raw[i] = std::sqrt(std::log1p(std::exp(double(row[i]))));
    }
    bias[n - 1] = 8.f;
    bias[0] = -3.f;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return raw[a] + bias[a] > raw[b] + bias[b]; });
    int ids[6];
    float weights[6];
    auto matches = [&](int kept) {
        double sum = 0, mass = 0;
        for (int j = 0; j < kept; ++j) sum += raw[order[j]];
        for (int j = 0; j < 6; ++j) {
            if (j >= kept) {
                if (ids[j] != -1 || weights[j] != 0) return false;
            } else if (ids[j] != order[j] || std::abs(weights[j] - 1.5 * raw[order[j]] / sum) > 2e-6) return false;
            mass += weights[j];
        }
        return std::abs(mass - 1.5) < 2e-6;
    };
    for (int k : {4, 6}) {
        const auto count = vj_router_wave_host<R, 6>(row, bias.data(), n, k, 1, 1.5f, 0, 1, 0, ids, weights);
        VJ_CHECK(count == k && matches(k));
    }
    if (n == 136 || n == 384) {
        VJ_CHECK(vj_ds41_router_dpp_cpu_run(n, 6, row, bias.data(), 1, 6, 1, 1.5f, ids, weights) == 0);
        VJ_CHECK(matches(6));
    }
    vjds41verifyonepass::Args a{};
    a.n_experts = n; a.gate_temp = 1; a.route_scale = 1.5f; a.logits_stride = 384;
    a.logits = reinterpret_cast<uintptr_t>(logits.data());
    a.bias = reinterpret_cast<uintptr_t>(bias.data());
    vjds41verifyonepass::cpu::top6(a, 1, ids, weights);
    VJ_CHECK(matches(6));
    // Same selected set, different bias magnitude: payload must be unchanged.
    const float first = weights[0];
    bias[n - 1] *= 2;
    vjds41verifyonepass::cpu::top6(a, 1, ids, weights);
    VJ_CHECK(matches(6) && weights[0] == first);
    std::swap(weights[0], weights[1]);  // corrupt payload but preserve total
    VJ_CHECK(!matches(6));
    a.route_scale = 1.f;
    vjds41verifyonepass::cpu::top6(a, 1, ids, weights);
    VJ_CHECK(!matches(6));
}
} // namespace

int main() {
    // Real lowering, mixed pack: a fixed-width optimization may only take
    // its eligible layers. Every selector must carry the trained parameters.
    auto s = ds41_plan_test::fixture();
    const uint32_t rows[] = {136, 120, 160, 192, 257, 384};
    for (auto& layer : s.layers) layer.packed_router_rows = rows[layer.id % 6];
    s.toggles.k7_moe = s.toggles.k7_hc_post = true;
    s.toggles.zero_vm_blocks = s.toggles.router_super = s.toggles.fuse_router_logits_r3k6 = true;
    const auto plan = vegajet::vmplan::lower_ds41(s, ds41_plan_test::recipe, 3);
    VJ_CHECK(plan.complete());
    VJ_CHECK(ds41_plan_test::count(plan, "router_super") == 7);
    VJ_CHECK(ds41_plan_test::count(plan, "router_logits_r3k6") == 14);
    size_t routers = 0;
    for (const auto& launch : plan.launches) {
        if (std::find(launch.roles.begin(), launch.roles.end(), "exp_probs_b.bias") == launch.roles.end()) continue;
        VJ_CHECK(launch.attrs.at("n_experts") == rows[launch.layer % 6]);
        VJ_CHECK(launch.attrs.at("route_scale") == 1.5 && launch.attrs.at("norm_topk_prob") == 1);
        VJ_CHECK(launch.attrs.at("top_k") == 6);
        if (launch.tag == "router_super") VJ_CHECK(rows[launch.layer % 6] == 136);
        ++routers;
    }
    VJ_CHECK(routers == s.layers.size());
    for (int n = 6; n <= 384; ++n) {
        if (n <= 64) check<1>(n);
        else if (n <= 128) check<2>(n);
        else if (n <= 192) check<3>(n);
        else if (n <= 256) check<4>(n);
        else if (n <= 320) check<5>(n);
        else check<6>(n);
    }
    std::puts("PASS: generic + dynamic verify 6..384; fixed DPP 136/384; scale/payload negative controls");
}
