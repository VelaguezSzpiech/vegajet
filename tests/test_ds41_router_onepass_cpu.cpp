// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_ROUTER_CPU_EMU
#include "ops/kernels/vj_ds41_router_super.hpp"
#include "ops/kernels/vj_ds41_router_dpp.hip"
#include "ops/kernels/vj_ds41_router_gemv.hip"
#include "ops/kernels/vj_router_math.h"

#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_lower_ds41.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace vegajet;
#if defined(VJ_TEST_ROUTER_SUPER)
using namespace vjds41super;
// A function pointer drops pack_router_super's default ragged-table argument.
constexpr auto pack_router = [](const auto& logits, const auto& route, uint64_t count,
                                vmling::Dispatch* out, std::string* why) {
    return vmds41::pack_router_super(logits, route, count, out, why);
};
constexpr auto tag = vmds41::kTagRouterSuper;
constexpr const char* toggle = "VJ_DS41_ROUTER_SUPER";
constexpr auto member = &vmplan::Ds41Toggles::router_super;
#else
using namespace vjds41onepass;
constexpr auto pack_router = vmds41::pack_router_onepass;
constexpr auto tag = vmds41::kTagRouterOnepass;
constexpr const char* toggle = "VJ_DS41_ROUTER_ONEPASS";
constexpr auto member = &vmplan::Ds41Toggles::router_onepass;
#endif

struct Result {
    std::array<int32_t, kTopK> ids{};
    std::array<float, kTopK> weights{};
};

bool same_route(const Result& a, const Result& b) {
    return a.ids == b.ids && std::memcmp(a.weights.data(), b.weights.data(), sizeof(float) * kTopK) == 0;
}

// Replay a row wave's lane walks and Wave64 XOR tree, then publish its row.
void publish_row(const Args& a, uint32_t row) {
    const auto* x = reinterpret_cast<const float*>(a.x);
    const auto* w = reinterpret_cast<const uint16_t*>(a.w);
    auto* logits = reinterpret_cast<float*>(a.logits);
    const auto* weight = w + static_cast<size_t>(row) * kDim;
    constexpr uint32_t groups8 = kDim / 8u;
    std::array<float, kWave> lanes{};
    for (uint32_t lane = 0; lane < kWave; ++lane) {
        float acc = 0.0f;
        const auto append = [&](uint32_t g) {
            for (uint32_t col = g * 8u; col < (g + 1u) * 8u; ++col)
                acc = ds41rg::rg_dot_fma(ds41rg::rg_bf16_to_f32(weight[col]), x[col], acc);
        };
#if defined(VJ_TEST_ROUTER_SUPER)
        for (uint32_t g = lane; g < groups8; g += kChunk) {
            append(g);
            append(g + kWave);
        }
#else
        for (uint32_t g = lane; g < groups8; g += kWave) append(g);
#endif
        lanes[lane] = acc;
    }
    for (uint32_t mask = kWave / 2; mask; mask /= 2)
        for (uint32_t lane = 0; lane < mask; ++lane)
            lanes[lane] += lanes[lane ^ mask];
    logits[row] = lanes[0];
}

#if defined(VJ_TEST_ROUTER_SUPER)
void select_super(const Args& a) {
    const auto logits = reinterpret_cast<const float*>(a.logits);
    const auto bias = reinterpret_cast<const float*>(a.bias);
    auto ids = reinterpret_cast<int32_t*>(a.ids);
    auto weights = reinterpret_cast<float*>(a.weights);
    uint32_t score[kRows];
    float sigma[kRows];
    bool live[kRows];
    for (uint32_t i = 0; i < kRows; ++i) {
        sigma[i] = vj_rtr::sqrtsoftplus(logits[i] / a.gate_temp);
        score[i] = uint32_t(vj_rtr::make_key(sigma[i] + bias[i], i) >> 32);
        live[i] = true;
    }
    float sum = 0.f;
    for (uint32_t rank = 0; rank < kTopK; ++rank) {
        const uint32_t best = *std::max_element(score, score + kRows);
        unsigned winner = kRows;
        for (unsigned b = 0; b < 3 && winner == kRows; ++b) {
            uint64_t bits = 0;
            for (unsigned l = 0; l < 64; ++l) {
                const unsigned i = b * 64 + l;
                if (i < kRows && live[i] && score[i] == best) bits |= 1ull << l;
            }
            if (bits) winner = b * 64 + __builtin_ctzll(bits);
        }
        VJ_CHECK(winner < kRows);
        ids[rank] = winner;
        sum += sigma[winner];
        live[winner] = false;
        score[winner] = 0;
    }
    for (uint32_t rank = 0; rank < kTopK; ++rank)
        weights[rank] = (sigma[ids[rank]] / (sum + 1e-20f)) * a.route_scale;
}
#endif

void replay(const Args& a, const std::array<uint32_t, kGroups>& order) {
    auto& count = *reinterpret_cast<uint32_t*>(a.count);
    for (const uint32_t group : order) {
#if defined(VJ_TEST_ROUTER_SUPER)
        for (uint32_t wave = 0; wave < kRowsPerGroup; ++wave) publish_row(a, row_for(group, wave));
#else
        publish_row(a, group);
#endif
        if (++count == kGroups) {
#if defined(VJ_TEST_ROUTER_SUPER)
            select_super(a);
#else
            router_wave_cpu<3, kTopK, kRows>(reinterpret_cast<const float*>(a.logits),
                reinterpret_cast<const float*>(a.bias), reinterpret_cast<int32_t*>(a.ids),
                reinterpret_cast<float*>(a.weights), 0, kTopK, a.gate_temp, a.route_scale);
#endif
            count = 0;
        }
    }
}

void check_parity() {
    std::mt19937 rng(0x1365120);
    std::uniform_real_distribution<float> input(-0.2f, 0.2f);
    std::vector<uint16_t> w(kRows * kDim);
    std::array<float, kDim> x;
    std::array<float, kRows> bias, ref_logits, fused_logits;
    std::array<uint32_t, kGroups> order;
    std::iota(order.begin(), order.end(), 0u);
    Result ref, fused, r3k6;
    uint32_t count = 0;
    const auto va = [](auto* p) { return reinterpret_cast<uint64_t>(p); };
    const Args a{va(x.data()), va(w.data()), va(fused_logits.data()), va(bias.data()),
                 va(fused.ids.data()), va(fused.weights.data()), va(&count), 1.0f, 1.5f};
    const vjds41spec::RouterLogitsArgs legacy{a.x, a.w, va(ref_logits.data()), 0, kDim, kRows, 1, 0};

    for (uint32_t trial = 0; trial < 16; ++trial) {
        for (auto& v : x) v = trial < 2 ? 0.0f : input(rng);
        for (auto& v : w) {
            const float f = input(rng);
            uint32_t bits;
            std::memcpy(&bits, &f, sizeof bits);
            v = static_cast<uint16_t>(bits >> 16);
        }
        for (uint32_t i = 0; i < kRows; ++i)
            bias[i] = trial == 0 ? 0.0f : trial == 1 ? float(i >= 128) : input(rng);

        VJ_CHECK(vj_ds41_router_logits_cpu_run(legacy, 240, ref_logits.data()));
        VJ_CHECK(vj_ds41_router_dpp_cpu_run(kRows, kTopK, ref_logits.data(), bias.data(), 1, kTopK,
                                           a.gate_temp, a.route_scale, ref.ids.data(), ref.weights.data()) == 0);
        VJ_CHECK((vj_router_wave_host<3, kTopK>(ref_logits.data(), bias.data(), kRows, kTopK, a.gate_temp,
                                               a.route_scale, 0, 1, 0, r3k6.ids.data(), r3k6.weights.data()) == kTopK));
        VJ_CHECK(same_route(ref, r3k6));

        std::shuffle(order.begin(), order.end(), rng);
        fused_logits.fill(NAN);
        replay(a, order);
        VJ_CHECK(count == 0);
        VJ_CHECK(std::memcmp(ref_logits.data(), fused_logits.data(), sizeof(float) * kRows) == 0);
        VJ_CHECK(same_route(fused, ref));

        // A forced winner from the partial third band must fail the parity check.
        const uint32_t changed = static_cast<uint32_t>(ref.ids[0]) == kRows - 1 ? kRows - 2 : kRows - 1;
        bias[changed] = 100.0f;
        replay(a, order);
        VJ_CHECK(count == 0 && fused.ids[0] == static_cast<int32_t>(changed) && !same_route(fused, ref));
    }
}

void check_packing() {
    const vmds41::RouterLogitsIn in{0x10000, 0x20000, 0x30000, 0x40000,
                                   kDim * 4, kRows * kDim * 2, kRows * 4, kDim, kRows, true, false};
    vmds41::RouterIn route;
    route.logits = in.y;
    route.bias = 0x50000;
    route.ids = 0x60000;
    route.weights = 0x70000;
    route.logits_bytes = route.bias_bytes = kRows * 4;
    route.ids_bytes = route.weights_bytes = kTopK * 4;
    route.n_experts = kRows;
    route.top_k = kTopK;
    route.route_scale = 1.5f;
    const uint64_t count = 0x80000;
    vmling::Dispatch d;
    VJ_CHECK(pack_router(in, route, count, &d, nullptr));
    VJ_CHECK(d.object == kObject && d.symbol == kSymbol && d.args.size() == kKernargBytes);
    VJ_CHECK(d.wg_x == kThreads && d.grid_x == kGroups * kThreads && d.grid_y == 1);
    Args a{};
    std::memcpy(&a, d.args.data(), sizeof a);
    VJ_CHECK(a.x == in.x && a.w == in.w && a.logits == in.y && a.bias == route.bias);
    VJ_CHECK(a.ids == route.ids && a.weights == route.weights && a.count == count);
    VJ_CHECK(a.gate_temp == 1.0f && a.route_scale == 1.5f);
    VJ_CHECK(!pack_router(in, route, count + 1, &d, nullptr));
    route.top_p = 0.9f;
    VJ_CHECK(!pack_router(in, route, count, &d, nullptr));
    route.top_p = 0.0f;
    route.max_experts = 5;
#if defined(VJ_TEST_ROUTER_SUPER)
    VJ_CHECK(pack_router(in, route, count, &d, nullptr));
    VJ_CHECK(d.args.size() == kKernargBytes);
    Args capped{};
    std::memcpy(&capped, d.args.data(), sizeof capped);
    VJ_CHECK(capped.max_experts == 5 && capped.route_scale == 1.5f);
    route.max_experts = 6;
    VJ_CHECK(pack_router(in, route, count, &d, nullptr));
    Args full{};
    std::memcpy(&full, d.args.data(), sizeof full);
    VJ_CHECK(full.gate_temp == 1.0f && full.route_scale == 1.5f);
    route.max_experts = 7;  // >= 6 stays uncapped and byte-identical to baseline
    VJ_CHECK(pack_router(in, route, count, &d, nullptr));
    Args beyond{};
    std::memcpy(&beyond, d.args.data(), sizeof beyond);
    VJ_CHECK(beyond.gate_temp == 1.0f && beyond.route_scale == 1.5f);
    route.max_experts = 0;
    route.gate_temp = 0.9f;
    VJ_CHECK(!pack_router(in, route, count, &d, nullptr));
#else
    VJ_CHECK(!pack_router(in, route, count, &d, nullptr));
#endif
}

void check_lowering() {
    using namespace vmplan;
    const auto no_env = [](const char*) -> const char* { return nullptr; };
    const auto onepass_env = [](const char* name) -> const char* {
        return std::strcmp(name, toggle) == 0 ? "1" : nullptr;
    };
    VJ_CHECK(!(ds41_toggles_from_env(no_env).*member));
    VJ_CHECK(ds41_toggles_from_env(onepass_env).*member);

    Ds41Spec s;
    s.cfg.n_layers = 40;
    s.cfg.norm_eps = 1e-20;
    s.hidden = kDim; s.heads = 64; s.head_dim = 512; s.rope = 64;
    s.q_lora = 1280; s.o_lora = 1024; s.o_groups = 8; s.window = 128;
    s.hc = 4; s.hc_iters = 20; s.hc_eps = 1e-6f;
    s.n_experts = 384; s.top_k = kTopK; s.vocab = 129280;
    s.norm_topk_prob = true; s.swiglu_limit = 10.0f; s.route_scale = 1.5f;
    s.toggles.zero_vm_blocks = s.toggles.hc_fused = s.toggles.k7_moe = true;
    for (int id = 0; id < 40; ++id) {
        Ds41LayerSpec l;
        l.id = id;
        l.packed_router_rows = kRows;
        s.layers.push_back(l);
        s.selection_backbone.push_back(id);
    }
    const auto num = [](const TokenPlan& p, const char* tag) {
        return std::count_if(p.launches.begin(), p.launches.end(), [&](const auto& l) { return l.tag == tag; });
    };
    const auto baseline = lower_ds41(s, Ds41Recipe::DTrunkW4, 3);
    VJ_CHECK(baseline.complete() && num(baseline, tag) == 0);
    VJ_CHECK(num(baseline, vmds41::kTagRouterLogits) == 40 && num(baseline, vmds41::kTagRouter) == 40);

    s.toggles.*member = true;
    const auto fused = lower_ds41(s, Ds41Recipe::DTrunkW4, 3);
    VJ_CHECK(fused.complete() && fused.launches.size() + 40 == baseline.launches.size());
    VJ_CHECK(num(fused, tag) == 40);
    VJ_CHECK(num(fused, vmds41::kTagRouterLogits) == 0 && num(fused, vmds41::kTagRouter) == 0);
    for (const auto& l : fused.launches) {
        if (l.tag != tag) continue;
        VJ_CHECK((l.ops == std::vector<vm::Opcode>{vm::GemvF32, vm::GridBarrier, vm::MoeRouterTopK}));
        VJ_CHECK(l.attrs.at("n_experts") == kRows && l.attrs.at("route_scale") == 1.5);
    }
    s.toggles.topp = 0.8f;
    VJ_CHECK(num(lower_ds41(s, Ds41Recipe::DTrunkW4, 3), tag) == 0);
}
}  // namespace

int main() {
    check_parity();
    check_packing();
    check_lowering();
    std::printf("%s: bit-exact logits, Top-6 parity, counter reuse and 40-layer lowering passed\n", tag);
}
