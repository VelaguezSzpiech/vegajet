// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/hot_refill.hpp"
#include "tests/test_common.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace vegajet::promo;

namespace {

RepackFn ok_repack(uint64_t* calls = nullptr) {
    return [calls](const RefillOpRequest& req) -> RepackResult {
        if (calls) ++(*calls);
        RepackResult r;
        r.ok = true;
        r.dst_addr = 0x100000ull + static_cast<uint64_t>(req.expert) * 4096ull;
        r.bytes = req.bytes;
        return r;
    };
}

DmaCopyFn ok_dma(uint64_t* calls = nullptr) {
    return [calls](const DmaCopyRequest& req) -> DmaCopyResult {
        if (calls) ++(*calls);
        DmaCopyResult r;
        r.ok = true;
        r.generation = req.generation;
        return r;
    };
}

void test_hysteresis_streak_pin_and_budget() {
    HotRefillConfig cfg;
    cfg.n_layers = 2;
    cfg.n_experts = 16;
    cfg.slots_per_layer = 2;
    cfg.slot_bytes = 1024;
    cfg.budget_bytes = 4 * 1024;
    cfg.bytes_per_step = 2048;
    cfg.max_swaps_per_step = 1; // enforce 1 swap/step even when both layers want swaps
    cfg.max_swaps_per_layer = 1;
    cfg.window = 2;
    cfg.min_residency = 2;
    cfg.min_streak = 2;
    cfg.hysteresis = 1.5;
    cfg.min_score = 2.0;

    uint64_t repack_calls = 0;
    uint64_t dma_calls = 0;
    HotRefillBridge bridge(cfg, ok_repack(&repack_calls), ok_dma(&dma_calls));

    VJ_CHECK(bridge.seed(0, 0, 0));
    VJ_CHECK(bridge.seed(0, 1, 1));
    VJ_CHECK(bridge.seed(1, 0, 0));
    VJ_CHECK(bridge.seed(1, 1, 1));
    bridge.pin(0, 0);

    // Step 1..2: first eligible window at step 2 must NOT swap (min_streak = 2).
    for (uint64_t s = 1; s <= 2; ++s) {
        bridge.observe(0, {0, 0, 2, 2}, s);
        bridge.observe(1, {3, 3, 3}, s);
        auto ev = bridge.plan_and_refill(s);
        VJ_CHECK(ev.empty());
    }
    VJ_CHECK(bridge.stats().swaps_committed == 0);

    // Step 3..4: step 4 is second eligible window, but min_residency=4 allows eviction at step >= 4.
    // Both layer 0 (expert 2) and layer 1 (expert 3) are eligible, max_swaps_per_step = 1 caps at 1!
    for (uint64_t s = 3; s <= 4; ++s) {
        bridge.observe(0, {0, 0, 2, 2}, s);
        bridge.observe(1, {3, 3, 3}, s);
    }
    auto ev4 = bridge.plan_and_refill(4);
    VJ_CHECK(ev4.size() == 1);
    VJ_CHECK(ev4[0].committed);
    VJ_CHECK(!ev4[0].stale_rejected);
    VJ_CHECK(ev4[0].layer == 1 && ev4[0].expert == 3);
    VJ_CHECK(repack_calls == 1 && dma_calls == 1);
    VJ_CHECK(bridge.stats().swaps_committed == 1);

    // Step 5..6: layer 0 promotes expert 2 into slot 1 (slot 0 is pinned with expert 0).
    for (uint64_t s = 5; s <= 6; ++s) {
        bridge.observe(0, {0, 2, 2}, s);
    }
    auto ev6 = bridge.plan_and_refill(6);
    VJ_CHECK(ev6.size() == 1);
    VJ_CHECK(ev6[0].committed);
    VJ_CHECK(ev6[0].layer == 0 && ev6[0].expert == 2 && ev6[0].slot == 1 && ev6[0].evicted_expert == 1);
    VJ_CHECK(bridge.slot_of(0, 0) == 0); // pinned expert untouched
    VJ_CHECK(bridge.slot_of(0, 2) == 1);
    VJ_CHECK(bridge.slot_of(0, 1) == -1);
    VJ_CHECK(bridge.check_invariants());

    // Hysteresis check: if expert 4 only marginally matches expert 2 (not > 1.5x), no swap occurs.
    for (uint64_t s = 7; s <= 12; ++s) {
        bridge.observe(0, {0, 2, 4}, s);
        auto ev = bridge.plan_and_refill(s);
        VJ_CHECK(ev.empty());
    }
    VJ_CHECK(bridge.slot_of(0, 4) == -1);
    VJ_CHECK(bridge.check_invariants());
}

void test_lease_blocking_and_stale_generation() {
    HotRefillConfig cfg;
    cfg.n_layers = 1;
    cfg.n_experts = 8;
    cfg.slots_per_layer = 1;
    cfg.slot_bytes = 512;
    cfg.window = 1;
    cfg.min_residency = 0;
    cfg.min_streak = 1;
    cfg.hysteresis = 1.25;
    cfg.min_score = 1.0;

    // 1. Active Lease blocks mutation on that layer until released.
    {
        HotRefillBridge bridge(cfg, ok_repack(), ok_dma());
        VJ_CHECK(bridge.seed(0, 0, 0));
        auto lease = bridge.acquire_lease(0, {0});
        VJ_CHECK(lease.valid());
        VJ_CHECK(lease.slots().size() == 1 && lease.slots()[0] == 0);

        bridge.observe(0, {1, 1, 1}, 1);
        auto ev = bridge.plan_and_refill(1);
        VJ_CHECK(ev.empty());
        VJ_CHECK(bridge.stats().deferred_by_lease >= 1);
        VJ_CHECK(lease.valid());
        VJ_CHECK(bridge.slot_of(0, 0) == 0);

        // Release lease -> next refill succeeds and invalidates any copy of old generation.
        const uint64_t old_gen = lease.generation();
        lease = HotRefillBridge::Lease{};
        auto ev2 = bridge.plan_and_refill(2);
        VJ_CHECK(ev2.size() == 1 && ev2[0].committed);
        VJ_CHECK(bridge.generation(0) > old_gen);
        VJ_CHECK(bridge.slot_of(0, 1) == 0);
        VJ_CHECK(bridge.check_invariants());
    }

    // 2. Stale DMA generation returned by DmaCopyFn is rejected without publishing slot.
    {
        DmaCopyFn stale_dma = [](const DmaCopyRequest& req) -> DmaCopyResult {
            DmaCopyResult r;
            r.ok = true;
            r.generation = req.generation + 99u; // mismatch!
            return r;
        };
        HotRefillBridge bridge(cfg, ok_repack(), stale_dma);
        VJ_CHECK(bridge.seed(0, 0, 0));
        bridge.observe(0, {2, 2, 2}, 1);
        auto ev = bridge.plan_and_refill(1);
        VJ_CHECK(ev.size() == 1);
        VJ_CHECK(!ev[0].committed);
        VJ_CHECK(ev[0].stale_rejected);
        VJ_CHECK(bridge.stats().stale_rejections == 1);
        VJ_CHECK(bridge.stats().swaps_committed == 0);
        VJ_CHECK(bridge.slot_of(0, 2) == -1);
        VJ_CHECK(bridge.check_invariants());
    }

    // 3. Mid-flight invalidation inside DmaCopyFn bumps generation and rejects commit.
    {
        HotRefillBridge* ptr = nullptr;
        DmaCopyFn racing_dma = [&ptr](const DmaCopyRequest& req) -> DmaCopyResult {
            VJ_CHECK(ptr->invalidate_slot(req.layer, req.slot));
            DmaCopyResult r;
            r.ok = true;
            r.generation = req.generation;
            return r;
        };
        HotRefillBridge bridge(cfg, ok_repack(), racing_dma);
        ptr = &bridge;
        VJ_CHECK(bridge.seed(0, 0, 0));
        bridge.observe(0, {3, 3, 3}, 1);
        auto ev = bridge.plan_and_refill(1);
        VJ_CHECK(ev.size() == 1);
        VJ_CHECK(!ev[0].committed);
        VJ_CHECK(ev[0].stale_rejected);
        VJ_CHECK(bridge.stats().stale_rejections == 1);
        VJ_CHECK(bridge.slot_of(0, 3) == -1);
        VJ_CHECK(bridge.resident_bytes() == 0);
        VJ_CHECK(bridge.check_invariants());
    }

    // 4. Repack failure rolls back cleanly without leaking budget.
    {
        RepackFn bad_repack = [](const RefillOpRequest&) -> RepackResult {
            return RepackResult{false, 0, 0, "simulated repack error"};
        };
        HotRefillBridge bridge(cfg, bad_repack, ok_dma());
        bridge.observe(0, {4, 4, 4}, 1);
        auto ev = bridge.plan_and_refill(1);
        VJ_CHECK(ev.size() == 1);
        VJ_CHECK(!ev[0].committed);
        VJ_CHECK(bridge.stats().swaps_failed == 1);
        VJ_CHECK(bridge.resident_bytes() == 0);
        VJ_CHECK(bridge.check_invariants());
    }
}

void test_uniform_zero_churn_and_zipf_gain() {
    auto run_trace = [](bool zipf) {
        HotRefillConfig cfg;
        cfg.n_layers = 1;
        cfg.n_experts = 256;
        cfg.slots_per_layer = 16;
        cfg.slot_bytes = 64;
        cfg.budget_bytes = 16 * 64;
        cfg.bytes_per_step = 2 * 64;
        cfg.max_swaps_per_step = 2;
        cfg.max_swaps_per_layer = 1;
        cfg.window = 32;
        cfg.min_residency = 64;
        cfg.min_streak = 2;
        cfg.decay = 0.98;
        cfg.hysteresis = 1.5;
        cfg.min_score = 4.0;

        HotRefillBridge bridge(cfg, ok_repack(), ok_dma());
        for (uint32_t s = 0; s < 16; ++s) {
            VJ_CHECK(bridge.seed(0, s, s));
        }

        std::mt19937 rng(306);
        std::vector<double> weights(256, 1.0);
        if (zipf) {
            for (size_t i = 0; i < 256; ++i) {
                weights[i] = 1.0 / std::pow(static_cast<double>(i + 1), 1.1);
            }
        }
        std::discrete_distribution<uint32_t> dist(weights.begin(), weights.end());

        uint64_t measured = 0;
        uint64_t hits = 0;
        uint64_t static_hits = 0;

        for (uint64_t step = 1; step <= 20000; ++step) {
            uint32_t e = dist(rng);
            if (zipf) e = (e + 128u) % 256u; // shifted away from initial 0..15 placement
            auto lease = bridge.acquire_lease(0, {e});
            VJ_CHECK(lease.valid());
            if (step > 1000) {
                ++measured;
                if (lease.slots()[0] >= 0) ++hits;
                if (e < 16u) ++static_hits;
            }
            lease = HotRefillBridge::Lease{};
            bridge.observe(0, {e}, step);
            auto ev = bridge.plan_and_refill(step);
            VJ_CHECK(ev.size() <= cfg.max_swaps_per_step);
            VJ_CHECK(bridge.resident_bytes() <= cfg.budget_bytes);
            VJ_CHECK(bridge.check_invariants());
        }

        const double hit_rate = static_cast<double>(hits) / static_cast<double>(measured);
        const double static_rate = static_cast<double>(static_hits) / static_cast<double>(measured);
        if (zipf) {
            VJ_CHECK(bridge.stats().swaps_committed > 0);
            VJ_CHECK(hit_rate - static_rate >= 0.15);
            std::cout << "PASS Zipf(1.1) hot_refill hit_rate=" << hit_rate << " static=" << static_rate
                      << " swaps=" << bridge.stats().swaps_committed << "\n";
        } else {
            VJ_CHECK(bridge.stats().swaps_committed == 0);
            VJ_CHECK(bridge.stats().evictions == 0);
            std::cout << "PASS uniform zero churn swaps=" << bridge.stats().swaps_committed << "\n";
        }
    };

    run_trace(false);
    run_trace(true);
}

} // namespace

int main() {
    test_hysteresis_streak_pin_and_budget();
    test_lease_blocking_and_stale_generation();
    test_uniform_zero_churn_and_zipf_gain();
    std::cout << "test_hot_refill: ALL PASS\n";
    return 0;
}
