// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/spine/bar0_exchange.hpp"
#include "vegajet/spine/engine_pack.hpp"
#include "vegajet/spine/sparse_indexer.hpp"
#include "vegajet/spine/spec_cascade.hpp"
#include "vegajet/spine/thermal_guard.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace vegajet::spine;

static void test_thermal_guard() {
    ThermalGuard guard;
    // Cool baseline
    auto d0 = guard.evaluate({{"card0", 72, 60, 0, false, true},
                              {"card2", 75, 62, 115, true, true}});
    assert(d0.action == ThermalAction::kContinue);
    assert(!guard.is_paused());

    // VrMem1 soft pause trip at 122 C
    auto d1 = guard.evaluate({{"card0", 75, 64, 0, false, true},
                              {"card2", 76, 65, 122, true, true}});
    assert(d1.action == ThermalAction::kSoftPause);
    assert(guard.is_paused());

    // Hysteresis: still paused at 119 C VrMem1 (above 116 C resume)
    auto d2 = guard.evaluate({{"card0", 70, 60, 0, false, true},
                              {"card2", 70, 60, 119, true, true}});
    assert(d2.action == ThermalAction::kSoftPause);

    // Resumes once VrMem1 <= 116 C, jct <= 78 C, mem <= 64 C
    auto d3 = guard.evaluate({{"card0", 70, 60, 0, false, true},
                              {"card2", 70, 60, 116, true, true}});
    assert(d3.action == ThermalAction::kContinue);
    assert(!guard.is_paused());

    // Hard stop on 95 C junction or 126 C VrMem1
    auto d4 = guard.evaluate({{"card2", 95, 65, 118, true, true}});
    assert(d4.action == ThermalAction::kHardStop);
    auto d5 = guard.evaluate({{"card2", 70, 60, 126, true, true}});
    assert(d5.action == ThermalAction::kHardStop);
    // Unreadable sensor fails closed
    auto d6 = guard.evaluate({{"card2", 0, 0, 0, false, false}});
    assert(d6.action == ThermalAction::kHardStop);
}

static void test_bar0_int8_and_accept_moe() {
    constexpr size_t kDim = 256;
    std::vector<float> r0(kDim), r1(kDim), r2(kDim), ref(kDim), approx(kDim);
    for (size_t i = 0; i < kDim; ++i) {
        r0[i] = std::sin(static_cast<float>(i) * 0.13f) * 1.5f;
        r1[i] = std::cos(static_cast<float>(i) * 0.07f) * 0.9f;
        r2[i] = std::sin(static_cast<float>(i) * 0.29f) * 1.2f;
        ref[i] = r0[i] + r1[i] + r2[i];
    }
    auto p0 = quantize_row_int8(r0);
    auto p1 = quantize_row_int8(r1);
    auto p2 = quantize_row_int8(r2);
    allreduce_tp3_int8(p0, p1, p2, approx);
    const double rel_err = bar0_relative_l2_error(ref, approx);
    assert(rel_err < 0.01);

    // AcceptMoE tail pruning
    std::vector<float> probs = {0.55f, 0.30f, 0.10f, 0.03f, 0.01f, 0.01f};
    auto chosen = select_accept_moe_experts(probs);
    assert(chosen.size() == 3);
    assert(chosen[0] == 0 && chosen[1] == 1 && chosen[2] == 2);
}

static void test_spec_cascade() {
    SuffixTrie trie(8, 4096);
    std::vector<int32_t> code = {10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30};
    trie.ingest(code);
    auto draft = trie.propose(std::span<const int32_t>(code).last(3), 4);
    assert(draft.size() == 4);
    assert(draft[0] == 40 && draft[1] == 50 && draft[2] == 60 && draft[3] == 70);

    // SpecFit prunes cold low-prob token while keeping hot token
    std::vector<SpecCandidate> branch = {
        {101, std::log(0.40f), true},
        {102, std::log(0.40f), false},  // < 0.65 cold gate -> prune here
        {103, std::log(0.95f), true},
    };
    auto kept = prune_specfit_branch(branch);
    assert(kept.size() == 1 && kept[0] == 101);
}

static void test_sparse_indexer() {
    constexpr size_t kDim = 4;
    constexpr size_t kTokens = 128;
    std::vector<float> keys(kTokens * kDim, 0.0f);
    // Page 0 (tokens 0..63): small negative keys; Page 1 (tokens 64..127): strong positive keys
    for (size_t t = 0; t < 64; ++t) {
        for (size_t d = 0; d < kDim; ++d) keys[t * kDim + d] = -1.0f;
    }
    for (size_t t = 64; t < 128; ++t) {
        for (size_t d = 0; d < kDim; ++d) keys[t * kDim + d] = 3.0f;
    }
    auto pages = build_coarse_envelopes(keys, kTokens, kDim, 64, 2);
    assert(pages.size() == 2);
    std::vector<float> q = {1.0f, 1.0f, 1.0f, 1.0f};
    auto top = select_top_coarse_pages(q, pages, 1);
    assert(top.size() == 1 && top[0] == 1);
}

static void test_engine_registry() {
    assert(EngineRegistry::all().size() == 5);
    auto q4 = EngineRegistry::find("qwen4");
    assert(q4.has_value() && q4->max_ctx == 122880 && q4->max_chats == 30);
    auto hy = EngineRegistry::find("hy41");
    assert(hy.has_value() && hy->max_ctx == 1048576);
    auto nano = EngineRegistry::find("mistral-nano");
    assert(nano.has_value() && nano->max_ctx == 250880 && nano->max_chats == 10);
    auto ds = EngineRegistry::find("deepseek");
    assert(ds.has_value() && ds->max_ctx == 1048576);
}

int main() {
    test_thermal_guard();
    test_bar0_int8_and_accept_moe();
    test_spec_cascade();
    test_sparse_indexer();
    test_engine_registry();
    std::cout << "ALL_SPINE_TESTS_PASS\n";
    return 0;
}
