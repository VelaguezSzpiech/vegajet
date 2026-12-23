// SPDX-License-Identifier: AGPL-3.0-only
// W72 offline CPU test for the VJ_DS41_SKIP_IDX_SHORT verify host policy:
//   * ds41_skip_idx_short_pos matches the exact pos0 + M - 1 < 512 boundary (no overflow);
//   * on an 8-index_source-layer DS41 shape, ds41_skip_idx_short_launch drops exactly the 40 dead query-side
//     indexer launches (iq, iw, iqf fp4 mode0/dst0, idx_score, idx_select = 5 x 8) and keeps every cache-maintaining
//     launch (pool, ikey fp4 dst1, cmp fp4 dst2, rope) plus all non-indexer projections;
//   * ds41_template_key separates the short-index regime from the boundary regime, so cached verify tables are
//     never reused across the two different launch sets;
//   * the env toggle is default OFF.
#include "core/ds41_dispatch_hot.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_engine.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace vegajet;
namespace hot = vegajet::vmengine::ds41hot;

int main() {
    ::unsetenv("VJ_DS41_SKIP_IDX_SHORT");
    assert(!hot::ds41_skip_idx_short_on());
    ::setenv("VJ_DS41_SKIP_IDX_SHORT", "1", 1);
    assert(hot::ds41_skip_idx_short_on());

    // Exact short-window boundary: max verified token position <= 511.
    assert(hot::ds41_skip_idx_short_pos(0u, 4u));
    assert(hot::ds41_skip_idx_short_pos(508u, 4u));   // 508+4-1 = 511
    assert(!hot::ds41_skip_idx_short_pos(509u, 4u));  // 512 -> selection needed
    assert(hot::ds41_skip_idx_short_pos(506u, 6u));   // 511
    assert(!hot::ds41_skip_idx_short_pos(507u, 6u));  // 512
    assert(hot::ds41_skip_idx_short_pos(0u, 512u));   // M=512 covers 0..511
    // The scalar CSA of an ordinary prompt_seed pass reads the selection list: dropping its writers made every
    // batched prompt row attend to compressed row 0 only.
    assert(!hot::ds41_skip_idx_short_allowed(true, 0u, 12u, false, false));
    assert(hot::ds41_skip_idx_short_allowed(true, 0u, 12u, false, true));
    assert(hot::ds41_skip_idx_short_allowed(true, 0u, 12u, true, false));
    assert(!hot::ds41_skip_idx_short_allowed(false, 0u, 12u, false, true));
    assert(!hot::ds41_skip_idx_short_allowed(true, 501u, 12u, false, true));
    assert(!hot::ds41_skip_idx_short_pos(1u, 512u));
    assert(!hot::ds41_skip_idx_short_pos(0xffffffffu, 2u));

    // Synthetic 8-index-source DS41 plan: per layer the exact non-tail verify launch list around the indexer chain.
    vmplan::TokenPlan plan;
    auto add = [&](const char* tag, std::vector<std::string> roles = {}) -> uint32_t {
        auto& l = plan.launches.emplace_back();
        l.layer = 0;
        l.tag = tag;
        l.kernel = vmplan::Kernel::Ds41Aux;
        l.ops = {vm::RmsF32};
        l.roles = std::move(roles);
        return static_cast<uint32_t>(plan.launches.size() - 1u);
    };
    std::vector<uint32_t> dead, kept;
    for (int L = 0; L < 8; ++L) {
        // Dead query-side chain (5 launches per index_source layer).
        dead.push_back(add(vmds41::kTagTrunkGemv, {"indexer.attn_q_b.weight"}));  // iq
        dead.push_back(add(vmds41::kTagTrunkGemv, {"indexer.proj.weight"}));      // iw
        {
            const uint32_t li = add(vmds41::kTagCsaFp4);
            plan.launches[li].attrs["dst"] = 0.0;
            plan.launches[li].attrs["mode"] = 0.0;
            dead.push_back(li);                                                    // iqf
        }
        dead.push_back(add(vmds41::kTagCsaScore));                                 // idx_score
        dead.push_back(add(vmds41::kTagCsaSelect));                                // idx_select
        // Kept cache-maintaining / non-indexer launches.
        kept.push_back(add(vmds41::kTagTrunkGemv, {"attn_comp_kv.weight"}));       // pool projection
        kept.push_back(add(vmds41::kTagCsaPool));                                  // pool
        {
            const uint32_t li = add(vmds41::kTagCsaFp4);
            plan.launches[li].attrs["dst"] = 1.0;
            plan.launches[li].attrs["mode"] = 0.0;
            kept.push_back(li);                                                    // ikey fp4
        }
        {
            const uint32_t li = add(vmds41::kTagCsaFp4);
            plan.launches[li].attrs["dst"] = 2.0;
            plan.launches[li].attrs["mode"] = 1.0;
            kept.push_back(li);                                                    // cmp fp4
        }
        kept.push_back(add(vmds41::kTagTrunkGemv, {"indexer.attn_k.weight"}));     // attn_k cache chain
        kept.push_back(add(vmds41::kTagCsaRopeRingFused));                         // rope+ring
        kept.push_back(add(vmds41::kTagTrunkGemv, {"attn_q_b.weight"}));           // backbone q_b
        kept.push_back(add(vmds41::kTagTrunkGemv, {"indexer.attn_q_b.weight"}));   // shared cache word for test
        plan.launches.back().attrs["draft_only"] = 1.404;                          // draft_only never skipped
        kept.pop_back();
    }
    assert(dead.size() == 40u && kept.size() == 56u);
    for (uint32_t li : dead) assert(hot::ds41_skip_idx_short_launch(plan, li));
    for (uint32_t li : kept) assert(!hot::ds41_skip_idx_short_launch(plan, li));
    size_t skipped = 0;
    for (uint32_t li = 0; li < plan.launches.size(); ++li)
        skipped += hot::ds41_skip_idx_short_launch(plan, li);
    assert(skipped == 40u);
    assert(!hot::ds41_skip_idx_short_launch(plan, 99999u));

    // Template key regime bit: short vs boundary positions must never share a cached packet table.
    vmengine::RankState s{};
    const auto key = [&](uint32_t pos0, uint32_t M, bool batch_attn = true) {
        return hot::ds41_template_key(plan, s, M, pos0, 0u, false, false, false, false, batch_attn, false,
                                           false, false, false, false, false, false, false, false);
    };
    const auto k_short = key(508u, 4u);
    const auto k_edge = key(509u, 4u);
    assert(k_short.skip_idx_short && !k_edge.skip_idx_short);
    assert(!(k_short == k_edge));
    assert(!key(508u, 4u, false).skip_idx_short);  // scalar CSA fallback: the selection list is read
    ::unsetenv("VJ_DS41_SKIP_IDX_SHORT");
    const auto k_off = key(508u, 4u);
    assert(!k_off.skip_idx_short);
    assert(!(k_off == k_short));
    ::setenv("VJ_DS41_SKIP_IDX_SHORT", "1", 1);
    assert(key(506u, 6u).skip_idx_short && !key(507u, 6u).skip_idx_short);

    std::printf("test_w72_verify_skip_idx_cpu: PASS (8 index_source layers: 40 dead launches skipped; cache/attn_k kept; "
                "pos0+M-1<512 boundary exact %u|%u; template key regime separated)\n",
                unsigned(k_short.skip_idx_short), unsigned(k_edge.skip_idx_short));
    return 0;
}
