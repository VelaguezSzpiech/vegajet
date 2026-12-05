// SPDX-License-Identifier: AGPL-3.0-only
// core/verify_cache_policy: per (layer, expert) L2/stream flags for one TreeWY verify batch.
//
// Hand-built routing with the shared override and untouched entries, the single-token batch, an empty
// batch, the reject paths, and a brute-force cross-check at Ornith MoE shapes (48 layers, 256 experts,
// top-8, 13 verify tokens).
#include "core/verify_cache_policy.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::spec;

namespace {

std::vector<uint16_t> ids(std::initializer_list<uint16_t> v) { return std::vector<uint16_t>(v); }

spec_cascade::Routing routing(std::initializer_list<std::vector<uint16_t>> layers) {
    return spec_cascade::Routing(layers);
}

void check_hand_example() {
    const uint32_t kLayers = 3, kExperts = 8;
    const std::vector<spec_cascade::Routing> batch = {
        routing({ids({1, 5}), ids({2}), ids({3})}),   // verify root
        routing({ids({1}), ids({2, 4}), ids({7})}),   // draft 1
        routing({ids({6}), ids({}), ids({7, 3, 3})}),  // draft 2 (duplicate id inside the token)
    };
    const std::vector<std::vector<uint16_t>> shared = {ids({5}), ids({}), ids({7, 5})};

    VerifyCachePolicy p;
    std::string err;
    VJ_CHECK(verify_cache_policy(batch, shared, kLayers, kExperts, &p, &err));
    VJ_CHECK(err.empty());
    VJ_CHECK(p.flags.size() == kLayers);
    for (const auto& layer : p.flags) VJ_CHECK(layer.size() == kExperts);
    VJ_CHECK(p.bytes() == size_t(kLayers) * kExperts);

    const uint8_t expect[3][8] = {
        {kVerifyCacheUnused, kVerifyCacheKeep, kVerifyCacheUnused, kVerifyCacheUnused, kVerifyCacheUnused,
         kVerifyCacheKeep, kVerifyCacheStream, kVerifyCacheUnused},
        {kVerifyCacheUnused, kVerifyCacheUnused, kVerifyCacheKeep, kVerifyCacheUnused, kVerifyCacheStream,
         kVerifyCacheUnused, kVerifyCacheUnused, kVerifyCacheUnused},
        {kVerifyCacheUnused, kVerifyCacheUnused, kVerifyCacheUnused, kVerifyCacheKeep, kVerifyCacheUnused,
         kVerifyCacheUnused, kVerifyCacheUnused, kVerifyCacheKeep},
    };
    for (uint32_t l = 0; l < kLayers; ++l)
        for (uint32_t e = 0; e < kExperts; ++e) {
            VJ_CHECK(p.flags[l][e] == expect[l][e]);
            VJ_CHECK(p.at(l, e) == expect[l][e]);
        }
    // e1 and e2 hit twice; e5 is shared on a single hit (override, not streamed); e3 hits twice through
    // token 2's duplicate; e7 is shared; e6 and e4 are single-use.
    VJ_CHECK(p.used == 7 && p.kept == 5 && p.streamed == 2);
    // A shared expert this batch never loads has no load to hint: 0xFF, e.g. layer 2 expert 5.
    VJ_CHECK(p.flags[2][5] == kVerifyCacheUnused);
    VJ_CHECK(p.at(kLayers, 0) == kVerifyCacheUnused && p.at(0, kExperts) == kVerifyCacheUnused);
    // The flags are the load instruction's own bits: GLC = bit 0, SLC = bit 1.
    VJ_CHECK(kVerifyCacheStream == 3);
    VJ_CHECK((kVerifyCacheStream & 1u) == 1u);  // GLC = 1
    VJ_CHECK((kVerifyCacheStream & 2u) == 2u);  // SLC = 1
    VJ_CHECK((kVerifyCacheKeep & 3u) == 0u);
    std::printf("[cache_policy] hand routing 3x8: kept %u (hits>=2 or shared), streamed %u, unused %u\n", p.kept,
                p.streamed, kLayers * kExperts - p.used);
}

void check_degenerate_batches() {
    std::string err;
    VerifyCachePolicy p;
    // No verify tokens: every entry untouched.
    VJ_CHECK(verify_cache_policy({}, {ids({2}), ids({})}, 2, 4, &p, &err));
    VJ_CHECK(p.used == 0 && p.kept == 0 && p.streamed == 0);
    for (const auto& layer : p.flags)
        for (uint8_t f : layer) VJ_CHECK(f == kVerifyCacheUnused);

    // One token: everything routed is single-use, except the shared ids that the batch does load.
    const std::vector<spec_cascade::Routing> one = {routing({ids({0, 1}), ids({2, 3})})};
    VJ_CHECK(verify_cache_policy(one, {ids({1}), ids({})}, 2, 4, &p, &err));
    const uint8_t expect[2][4] = {{kVerifyCacheStream, kVerifyCacheKeep, kVerifyCacheUnused, kVerifyCacheUnused},
                                  {kVerifyCacheUnused, kVerifyCacheUnused, kVerifyCacheStream, kVerifyCacheStream}};
    for (uint32_t l = 0; l < 2; ++l)
        for (uint32_t e = 0; e < 4; ++e) VJ_CHECK(p.flags[l][e] == expect[l][e]);
    VJ_CHECK(p.used == 4 && p.kept == 1 && p.streamed == 3);

    // An empty shared list means "no shared experts", not a validation error.
    VJ_CHECK(verify_cache_policy(one, {}, 2, 4, &p, &err));
    VJ_CHECK(p.flags[0][1] == kVerifyCacheStream);
    std::printf("[cache_policy] empty batch all 0xFF, single-token batch all streamed but shared OK\n");
}

void check_rejects() {
    VerifyCachePolicy p;
    std::string err;
    // Wrong layer count inside one token.
    VJ_CHECK(!verify_cache_policy({routing({ids({0}), ids({1})})}, {}, 3, 4, &p, &err));
    VJ_CHECK(!err.empty());
    // Expert id outside n_experts, in the routing and in the shared list.
    err.clear();
    VJ_CHECK(!verify_cache_policy({routing({ids({4})})}, {}, 1, 4, &p, &err));
    err.clear();
    VJ_CHECK(!verify_cache_policy({routing({ids({0})})}, {ids({9})}, 1, 4, &p, &err));
    err.clear();
    // Layers or experts of zero, and a shared list that does not cover every layer.
    VJ_CHECK(!verify_cache_policy({}, {}, 0, 4, &p, &err));
    VJ_CHECK(!verify_cache_policy({}, {}, 1, 0, &p, &err));
    VJ_CHECK(!verify_cache_policy({}, {ids({0})}, 2, 4, &p, &err));
    VJ_CHECK(!verify_cache_policy({routing({ids({0})})}, {}, 1, 4, nullptr, &err));
    std::printf("[cache_policy] reject paths (layer count, id range, zero shapes, short shared, null out) OK\n");
}

// Independent recount over the same batch, compared entry by entry.
void check_brute_force(uint32_t n_layers, uint32_t n_experts, uint32_t n_tokens, uint32_t top_k, uint64_t seed) {
    std::mt19937_64 gen(seed);
    std::vector<spec_cascade::Routing> batch(n_tokens);
    for (auto& r : batch) {
        r.assign(n_layers, {});
        for (auto& layer : r) {
            std::set<uint16_t> pick;
            while (pick.size() < top_k) pick.insert(uint16_t(gen() % n_experts));
            layer.assign(pick.begin(), pick.end());
        }
    }
    std::vector<std::vector<uint16_t>> shared(n_layers);
    for (auto& layer : shared) {
        std::set<uint16_t> pick;
        while (pick.size() < 4) pick.insert(uint16_t(gen() % n_experts));
        layer.assign(pick.begin(), pick.end());
    }

    VerifyCachePolicy p;
    std::string err;
    VJ_CHECK(verify_cache_policy(batch, shared, n_layers, n_experts, &p, &err));
    VJ_CHECK(err.empty());

    uint32_t used = 0, kept = 0, streamed = 0;
    for (uint32_t l = 0; l < n_layers; ++l) {
        std::set<uint16_t> resident(shared[l].begin(), shared[l].end());
        for (uint32_t e = 0; e < n_experts; ++e) {
            uint32_t hits = 0;
            for (const auto& r : batch) hits += uint32_t(std::count(r[l].begin(), r[l].end(), uint16_t(e)));
            const uint8_t want = hits == 0                                    ? kVerifyCacheUnused
                                 : (hits >= 2 || resident.count(uint16_t(e))) ? kVerifyCacheKeep
                                                                              : kVerifyCacheStream;
            VJ_CHECK(p.flags[l][e] == want);
            if (want != kVerifyCacheUnused) ++used;
            if (want == kVerifyCacheKeep) ++kept;
            if (want == kVerifyCacheStream) ++streamed;
        }
    }
    VJ_CHECK(p.used == used && p.kept == kept && p.streamed == streamed);
    VJ_CHECK(p.bytes() == size_t(n_layers) * n_experts);
    std::printf("[cache_policy] %ux%u top-%u, %u tokens: used %u, kept %u, streamed %u (brute force match)\n",
                n_layers, n_experts, top_k, n_tokens, p.used, p.kept, p.streamed);
}

}  // namespace

int main() {
    check_hand_example();
    check_degenerate_batches();
    check_rejects();
    check_brute_force(48, 256, 13, 8, 0xC0FFEEull);
    check_brute_force(4, 16, 1, 4, 0xFEEDull);
    std::printf("PASS test_verify_cache_policy: shared/hits>=2 keep (0), single hit stream (3), unused 0xFF\n");
    return 0;
}
