// SPDX-License-Identifier: AGPL-3.0-only
// VJ-302 SuffixDecoding core: candidate-tree correctness (D(N), scoring, limits), per-request/global
// isolation, incremental update and the memory bound with eviction.
#include "core/suffix_pool.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <utility>
#include <vector>

using namespace vegajet::sfx;

namespace {

using Key = std::vector<int32_t>;

// Independent brute-force n-gram counter: for every position, every context of length 1 .. max_depth - 1.
struct NgramOracle {
    std::map<Key, uint32_t> ctx_total;
    std::map<std::pair<Key, int32_t>, uint32_t> edge;
    void add(const std::vector<int32_t>& history, uint32_t max_depth) {
        for (size_t i = 0; i < history.size(); ++i) {
            const size_t max_len = std::min<size_t>(i, max_depth - 1);
            for (size_t len = 1; len <= max_len; ++len) {
                Key ctx(history.begin() + static_cast<std::ptrdiff_t>(i - len),
                        history.begin() + static_cast<std::ptrdiff_t>(i));
                ++ctx_total[ctx];
                ++edge[{ctx, history[i]}];
            }
        }
    }
    double prob(const Key& ctx, int32_t token) const {
        auto it = ctx_total.find(ctx);
        if (it == ctx_total.end() || it->second == 0) return 0.0;
        auto e = edge.find({ctx, token});
        if (e == edge.end()) return 0.0;
        return static_cast<double>(e->second) / static_cast<double>(it->second);
    }
};

Key path_of(const DraftTree& tree, size_t index, const Key& context) {
    std::vector<int32_t> reversed;
    for (int32_t cur = static_cast<int32_t>(index); cur >= 0; cur = tree.nodes[static_cast<size_t>(cur)].parent)
        reversed.push_back(tree.nodes[static_cast<size_t>(cur)].token);
    Key ctx(context.end() - static_cast<std::ptrdiff_t>(tree.match_length), context.end());
    for (auto it = reversed.rbegin(); it != reversed.rend(); ++it) ctx.push_back(*it);
    return ctx;
}

void test_repetitive_stream() {
    SuffixPool pool;
    for (int rep = 0; rep < 50; ++rep)
        for (int32_t t : {1, 2, 3, 4, 5}) pool.push(t);
    DraftLimits limits;
    limits.max_depth = 6;
    limits.max_spec_tokens = 12;
    limits.max_branch = 2;
    const DraftTree tree = pool.draft_tree(TreeSource::kPerRequest, {9, 1, 2, 3, 4}, limits);
    VJ_CHECK(tree.match_length >= 3);
    const std::vector<int32_t> chain = tree.best_chain();
    VJ_CHECK(chain.size() >= 2);
    VJ_CHECK(chain[0] == 5);   // context tail ... 3 4 -> 5
    VJ_CHECK(chain[1] == 1);   // ... 3 4 5 -> 1
    VJ_CHECK(tree.score >= 1.0);  // deterministic continuation
    // Every tree node is an ancestor-closed continuation and in history.
    for (size_t i = 0; i < tree.nodes.size(); ++i) VJ_CHECK(tree.nodes[i].parent < static_cast<int32_t>(i));
    std::printf("[PASS] repetitive stream: match=%u chain=%zu score=%.2f\n", tree.match_length, chain.size(),
                tree.score);
}

void test_dn_matches_oracle() {
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int32_t> dist(0, 5);
    std::vector<int32_t> history;
    for (int i = 0; i < 3000; ++i) history.push_back(dist(rng));

    PoolLimits plim;
    plim.max_depth = 12;
    SuffixPool pool(plim);
    pool.extend(history);
    NgramOracle oracle;
    oracle.add(history, pool.store_depth());

    DraftLimits limits;
    limits.max_depth = 10;
    limits.max_spec_tokens = 48;
    limits.max_branch = 3;
    const std::vector<int32_t> context(history.end() - 12, history.end());
    const DraftTree tree = pool.draft_tree(TreeSource::kPerRequest, context, limits);
    VJ_CHECK(!tree.empty());
    size_t checked = 0;
    for (size_t i = 0; i < tree.nodes.size(); ++i) {
        const Key path = path_of(tree, i, context);  // matched context + node path
        const Key parent_path(path.begin(), path.end() - 1);
        const double expected = oracle.prob(parent_path, path.back());
        VJ_CHECK(std::fabs(tree.nodes[i].prob - expected) < 1e-12);
        // Path score is the product of D along the path; reconstruct it from the oracle too.
        double prod = 1.0;
        Key growing(path.begin(), path.begin() + static_cast<std::ptrdiff_t>(tree.match_length));
        for (size_t j = tree.match_length; j < path.size(); ++j) {
            prod *= oracle.prob(growing, path[j]);
            growing.push_back(path[j]);
        }
        VJ_CHECK(std::fabs(tree.nodes[i].score - prod) < 1e-12);
        ++checked;
    }
    VJ_CHECK(checked == tree.nodes.size());
    VJ_CHECK(tree.nodes.size() <= limits.max_spec_tokens);
    std::printf("[PASS] D(N) == count(child)/count(parent) on %zu nodes (oracle std::map)\n", checked);
}

void test_limits_and_ancestors() {
    SuffixPool pool;
    for (int rep = 0; rep < 200; ++rep)
        for (int32_t t : {1, 2, 1, 3, 1, 4, 5}) pool.push(t);
    DraftLimits limits;
    limits.max_depth = 3;
    limits.max_spec_tokens = 5;
    limits.max_branch = 2;
    const DraftTree tree = pool.draft_tree(TreeSource::kPerRequest, {1, 2, 1}, limits);
    VJ_CHECK(tree.nodes.size() <= limits.max_spec_tokens);
    for (size_t i = 0; i < tree.nodes.size(); ++i) {
        VJ_CHECK(tree.nodes[i].depth >= 1 && tree.nodes[i].depth <= limits.max_depth);
        VJ_CHECK(tree.nodes[i].parent < static_cast<int32_t>(i));
    }
    // Node cap 1 still returns the single best continuation; 0 returns nothing.
    limits.max_spec_tokens = 1;
    const DraftTree one = pool.draft_tree(TreeSource::kPerRequest, {1, 2, 1}, limits);
    VJ_CHECK(one.nodes.size() == 1 && one.nodes[0].parent == -1);
    limits.max_spec_tokens = 0;
    VJ_CHECK(pool.draft_tree(TreeSource::kPerRequest, {1, 2, 1}, limits).empty());
    std::printf("[PASS] max-depth / max-spec-tokens limits, ancestors closed\n");
}

void test_incremental_update() {
    std::vector<int32_t> history;
    for (int rep = 0; rep < 40; ++rep)
        for (int32_t t : {7, 8, 9, 10}) history.push_back(t);

    SuffixPool incremental;
    for (int32_t t : history) incremental.push(t);
    SuffixPool batch;
    batch.extend(history);
    DraftLimits limits;
    limits.max_depth = 8;
    limits.max_spec_tokens = 16;
    const std::vector<int32_t> context = {3, 7, 8, 9};
    const DraftTree a = incremental.draft_tree(TreeSource::kPerRequest, context, limits);
    const DraftTree b = batch.draft_tree(TreeSource::kPerRequest, context, limits);
    VJ_CHECK(a.nodes.size() == b.nodes.size());
    for (size_t i = 0; i < a.nodes.size(); ++i) {
        VJ_CHECK(a.nodes[i].token == b.nodes[i].token);
        VJ_CHECK(std::fabs(a.nodes[i].prob - b.nodes[i].prob) < 1e-12);
    }
    // Simulate acceptance: the drafted continuation is committed, so the next draft follows it.
    const std::vector<int32_t> chain = a.best_chain();
    VJ_CHECK(!chain.empty() && chain[0] == 10);
    const size_t before = incremental.request_history().size();
    incremental.commit(chain);
    VJ_CHECK(incremental.request_history().size() == before + chain.size());
    // And the tree grew consistently with a fresh build of the same history.
    SuffixPool fresh;
    fresh.extend(incremental.request_history());
    const DraftTree c = incremental.draft_tree(TreeSource::kPerRequest, {7, 8, 9, 10}, limits);
    const DraftTree d = fresh.draft_tree(TreeSource::kPerRequest, {7, 8, 9, 10}, limits);
    VJ_CHECK(c.nodes.size() == d.nodes.size());
    for (size_t i = 0; i < c.nodes.size(); ++i) VJ_CHECK(c.nodes[i].token == d.nodes[i].token);
    std::printf("[PASS] incremental update after acceptance matches batch build\n");
}

void test_global_tree() {
    SuffixPool pool;
    const std::vector<int32_t> other = {20, 21, 22, 20, 21, 22, 20, 21, 22};
    for (int32_t t : other) pool.push_global(t);
    VJ_CHECK(pool.request_history().empty());
    // No per-request history: only the global tree can draft.
    DraftLimits limits;
    limits.max_depth = 6;
    limits.max_spec_tokens = 8;
    DraftTree tree = pool.draft({5, 20, 21, 22}, limits);
    VJ_CHECK(tree.source == TreeSource::kGlobal);
    VJ_CHECK(tree.match_length >= 3);
    const std::vector<int32_t> chain = tree.best_chain();
    VJ_CHECK(!chain.empty() && chain[0] == 20);
    // No token outside the global history can appear.
    for (const auto& node : tree.nodes) {
        VJ_CHECK(std::find(pool.global_history().begin(), pool.global_history().end(), node.token) !=
                 pool.global_history().end());
    }
    // Per-request tree wins a tie when both have the same data.
    for (int32_t t : other) pool.push(t);
    const DraftTree tie = pool.draft({20, 21, 22}, limits);
    VJ_CHECK(tie.source == TreeSource::kPerRequest);
    // begin_request isolates the next request but keeps the global tree.
    pool.begin_request();
    VJ_CHECK(pool.request_history().empty());
    VJ_CHECK(pool.match_length(TreeSource::kGlobal, {20, 21, 22}) >= 3);
    std::printf("[PASS] global tree: source selection, isolation, no token outside history\n");
}

void test_memory_bound() {
    PoolLimits limits;
    limits.max_depth = 8;
    limits.request_token_cap = 256;
    limits.request_node_cap = 512;
    limits.global_token_cap = 200;
    limits.global_node_cap = 400;
    SuffixPool pool(limits);
    std::mt19937 rng(99);
    std::uniform_int_distribution<int32_t> dist(0, 31);
    for (int i = 0; i < 5000; ++i) {
        const int32_t t = dist(rng);
        pool.commit(t);
        VJ_CHECK(pool.request_history().size() <= limits.request_token_cap);
        VJ_CHECK(pool.global_history().size() <= limits.global_token_cap);
        VJ_CHECK(pool.stats().request_nodes <= limits.request_node_cap + limits.max_depth);
        VJ_CHECK(pool.stats().global_nodes <= limits.global_node_cap + limits.max_depth);
    }
    VJ_CHECK(pool.stats().request_compactions > 0);
    VJ_CHECK(pool.stats().global_compactions > 0);
    VJ_CHECK(pool.stats().request_evicted > 0 && pool.stats().global_evicted > 0);
    // Still usable after eviction: the most recent pattern is still draftable.
    for (int32_t t : {30, 31, 30, 31, 30, 31}) pool.push(t);
    const DraftTree tree = pool.draft({31, 30, 31}, DraftLimits{});
    VJ_CHECK(!tree.empty());
    std::printf("[PASS] memory bound: request %llu/%u tokens, global %llu/%u, compactions r=%llu g=%llu\n",
                static_cast<unsigned long long>(pool.request_history().size()), limits.request_token_cap,
                static_cast<unsigned long long>(pool.global_history().size()), limits.global_token_cap,
                static_cast<unsigned long long>(pool.stats().request_compactions),
                static_cast<unsigned long long>(pool.stats().global_compactions));
}

void test_unknown_context() {
    SuffixPool pool;
    pool.extend({1, 2, 3, 4});
    VJ_CHECK(pool.match_length(TreeSource::kPerRequest, {99, 98}) == 0);
    VJ_CHECK(pool.draft_tree(TreeSource::kPerRequest, {99, 98}, DraftLimits{}).empty());
    // A context seen only at the end of the history has no continuation.
    VJ_CHECK(pool.draft_tree(TreeSource::kPerRequest, {1, 2, 3, 4}, DraftLimits{}).empty());
    std::printf("[PASS] unseen and end-of-history contexts produce no draft\n");
}

}  // namespace

int main() {
    test_repetitive_stream();
    test_dn_matches_oracle();
    test_limits_and_ancestors();
    test_incremental_update();
    test_global_tree();
    test_memory_bound();
    test_unknown_context();
    std::printf("[PASS] test_suffix_pool\n");
    return 0;
}