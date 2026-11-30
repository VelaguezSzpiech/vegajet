// SPDX-License-Identifier: AGPL-3.0-only
#include "core/suffix_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <queue>

namespace vegajet::sfx {
namespace {

using Clock = std::chrono::steady_clock;

uint64_t elapsed_us(Clock::time_point start) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count());
}

// Deterministic best-first order: higher path probability first, then lower token, then earlier parent.
struct Item {
    double score = 0.0;
    uint32_t node = 0;
    int32_t parent = -1;
    int32_t token = -1;
    uint32_t depth = 0;
    double prob = 0.0;
    bool operator<(const Item& o) const {
        if (score != o.score) return score < o.score;  // priority_queue is a max-heap
        if (token != o.token) return token > o.token;
        if (depth != o.depth) return depth > o.depth;
        return parent > o.parent;
    }
};

}  // namespace

SuffixPool::SuffixPool(PoolLimits limits) : lim_(limits) {
    if (lim_.max_depth == 0) lim_.max_depth = 1;
    store_depth_ = lim_.max_depth + kTreeHeadroom;
    if (lim_.request_token_cap < lim_.max_depth) lim_.request_token_cap = lim_.max_depth;
    if (lim_.global_token_cap < lim_.max_depth) lim_.global_token_cap = lim_.max_depth;
}

void SuffixPool::insert(Tree& tree, int32_t token) {
    tree.history.push_back(token);
    const uint32_t md = store_depth_;
    std::vector<uint32_t> next;
    next.reserve(std::min<size_t>(tree.path.size() + 1, md + 1));
    next.push_back(0);
    const size_t last_parent_depth = std::min<size_t>(tree.path.size() - 1, md - 1);
    for (size_t d = 0; d <= last_parent_depth; ++d) {
        const uint32_t parent = tree.path[d];
        uint32_t child;
        if (uint32_t* existing = tree.nodes[parent].find(token)) {
            child = *existing;
        } else {
            child = static_cast<uint32_t>(tree.nodes.size());
            tree.nodes.emplace_back();  // may grow the vector: re-index the parent afterwards
            tree.nodes[parent].add(token, child);
        }
        ++tree.nodes[child].edge_count;
        ++tree.nodes[parent].follows;
        next.push_back(child);
    }
    tree.path.swap(next);
}

void SuffixPool::rebuild(Tree& tree, size_t keep_tokens, bool global) {
    const size_t old = tree.history.size();
    keep_tokens = std::min(keep_tokens, old);
    std::vector<int32_t> tail(tree.history.end() - static_cast<std::ptrdiff_t>(keep_tokens), tree.history.end());
    tree.nodes.clear();
    tree.nodes.emplace_back();
    tree.history.clear();
    tree.path.assign(1, 0);
    tree.history.reserve(keep_tokens);
    for (int32_t t : tail) insert(tree, t);
    const uint64_t evicted = old - keep_tokens;
    if (global) {
        ++stats_.global_compactions;
        stats_.global_evicted += evicted;
    } else {
        ++stats_.request_compactions;
        stats_.request_evicted += evicted;
    }
}

void SuffixPool::enforce_bounds(Tree& tree, uint32_t token_cap, uint32_t node_cap, bool global) {
    while (tree.history.size() > token_cap) rebuild(tree, token_cap / 2, global);
    // A dense vocabulary can reach the node cap before the token cap; halve the history until it fits.
    uint32_t guard = 0;
    while (tree.nodes.size() > node_cap && tree.history.size() > store_depth_ && guard++ < 32)
        rebuild(tree, tree.history.size() / 2, global);
}

void SuffixPool::begin_request() {
    request_ = Tree{};
    stats_.request_compactions = 0;
    stats_.request_evicted = 0;
    stats_.request_tokens = 0;
    stats_.request_nodes = 1;
}

void SuffixPool::push(int32_t token) {
    const Clock::time_point start = Clock::now();
    insert(request_, token);
    enforce_bounds(request_, lim_.request_token_cap, lim_.request_node_cap, false);
    stats_.build_us += elapsed_us(start);
    stats_.request_tokens = request_.history.size();
    stats_.request_nodes = request_.nodes.size();
}

void SuffixPool::extend(const std::vector<int32_t>& tokens) {
    const Clock::time_point start = Clock::now();
    for (int32_t t : tokens) {
        insert(request_, t);
        enforce_bounds(request_, lim_.request_token_cap, lim_.request_node_cap, false);
    }
    stats_.build_us += elapsed_us(start);
    stats_.request_tokens = request_.history.size();
    stats_.request_nodes = request_.nodes.size();
}

void SuffixPool::push_global(int32_t token) {
    const Clock::time_point start = Clock::now();
    insert(global_, token);
    enforce_bounds(global_, lim_.global_token_cap, lim_.global_node_cap, true);
    stats_.build_us += elapsed_us(start);
    stats_.global_tokens = global_.history.size();
    stats_.global_nodes = global_.nodes.size();
}

void SuffixPool::commit(int32_t token) {
    const Clock::time_point start = Clock::now();
    insert(request_, token);
    enforce_bounds(request_, lim_.request_token_cap, lim_.request_node_cap, false);
    insert(global_, token);
    enforce_bounds(global_, lim_.global_token_cap, lim_.global_node_cap, true);
    stats_.build_us += elapsed_us(start);
    stats_.request_tokens = request_.history.size();
    stats_.request_nodes = request_.nodes.size();
    stats_.global_tokens = global_.history.size();
    stats_.global_nodes = global_.nodes.size();
}

void SuffixPool::commit(const std::vector<int32_t>& tokens) {
    for (int32_t t : tokens) commit(t);
}

void SuffixPool::compact_global() {
    const Clock::time_point start = Clock::now();
    rebuild(global_, global_.history.size() / 2, true);
    stats_.build_us += elapsed_us(start);
    stats_.global_tokens = global_.history.size();
    stats_.global_nodes = global_.nodes.size();
}

void SuffixPool::clear_global() {
    global_ = Tree{};
    stats_.global_tokens = 0;
    stats_.global_nodes = 1;
}

int64_t SuffixPool::walk(const Tree& tree, const std::vector<int32_t>& context, size_t length) const {
    uint32_t node = 0;
    const size_t begin = context.size() - length;
    for (size_t i = begin; i < context.size(); ++i) {
        const uint32_t* next = tree.nodes[node].find(context[i]);
        if (!next) return -1;
        node = *next;
    }
    return static_cast<int64_t>(node);
}

uint32_t SuffixPool::match_length(TreeSource source, const std::vector<int32_t>& context) const {
    const Tree& tree = source == TreeSource::kGlobal ? global_ : request_;
    if (tree.nodes.size() <= 1 || context.empty()) return 0;
    const size_t limit = std::min<size_t>(context.size(), lim_.max_depth);
    for (size_t m = limit; m > 0; --m) {
        const int64_t node = walk(tree, context, m);
        // `follows == 0` means the context only ever occurred at the end of the history: no continuation.
        if (node >= 0 && tree.nodes[static_cast<size_t>(node)].follows > 0) return static_cast<uint32_t>(m);
    }
    return 0;
}

DraftTree SuffixPool::draft_tree(TreeSource source, const std::vector<int32_t>& context,
                                 const DraftLimits& limits) const {
    DraftTree out;
    out.source = source;
    const Tree& tree = source == TreeSource::kGlobal ? global_ : request_;
    if (limits.max_spec_tokens == 0 || tree.nodes.size() <= 1) return out;
    const uint32_t matched = match_length(source, context);
    if (matched == 0) return out;
    const int64_t start = walk(tree, context, matched);
    if (start < 0) return out;
    out.match_length = matched;

    const uint32_t depth_cap = limits.max_depth == 0 ? 1 : limits.max_depth;
    std::priority_queue<Item> queue;
    // Enqueue the best `max_branch` children of `node`, continuing the path with probability `base`.
    auto expand = [&](uint32_t node, int32_t out_parent, double base, uint32_t depth) {
        const Node& pnode = tree.nodes[node];
        if (pnode.follows == 0 || depth >= depth_cap) return;
        std::vector<std::pair<uint32_t, int32_t>> kids;  // (edge count, token)
        pnode.children(kids, tree.nodes);
        std::sort(kids.begin(), kids.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        const size_t take = limits.max_branch == 0 ? kids.size() : std::min<size_t>(kids.size(), limits.max_branch);
        for (size_t i = 0; i < take; ++i) {
            const double prob = static_cast<double>(kids[i].first) / static_cast<double>(pnode.follows);
            const double score = base * prob;
            if (score < limits.min_score) continue;
            const uint32_t* child = pnode.find(kids[i].second);
            if (!child) continue;
            queue.push({score, *child, out_parent, kids[i].second, depth + 1, prob});
        }
    };
    expand(static_cast<uint32_t>(start), -1, 1.0, 0);
    while (!queue.empty() && out.nodes.size() < limits.max_spec_tokens) {
        const Item it = queue.top();
        queue.pop();
        out.nodes.push_back({it.token, it.parent, it.depth, it.prob, it.score});
        out.score += it.score;
        if (out.nodes.size() < limits.max_spec_tokens)
            expand(it.node, static_cast<int32_t>(out.nodes.size() - 1), it.score, it.depth);
    }
    return out;
}

DraftTree SuffixPool::draft(const std::vector<int32_t>& context, const DraftLimits& limits) const {
    ++stats_.draft_calls;
    DraftTree per_request = draft_tree(TreeSource::kPerRequest, context, limits);
    DraftTree global = draft_tree(TreeSource::kGlobal, context, limits);
    // Per-request tree wins ties (it cannot leak a different request's habits).
    if (global.score > per_request.score + 1e-12) return global;
    return per_request;
}

DraftTree SuffixPool::draft(const DraftLimits& limits) const { return draft(request_.history, limits); }

std::vector<int32_t> DraftTree::best_chain() const {
    std::vector<int32_t> chain;
    if (nodes.empty()) return chain;
    std::vector<int32_t> best(nodes.size(), -1);  // parent -> best child index
    int32_t root = -1;
    for (size_t i = 0; i < nodes.size(); ++i) {
        const int32_t parent = nodes[i].parent;
        if (parent < 0) {
            if (root < 0 || nodes[i].score > nodes[static_cast<size_t>(root)].score) root = static_cast<int32_t>(i);
            continue;
        }
        int32_t& b = best[static_cast<size_t>(parent)];
        if (b < 0 || nodes[i].score > nodes[static_cast<size_t>(b)].score) b = static_cast<int32_t>(i);
    }
    for (int32_t cur = root; cur >= 0; cur = best[static_cast<size_t>(cur)]) chain.push_back(nodes[static_cast<size_t>(cur)].token);
    return chain;
}

}  // namespace vegajet::sfx