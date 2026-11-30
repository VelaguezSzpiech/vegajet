// SPDX-License-Identifier: AGPL-3.0-only
// SuffixDecoding (arXiv 2411.04975) tree source: a per-request suffix trie over prompt + generated tokens plus a
// bounded global trie over the outputs of all live requests.
//
// What this is
//   * SuffixTrie is a depth-bounded token trie with per-transition counts. Every push adds the token to each
//     active suffix context (length 1 .. max_depth), so a node carries `follows` (times the context was seen
//     followed by any token) and every child edge carries `edge_count`. The paper's D(N) is then a pure
//     division: D(N) = edge_count(child) / follows(parent).
//   * SuffixPool owns two of them. `per_request` receives the prompt and every committed output token of one
//     request; `global` receives committed tokens from every request through a bounded ring. Both trees are
//     memory-bounded (token cap and node cap) and evict by rebuilding from the most recent half of their
//     history, which also caps the amortised update cost (a rebuild of m tokens costs O(m * max_depth)).
//   * draft_tree() extracts an ancestors-closed candidate tree below the longest matching context suffix:
//     best-first by path probability (product of D along the path), branching capped, depth capped and total
//     node count capped by max_spec_tokens. DraftTree::score is the paper's SCORE(T) = sum of node scores and
//     is what the governor compares against tau.
//
// Losslessness: a tree is only a proposal. Verification is unchanged, so nothing here can change the committed
// token stream. The module is pure CPU (no device types, no vegajet_core symbols) and single-threaded by
// design; a caller that shares one global tree across request threads must serialise pool access.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vegajet::sfx {

enum class TreeSource : uint8_t { kPerRequest = 0, kGlobal = 1 };

struct DraftLimits {
    uint32_t max_depth = 16;        // candidate tree depth below the matched context (1 = one token)
    uint32_t max_spec_tokens = 16;  // ancestors-closed node cap (the governor's MAX_SPEC)
    uint32_t max_branch = 2;        // children expanded per node (0 = unlimited)
    double min_score = 0.0;         // prune a node whose path probability is below this
};

struct TreeNode {
    int32_t token = -1;
    int32_t parent = -1;   // index into DraftTree::nodes, -1 = continues the matched context
    uint32_t depth = 0;    // 1-based distance below the matched context
    double prob = 0.0;     // D(N) = count(child) / count(parent)
    double score = 0.0;    // product of prob along the path from the context
};

struct DraftTree {
    TreeSource source = TreeSource::kPerRequest;
    uint32_t match_length = 0;   // context suffix tokens that matched (0 = no draft)
    double score = 0.0;          // SCORE(T) = sum of node scores
    std::vector<TreeNode> nodes; // parents strictly precede children

    bool empty() const { return nodes.empty(); }
    // Greedy best path through the tree (highest score at each level), root first.
    std::vector<int32_t> best_chain() const;
};

struct PoolLimits {
    // Bound on the context suffix that may be matched. The trie stores kTreeHeadroom extra continuation levels
    // beyond it, so a maximum-depth match can still be expanded into a full draft tree.
    uint32_t max_depth = 24;  // same default as spec::SuffixTree::max_depth
    // Hard memory bound of the per-request tree; on overflow the oldest half is dropped and the tree rebuilt.
    uint32_t request_token_cap = 1u << 20;
    uint32_t request_node_cap = 1u << 20;
    // Hard memory bound of the cross-request tree (plan default ~1 M tokens, 1-4 M in the paper).
    uint32_t global_token_cap = 1u << 20;
    uint32_t global_node_cap = 1u << 21;
};

struct PoolStats {
    uint64_t request_tokens = 0;  // tokens currently in the per-request tree
    uint64_t request_nodes = 0;   // nodes currently in the per-request tree
    uint64_t global_tokens = 0;   // tokens currently in the global ring/tree
    uint64_t global_nodes = 0;
    uint64_t request_compactions = 0;
    uint64_t global_compactions = 0;
    uint64_t request_evicted = 0;  // tokens dropped by per-request eviction
    uint64_t global_evicted = 0;
    mutable uint64_t draft_calls = 0;  // extraction is const but counted for diagnostics
    uint64_t build_us = 0;  // cumulative wall time spent inserting / compacting
};

class SuffixPool {
public:
    explicit SuffixPool(PoolLimits limits = PoolLimits());

    // Per-request tree.
    void begin_request();  // drop the previous request's tree (global tree survives)
    void push(int32_t token);
    void extend(const std::vector<int32_t>& tokens);
    // Global tree only (a request that is not part of the live set can feed the shared tree this way).
    void push_global(int32_t token);
    // Both trees: call once per committed token (prompt prefill and accepted drafts).
    void commit(int32_t token);
    void commit(const std::vector<int32_t>& tokens);

    // Longest suffix of `context` that occurred earlier with at least one continuation (0 if none).
    uint32_t match_length(TreeSource source, const std::vector<int32_t>& context) const;
    // Candidate tree below that match. Empty when the trees offer no continuation.
    DraftTree draft_tree(TreeSource source, const std::vector<int32_t>& context, const DraftLimits& limits) const;
    // Both trees; the higher SCORE(T) wins, the per-request tree wins a tie (plan risk mitigation).
    DraftTree draft(const std::vector<int32_t>& context, const DraftLimits& limits) const;
    // Same with the per-request history tail as context.
    DraftTree draft(const DraftLimits& limits) const;

    // Force a compaction of the global tree (keeps the most recent half of the ring).
    void compact_global();
    void clear_global();

    const std::vector<int32_t>& request_history() const { return request_.history; }
    const std::vector<int32_t>& global_history() const { return global_.history; }
    // Internal trie depth: max_depth + kTreeHeadroom. Exposed for tests that count D(N) independently.
    uint32_t store_depth() const { return store_depth_; }
    const PoolLimits& limits() const { return lim_; }
    const PoolStats& stats() const { return stats_; }

private:
    // A node's children stay in a sorted vector while the branch is small; the few high-fan-out nodes (the
    // root and the first levels) promote to a hash map. This keeps a fresh-text trie at a few tens of bytes per
    // node instead of an unordered_map per node, which is what makes the token/node caps meaningful.
    struct Node {
        static constexpr size_t kSmallBranch = 16;
        std::vector<std::pair<int32_t, uint32_t>> small;  // sorted by token
        std::unique_ptr<std::unordered_map<int32_t, uint32_t>> big;
        uint32_t follows = 0;     // times this context was followed by any token
        uint32_t edge_count = 0;  // times this node's incoming edge was taken

        const uint32_t* find(int32_t token) const {
            if (big) {
                auto it = big->find(token);
                return it == big->end() ? nullptr : &it->second;
            }
            auto it = std::lower_bound(small.begin(), small.end(), token,
                                       [](const std::pair<int32_t, uint32_t>& e, int32_t t) { return e.first < t; });
            return (it != small.end() && it->first == token) ? &it->second : nullptr;
        }
        uint32_t* find(int32_t token) {
            return const_cast<uint32_t*>(static_cast<const Node*>(this)->find(token));
        }
        void add(int32_t token, uint32_t child) {
            if (big) {
                (*big)[token] = child;
                return;
            }
            auto it = std::lower_bound(small.begin(), small.end(), token,
                                       [](const std::pair<int32_t, uint32_t>& e, int32_t t) { return e.first < t; });
            small.insert(it, {token, child});
            if (small.size() > kSmallBranch) {
                big = std::make_unique<std::unordered_map<int32_t, uint32_t>>();
                big->reserve(small.size() * 2);
                for (const auto& e : small) (*big)[e.first] = e.second;
                small.clear();
                small.shrink_to_fit();
            }
        }
        // (edge count, token) of every child; order is unspecified.
        void children(std::vector<std::pair<uint32_t, int32_t>>& out, const std::vector<Node>& all) const {
            out.clear();
            out.reserve(big ? big->size() : small.size());
            if (big) {
                for (const auto& kv : *big) out.emplace_back(all[kv.second].edge_count, kv.first);
            } else {
                for (const auto& kv : small) out.emplace_back(all[kv.second].edge_count, kv.first);
            }
        }
    };
    struct Tree {
        std::vector<Node> nodes;
        std::vector<int32_t> history;
        std::vector<uint32_t> path;  // path[d] = node of the suffix of length d ending at the last token
        Tree() {
            nodes.emplace_back();
            path.push_back(0);
        }
    };

    void insert(Tree& tree, int32_t token);
    void enforce_bounds(Tree& tree, uint32_t token_cap, uint32_t node_cap, bool global);
    void rebuild(Tree& tree, size_t keep_tokens, bool global);
    int64_t walk(const Tree& tree, const std::vector<int32_t>& context, size_t length) const;

    static constexpr uint32_t kTreeHeadroom = 16;  // continuation levels above max_depth
    PoolLimits lim_;
    uint32_t store_depth_ = 0;
    Tree request_, global_;
    PoolStats stats_;
};

}  // namespace vegajet::sfx