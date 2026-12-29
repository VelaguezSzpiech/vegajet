// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace vegajet::spine {

// 0 ms CPU SuffixTrie exact-match draft cascade for coding/tool/JSON loops.
class SuffixTrie {
public:
    explicit SuffixTrie(size_t max_ngram = 16, size_t max_entries = 65536);

    void ingest(std::span<const int32_t> tokens);
    void clear();

    // Propose up to max_draft continuation tokens matching the longest suffix of context.
    std::vector<int32_t> propose(
        std::span<const int32_t> context,
        size_t max_draft = 8) const;

    size_t size() const { return next_map_.size(); }

private:
    size_t max_ngram_;
    size_t max_entries_;
    // Hash of n-gram suffix -> predicted next token + hit count.
    struct Entry {
        int32_t next_token = 0;
        uint32_t hits = 0;
    };
    std::unordered_map<uint64_t, Entry> next_map_;

    static uint64_t hash_span(std::span<const int32_t> s);
};

// SpecFit cache-residency subtree pruner (avoids cold host-offloaded expert rollbacks).
struct SpecCandidate {
    int32_t token_id = 0;
    float logprob = 0.0f;
    bool expert_hot_in_vram = true;
};

std::vector<int32_t> prune_specfit_branch(
    std::span<const SpecCandidate> branch,
    float min_prob_hot = 0.15f,
    float min_prob_cold = 0.65f);

}  // namespace vegajet::spine
