// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/spine/spec_cascade.hpp"

#include <algorithm>
#include <cmath>

namespace vegajet::spine {

SuffixTrie::SuffixTrie(size_t max_ngram, size_t max_entries)
    : max_ngram_(std::max<size_t>(1, max_ngram)),
      max_entries_(std::max<size_t>(64, max_entries)) {}

uint64_t SuffixTrie::hash_span(std::span<const int32_t> s) {
    // FNV-1a 64-bit over token IDs + length salt.
    uint64_t h = 14695981039346656037ULL ^ (static_cast<uint64_t>(s.size()) * 0x9e3779b97f4a7c15ULL);
    for (int32_t tok : s) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(tok));
        h *= 1099511628211ULL;
    }
    return h;
}

void SuffixTrie::clear() { next_map_.clear(); }

void SuffixTrie::ingest(std::span<const int32_t> tokens) {
    if (tokens.size() < 2) return;
    for (size_t pos = 1; pos < tokens.size(); ++pos) {
        const int32_t next_tok = tokens[pos];
        const size_t max_len = std::min(max_ngram_, pos);
        for (size_t len = 1; len <= max_len; ++len) {
            if (next_map_.size() >= max_entries_) {
                // Bounded memory: stop adding new n-grams once cap reached, still update existing.
                const uint64_t h = hash_span(tokens.subspan(pos - len, len));
                auto it = next_map_.find(h);
                if (it != next_map_.end()) {
                    it->second.next_token = next_tok;
                    it->second.hits += 1;
                }
                continue;
            }
            const uint64_t h = hash_span(tokens.subspan(pos - len, len));
            auto& entry = next_map_[h];
            entry.next_token = next_tok;
            entry.hits += 1;
        }
    }
}

std::vector<int32_t> SuffixTrie::propose(
    std::span<const int32_t> context,
    size_t max_draft) const {
    std::vector<int32_t> out;
    if (context.empty() || max_draft == 0 || next_map_.empty()) return out;

    // Rolling scratch buffer holding tail of context + proposed draft tokens.
    const size_t keep = std::min(context.size(), max_ngram_);
    std::vector<int32_t> window(context.end() - static_cast<std::ptrdiff_t>(keep), context.end());
    window.reserve(keep + max_draft);
    out.reserve(max_draft);

    for (size_t step = 0; step < max_draft; ++step) {
        bool found = false;
        int32_t predicted = 0;
        const size_t max_len = std::min(max_ngram_, window.size());
        for (size_t len = max_len; len >= 1; --len) {
            const uint64_t h = hash_span(std::span<const int32_t>(window).subspan(window.size() - len, len));
            auto it = next_map_.find(h);
            if (it != next_map_.end()) {
                predicted = it->second.next_token;
                found = true;
                break;
            }
        }
        if (!found) break;
        out.push_back(predicted);
        window.push_back(predicted);
    }
    return out;
}

std::vector<int32_t> prune_specfit_branch(
    std::span<const SpecCandidate> branch,
    float min_prob_hot,
    float min_prob_cold) {
    std::vector<int32_t> kept;
    kept.reserve(branch.size());
    for (const auto& c : branch) {
        const float prob = std::exp(c.logprob);
        const float gate = c.expert_hot_in_vram ? min_prob_hot : min_prob_cold;
        if (prob < gate) break;
        kept.push_back(c.token_id);
    }
    return kept;
}

}  // namespace vegajet::spine
