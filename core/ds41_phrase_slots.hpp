// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "core/suffix_trie.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace vegajet::phrase {

// Host proposal only. The target still consumes one *real* vocabulary ID per row.
constexpr uint32_t slots = 5, max_draft = 11, max_phrase = 3;
struct Pack {
    std::array<int32_t, max_draft> ids{};
    std::array<uint8_t, slots> lengths{};
    uint32_t n = 0;
};

inline uint32_t budget(uint32_t pos, uint32_t capacity, uint32_t room, uint32_t rows) {
    if (pos >= capacity || rows < 6) return 0;
    return std::min({max_draft, room, rows - 1, capacity - pos - 1});
}

// Each slot can absorb a unique continuation of its exact proposed prefix.
// Markov outputs are depth-specific: never slide a later ID past an insertion.
// In particular, keep the entire selected neural prefix or decline the plan.
template<class Valid>
Pack expand(const sfx::SuffixIndex& index, const int32_t* neural, const float* confidence,
            uint32_t k, uint32_t cap, Valid valid) {
    if (!k || k > slots || cap > max_draft || cap < k + 2) return {};
    // Screening heuristic, NOT a proof of calibration. Avoid paying a wide
    // verify for a tail behind an unlikely neural prefix.
    double reach = 1;
    for (uint32_t j = 0; j < k; ++j) {
        if (!valid(neural[j]) || !(confidence[j] >= 0 && confidence[j] <= 1)) return {};
        reach *= confidence[j];
    }
    // Maximize predicted additional tokens minus the price of extra rows.
    // Conservative prior: .90 conditional survival per unique copied edge;
    // ~.31 tokens/row at .135 tok/ms and 2.25 ms/row (TP3 M6..12).
    // Marginals decrease, so stop at the first unprofitable extension.
    uint32_t priced = k;
    while (priced < cap && (reach *= .90) > .31) ++priced;
    if (priced < k + 2) return {};
    cap = priced;
    Pack p;
    std::vector<int32_t> prefix;
    prefix.reserve(cap);
    for (auto& len : p.lengths) {
        if (p.n == cap) break;
        if (p.n < k) {
            p.ids[p.n] = neural[p.n];
            prefix.push_back(p.ids[p.n++]);
            ++len;
        }
        if (p.n == cap) break;
        // Re-anchor each phrase, including after a prior occurrence runs out.
        if (index.longest_match_after(prefix).length >= 4) {
            const auto tail = index.draft_after(prefix, std::min(max_phrase - len, cap - p.n));
            const auto degree = index.continuation_degrees_after(prefix, tail);
            for (size_t j = 0; j < degree.size() && j < tail.size(); ++j) {
                if (degree[j] != 1 || !valid(tail[j]) || (p.n < k && neural[p.n] != tail[j])) break;
                p.ids[p.n++] = tail[j];
                prefix.push_back(tail[j]);
                ++len;
            }
        }
        if (!len) break;
    }
    return p.n >= k + 2 ? p : Pack{};
}

// One engine, single-replica lease only. No KV, logits, tokenizer strings,
// disk writes or cross-engine keys. This opt-in retains token IDs in RAM
// separately from prefix KV capture. Never publish from speculative history.
class Bank {
    static constexpr size_t max_prompt = 4096, max_output = 512;
    struct Entry {
        uint64_t generation = 0;
        size_t prompt = 0, end = 0;
        std::array<int32_t, max_prompt + max_output> ids{};
    };
    std::array<Entry, 8> entries_{};
    size_t cursor_ = 0;
public:
    using Tokens = std::vector<int32_t>;
    void publish(const Tokens& prompt, const Tokens& history, size_t emitted, uint64_t generation) {
        if (!generation || prompt.empty() || prompt.size() > max_prompt || emitted < 3 ||
            history.size() < prompt.size() || history.size() - prompt.size() != emitted ||
            !std::equal(prompt.begin(), prompt.end(), history.begin())) return;
        auto& e = entries_[cursor_++ % entries_.size()];
        e = {}; // do not retain the tail of an evicted, longer entry
        e.prompt = prompt.size();
        e.end = e.prompt + std::min(max_output, emitted);
        std::copy_n(history.begin(), e.end, e.ids.begin());
        e.generation = generation;
    }

    // Check *all* committed IDs including the actual root/bonus, not just
    // the prompt hash. A divergence immediately invalidates that continuation.
    template<class Valid>
    Pack propose(const Tokens& history, size_t prompt, uint32_t pos, uint64_t generation,
                 uint32_t cap, Valid valid) const {
        if (cap < 2 || cap > max_draft || pos < prompt || history.size() != size_t(pos) + 1) return {};
        const Entry* hit = nullptr;
        for (const auto& e : entries_) {
            if (e.prompt == prompt && e.end > history.size() && e.generation < generation &&
                (!hit || hit->generation < e.generation) &&
                std::equal(history.begin(), history.end(), e.ids.begin())) hit = &e;
        }
        if (!hit) return {};
        Pack p;
        const size_t count = std::min<size_t>(cap, hit->end - history.size());
        if (count < 2) return {};
        for (auto& len : p.lengths) {
            while (p.n < count && len < max_phrase) {
                const int32_t id = hit->ids[history.size() + p.n];
                if (!valid(id)) return {};
                p.ids[p.n++] = id;
                ++len;
            }
        }
        return p;
    }
};
static_assert(sizeof(Bank) < 150000);

} // namespace vegajet::phrase
