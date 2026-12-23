// SPDX-License-Identifier: AGPL-3.0-only
// Which parts of earlier prompts are kept, and where a new prompt can go on. No device code here (tests/test_m5n_prompt_cache.cpp).
//
// Prompts are cut on the fixed grid of the prefill chunks (32 tokens). Every full chunk is a node of a tree; its attention rows
// lie in one page of the pool. Some nodes also hold a checkpoint of the recurrent state behind their last token. A prompt goes on
// from its deepest node with a checkpoint. All chunks behind it run on the same grid as without the cache, so the result is the same
// to the last bit. Only prompts are kept, never the rows of decode steps, whose sums may differ in the last bits.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace vegajet::m5n {

inline constexpr uint32_t kCacheChunk = 32;       // tokens of a node
inline constexpr uint32_t kCacheEvery = 16;       // a checkpoint every so many chunks
inline constexpr uint32_t kCacheTail = 16;        // tokens a chat template may change at the end of a prompt

class PromptCache {
public:
    struct Copy { uint32_t chunk, page; };   // the rows of chunk `chunk` of the prompt <-> page `page`
    struct Save { uint32_t chunks, slot; };  // the state after `chunks` chunks -> checkpoint `slot`
    struct Plan {
        uint32_t resume = 0;   // chunks that need no work
        uint32_t matched = 0;  // chunks known from earlier prompts
        int slot = -1;         // the checkpoint to go on from
        std::vector<Copy> load, store;
        std::vector<Save> saves;  // ascending
        std::vector<int> path;    // the nodes of the prompt
    };

    PromptCache() = default;
    PromptCache(uint32_t pages, uint32_t slots) {
        for (uint32_t i = pages; i--;) free_pages_.push_back(i);
        for (uint32_t i = slots; i--;) free_slots_.push_back(i);
    }

    // `space` separates prompts whose stored rows differ (with or without the draft block). The caller runs the plan before the next call.
    Plan begin(const std::vector<int>& ids, int space) {
        Plan p;
        if (ids.empty()) return p;
        ++clock_;
        const uint32_t n = uint32_t(ids.size()), full = n / kCacheChunk, usable = (n - 1) / kCacheChunk;  // one token must run
        int at = -1 - space;
        for (uint32_t i = 0; i < full; ++i) {
            const auto it = kids_.find(key(at, ids, i));
            if (it == kids_.end()) break;
            touch(at = it->second);
            p.path.push_back(at);
        }
        p.matched = uint32_t(p.path.size());
        for (uint32_t d = std::min(p.matched, usable); d; --d)
            if (nodes_[size_t(p.path[d - 1])].slot >= 0) {
                p.resume = d, p.slot = nodes_[size_t(p.path[d - 1])].slot;
                touch_slot(p.path[d - 1]);
                break;
            }
        for (uint32_t i = 0; i < p.resume; ++i) p.load.push_back({i, nodes_[size_t(p.path[i])].page});
        for (uint32_t i = p.matched; i < full; ++i) {
            const int page = take_page();
            if (page < 0) break;
            const Key k = key(at, ids, i);
            at = add(k, uint32_t(page), i);
            p.path.push_back(at);
            p.store.push_back({i, uint32_t(page)});
        }
        // The most useful checkpoints first, in case there is no room for all.
        std::vector<uint32_t> want{usable, n > kCacheTail ? (n - 1 - kCacheTail) / kCacheChunk : 0, std::min(p.matched, usable)};
        for (uint32_t d = kCacheEvery; d <= usable; d += kCacheEvery) want.push_back(d);
        for (uint32_t d : want) {
            if (d <= p.resume || d > p.path.size() || nodes_[size_t(p.path[d - 1])].slot >= 0) continue;
            const int slot = take_slot();
            if (slot < 0) break;
            give_slot(p.path[d - 1], slot);
            p.saves.push_back({d, uint32_t(slot)});
        }
        std::sort(p.saves.begin(), p.saves.end(), [](const Save& a, const Save& b) { return a.chunks < b.chunks; });
        return p;
    }

    // The prompt was stopped after `done` chunks: forget what was not computed.
    void cut(Plan& p, uint32_t done) {
        for (const Save& s : p.saves)
            if (s.chunks > done) drop_slot(p.path[s.chunks - 1]);
        std::erase_if(p.saves, [&](const Save& s) { return s.chunks > done; });
        while (!p.store.empty() && p.store.back().chunk >= done) {
            remove(p.path[p.store.back().chunk]);
            p.store.pop_back();
        }
        p.path.resize(std::min<size_t>(p.path.size(), std::max(done, p.matched)));
    }
    // A checkpoint after `done` chunks of a plan that is being stopped there; -1: none (or there is one already).
    int extra(const Plan& p, uint32_t done) {
        if (!done || done > p.path.size() || nodes_[size_t(p.path[done - 1])].slot >= 0) return -1;
        const int slot = take_slot();
        if (slot >= 0) give_slot(p.path[done - 1], slot);
        return slot;
    }

    size_t nodes() const { return kids_.size(); }
    size_t slots() const { return slot_order_.size(); }
    // Throws if the books do not add up. For tests.
    void check(uint32_t pages, uint32_t slots) const {
        const auto need = [](bool ok) { if (!ok) throw std::logic_error("prompt cache: broken books"); };
        need(kids_.size() == order_.size() && kids_.size() + free_pages_.size() == pages && slot_order_.size() + free_slots_.size() == slots);
        std::set<uint32_t> seen(free_pages_.begin(), free_pages_.end()), used(free_slots_.begin(), free_slots_.end());
        for (const auto& [k, id] : kids_) {
            const Node& v = nodes_[size_t(id)];
            need(v.live && v.key == k && seen.insert(v.page).second && order_.count({v.stamp, ~v.depth, id}));
            if (v.slot >= 0) need(used.insert(uint32_t(v.slot)).second && slot_order_.count({v.slot_stamp, id}));
            if (k.first >= 0) need(nodes_[size_t(k.first)].live && nodes_[size_t(k.first)].stamp >= v.stamp && nodes_[size_t(k.first)].depth + 1 == v.depth);
        }
    }

private:
    using Key = std::pair<int, std::array<int, kCacheChunk>>;  // parent (or the root of a space) and the tokens themselves: no hash to collide
    struct Node { Key key; uint32_t page = 0, depth = 0; int slot = -1; uint64_t stamp = 0, slot_stamp = 0; bool live = false; };

    static Key key(int parent, const std::vector<int>& ids, uint32_t chunk) {
        Key k{parent, {}};
        std::copy_n(ids.begin() + long(size_t(chunk) * kCacheChunk), kCacheChunk, k.second.begin());
        return k;
    }
    int add(const Key& k, uint32_t page, uint32_t depth) {
        int id;
        if (free_nodes_.empty()) id = int(nodes_.size()), nodes_.emplace_back();
        else id = free_nodes_.back(), free_nodes_.pop_back();
        nodes_[size_t(id)] = {k, page, depth, -1, clock_, 0, true};
        kids_.emplace(k, id);
        order_.insert({clock_, ~depth, id});
        return id;
    }
    void touch(int id) {
        Node& v = nodes_[size_t(id)];
        order_.erase({v.stamp, ~v.depth, id});
        v.stamp = clock_;
        order_.insert({v.stamp, ~v.depth, id});
    }
    void remove(int id) {
        Node& v = nodes_[size_t(id)];
        if (v.slot >= 0) drop_slot(id);
        order_.erase({v.stamp, ~v.depth, id});
        kids_.erase(v.key);
        free_pages_.push_back(v.page);
        free_nodes_.push_back(id);
        v.live = false;
    }
    // Oldest first, and the deepest of the same age: a parent is never older than its child, so this is always a leaf.
    // Nothing of the prompt being planned is taken (its age is the current one).
    int take_page() {
        if (free_pages_.empty() && !order_.empty() && std::get<0>(*order_.begin()) < clock_) remove(std::get<2>(*order_.begin()));
        if (free_pages_.empty()) return -1;
        const uint32_t p = free_pages_.back();
        free_pages_.pop_back();
        return int(p);
    }
    int take_slot() {
        if (free_slots_.empty() && !slot_order_.empty() && slot_order_.begin()->first < clock_) drop_slot(slot_order_.begin()->second);
        if (free_slots_.empty()) return -1;
        const uint32_t s = free_slots_.back();
        free_slots_.pop_back();
        return int(s);
    }
    void give_slot(int id, int slot) {
        Node& v = nodes_[size_t(id)];
        v.slot = slot, v.slot_stamp = clock_;
        slot_order_.insert({clock_, id});
    }
    void touch_slot(int id) {
        Node& v = nodes_[size_t(id)];
        slot_order_.erase({v.slot_stamp, id});
        v.slot_stamp = clock_;
        slot_order_.insert({clock_, id});
    }
    void drop_slot(int id) {
        Node& v = nodes_[size_t(id)];
        slot_order_.erase({v.slot_stamp, id});
        free_slots_.push_back(uint32_t(v.slot));
        v.slot = -1;
    }

    std::vector<Node> nodes_;
    std::map<Key, int> kids_;
    std::set<std::tuple<uint64_t, uint32_t, int>> order_;   // age, deepest first, node
    std::set<std::pair<uint64_t, int>> slot_order_;         // age of the checkpoint, node
    std::vector<uint32_t> free_pages_, free_slots_;
    std::vector<int> free_nodes_;
    uint64_t clock_ = 0;
};

}  // namespace vegajet::m5n
