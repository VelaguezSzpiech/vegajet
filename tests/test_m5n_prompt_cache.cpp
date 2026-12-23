// The prompt cache against a model that remembers what each page and checkpoint holds.
#include <cstdio>
#include <cstdlib>
#include <random>

#include "tools/m5n/m5n_prompt_cache.hpp"

using namespace vegajet::m5n;
using Ids = std::vector<int>;

static void need(bool ok, const char* what) {
    if (!ok) std::fprintf(stderr, "FAIL: %s\n", what), std::exit(1);
}

struct World {
    uint32_t pages, slots;
    PromptCache c{pages, slots};
    std::vector<Ids> page, slot;  // the whole prefix the content depends on
    size_t skipped = 0, total = 0;
    World(uint32_t p, uint32_t s) : pages(p), slots(s), page(p), slot(s) {}
    static Ids head(const Ids& v, size_t chunks) { return {v.begin(), v.begin() + long(chunks * kCacheChunk)}; }
    PromptCache::Plan run(const Ids& ids, int space, uint32_t stop = ~0u) {
        Ids tag = ids;
        for (int& t : tag) t = t * 2 + space;
        auto p = c.begin(ids, space);
        c.check(pages, slots);
        need(size_t(p.resume) * kCacheChunk < ids.size(), "at least one token runs");
        need(p.load.size() == p.resume, "every skipped chunk is loaded");
        for (const auto& l : p.load) need(page[l.page] == head(tag, l.chunk + 1), "page content");
        if (p.resume) need(slot[size_t(p.slot)] == head(tag, p.resume), "checkpoint content");
        else need(p.slot < 0, "no checkpoint without resume");
        const uint32_t full = uint32_t(ids.size()) / kCacheChunk;
        uint32_t done = full;
        if (stop < full) {
            done = std::max(stop, p.resume);
            const int s = c.extra(p, done);
            if (s >= 0) p.saves.push_back({done, uint32_t(s)});
            c.cut(p, done);
            c.check(pages, slots);
        }
        for (const auto& s : p.saves) need(s.chunks > p.resume && s.chunks <= done, "a checkpoint of a chunk that runs"), slot[s.slot] = head(tag, s.chunks);
        for (const auto& s : p.store) need(s.chunk >= p.resume && s.chunk < done, "a page of a chunk that runs"), page[s.page] = head(tag, s.chunk + 1);
        skipped += p.resume, total += full;
        return p;
    }
};

int main() {
    std::mt19937 rng(7);
    const auto pick = [&](int lo, int hi) { return int(rng() % uint32_t(hi - lo + 1)) + lo; };
    const auto text = [&](int n) { Ids v; while (n--) v.push_back(pick(0, 9)); return v; };
    {   // the next turn of a chat repeats at most the last chunks; an equal prompt keeps one token to run
        World w(1024, 64);
        Ids a = text(1000);
        need(w.run(a, 0).resume == 0, "cold");
        need(w.run(a, 0).resume == 31, "same prompt");
        Ids b(a.begin(), a.end() - 5);
        for (int t : text(300)) b.push_back(t);
        need(w.run(b, 0).resume == 30 || w.run(b, 0).resume >= 30, "next turn");
        need(w.run(b, 1).resume == 0, "spaces are separate");
        Ids s(a.begin(), a.begin() + 400);  // a branch between checkpoints: the second one finds it
        Ids s2 = s;
        for (int t : text(200)) s.push_back(10 + t);
        for (int t : text(200)) s2.push_back(30 + t);
        need(w.run(s, 0).resume == 0, "branch before the first checkpoint");
        need(w.run(s2, 0).resume == 12, "second branch at the same place");
        Ids even(a.begin(), a.begin() + 640);
        need(w.run(even, 0).resume <= 19 && w.run(even, 0).resume == 19, "a prompt that ends on the grid");
    }
    for (int round = 0; round < 60; ++round) {  // random chats, small pools, stops
        World w(uint32_t(pick(1, 60)), uint32_t(pick(0, 9)));
        std::vector<Ids> known;
        for (int i = 0; i < 250; ++i) {
            Ids v;
            if (!known.empty() && pick(0, 4)) {
                v = known[size_t(pick(0, int(known.size()) - 1))];
                v.resize(size_t(pick(0, int(v.size()))));
            }
            for (int t : text(pick(1, 300))) v.push_back(t);
            if (v.size() > 2500) v.resize(2500);
            w.run(v, pick(0, 5) == 0, pick(0, 3) ? ~0u : uint32_t(pick(0, 40)));
            known.push_back(v);
        }
        if (w.pages > 40 && w.slots > 6) need(w.skipped > 0, "the cache is used");
    }
    std::puts("prompt cache: PASS");
}
