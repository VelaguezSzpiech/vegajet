// SPDX-License-Identifier: AGPL-3.0-only
// VJ_Q4_HEAD_SPLIT: card 1 computes the attention heads of one K/V head for some chats. Chats lie in three classes along the rows of a step:
// Low (card 1 has K/V head 0 instead of card 0), Both (as before) and High (card 1 has head 1 instead of card 2). The sum of the parts
// 0 + a + b keeps its bits, whichever card holds a part. Set at startup: weights and memory on card 1. 1 = on, 0 = off, changeable between steps.
// VJ_Q4_HEAD_MID: size of the classes Low and High in percent of the chats (33).
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>
namespace vegajet::q4 {
inline bool heads_provisioned() {
    static const bool have = std::getenv("VJ_Q4_HEAD_SPLIT") != nullptr;
    return have;
}
inline bool heads_enabled() {
    const char* e = heads_provisioned() ? std::getenv("VJ_Q4_HEAD_SPLIT") : nullptr;
    return e && std::atoi(e) == 1;
}
// Which card has valid rows of a chat's moving head. Every step reads rows 0 .. p-1 and writes from p on, at one of the two places. Rows that
// the other place has not seen are copied before the step: copy(chat, high, to_middle, from, to).
struct HeadPlan {
    enum Class : uint8_t { None, Low, Both, High };
    struct Chat { Class cls = None; uint32_t home = 0, mid = 0; };  // rows 0 .. home-1 are valid on card 0 or 2, rows 0 .. mid-1 on card 1
    std::vector<Chat> chats;
    uint32_t planned = 0, low = 0, both = 0;  // chats of the last plan
    uint64_t steps = 0, last_plan = 0, plans = 0, split = 0, refused = 0, moved = 0;
    static uint32_t outer(uint32_t n) {
        const char* e = std::getenv("VJ_Q4_HEAD_MID");
        const uint32_t p = e && *e ? std::min(50u, uint32_t(std::max(0, std::atoi(e)))) : 33u;
        return std::min(n / 2u, std::max(1u, (n * p + 50u) / 100u));
    }
    static bool moves(Class c) { return c == Low || c == High; }
    void replaced(uint32_t sid) { if (sid < chats.size()) chats[sid].home = ~0u, chats[sid].mid = 0; }  // the caches of cards 0 and 2 were written from outside
    template<class Copy> void bring(uint32_t sid, bool to_middle, uint32_t rows, Copy&& copy) {
        Chat& c = chats[sid];
        uint32_t& here = to_middle ? c.mid : c.home;
        const uint32_t end = std::min(rows, to_middle ? c.home : c.mid);
        if (!moves(c.cls) || here >= end || end == ~0u) return;
        copy(sid, c.cls == High, to_middle, here, end);
        moved += end - here;
        here = end;
    }
    template<class Copy> void assign(const std::vector<uint32_t>& order, Copy&& copy) {
        const uint32_t n = uint32_t(order.size()), a = outer(n);
        for (uint32_t i = 0; i < n; ++i) {
            const Class to = i < a ? Low : i < n - a ? Both : High;
            Chat& c = chats[order[i]];
            if (c.cls == to) continue;
            bring(order[i], false, ~0u, copy);
            c.cls = to, c.mid = 0;
        }
        planned = n, low = a, both = n - 2u * a, last_plan = steps, ++plans;
    }
    // Rows sorted by class, as planned. cut: first row of Both, first row of High.
    bool ordered(const std::vector<uint32_t>& order, const std::vector<uint32_t>& starts, uint32_t (&cut)[2]) const {
        const uint32_t n = uint32_t(order.size());
        if (n != planned) return false;
        for (uint32_t i = 0; i < n; ++i) if (chats[order[i]].cls != (i < low ? Low : i < low + both ? Both : High)) return false;
        cut[0] = starts[low], cut[1] = starts[low + both];
        return true;
    }
    // One step of chats order[i] with rows starts[i] .. starts[i+1]-1 at consecutive positions. True: card 1 takes its part, cut is set.
    template<class Copy> bool step(bool want, const std::vector<uint32_t>& order, const std::vector<uint32_t>& starts, const std::vector<uint32_t>& pos, uint32_t (&cut)[2], Copy&& copy) {
        ++steps;
        bool on = want && order.size() >= 3u;
        for (size_t i = 0; on && i < order.size(); ++i) for (size_t j = 0; j < i; ++j) if (order[i] == order[j]) on = false;  // a chat in two places
        if (on && !ordered(order, starts, cut)) {
            // New chats or another order: a new plan moves whole heads (about 0.5 GB a chat), so not again and again.
            if (!plans || steps - last_plan >= 64u) assign(order, copy);
            on = ordered(order, starts, cut);
        }
        if (want && !on) ++refused;
        split += on;
        for (size_t i = 0; i < order.size(); ++i) {
            const uint32_t sid = order[i], p = pos[starts[i]], end = pos[starts[i + 1] - 1u] + 1u;
            Chat& c = chats[sid];
            const bool there = on && moves(c.cls);
            bring(sid, there, p, copy);
            (there ? c.mid : c.home) = end;
            uint32_t& other = there ? c.home : c.mid;
            other = std::min(other, p);
        }
        return on;
    }
};
}  // namespace vegajet::q4
