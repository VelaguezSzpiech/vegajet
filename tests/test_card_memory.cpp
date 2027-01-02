// SPDX-License-Identifier: AGPL-3.0-only
#include "core/card_memory.hpp"
#include <cstdlib>
#include <random>
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); std::exit(1); } } while (0)
using vegajet::planning::CardMemory;
template<class E, class F> static bool throws(F f) { try { f(); } catch (const E&) { return true; } return false; }
int main() {
    {   // own buffers are rounded one by one, one number stands for all cards
        CardMemory m({100000, 50000}); m.add("weights", {5000, 1}); m.add("state", {4096}); m.driver({10}, false);
        const auto r = m.plan();
        CHECK(r.fits && r.total[0] == 8192 + 4096 + 4096 && r.total[1] == 3 * 4096 && r.left[0] == 100000 - r.total[0]);
        CHECK(m.table(r).find("ASSUMED") != std::string::npos);
    }
    {   // the pool is paid as a whole, its blocks must fit into it with their alignment
        CardMemory m({1 << 20}); const int p = m.pool("arena", {1024}, 256); m.add("a", {257}, p); m.add("b", {512}, p);
        CHECK(m.plan().fits && m.plan().total[0] == 4096);
        m.add("c", {1}, p); const auto r = m.plan();
        CHECK(!r.fits && r.refuse.size() == 1 && r.refuse[0].find("arena") != std::string::npos && m.table(r).find("DOES NOT FIT") != std::string::npos);
    }
    {   // the tightest card decides; the minimum of a later block is kept free
        CardMemory m({40960, 81920}); m.elastic("slots", {4096}, 1, 100); m.elastic("cache", {8192}, 2, 9);
        const auto r = m.plan(); CHECK(r.fits && r.units[0] == 6 && r.units[1] == 2 && r.left[0] == 0);
    }
    { CardMemory m({4096}); m.elastic("slots", {4096}, 2, 5); const auto r = m.plan(); CHECK(!r.fits && r.units[0] == 2 && r.left[0] == 0); }
    {   // no unit too many and none too few, against counting up one by one
        std::mt19937 g(7);
        for (int k = 0; k < 3000; ++k) {
            const uint64_t lim = 4096ull * (1 + g() % 500), used = g() % 900000, unit = 1 + g() % 40000; const uint32_t max = 1 + g() % 200;
            CardMemory m({lim}); m.add("x", {used}); m.elastic("e", {unit}, 0, max); const auto r = m.plan();
            const auto up = [](uint64_t x) { return (x + 4095) / 4096 * 4096; };
            CHECK(r.fits == (up(used) <= lim)); if (!r.fits) continue;
            uint32_t n = 0; while (n < max && up(used) + up(unit * (n + 1)) <= lim) ++n;
            CHECK(r.units[0] == n && r.total[0] == up(used) + up(unit * n));
        }
    }
    CHECK(throws<std::invalid_argument>([] { CardMemory m({1, 2}); m.add("x", {1, 2, 3}); }));
    CHECK(throws<std::invalid_argument>([] { CardMemory m({1}); m.add("x", {1}, 0); }));
    CHECK(throws<std::invalid_argument>([] { CardMemory m({1}); m.elastic("x", {1}, 3, 2); }));
    CHECK(throws<std::overflow_error>([] { CardMemory m({1}); m.add("x", {~0ull}); (void)m.plan(); }));
    std::puts("card memory: PASS");
}
