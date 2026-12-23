// SPDX-License-Identifier: AGPL-3.0-only
// W87 lane 4: host-side tree logic (topology ABI, drafter top-2 order, greedy walk, commit ordering).
#include "core/ds41_verify_tree.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)
namespace tr = vegajet::ds41tree;

int main() {
    // top2: value order, ties to the lower id, NaN skipped.
    {
        const float x[] = {1.0f, 3.0f, 3.0f, -2.0f, 0.0f / 0.0f, 2.5f};
        const auto t = tr::top2(x, 6);
        CHECK(t[0] == 1 && t[1] == 2);
        const float y[] = {0.0f / 0.0f, 4.0f};
        CHECK(tr::top2(y, 2)[0] == 1 && tr::top2(y, 2)[1] == -1);
    }
    // Greedy walk over every outcome of the M=6 tree: rows 0:r 1:a1 2:b1 3:a2 4:b2 5:a3.
    const auto t = tr::make_top2(tr::Shape::Top2M6, 100, {1, 2, 3}, 4, 5);
    CHECK(t.M == 6 && t.anc == 0x2b150b050301ull);
    struct Case { int32_t pred[6]; uint32_t L; uint32_t rows[4]; int32_t bonus; };
    const Case cases[] = {
        {{9, 0, 0, 0, 0, 0}, 0, {0}, 9},              // root only
        {{1, 7, 0, 0, 0, 0}, 1, {0, 1}, 7},           // A depth 1
        {{1, 2, 0, 8, 0, 0}, 2, {0, 1, 3}, 8},        // A depth 2
        {{1, 2, 0, 3, 0, 6}, 3, {0, 1, 3, 5}, 6},     // A depth 3 (+ bonus after a3)
        {{4, 0, 7, 0, 0, 0}, 1, {0, 2}, 7},           // B depth 1
        {{4, 0, 5, 0, 9, 0}, 2, {0, 2, 4}, 9},        // B depth 2
    };
    for (const auto& c : cases) {
        const auto a = tr::accept(t, c.pred);
        CHECK(a.accepted == c.L && a.bonus == c.bonus);
        for (uint32_t e = 0; e <= c.L; ++e) CHECK(a.rows[e] == c.rows[e]);
        for (uint32_t e = 1; e <= c.L; ++e) CHECK(vjds41tree::path_row(a.path, e) == c.rows[e]);
    }
    // Linear chain degenerates to the existing accept rule.
    const auto chain = tr::make_chain(100, {1, 2, 3, 4, 5}, 6);
    const int32_t pc[6] = {1, 2, 3, 9, 0, 0};
    const auto ac = tr::accept(chain, pc);
    CHECK(ac.accepted == 3 && ac.bonus == 9);
    // Commit: ring-kind collision on a 2-slot ring (depth 1 and depth 3 share slot) -> deepest wins;
    // entry-kind publishes only on completion.
    {
        std::vector<uint32_t> live(4, 0xaaaaaaaau), tree(6, 0);
        for (uint32_t j = 0; j < 6; ++j) tree[j] = 0x100u + j;
        vjds41tree::CommitEntry ring{reinterpret_cast<uint64_t>(live.data()), reinterpret_cast<uint64_t>(tree.data()),
                                     0, 2, 4, 4, 4, {}};
        std::vector<uint32_t> cmp(8, 0xbbbbbbbbu);
        vjds41tree::CommitEntry ent{reinterpret_cast<uint64_t>(cmp.data()), reinterpret_cast<uint64_t>(tree.data()),
                                    1, 4, 4, 4, 4, {}};
        const int32_t pred[6] = {1, 2, 0, 3, 0, 6};
        const auto a = tr::accept(t, pred);  // path rows 1, 3, 5
        const vjds41tree::CommitEntry both[] = {ring, ent};
        tr::commit_cpu(both, 2, /*pos0=*/10, a);
        // positions 11, 12, 13 -> ring slots 1, 0, 1: slot 1 = row 5 (depth 3), slot 0 = row 3.
        CHECK(live[1] == 0x105u && live[0] == 0x103u && live[2] == 0xaaaaaaaau);
        // ratio 4: only position 11 completes ((11 + 1) % 4 == 0) -> cmp[2] = row 1.
        CHECK(cmp[2] == 0x101u && cmp[3] == 0xbbbbbbbbu && cmp[0] == 0xbbbbbbbbu);
        const auto ka = tr::commit_args(0x1000, 2, 0x2000, 10, a);
        CHECK(ka.path == (1u | (3u << 3) | (5u << 6)) && ka.accepted == 3 && ka.pos0 == 10);
    }
    // Malformed topologies.
    {
        tr::Tree bad = t;
        bad.parent[3] = 4;  // parent after child
        CHECK(!tr::finalize(bad));
    }
    std::printf("tree host logic: top2, 6 outcomes, chain, commit ordering, validation\nPASS\n");
    return 0;
}
