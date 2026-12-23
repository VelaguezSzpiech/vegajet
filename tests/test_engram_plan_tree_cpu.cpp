// SPDX-License-Identifier: AGPL-3.0-only
// W87 lane 4: HashPlanner::plan_tree (Engram n-gram ids of a top-2 token tree) is bit-exact with serial
// HashPlanner::plan along each branch, and seeding the accepted path leaves the planner exactly where serial
// decoding would be. Uses the checked-in tests/data/engram_hash_tables.bin.
#include "core/vj_engram_iouring.hpp"
#include "core/ds41_verify_tree.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : "tests/data/engram_hash_tables.bin";
    vj::HashTables tables;
    std::string err;
    if (!tables.load(path, &err)) { std::printf("SKIP: %s (%s)\n", path.c_str(), err.c_str()); return 0; }
    const uint32_t row = tables.n_layers() * tables.n_hash_cols();
    namespace tr = vegajet::ds41tree;
    uint32_t checked = 0;
    for (const uint32_t prompt : {1u, 2u, 3u, 7u, 40u}) {
        std::vector<uint32_t> prefix(prompt);
        for (uint32_t i = 0; i < prompt; ++i) prefix[i] = (i * 7919u + 13u) % 50000u;
        const uint32_t root = 1234, a1 = 11, a2 = 22, a3 = 33, b1 = 44, b2 = 55;
        const auto tree = tr::make_top2(tr::Shape::Top2M6, int32_t(root), {int32_t(a1), int32_t(a2), int32_t(a3)},
                                        int32_t(b1), int32_t(b2));
        CHECK(tree.M == 6);
        // Serial references along branch A and branch B.
        auto seq_a = prefix, seq_b = prefix;
        for (uint32_t t : {root, a1, a2, a3}) seq_a.push_back(t);
        for (uint32_t t : {root, b1, b2}) seq_b.push_back(t);
        vj::HashPlanner pa, pb, pt;
        CHECK(pa.init(tables, 4096, &err) && pb.init(tables, 4096, &err) && pt.init(tables, 4096, &err));
        std::vector<uint32_t> ida(seq_a.size() * row), idb(seq_b.size() * row);
        pa.plan(seq_a.data(), seq_a.size(), 0, nullptr, ida.data());
        pb.plan(seq_b.data(), seq_b.size(), 0, nullptr, idb.data());
        // Tree: prefix serially, then the 6 tree rows in one plan_tree call (root at pos0 = prompt).
        std::vector<uint32_t> idp(prompt * row), idt(6 * row);
        pt.plan(prefix.data(), prompt, 0, nullptr, idp.data());
        uint32_t toks[6];
        for (uint32_t m = 0; m < 6; ++m) toks[m] = uint32_t(tree.token[m]);
        pt.plan_tree(toks, 6, prompt, tree.anc, idt.data());
        const uint32_t on_a[] = {0, 1, 3, 5}, on_b[] = {0, 2, 4};
        for (uint32_t e = 0; e < 4; ++e, ++checked)
            CHECK(std::equal(idt.begin() + on_a[e] * row, idt.begin() + (on_a[e] + 1) * row, ida.begin() + (prompt + e) * row));
        for (uint32_t e = 0; e < 3; ++e, ++checked)
            CHECK(std::equal(idt.begin() + on_b[e] * row, idt.begin() + (on_b[e] + 1) * row, idb.begin() + (prompt + e) * row));
        // Accept branch B (b1, b2): seed it, then the next position must hash exactly like serial.
        const uint32_t acc[] = {b1, b2};
        pt.seed(acc, 2, prompt + 1, nullptr);
        const uint32_t next = 777;
        std::vector<uint32_t> nt(row), ns(row);
        pt.plan(&next, 1, prompt + 3, nullptr, nt.data());
        pb.plan(&next, 1, prompt + 3, nullptr, ns.data());
        CHECK(nt == ns);
        ++checked;
        auto wide = tree;
        wide.M = 12;
        for (int m = 6; m < 12; ++m) {
            wide.parent[m] = int8_t(m == 6 ? 4 : m - 1);
            wide.token[m] = 100 + m;
            seq_b.push_back(100 + m);
        }
        CHECK(tr::finalize(wide));
        std::vector<uint32_t> ids(wide.token.begin(), wide.token.end());
        idt.resize(wide.M * row);
        idb.resize(seq_b.size() * row);
        pt.plan_tree(ids.data(), wide.M, prompt, wide.anc, idt.data());
        pb.plan(seq_b.data(), seq_b.size(), 0, nullptr, idb.data());
        for (uint32_t m = 6; m < 12; ++m, ++checked)
            CHECK(std::equal(idt.begin() + m * row, idt.begin() + (m + 1) * row, idb.begin() + (prompt + m - 3) * row));
    }
    std::printf("engram plan_tree: %u tree rows / continuations bit-exact vs serial plan\nPASS\n", checked);
    return 0;
}
