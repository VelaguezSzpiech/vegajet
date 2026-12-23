// R1 rows.cpp: all ranks agree on rewritten rows, but the cached lender does not.
#include "core/prefix_cache_12g.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace vegajet::prefix12g;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

static void run(uint32_t n, unsigned changed, uint32_t lender) {
    Layout layout;
    layout.regions = {{RegionKind::Window, 0, 1, 0, 128, 128},
                      {RegionKind::Cmp, 0, 4, 1, 0, 128},
                      {RegionKind::Ikey, 0, 2, 1, 0, 128},
                      {RegionKind::Pool, 0, 1, 0, 0, 128},
                      {RegionKind::Hidden, 0, 1, 0, 0, 128}};
    PrefixCache cache(layout, 1 << 20);
    uint8_t mem[3][5][128]{};
    StateIO io;
    io.ranks = 3;
    io.verify_restore = io.verify_capture = true;
    io.read_rank = [&](unsigned t, size_t r, uint64_t o, uint8_t* d, size_t len, std::string*) {
        std::memcpy(d, mem[t][r] + o, len);
        return true;
    };
    io.read = [&](size_t r, uint64_t o, uint8_t* d, size_t len, std::string* w) {
        return io.read_rank(0, r, o, d, len, w);
    };
    io.write = [&](size_t r, uint64_t o, const uint8_t* d, size_t len, std::string*) {
        for (auto& m : mem) std::memcpy(m[r] + o, d, len);
        return true;
    };
    int32_t ids[256] = {1, 2, 3, 4};
    std::string why;
    RestoreRequirements q;
    q.exact_fingerprint = 123;
    q.vocab_size = 128;
    q.prompt_tokens = n;
    // The state on the cards at the save that must come back: rows and fixed regions of one run, never a mix.
    uint8_t want[5][128]{};
    const auto keep = [&] { std::memcpy(want, mem[0], sizeof want); };
    auto restore = [&](bool exact) {
        std::memset(mem, 0, sizeof mem);
        RestorePlan plan;
        CHECK(cache.restore(ids, n, io, nullptr, &plan, &why, q));
        CHECK(plan.anchor_tokens == n && plan.replay_tokens == (exact ? 0u : 1u));
        CHECK(plan.exact_next_token == (exact ? 41 : -1));
        for (auto& m : mem) {
            for (unsigned r : {0u, 3u, 4u}) CHECK(!std::memcmp(m[r], want[r], sizeof want[r]));
            for (unsigned r : {1u, 2u}) CHECK(!std::memcmp(m[r], want[r], n / layout.regions[r].ratio));
        }
        CHECK(cache.check_invariants());
    };
    for (auto& m : mem)
        for (unsigned r = 0; r < 5; ++r) std::memset(m[r], 10 + r, sizeof m[r]);
    if (lender) CHECK(cache.save_committed(ids, lender, io, 0, &why, true));
    CHECK(cache.save_committed(ids, n, io, 0, &why, true));
    keep();
    restore(false);
    const auto upgrade = [&] {
        for (auto& m : mem)
            for (unsigned r : {0u, 3u, 4u}) m[r][0] = 20 + r;
        CHECK(cache.save_committed(ids, n, io, 0, &why, true, nullptr, {123, n, 41, true}));
    };
    for (auto& m : mem) m[changed][n / layout.regions[changed].ratio - 1] = 20 + changed;
    upgrade();
    if (n == 128) {  // the changed row belongs to a full chunk: another entry, complete with its own rows, window and prediction
        keep();
        restore(true);
    } else {
        restore(false);  // the same partial turn: no prediction and no refreshed fixed state over other rows
    }
    upgrade();       // byte-identical replay can promote
    keep();
    restore(true);
    if (n >= 128) {
        // Another first chunk: again an entry of its own; the prediction belongs to the rows it was made on.
        for (auto& m : mem) m[changed][0] ^= 1;
        upgrade();
        keep();
        restore(true);
    } else {
        // A newly captured longer turn must not replace the exact turn's backing image.
        for (auto& m : mem) m[changed][0] = 99;
        CHECK(cache.save_committed(ids, 12, io, 0, &why, true, nullptr, {123, 12, 42, true}));
        restore(true);
    }
}

int main() {
    for (unsigned changed : {1u, 2u}) {
        for (unsigned lender : {0u, 8u, 128u}) run(4, changed, lender);
        run(128, changed, 0);
        run(132, changed, 0);
    }
    std::puts("DS41 rows: TP3 Cmp/Ikey replay mismatch rejected, lender isolation and aligned upgrades OK");
}
