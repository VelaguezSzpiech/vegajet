// SPDX-License-Identifier: AGPL-3.0-only
// Protocol test for the tile-pipelined push-only AllReduce (ops/kernels/vj_vm_ar.hpp), CPU only: one std::thread
// per emulated card runs the exact header functions on shared host memory with real atomics.
//   * 2, 3 and 4 cards, uneven last tile, several epochs on the same buffers;
//   * every card's result is bit-identical to the card-order sum, under randomised per-card delays;
//   * a card that never arrives makes the bounded wait return false instead of hanging.
// It verifies the protocol logic (ordering, flags, epochs, determinism), not PCIe BAR semantics or GLC behaviour,
// which only a rig run can show.
#include "ops/kernels/vj_vm_ar.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace vegajet::vmar;
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

struct Cluster {
    uint32_t n, rows, tile;
    std::vector<std::vector<float>> partial, out, rx;
    std::vector<std::vector<uint32_t>> flag;
    Cluster(uint32_t n_, uint32_t rows_, uint32_t tile_) : n(n_), rows(rows_), tile(tile_) {
        const uint32_t tiles = (rows + tile - 1) / tile;
        partial.assign(n, std::vector<float>(rows));
        out.assign(n, std::vector<float>(rows, -1.0f));
        rx.assign(n, std::vector<float>(2ull * n * rows, 0.0f));  // two banks (vmar::ar_bank)
        flag.assign(n, std::vector<uint32_t>(static_cast<size_t>(n) * tiles, 0u));
    }
    ArTileDesc desc(uint32_t me, uint32_t epoch) {
        ArTileDesc d{};
        d.partial = reinterpret_cast<uint64_t>(partial[me].data());
        d.out = reinterpret_cast<uint64_t>(out[me].data());
        for (uint32_t c = 0; c < n; ++c) {
            d.peer_rx[c] = reinterpret_cast<uint64_t>(rx[c].data());
            d.peer_flag[c] = reinterpret_cast<uint64_t>(flag[c].data());
        }
        d.rx = reinterpret_cast<uint64_t>(rx[me].data());
        d.flag = reinterpret_cast<uint64_t>(flag[me].data());
        d.me = me;
        d.n = n;
        d.rows = rows;
        d.tile_rows = tile;
        d.epoch = epoch;
        return d;
    }
};

// One card: tiles in a card-specific order with random sleeps, as independent workgroups would run them.
bool run_card(Cluster& cl, uint32_t me, uint32_t epoch, uint32_t seed, bool absent) {
    if (absent) return true;
    const ArTileDesc d = cl.desc(me, epoch);
    const uint32_t tiles = ar_tiles(d);
    std::mt19937 rng(seed);
    std::vector<uint32_t> order(tiles);
    for (uint32_t t = 0; t < tiles; ++t) order[t] = t;
    std::shuffle(order.begin(), order.end(), rng);
    bool ok = true;
    for (uint32_t t : order) {
        std::this_thread::sleep_for(std::chrono::microseconds(rng() % 200));
        ar_push_tile(d, t, 0, 1);
        ar_post_flags(d, t);
    }
    for (uint32_t t : order) {
        if (!ar_wait_tile(d, t)) { ok = false; continue; }
        for (uint32_t r = t * d.tile_rows; r < d.rows && r < (t + 1) * d.tile_rows; ++r)
            cl.out[me][r] = ar_reduce_elem(d, r);
    }
    return ok;
}

void allreduce(uint32_t n, uint32_t rows, uint32_t tile) {
    Cluster cl(n, rows, tile);
    std::mt19937 rng(n * 1000 + rows);
    for (uint32_t epoch = 1; epoch <= 3; ++epoch) {
        for (auto& p : cl.partial)
            for (auto& x : p) x = std::uniform_real_distribution<float>(-1e3f, 1e3f)(rng);
        std::vector<std::thread> th;
        std::vector<int> ok(n, 0);
        for (uint32_t c = 0; c < n; ++c)
            th.emplace_back([&, c] { ok[c] = run_card(cl, c, epoch, epoch * 31 + c, false) ? 1 : 0; });
        for (auto& t : th) t.join();
        bool all_ok = true, exact = true;
        for (uint32_t c = 0; c < n; ++c) all_ok = all_ok && ok[c];
        for (uint32_t r = 0; r < rows; ++r) {
            float want = 0.0f;
            for (uint32_t c = 0; c < n; ++c) want += cl.partial[c][r];  // card order
            for (uint32_t c = 0; c < n; ++c) exact = exact && std::memcmp(&cl.out[c][r], &want, 4) == 0;
        }
        const std::string tag = std::to_string(n) + " cards, " + std::to_string(rows) + " rows / tile " +
                                std::to_string(tile) + ", epoch " + std::to_string(epoch);
        check(all_ok, "every wait completed: " + tag);
        check(exact, "every card holds the bit-exact card-order sum: " + tag);
    }
}

void absent_peer_times_out() {
    Cluster cl(3, 64, 32);
    // shorten nothing: kSpinCap polls of a pause are well under a second on the host
    std::vector<int> ok(3, 1);
    std::vector<std::thread> th;
    for (uint32_t c = 0; c < 3; ++c) th.emplace_back([&, c] { ok[c] = run_card(cl, c, 1, c, c == 2) ? 1 : 0; });
    for (auto& t : th) t.join();
    check(!ok[0] && !ok[1], "with card 2 absent the others' bounded waits time out instead of hanging");
}

}  // namespace

int main() {
    allreduce(2, 3072, 256);
    allreduce(3, 2560, 384);  // uneven last tile
    allreduce(4, 1000, 64);
    absent_peer_times_out();
    if (failures) {
        std::printf("test_vm_ar: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_vm_ar: all checks passed\n");
    return 0;
}
