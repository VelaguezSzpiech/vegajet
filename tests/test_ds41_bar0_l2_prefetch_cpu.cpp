// SPDX-License-Identifier: AGPL-3.0-only
// Offline feasibility model only. No BAR0 accesses, no GPU dispatch.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
struct Window {
    uint64_t va, available;
    uint32_t bytes;
    bool valid() const {
        return va && !(va & 15) && bytes && !(bytes & 15) && bytes <= available &&
               va < (1ull << 48) && bytes <= (1ull << 48) - va;
    }
};
// One x4 per lane per round. Exclude the entire wave containing each tile leader.
bool cover(Window w, unsigned tiles, unsigned threads, unsigned expected_rounds) {
    if (!w.valid() || !tiles || threads <= 64 || threads % 64) return false;
    const unsigned stride = tiles * (threads - 64);
    std::vector<unsigned char> hits(w.bytes / 16);
    unsigned rounds = 0;
    for (unsigned wg = 0; wg < tiles; ++wg) {
        for (unsigned tid = 64; tid < threads; ++tid) {
            unsigned count = 0;
            for (size_t i = wg * (threads - 64) + tid - 64; i < hits.size(); i += stride) {
                if (16*i + 16 > w.available || hits[i]++) return false;
                ++count;
            }
            rounds = std::max(rounds, count);
        }
    }
    return rounds == expected_rounds && std::all_of(hits.begin(), hits.end(), [](auto n){ return n == 1; });
}
}
int main() {
    for (Window w : {Window{0,16,16}, {16,16,0}, {16,15,16}, {17,16,16},
                     {16,32,31}, {(1ull<<48)-16,32,32}, {UINT64_MAX-15,32,32}})
        if (w.valid()) return 1;
    if (!cover({4096,4900000,4900000},20,256,80) ||
        !cover({4096,4800000,4800000},59,1024,6)) return 2;
    // Counterexample to hiding all loads: if the peer flag is already satisfied,
    // the post-poll barrier can still be waiting for outstanding prefetch loads.
    std::puts("window/coverage model PASS; HC 80 rounds, K7 6 rounds; no minimum wait guaranteed");
}
