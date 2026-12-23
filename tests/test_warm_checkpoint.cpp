// SPDX-License-Identifier: AGPL-3.0-only
#include "core/warm_checkpoint.hpp"
#include "core/recurrent_snapshot.hpp"
using namespace vegajet::vmengine;

int main() {
    struct Device : MockBackend {
        Device() : MockBackend(1, 4096, {}) {}
        int resets = 0;
        int fail_after = -1;
        bool download(uint32_t rank, void* dst, uint64_t va, size_t n, std::string* err) override {
            if (fail_after == 0) return false;
            if (fail_after > 0) --fail_after;
            return MockBackend::download(rank, dst, va, n, err);
        }
        bool reset_peer_state() override { ++resets; return true; }
    } be;
    Replica r;
    r.ranks = {0};
    r.st.resize(1);
    auto& a = be.arena(0);
    const auto va = a.alloc(12, 4);
    WeightRec w;
    w.va = va + 4;
    w.bytes = 4;
    r.st[0].weights.push_back(w);
    std::string why;
    uint32_t values[] = {7, 42, 9};
    if (!be.upload(0, va, values, sizeof(values), &why)) return 1;
    WarmCheckpoint checkpoint;
    if (!checkpoint.capture(be, r, &why)) return 2;
    for (int i = 0; i < 2; ++i) {
        r.st[0].epoch = 87;
        r.st[0].bar_primed = true;
        r.history.push_back(1);
        uint32_t dirty[] = {999, 43, 777};
        if (!be.upload(0, va, dirty, sizeof(dirty), &why) || !checkpoint.restore(be, r, &why)) return 3;
        if (!be.read(0, va, values, sizeof(values)) || values[0] != 7 || values[1] != 43 || values[2] != 9) return 4;
        if (r.st[0].epoch || r.st[0].bar_primed || !r.history.empty() || be.resets != i + 1) return 5;
    }
    // Same cursor does not imply the same backing store or immutable ranges.
    r.inflight_jobs.store(1);
    if (WarmCheckpoint().capture(be, r, &why) || checkpoint.restore(be, r, &why)) return 15;
    r.inflight_jobs.store(0);
    Replica other;
    other.ranks = r.ranks;
    other.st = r.st;
    if (checkpoint.restore(be, other, &why)) return 16;
    a.chunks.push_back(a.slab);
    WarmCheckpoint chunked;
    if (!chunked.capture(be, r, &why)) return 17;
    a.chunks.front().set_lifetime_nonce(42);
    if (chunked.restore(be, r, &why) || be.resets != 2) return 18;
    a.chunks.clear();
    a.slab.set_lifetime_nonce(1);
    if (checkpoint.restore(be, r, &why) || be.resets != 2) return 8;
    a.slab.set_lifetime_nonce(0);
    a.quarantine.emplace_back(0, 4);
    if (checkpoint.restore(be, r, &why) || be.resets != 2) return 9;
    a.quarantine.clear();
    r.st[0].weights[0].va = va;
    if (checkpoint.restore(be, r, &why) || be.resets != 2) return 10;
    r.st[0].weights[0].va = va + 4;
    WarmCheckpoint retry;
    be.fail_after = 1;
    if (retry.capture(be, r, &why) || retry.restore(be, r, &why)) return 11;
    be.fail_after = -1;
    // Retry skips a different weight. Never replay the old first region over it.
    r.st[0].weights[0].va = va;
    if (!retry.capture(be, r, &why)) return 12;
    uint32_t immutable = 123;
    if (!be.upload(0, va, &immutable, sizeof immutable, &why) || !retry.restore(be, r, &why)) return 13;
    if (!be.read(0, va, values, sizeof values) || values[0] != immutable) return 14;
    r.st[0].weights[0].va = va + 4;
    a.alloc(4, 4);
    if (checkpoint.restore(be, r, &why)) return 6;
    a.quarantine.emplace_back(0, 4);
    if (WarmCheckpoint().capture(be, r, &why)) return 7;
    MockBackend peers(2, 4096, {});
    Replica pair;
    pair.ranks = {1, 0};
    pair.st.resize(2);
    for (size_t t = 0; t < 2; ++t) {
        const auto address = peers.arena(pair.ranks[t]).alloc(4, 4);
        pair.st[t].recurrent_regions.emplace_back(address, 4);
    }
    const HostRecurrentSnapshot original{{{1,2,3,4}}, {{5,6,7,8}}};
    if (!restore_host_recurrent(peers, pair, original, &why)) return 19;
    auto fork = original;
    fork[0][0][0] = 99;
    auto broken = fork;
    broken.pop_back();
    if (restore_host_recurrent(peers, pair, broken, &why)) return 20;
    broken = fork;
    broken[1].clear();
    if (restore_host_recurrent(peers, pair, broken, &why)) return 21;
    broken = fork;
    broken[1][0].pop_back();
    if (restore_host_recurrent(peers, pair, broken, &why)) return 22;
    const auto first = pair.st[0].recurrent_regions[0].first;
    uint8_t byte = 0;
    if (!peers.read(1, first, &byte, 1) || byte != 1) return 23;
    if (!restore_host_recurrent(peers, pair, fork, &why) || !peers.read(1, first, &byte, 1) || byte != 99) return 24;
    if (!restore_host_recurrent(peers, pair, original, &why) || !peers.read(1, first, &byte, 1) || byte != 1) return 25;
    return 0;
}
