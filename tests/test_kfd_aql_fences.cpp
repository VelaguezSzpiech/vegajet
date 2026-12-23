// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_aql.hpp"
#include "core/vm_ds41_engram_host.hpp"
#include <cassert>

using namespace vegajet::kfd;

static void check_policy(int mask) {
    const char* keys[] = {"VJ_AQL_RELEASE_NONE", "VJ_AQL_ACQ_NONE", "VJ_AQL_ACQ_NONE_BAR0"};
    for (int bit = 0; bit < 3; ++bit) {
        if (mask < 0) unsetenv(keys[bit]);
        else setenv(keys[bit], mask & (1 << bit) ? "1" : "0", 1);
    }
    if (mask < 0) mask = 0;
    const bool rel = mask & 1, acq = mask & 2, overlap = mask & 4;
    constexpr auto S = kFenceScopeSystem, A = kFenceScopeAgent, N = kFenceScopeNone;
    constexpr size_t n = 9;
    // Waves [0] [1,2] [3,4] [5 collective] [6] [7,8].
    const uint8_t sc[n] = {0,0,0,0,0,1,0,0,0};
    const uint8_t input[n] = {0,1,0,1,0,0,0,1,0};
    const uint8_t forced[n] = {1,1,0,1,0,1,1,1,0};
    for (bool local : {false,true}) for (bool verify : {false,true}) {
        AqlPrebakedDispatch specs[n]{};
        uint8_t b[n], rank[n];
        uint16_t a[n], r[n];
        for (size_t i = 0; i < n; ++i) {
            specs[i].system_collective = sc[i];
            specs[i].barrier = b[i] = input[i];
            rank[i] = local;
            specs[i].rank_local = local;
        }
        if (verify) assign_aql_verify_fences(n, b, sc, a, r);
        else assign_aql_batch_fences(n, b, sc, false, a, r, rank);
        assert(!std::memcmp(b, forced, n));
        assert(a[5] == S && r[5] == S);
        assert(a[0] == (!verify || acq ? S : A));
        assert(a[6] == (acq || (!verify && !local) ? S : A));
        for (size_t i : {1, 3, 7}) assert(a[i] == (acq ? N : A));
        for (size_t i : {2, 4, 8}) assert(a[i] == (acq || overlap || (!verify && !local) ? N : A));
        for (size_t i : {0, 1, 2, 6}) assert(r[i] == (rel ? N : A));
        for (size_t i : {3, 4}) assert(r[i] == (!verify && (!local || rel) ? S : rel ? N : A));
        for (size_t i : {7, 8}) assert(r[i] == (!verify ? S : rel ? N : A));
        AqlFenceScopeCounts counts;
        const auto h = prebaked_dispatch_headers(specs, n, verify, false, &counts);
        assert(counts.packets == n && counts.system_acquire + counts.agent_acquire + counts.none_acquire == n);
        assert(counts.none_release == (rel ? (verify ? 8u : 4u) : 0u));
        const auto strict = prebaked_dispatch_headers(specs, n, false, true);
        for (size_t i = 0; i < n; ++i) {
            assert(h[i] == make_aql_header(kPacketTypeKernelDispatch, b[i], a[i], r[i]));
            if (verify) assert(strict[i] == make_aql_header(kPacketTypeKernelDispatch, b[i], i ? a[i] : S, r[i]));
        }
        if (!verify && !local) {
            AqlDispatchPacket ring[n + 1]{};
            KfdAqlQueue q{};
            uint64_t wp = 0, db = 0;
            q.ring_buf.host_ptr = ring;
            q.ring_packets = n + 1;
            q.write_ptr = &wp;
            q.doorbell = &db;
            std::vector<TokenLaunch> token(n);
            for (size_t i = 1; i < n; ++i) {
                token[i].system_collective = sc[i];
                if (!input[i]) token[i].chain_wait = token[i-1].chain_done = i;
            }
            assert(aql_submit_token(q, token, 0xabc0, nullptr, true));
            assert(wp == n + 1 && db == n);
            for (size_t i = 0; i < n; ++i) assert(ring[i].header == h[i]);
            assert(ring[n].header == prebaked_completion_header());
        }
        assign_aql_batch_fences(n, b, sc, true, a, r, rank);
        for (size_t i = 0; i < n; ++i) assert(a[i] == S && r[i] == S);
        assert(prebaked_completion_header() == make_aql_header(kPacketTypeBarrierAnd, true, S, S));
    }
}

int main() {
    for (int mask = -1; mask < 8; ++mask) check_policy(mask);
    using vegajet::vmds41::verify_engram_cuts;
    std::vector<std::vector<uint32_t>> cuts(3, {12, 340});
    assert(verify_engram_cuts(true, 2, 600, cuts).empty()); // warm LRU: single submit
    assert(verify_engram_cuts(false, 2, 600, cuts) == cuts[0]);
    cuts.back()[1]++;
    assert(verify_engram_cuts(false, 2, 600, cuts).empty());
}
