// SPDX-License-Identifier: AGPL-3.0-only
// W70 offline CPU test for VJ_AQL_RAW_BAR0_AGENT (core/kfd_aql.hpp assign_aql_raw_fast_fences):
//   * default (bar0_agent=false): byte-identical headers to the promoted raw fast policy
//     (SYSTEM/SYSTEM on every system collective, AGENT/AGENT elsewhere, sc + successor barrier forced);
//   * bar0_agent=true: ONLY collectives with bar0_uc=1 drop to AGENT/AGENT; a collective without the UC-mailbox
//     audit bit keeps SYSTEM/SYSTEM (fail closed); every barrier bit and packet type is unchanged;
//   * AqlPrebakedDispatch::operator== distinguishes bar0_uc (a cached template can never be reused across policies);
//   * the token shape is the W70 inventory of the promoted Raw M=1 token (279 dispatches, 83 SYSTEM collectives).
#include "core/kfd_aql.hpp"
#include "core/kfd_device.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace vegajet::kfd;

namespace {
uint16_t acq(uint16_t h) { return static_cast<uint16_t>((h >> 9u) & 3u); }
uint16_t rel(uint16_t h) { return static_cast<uint16_t>((h >> 11u) & 3u); }
bool bar(uint16_t h) { return ((h >> 8u) & 1u) != 0u; }
uint16_t type(uint16_t h) { return static_cast<uint16_t>(h & 0xFFu); }

// Reference: the promoted (pre-W70) raw fast policy, copied verbatim from adbe687 core/kfd_aql.hpp.
std::vector<uint16_t> reference_headers(const std::vector<AqlPrebakedDispatch>& l) {
    const size_t n = l.size();
    std::vector<uint8_t> barriers(n), sysc(n);
    for (size_t i = 0; i < n; ++i) { barriers[i] = l[i].barrier; sysc[i] = l[i].system_collective; }
    barriers[0] = 1;
    for (size_t i = 0; i < n; ++i) {
        if (!sysc[i]) continue;
        barriers[i] = 1;
        if (i + 1 < n) barriers[i + 1] = 1;
    }
    std::vector<uint16_t> h(n);
    for (size_t i = 0; i < n; ++i) {
        const uint16_t s = sysc[i] ? kFenceScopeSystem : kFenceScopeAgent;
        h[i] = make_aql_header(kPacketTypeKernelDispatch, barriers[i] != 0, s, s);
    }
    return h;
}

// W70 inventory (inventory/DISPATCH_INVENTORY.md): per layer T1..T6 with T4 (raw_wob_mega) and T6 (k7_down) BAR0;
// Engram layers 1/14 prepend E1, E2 (engram_gather, BAR0), E3; pool layers 2/8/14 add C1..C8 (C8 barrier=0),
// layer 20 adds C1,C3..C8; tail hc_pre + head (BAR0 tropical).
std::vector<AqlPrebakedDispatch> token(bool all_uc, size_t* n_sysc) {
    static LoadedKernel k;  // kernel identity is irrelevant to the header policy
    std::vector<AqlPrebakedDispatch> t;
    auto push = [&](bool sc, uint8_t barrier = 1) {
        AqlPrebakedDispatch d{};
        d.kernel = &k;
        d.grid_x = 256;
        d.barrier = barrier;
        d.system_collective = sc ? 1u : 0u;
        d.bar0_uc = (sc && all_uc) ? 1u : 0u;
        t.push_back(d);
    };
    for (int L = 0; L < 40; ++L) {
        const bool engram = L == 1 || L == 14, pool = L == 2 || L == 8 || L == 14 || L == 20;
        if (engram) { push(false); push(true); push(false); }
        push(false);                                   // T1 sol_dual
        if (pool) {
            push(false);                               // C1 comp_kv
            if (L != 20) push(false);                  // C2 comp_gate
            for (int c = 0; c < 4; ++c) push(false);   // C3..C6
        }
        push(false);                                   // T2 sol_chain
        if (pool) { push(false); push(false, 0); }     // C7, C8 (independent_fp4 -> barrier 0)
        push(false);                                   // T3 sol_csa_woa
        push(true);                                    // T4 raw_wob_mega (BAR0)
        push(false);                                   // T5 raw_gu
        push(true);                                    // T6 k7_down (BAR0)
    }
    push(false);  // hc_pre
    push(true);   // head (tropical BAR0)
    size_t s = 0;
    for (const auto& d : t) s += d.system_collective;
    if (n_sysc) *n_sysc = s;
    return t;
}
}  // namespace

int main() {
    size_t n_sysc = 0;
    auto tok = token(true, &n_sysc);
    assert(tok.size() == 279u && "W70 inventory: 279 dispatches per Raw M=1 token at pos < 512");
    assert(n_sysc == 83u && "W70 inventory: 80 per-layer AllReduces + 2 engram_gather + 1 head");

    // 1. Default policy is byte-identical to the promoted one.
    {
        AqlFenceScopeCounts c{};
        const auto h = prebaked_raw_fast_headers(tok.data(), tok.size(), &c, false, /*bar0_agent=*/false);
        const auto ref = reference_headers(tok);
        assert(h == ref);
        assert(c.system_acquire == 83u && c.system_release == 83u && c.none_acquire == 0u && c.none_release == 0u);
    }
    // 2. bar0_agent=true with every collective audited: zero SYSTEM dispatch fences, barriers unchanged.
    {
        AqlFenceScopeCounts c{};
        size_t free_ = 99;
        const auto h = prebaked_raw_fast_headers(tok.data(), tok.size(), &c, false, true, &free_);
        const auto ref = reference_headers(tok);
        assert(h.size() == ref.size());
        for (size_t i = 0; i < h.size(); ++i) {
            assert(type(h[i]) == kPacketTypeKernelDispatch);
            assert(bar(h[i]) == bar(ref[i]));
            assert(acq(h[i]) == kFenceScopeAgent && rel(h[i]) == kFenceScopeAgent);
        }
        assert(c.system_acquire == 0u && c.system_release == 0u && c.agent_acquire == 279u && c.agent_release == 279u);
        assert(free_ == 4u && "only the 4 C8 fp4 siblings are barrier-free");
    }
    // 3. Fail closed: a collective without the UC audit bit keeps SYSTEM/SYSTEM even with the toggle on.
    {
        auto mixed = token(true, nullptr);
        size_t victim = SIZE_MAX;
        for (size_t i = 0; i < mixed.size(); ++i)
            if (mixed[i].system_collective) { victim = i; break; }
        assert(victim != SIZE_MAX);
        mixed[victim].bar0_uc = 0;
        AqlFenceScopeCounts c{};
        const auto h = prebaked_raw_fast_headers(mixed.data(), mixed.size(), &c, false, true);
        assert(acq(h[victim]) == kFenceScopeSystem && rel(h[victim]) == kFenceScopeSystem);
        assert(c.system_acquire == 1u && c.system_release == 1u);
        // Non-collectives never become SYSTEM, NONE never appears.
        assert(c.none_acquire == 0u && c.none_release == 0u);
        auto none = token(false, nullptr);
        const auto hn = prebaked_raw_fast_headers(none.data(), none.size(), nullptr, false, true);
        assert(hn == reference_headers(none) && "no audit bits -> toggle is a no-op");
    }
    // 4. VJ_VRAM_KERNARG=2 packet-0 SYSTEM acquire is preserved under the toggle.
    {
        const auto h = prebaked_raw_fast_headers(tok.data(), tok.size(), nullptr, /*force_packet0_system=*/true, true);
        assert(acq(h[0]) == kFenceScopeSystem && rel(h[0]) == kFenceScopeAgent);
    }
    // 5. The template signature includes bar0_uc.
    {
        AqlPrebakedDispatch a = tok[0], b = tok[0];
        assert(a == b);
        b.bar0_uc = 1;
        assert(!(a == b));
    }
    // 6. Completion packet is untouched.
    assert(acq(prebaked_completion_header()) == kFenceScopeSystem && rel(prebaked_completion_header()) == kFenceScopeSystem);
    std::puts("test_w70_raw_bar0_agent_cpu: PASS (279 dispatches, 83 collectives; default identical, "
              "toggle -> 0 SYSTEM dispatch fences, fail-closed without UC audit bit)");
    return 0;
}
