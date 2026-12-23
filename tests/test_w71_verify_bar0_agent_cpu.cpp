// SPDX-License-Identifier: AGPL-3.0-only
// W71 offline CPU test for VJ_AQL_VERIFY_BAR0_AGENT (core/kfd_aql.hpp assign_aql_verify_fences +
// prebaked_dispatch_headers, the strict batched-verify fence policy used by Device::submit_verify_prebaked):
//   * default (toggle off): byte-identical headers to the promoted strict verify policy (df41fc7);
//   * toggle on: ONLY system collectives with bar0_uc=1 drop SYSTEM/SYSTEM -> AGENT/AGENT; barrier bits, packet
//     types and every non-collective scope are unchanged;
//   * fail closed: a collective without the UC audit bit keeps SYSTEM/SYSTEM;
//   * the strict_agent (non-verify) policy never honours the verify toggle;
//   * VJ_VRAM_KERNARG=2 packet-0 SYSTEM acquire survives;
//   * the shape is a synthetic DS41 M=4 verify step (887 dispatches; collective census of W45C_3: 80 per-layer ARs + 2 engram
//     gathers + 1 head tropical = 83 collectives), with the 16 barrier-free fp4 siblings.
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

// Reference: the promoted strict verify policy, copied verbatim from df41fc7 core/kfd_aql.hpp
// (assign_aql_verify_fences with no VJ_AQL_* overrides in the environment).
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

// Synthetic DS41 M=4 verify step (collective census of W45C_3): per layer ~20 dispatches with two BAR0
// collectives (attention-boundary AR/post and FFN AR/post), Engram layers 1/14 add engram + gather (BAR0),
// index layers add score/select/fp4 (fp4 siblings barrier-free), plus seed/draft/head tail with the head BAR0.
std::vector<AqlPrebakedDispatch> verify_step(bool all_uc, size_t* n_sysc, size_t* n_free) {
    static LoadedKernel k;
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
    push(false);  // seed
    for (int L = 0; L < 40; ++L) {
        const bool engram = L == 1 || L == 14;
        const bool idx = L == 2 || L == 8 || L == 14 || L == 20 || L == 24 || L == 28 || L == 32 || L == 36;
        if (engram) { push(false); push(false); push(true); push(false); }  // enraw, engram, gather (BAR0), engram
        for (int i = 0; i < 9; ++i) push(false);                           // hc_pre, rms, dense x4, quant, ring, csa
        if (idx) { push(false); push(false); push(false, 0); push(false, 0); }  // score, select, fp4 siblings
        push(false); push(false);                                          // woa prep + woa
        push(true);                                                        // attention-boundary AR/post (BAR0)
        for (int i = 0; i < 7; ++i) push(false);                           // hc collapse, router x2, gu prep, gu, down, combine
        push(true);                                                        // FFN AR/post (BAR0)
        push(false);                                                       // micro rms
    }
    for (int i = 0; i < 4; ++i) push(false);  // draft tiles
    push(false);                              // head prep
    push(true);                               // head batch (tropical BAR0)
    size_t s = 0, f = 0;
    for (const auto& d : t) { s += d.system_collective; f += d.barrier == 0; }
    if (n_sysc) *n_sysc = s;
    if (n_free) *n_free = f;
    return t;
}
}  // namespace

int main() {
    size_t n_sysc = 0, n_free = 0;
    auto step = verify_step(true, &n_sysc, &n_free);
    assert(n_sysc == 83u && "80 per-layer ARs + 2 engram gathers + 1 head");
    assert(n_free == 16u);

    // 1. Toggle off (parameter false): byte-identical to the promoted strict verify policy.
    {
        AqlFenceScopeCounts c{};
        const auto h = prebaked_dispatch_headers(step.data(), step.size(), /*strict_verify_fences=*/true,
                                                 /*strict_agent=*/false, &c, false, /*verify_bar0_agent=*/false);
        assert(h == reference_headers(step));
        assert(c.system_acquire == 83u && c.system_release == 83u && c.none_acquire == 0u && c.none_release == 0u);
    }
    // 2. Toggle on, every collective audited: zero SYSTEM dispatch fences; barrier bits unchanged.
    {
        AqlFenceScopeCounts c{};
        const auto h = prebaked_dispatch_headers(step.data(), step.size(), true, false, &c, false, true);
        const auto ref = reference_headers(step);
        assert(h.size() == ref.size());
        size_t free_ = 0;
        for (size_t i = 0; i < h.size(); ++i) {
            assert(type(h[i]) == kPacketTypeKernelDispatch);
            assert(bar(h[i]) == bar(ref[i]));
            assert(acq(h[i]) == kFenceScopeAgent && rel(h[i]) == kFenceScopeAgent);
            free_ += !bar(h[i]);
        }
        assert(free_ == n_free && "barrier-free fp4 siblings survive; collective successors keep barrier=1");
        assert(c.system_acquire == 0u && c.system_release == 0u);
        assert(c.agent_acquire == step.size() && c.agent_release == step.size());
    }
    // 3. Fail closed: one collective without the UC audit bit keeps SYSTEM/SYSTEM.
    {
        auto mixed = step;
        size_t victim = SIZE_MAX;
        for (size_t i = 0; i < mixed.size(); ++i)
            if (mixed[i].system_collective) { victim = i; }
        assert(victim != SIZE_MAX);
        mixed[victim].bar0_uc = 0;
        AqlFenceScopeCounts c{};
        const auto h = prebaked_dispatch_headers(mixed.data(), mixed.size(), true, false, &c, false, true);
        assert(acq(h[victim]) == kFenceScopeSystem && rel(h[victim]) == kFenceScopeSystem);
        assert(c.system_acquire == 1u && c.system_release == 1u && c.none_acquire == 0u && c.none_release == 0u);
        auto none = verify_step(false, nullptr, nullptr);
        assert(prebaked_dispatch_headers(none.data(), none.size(), true, false, nullptr, false, true) ==
               reference_headers(none) && "no audit bits -> toggle is a no-op");
    }
    // 4. strict_agent (raw M=1 legacy prebake, strict_verify_fences=false) never honours the verify toggle.
    {
        const auto on = prebaked_dispatch_headers(step.data(), step.size(), false, true, nullptr, false, true);
        const auto off = prebaked_dispatch_headers(step.data(), step.size(), false, true, nullptr, false, false);
        assert(on == off);
        for (size_t i = 0; i < step.size(); ++i)
            if (step[i].system_collective) assert(acq(on[i]) == kFenceScopeSystem && rel(on[i]) == kFenceScopeSystem);
    }
    // 5. VJ_VRAM_KERNARG=2 packet-0 SYSTEM acquire survives the toggle.
    {
        const auto h = prebaked_dispatch_headers(step.data(), step.size(), true, false, nullptr, true, true);
        assert(acq(h[0]) == kFenceScopeSystem && rel(h[0]) == kFenceScopeAgent);
    }
    // 6. Direct policy call (per-packet fallback in submit_batch_dispatches_impl): same result as the prebake.
    {
        const size_t n = step.size();
        std::vector<uint8_t> b(n), s(n), u(n);
        for (size_t i = 0; i < n; ++i) { b[i] = step[i].barrier; s[i] = step[i].system_collective; u[i] = step[i].bar0_uc; }
        std::vector<uint16_t> a(n), r(n);
        assign_aql_verify_fences(n, b.data(), s.data(), a.data(), r.data(), u.data(), true);
        for (size_t i = 0; i < n; ++i) assert(a[i] == kFenceScopeAgent && r[i] == kFenceScopeAgent);
        assign_aql_verify_fences(n, b.data(), s.data(), a.data(), r.data());  // legacy signature unchanged
        for (size_t i = 0; i < n; ++i)
            assert(a[i] == (s[i] ? kFenceScopeSystem : kFenceScopeAgent) && r[i] == a[i]);
    }
    // 7. Completion packet untouched; template identity distinguishes bar0_uc (no cross-policy reuse).
    assert(acq(prebaked_completion_header()) == kFenceScopeSystem && rel(prebaked_completion_header()) == kFenceScopeSystem);
    {
        AqlPrebakedDispatch a = step[0], b = step[0];
        b.bar0_uc = 1;
        assert(!(a == b));
    }
    std::printf("test_w71_verify_bar0_agent_cpu: PASS (%zu dispatches, %zu collectives; default identical, toggle -> "
                "0 SYSTEM dispatch fences (-%zu L2 WB + -%zu L2 INV), fail-closed without UC audit bit)\n",
                step.size(), n_sysc, n_sysc, n_sysc);
    return 0;
}
