// SPDX-License-Identifier: AGPL-3.0-only
// Speculative decoding locks: the KV rollback has to be exact (a rejected draft must leave no trace)
// and the governor has to switch speculation off on its own when the measured efficiency says so.
//
// Scope note: the governor and the paged-KV rollback below are the frozen interfaces the universal
// executor drives today. The separate spec-engine API that the spec workstream owns had not landed in
// this tree when this test was written, so nothing here asserts against it.
#include "core/paged_kv.hpp"
#include "core/suffix_governor.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what, const std::string& detail = std::string()) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s%s%s\n", what, detail.empty() ? "" : " -- ", detail.c_str());
    }
}

std::string fmt1(double v) {
    char b[64];
    std::snprintf(b, sizeof(b), "%.3f", v);
    return b;
}

std::vector<int32_t> tokens(uint32_t n, int32_t seed) {
    std::vector<int32_t> t(n);
    for (uint32_t i = 0; i < n; ++i) t[i] = seed + static_cast<int32_t>(i);
    return t;
}

// Concatenation of the first n recorded tokens across the sequence's blocks.
std::vector<int32_t> materialize(const vegajet::paged::PagedKv& kv, vegajet::paged::SeqId s, uint32_t n) {
    std::vector<int32_t> out;
    for (vegajet::paged::BlockId b : kv.block_table(s)) {
        for (int32_t t : kv.block_contents(b)) {
            if (out.size() == n) break;
            out.push_back(t);
        }
    }
    if (out.size() > n) out.resize(n);
    return out;
}

void test_rollback_is_exact() {
    vegajet::paged::PagedKv kv(64, 16);
    const auto s = kv.create();
    const auto full = tokens(40, 1000);
    check(kv.append(s, full.data(), 40), "40 tokens append");
    check(kv.length(s) == 40, "length follows the append", std::to_string(kv.length(s)));

    // Reject everything past position 20, as a verify pass that accepted no draft would.
    kv.truncate(s, 20);
    check(kv.length(s) == 20, "rollback restores the committed length", std::to_string(kv.length(s)));
    check(kv.blocks_needed(20) == kv.block_table(s).size(), "the block table shrinks to the committed prefix",
          std::to_string(kv.block_table(s).size()));
    const auto kept = materialize(kv, s, 20);
    check(kept == std::vector<int32_t>(full.begin(), full.begin() + 20), "the committed prefix is byte-exact");
    check(kv.check_invariants(), "the allocator is consistent after the rollback");

    // The rolled-back positions must be free for different tokens: no stale draft may survive.
    const auto redraft = tokens(5, 5000);
    check(kv.append(s, redraft.data(), 5), "a redraft appends over the rolled-back region");
    check(kv.length(s) == 25, "the sequence grows from the committed prefix", std::to_string(kv.length(s)));
    const auto after = materialize(kv, s, 25);
    std::vector<int32_t> expect(full.begin(), full.begin() + 20);
    expect.insert(expect.end(), redraft.begin(), redraft.end());
    check(after == expect, "the redrafted tokens replace the rejected ones exactly");
    check(kv.check_invariants(), "the allocator is consistent after the redraft");
}

void test_rollback_inside_a_shared_block_copies_first() {
    vegajet::paged::PagedKv kv(64, 16);
    const auto parent = kv.create();
    const auto seed = tokens(20, 100);   // one full block + one partial block
    check(kv.append(parent, seed.data(), 20), "the parent sequence appends");
    kv.take_copies();

    const auto child = kv.fork(parent);
    check(kv.length(child) == 20, "the fork starts at the parent's length", std::to_string(kv.length(child)));
    // Writing past the shared partial block must copy it, never mutate the parent's block.
    const auto extra = tokens(4, 900);
    check(kv.append(child, extra.data(), 4), "the child extends past the shared prefix");
    const auto copies = kv.take_copies();
    check(!copies.empty(), "a full block was copied-on-write", std::to_string(copies.size()));
    for (const auto& c : copies) {
        check(c.src != c.dst, "the copy targets a different block");
        check(c.tokens > 0, "the copy carries the shared prefix tokens");
    }

    const auto parent_view = materialize(kv, parent, 20);
    check(parent_view == seed, "the parent's tokens are untouched by the child");
    const auto child_view = materialize(kv, child, 24);
    std::vector<int32_t> expect = seed;
    expect.insert(expect.end(), extra.begin(), extra.end());
    check(child_view == expect, "the child sees its own extension");
    check(kv.check_invariants(), "the allocator is consistent after the fork");

    // Rolling the child back to the shared prefix must not touch the parent either.
    kv.truncate(child, 20);
    check(materialize(kv, child, 20) == seed, "rolling the child back restores the shared prefix");
    check(materialize(kv, parent, 20) == seed, "the parent is still intact after the child's rollback");
}

void test_governor_enables_worthwhile_speculation() {
    vegajet::spec::GovernorConfig gc;
    vegajet::spec::SuffixGovernor gov(gc);
    for (int i = 0; i < 32; ++i) gov.observe(4, 4, 6.0, 1.0);  // verify costs a plain step, drafts are cheap
    const auto d = gov.decide();
    check(d.enabled, "a cycle that commits more per unit of work keeps speculation on",
          "efficiency " + fmt1(gov.efficiency()));
    check(gov.efficiency() > gc.enable_ratio, "the measured efficiency clears the enable ratio",
          fmt1(gov.efficiency()) + " vs " + fmt1(gc.enable_ratio));
    check(d.k >= gc.k_min && d.k <= gc.k_max, "MAX_SPEC stays inside the clamp",
          std::to_string(d.k) + " in [" + std::to_string(gc.k_min) + ", " + std::to_string(gc.k_max) + "]");
    check(!d.cooling, "no prose cool-down on a speculative-friendly workload");
    check(gov.prose_events() == 0, "no prose event was recorded");
}

void test_governor_disables_losing_speculation() {
    vegajet::spec::GovernorConfig gc;
    vegajet::spec::SuffixGovernor gov(gc);
    // Two positions proposed, verified for 20 ms with 5 ms of drafting: the verify pass alone costs
    // several plain steps, so speculating loses. proposed stays under prose_min_proposed, so this is
    // the cost gate acting on its own, not the prose guard.
    for (int i = 0; i < 48; ++i) gov.observe(2, 1, 20.0, 5.0);
    check(gov.efficiency() < gc.disable_ratio, "the measured efficiency falls under the disable ratio",
          fmt1(gov.efficiency()) + " vs " + fmt1(gc.disable_ratio));
    const auto d = gov.decide();
    check(!d.enabled, "the governor switches speculation off by itself");
    check(gov.prose_events() == 0, "the cost gate fired, not the prose guard");

    // A disabled governor still probes so a workload change can bring speculation back.
    bool probed = false;
    for (uint32_t i = 0; i < gc.probe_every + 4 && !probed; ++i) {
        gov.observe(2, 1, 20.0, 5.0);
        probed = gov.decide().probe;
    }
    check(probed, "a disabled governor still emits a periodic probe");
}

void test_governor_prose_guard_cools_down() {
    vegajet::spec::GovernorConfig gc;
    vegajet::spec::SuffixGovernor gov(gc);
    // Prose: every draft proposed, none accepted, cycle after cycle.
    for (uint32_t i = 0; i < gc.w_off + 2; ++i) gov.observe(gc.prose_min_proposed, 0, 8.0, 4.0);
    check(gov.prose_events() >= 1, "a prose streak is counted", std::to_string(gov.prose_events()));
    check(gov.cooling_remaining() > 0, "the prose guard enters its cool-down",
          std::to_string(gov.cooling_remaining()) + " cycle(s) left");
    check(gov.alpha() == 1.0, "alpha is pinned to 1 during the cool-down", fmt1(gov.alpha()));
    check(gov.max_spec() == gc.k_min, "speculation drops to the minimum depth",
          std::to_string(gov.max_spec()));
    const auto d = gov.decide();
    check(d.cooling, "the decision reports the cool-down");
}

} // namespace

int main() {
    test_rollback_is_exact();
    test_rollback_inside_a_shared_block_copies_first();
    test_governor_enables_worthwhile_speculation();
    test_governor_disables_losing_speculation();
    test_governor_prose_guard_cools_down();
    if (failures != 0) {
        std::printf("test_universal_spec: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_universal_spec: all checks passed\n");
    return 0;
}
