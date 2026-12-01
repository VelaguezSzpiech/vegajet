// SPDX-License-Identifier: AGPL-3.0-only
// DSpark / D-Loop draft-loop policy (pure functions; no clock, no state, no device).
//
// DSpark (arXiv 2607.05147) keeps the parallel backbone for the first `n_par` positions
// and adds a cheap sequential tail (`n_seq`) for the positions where acceptance decays.
// D-Loop (arXiv 2610.07659) runs the drafter on its own draft inside one cycle
// (`loops` passes). Both change *what* is proposed, never how a draft is verified, so
// every schedule here is lossless by construction.
//
// The policy is a single pure call: `plan_schedule()` maps an acceptance snapshot plus
// a cycle cost model to a `Schedule`; `plan_cycle()` turns the head's per-position
// confidence into the keep mask that truncates the draft before verification.
// `loops` only grows past 1 when the modelled tokens/time actually improves
// (`min_loop_gain`), which is the same rule release/docs/CLI_REFERENCE.md documents for
// the opt-in flag.
#pragma once

#include <cstdint>
#include <vector>

namespace vegajet::draft {

struct Schedule {
    uint32_t n_par = 0; // parallel backbone rows per pass (tree width)
    uint32_t n_seq = 0; // cheap sequential tail rows (DSpark)
    uint32_t loops = 1; // drafter passes per cycle (D-Loop), 1 = today
    bool stop_on_confidence = true;
    float p_min = 0.35f;

    uint32_t width() const { return n_par; }                   // rows one pass emits in parallel
    uint32_t depth() const { return loops * (n_par + n_seq); } // verified positions per cycle
    uint32_t max_tokens() const { return depth(); }
};

struct ScheduleCfg {
    uint32_t k_max = 8;          // hard cap on verified positions per cycle
    uint32_t n_par_max = 8;      // widest parallel backbone
    uint32_t n_seq_max = 4;      // longest DSpark tail
    uint32_t loops_max = 2;      // D-Loop cap (the governor rejects L>1 anyway when it does not pay)
    uint32_t min_samples = 2;    // cycles before the measured rate replaces the warm width
    float seq_below = 0.5f;      // run the DSpark tail while acceptance is below this
    float p_min = 0.35f;         // per-position confidence floor
    double min_loop_gain = 1.02; // D-Loop must beat the shorter plan by this factor
};

// One verification window, as the governor reports it.
struct Acceptance {
    double proposed = 0;
    double accepted = 0;
    uint32_t cycles = 0;
};

// Cycle cost model, in milliseconds. `draft_ms` is ONE drafter pass; `verify_ms` is the
// fixed verify cost and `verify_per_token_ms` scales with the verified positions.
struct CycleCost {
    double draft_ms = 1.0;
    double verify_ms = 6.0;
    double verify_per_token_ms = 0.5;
};

double acceptance_rate(const Acceptance&);                          // 0 when no cycles
double expected_tokens(double alpha, uint32_t drafted);             // sum_{i=1..drafted} alpha^i
double cycle_rate(double alpha, const Schedule&, const CycleCost&); // expected tokens per ms

// DSpark/D-Loop policy. Deterministic: same snapshot, same schedule. `cycles <
// min_samples` returns the warm width (n_par_max clamped to k_max) so the first cycles
// are not blindly narrow.
Schedule plan_schedule(const Acceptance&, const ScheduleCfg&, const CycleCost&);
// Pure policy at its defaults (n_par_max rows, no tail, one pass): the shape a caller
// gets when the governor has no measurements yet.
Schedule default_schedule(const ScheduleCfg&);

// Prefix keep mask from per-position confidence: true up to the first position below
// p_min (or every row when stop_on_confidence is false). The mask is always a prefix,
// so dropping position i drops every later position.
std::vector<uint8_t> plan_cycle(const float* confidence, uint32_t rows, const Schedule&);

} // namespace vegajet::draft
