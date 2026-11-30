// SPDX-License-Identifier: AGPL-3.0-only
// Adaptive speculation governor for SuffixDecoding (arXiv 2411.04975): MAX_SPEC(p) = clamp(alpha * p, k_min,
// k_max) with alpha in [1,4], a measured-cost on/off gate, and the per-request prose hysteresis of the plan.
// Also the adapter that turns the pool into the shape the engine's drafter routing already uses (a linear
// draft chain plus a source tag), behind a flag that is OFF by default.
//
// Governor inputs per speculative cycle, all host-measured by the engine:
//   observe(proposed, accepted, verify_ms, draft_ms)
//     proposed  drafted tokens submitted to verification (without the bonus position)
//     accepted  drafts the target accepted
//     verify_ms wall time of the verify pass (proposed + 1 positions)
//     draft_ms  wall time spent producing the drafts (tree extraction, plus neuron drafter if any)
// The governor keeps a rolling window (not an exponential average) so a prose streak cannot be hidden by old
// good cycles. `efficiency` = (1 + accepted/cycle) * plain_ms / (verify_ms + draft_ms): committed tokens per
// unit of work relative to one plain decode step. It enables speculation above enable_ratio and disables it
// below disable_ratio (the gap is the hysteresis band); a disabled governor still emits one k_min probe every
// probe_every cycles so a workload change can bring it back.
//
// Prose guard: after w_off consecutive cycles with >= prose_min_proposed drafts and per-cycle acceptance below
// prose_alpha, alpha is forced to 1.0 (smallest speculation length) for w_cool cycles. The event is counted
// once per streak (`prose_events()`), so a long prose run cannot keep re-triggering the counter.
//
// Default-OFF adapter: `RouterConfig::enabled` is false in code. The engine flip (documented in
// docs/plan/TECH_PHASE_C.md, VJ-302) happens only after the C302-6 rig qualification passes; this header adds
// no environment reads and no engine wiring, so the flag can be evaluated on CPU first.
#pragma once

#include "core/suffix_pool.hpp"

#include <cstdint>
#include <deque>
#include <vector>

namespace vegajet::spec {

struct GovernorConfig {
    uint32_t k_min = 1;
    uint32_t k_max = 16;       // paper's clamp upper bound for MAX_SPEC
    uint32_t max_depth = 16;   // depth cap handed to the pool each cycle
    double alpha_min = 1.0, alpha_max = 4.0;
    double alpha_gain = 3.0;   // alpha = clamp(1 + alpha_gain * acceptance, alpha_min, alpha_max)
    uint32_t window = 32;      // rolling cycles behind acceptance / cost
    uint32_t min_cycles = 4;   // cycles before the on/off gate acts
    double enable_ratio = 1.02;   // efficiency above this -> on
    double disable_ratio = 0.98;  // efficiency below this -> off
    uint32_t probe_every = 32;    // disabled: one k_min probe cycle every N cycles
    double plain_ms = 6.0;        // measured plain decode step (caller calibrates; plan: 6.0 ms)
    double prose_alpha = 0.25;    // per-cycle acceptance below this counts as prose
    uint32_t prose_min_proposed = 4;
    uint32_t w_off = 8;           // consecutive prose cycles before the cool-down
    uint32_t w_cool = 16;         // cycles at alpha = 1
    double tau_override = 0.0;    // > 0: replace the automatic score threshold (neural mean accepted tokens)
    double tau_min = 1.0, tau_max = 6.0;  // plan clamp for tau
};

struct GovernorDecision {
    bool enabled = true;      // speculation may be used this cycle
    bool probe = false;       // this cycle is the periodic k_min probe of a disabled governor
    bool cooling = false;     // prose cool-down active: alpha forced to 1
    uint32_t k = 1;           // max spec tokens (MAX_SPEC); 0 = plain decode
    uint32_t max_depth = 16;
    double alpha = 1.0;
    double score_threshold = 1.0;  // tau: use a candidate tree only when SCORE(T) > tau
    double efficiency = 0.0;       // measured committed tokens per plain-step equivalent
    double acceptance = 0.0;       // rolling per-token acceptance
};

class SuffixGovernor {
public:
    explicit SuffixGovernor(GovernorConfig cfg = GovernorConfig());

    // One verification cycle. `proposed == 0` means the engine decoded without speculation.
    void observe(uint32_t proposed, uint32_t accepted, double verify_ms, double draft_ms = 0.0);
    void observe_plain(double ms) { observe(0, 0, ms, 0.0); }
    // Calibrate the plain-decode step cost used by the efficiency gate.
    void observe_plain_step(double ms);
    // Replace the automatic tau = 1 + accepted/cycle with the neural drafter's measured mean accepted tokens.
    void set_neural_mean_tokens(double tokens) { neural_mean_ = tokens; }

    GovernorDecision decide() const;

    double alpha() const;                // current alpha (1.0 during cool-down)
    double acceptance() const;           // rolling accepted / proposed
    double accepted_per_cycle() const;   // rolling accepted drafts per cycle
    double verify_us_per_token() const;  // measured verify cost, per verified position
    double efficiency() const;
    double tau() const;
    uint32_t max_spec() const;           // MAX_SPEC with the current alpha
    uint32_t cooling_remaining() const { return cool_left_; }
    uint64_t prose_events() const { return prose_events_; }
    uint64_t cycles() const { return cycles_; }
    bool enabled() const { return enabled_; }
    const GovernorConfig& config() const { return cfg_; }

    // SCORE(T) of a candidate tree (paper). Kept as a named helper so the engine gates on the same value.
    static double tree_score(const sfx::DraftTree& tree) { return tree.score; }

private:
    struct Sample {
        uint32_t proposed = 0;
        uint32_t accepted = 0;
        double verify_ms = 0.0;
        double draft_ms = 0.0;
    };

    GovernorConfig cfg_;
    std::deque<Sample> win_;
    uint32_t prose_streak_ = 0;
    uint32_t cool_left_ = 0;
    uint32_t since_off_ = 0;
    uint32_t probe_left_ = 0;
    uint64_t cycles_ = 0;
    uint64_t prose_events_ = 0;
    double neural_mean_ = 0.0;  // 0 = automatic tau
    bool enabled_ = true;
    // Rolling sums (recomputed from win_ on every observe; window <= a few dozen entries).
    uint32_t sum_proposed_ = 0, sum_accepted_ = 0;
    double sum_verify_ms_ = 0.0, sum_draft_ms_ = 0.0;
};

// ---------------------------------------------------------------------------------------------------------
// Drafter adapter. The engine's current route is `spec_cascade::CascadeStep` / `mtp_draft::BypassDecision`:
// a source tag plus a linear draft chain to verify after the committed prefix. RouterStep is that same shape
// for the suffix pool, so wiring C302-4 only has to copy `draft` / `match_length` across. No dependency on
// vegajet_core, so the decisions are unit-testable on CPU without a model.
// ---------------------------------------------------------------------------------------------------------
enum class SuffixSource : uint8_t { kNone = 0, kPerRequest = 1, kGlobal = 2 };
const char* suffix_source_name(SuffixSource source);

struct RouterConfig {
    // OFF in code. Flip only after the VJ-302 rig qualification (docs/plan/TECH_PHASE_C.md §1.5, C302-6):
    // the prose workload must be >= 0.99x legacy tok/s with identical tokens before this becomes the default.
    bool enabled = false;
    sfx::PoolLimits pool;
    sfx::DraftLimits limits;
    GovernorConfig governor;
};

struct RouterStep {
    bool enabled = false;      // governor allowed speculation this cycle
    bool probe = false;        // periodic probe of a disabled governor
    SuffixSource source = SuffixSource::kNone;
    std::vector<int32_t> draft;  // linear chain to verify after the committed prefix
    uint32_t match_length = 0;
    double score = 0.0;
    double score_threshold = 1.0;
    uint32_t max_spec = 0;

    bool proposed() const { return !draft.empty(); }
};

class SuffixDraftRouter {
public:
    explicit SuffixDraftRouter(RouterConfig cfg = RouterConfig());

    // New request: drops the per-request tree and its governor history; the global tree survives.
    void begin_request();
    void commit(int32_t token);  // one committed token (prompt prefill or accepted output)
    void commit(const std::vector<int32_t>& tokens);
    // After the verify pass: feed the governor and append the committed tokens (accepted drafts + bonus).
    void on_cycle_end(const std::vector<int32_t>& committed, uint32_t proposed, uint32_t accepted, double verify_ms,
                      double draft_ms = 0.0);
    void observe_cycle(uint32_t proposed, uint32_t accepted, double verify_ms, double draft_ms = 0.0);

    RouterStep decide();  // context = the per-request history tail
    RouterStep decide(const std::vector<int32_t>& context);

    void set_enabled(bool on) { cfg_.enabled = on; }
    bool enabled() const { return cfg_.enabled; }
    const SuffixGovernor& governor() const { return governor_; }
    const sfx::SuffixPool& pool() const { return pool_; }
    const RouterConfig& config() const { return cfg_; }

private:
    RouterConfig cfg_;
    sfx::SuffixPool pool_;
    SuffixGovernor governor_;
};

}  // namespace vegajet::spec
