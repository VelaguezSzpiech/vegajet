// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// Acceptance-aware speculative/raw gate. Model- and drafter-agnostic: it only sees per-cycle timings and the
// number of tokens each cycle emitted. Speculation pays only while (tokens per speculative cycle) / (cycle time)
// beats (1 token) / (raw step time). When it does not, the gate runs raw single steps for a back-off window and
// then probes speculation again. Raw steps are exact target steps, so the output stays lossless.
#include <cstdint>
#include <deque>

namespace vegajet::spec_gate {

struct Config {
    double   ema_alpha    = 0.25;  // weight of the newest sample
    double   margin       = 1.02;  // speculation must beat raw by this factor to stay on
    uint32_t warmup       = 2;     // speculative cycles before the first decision
    uint32_t backoff_min  = 32;    // raw steps after the first switch-off
    uint32_t backoff_max  = 1024;  // back-off doubles up to this on repeated failures
};

class Gate {
public:
    explicit Gate(Config c = {}) : c_(c), backoff_(c.backoff_min) {}

    // True: run a speculative cycle now. False: run one raw step.
    bool want_spec() const { return raw_left_ == 0u; }

    // One speculative cycle emitted `emitted` tokens (accepted + correction) in `ms`.
    void on_spec(uint32_t emitted, double ms) {
        if (ms <= 0.0) return;
        const double tpms = static_cast<double>(emitted) / ms;
        spec_tpms_ = n_spec_ ? (1.0 - c_.ema_alpha) * spec_tpms_ + c_.ema_alpha * tpms : tpms;
        ++n_spec_;
        if (n_spec_ < c_.warmup || raw_ms_ <= 0.0) return;
        if (spec_tpms_ * raw_ms_ < c_.margin) {           // tokens per raw-step-time below margin: speculation loses
            raw_left_ = backoff_;
            backoff_ = backoff_ * 2u > c_.backoff_max ? c_.backoff_max : backoff_ * 2u;
            n_spec_ = 0u;                                  // re-warm after the back-off
            ++switches_;
        } else {
            backoff_ = c_.backoff_min;
        }
    }

    // One raw step took `ms`.
    void on_raw(double ms) {
        if (ms > 0.0) raw_ms_ = raw_ms_ > 0.0 ? (1.0 - c_.ema_alpha) * raw_ms_ + c_.ema_alpha * ms : ms;
        if (raw_left_) --raw_left_;
    }

    // Seed the raw step cost (e.g. from a measured raw tg128 run) so the first decision needs no raw sample.
    void seed_raw_ms(double ms) { if (ms > 0.0 && raw_ms_ <= 0.0) raw_ms_ = ms; }

    uint32_t switches() const { return switches_; }
    double   raw_ms() const { return raw_ms_; }
    double   spec_tokens_per_ms() const { return spec_tpms_; }

private:
    Config   c_;
    double   spec_tpms_ = 0.0, raw_ms_ = 0.0;
    uint32_t n_spec_ = 0u, raw_left_ = 0u, backoff_, switches_ = 0u;
};


// ---------------------------------------------------------------------------------------------------------
// Acceptance governor.
//
// The gate above is a cycle-level timing comparison. The governor is the policy layer of the unified
// drafter contract: it owns one sliding window of (proposed, accepted) samples per drafter, turns them into
// a windowed accept rate, and answers one question per cycle with a trace the bench can print: draft K
// tokens or run a raw target step, and why.
//
// Three independent reasons keep or force drafting off:
//   * continuous batch B >= 3: with three or more sequences in the step the target pass is already
//     amortised over the batch, so one sequence's draft cannot pay for the drafter. Drafting is switched off
//     for as long as the batch stays that wide, and the drafter's own latch is untouched, so dropping back
//     to B <= 2 resumes it;
//   * losing to raw decode: measured tokens per cycle / cycle time below the raw step rate;
//   * windowed accept rate below the floor.
// A disabled drafter is probed every probe_every cycles with probe_len drafts; a probe that beats raw
// re-enables it, otherwise the latch stays and the trace names the reason it was disabled.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kMaxGovernorDrafts = 5;  // M = K + 1 <= 6, the GDN verify ring

enum class DraftMode : uint8_t { kDraft = 0, kRaw = 1 };

enum class Reason : uint8_t {
    kDraft = 0,        // drafting pays
    kWarmup,           // window not full yet: draft with the configured length
    kBatchTooWide,     // continuous batch >= 3
    kLosingToRaw,      // measured tokens per ms below raw decode
    kLowAccept,        // windowed accept rate below the floor
    kDisabledBackoff,  // disabled, waiting for the probe
    kProbe,            // this cycle is the probe of a disabled drafter
};
const char* reason_name(Reason r);

struct GovernorConfig {
    uint32_t window = 32;        // cycles in the acceptance window
    uint32_t min_samples = 8;    // cycles before the first disable decision
    uint32_t max_batch = 2;      // a continuous batch above this switches drafting off
    uint32_t k_max = kMaxGovernorDrafts;
    uint32_t k_init = 4;
    double   raw_margin = 1.02;  // drafting must beat the raw step rate by this factor
    double   min_accept = 0.20;  // windowed accept-rate floor
    uint32_t probe_every = 64;   // cycles between probes of a disabled drafter
    uint32_t probe_len = 1;      // drafts per probe cycle
};

struct Trace {
    DraftMode mode = DraftMode::kDraft;
    Reason reason = Reason::kWarmup;
    uint32_t draft_len = 0;          // K to propose this cycle (0 = raw step)
    uint32_t batch = 1;              // continuous batch width the decision was made for
    uint32_t samples = 0;            // cycles in the window
    double accept_rate = 0.0;        // windowed accepted / proposed
    double expected_tokens = 1.0;    // committed tokens per cycle at this accept rate and draft_len
    double tokens_per_ms = 0.0;      // measured while drafting
    double raw_tokens_per_ms = 0.0;  // measured raw decode
    bool drafting() const { return mode == DraftMode::kDraft && draft_len > 0; }
};

class AcceptanceGovernor {
public:
    explicit AcceptanceGovernor(GovernorConfig cfg = {});
    // Seeds the raw step cost (e.g. from a measured raw tg128 run) so the first decision needs no sample.
    void seed_raw_ms(double ms);
    // Continuous batch width of the next cycle (1 = a single sequence).
    void set_batch(uint32_t sequences);
    // One draft cycle: proposed drafts, accepted of them taken, wall time of draft and verify.
    void observe(uint32_t proposed, uint32_t accepted, double draft_ms, double verify_ms);
    // This cycle's decision. Consumes a probe credit when a disabled drafter gets one.
    Trace decide();

    double accept_rate() const;
    double raw_ms() const { return raw_ms_; }
    uint32_t k() const { return k_; }
    bool disabled() const { return disabled_; }
    Reason disable_reason() const { return disable_reason_; }
    uint64_t disables() const { return disables_; }
    uint64_t probes() const { return probes_; }

private:
    struct Sample {
        uint32_t proposed = 0;
        uint32_t accepted = 0;
        double cycle_ms = 0.0;
    };
    GovernorConfig c_;
    std::deque<Sample> win_;
    double raw_ms_ = 0.0;
    double tokens_per_ms_ = 0.0;
    uint32_t k_ = 4;
    uint32_t batch_ = 1;
    bool disabled_ = false;
    bool probe_in_flight_ = false;
    Reason disable_reason_ = Reason::kWarmup;
    uint32_t since_disable_ = 0;
    uint64_t disables_ = 0;
    uint64_t probes_ = 0;
};

} // namespace vegajet::spec_gate
