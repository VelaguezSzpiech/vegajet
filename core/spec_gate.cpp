// SPDX-License-Identifier: AGPL-3.0-only
// Acceptance governor: windowed accept rate, auto-disable of a drafter that loses to raw decode, and the
// forced off switch for a continuous batch of three or more sequences. Decision trace with a reason id.
#include "core/spec_gate.hpp"

#include <algorithm>
#include <cmath>

namespace vegajet::spec_gate {

namespace {

// Expected committed tokens of one cycle with k drafts at per-position acceptance a: 1 + a + ... + a^k.
double expected_tokens(double a, uint32_t k) {
    if (k == 0) return 1.0;
    if (a >= 1.0) return static_cast<double>(k) + 1.0;
    return (1.0 - std::pow(a, static_cast<double>(k) + 1.0)) / (1.0 - a);
}

}  // namespace

const char* reason_name(Reason r) {
    switch (r) {
        case Reason::kDraft: return "drafting-pays";
        case Reason::kWarmup: return "warmup";
        case Reason::kBatchTooWide: return "batch>=3";
        case Reason::kLosingToRaw: return "losing-to-raw";
        case Reason::kLowAccept: return "low-accept";
        case Reason::kDisabledBackoff: return "disabled-backoff";
        case Reason::kProbe: return "probe";
    }
    return "unknown";
}

AcceptanceGovernor::AcceptanceGovernor(GovernorConfig cfg) : c_(cfg) {
    c_.window = std::max(1u, c_.window);
    c_.min_samples = std::min(c_.min_samples, c_.window);
    c_.k_max = std::max(1u, std::min(c_.k_max, kMaxGovernorDrafts));
    c_.probe_len = std::max(1u, std::min(c_.probe_len, c_.k_max));
    c_.probe_every = std::max(1u, c_.probe_every);
    k_ = std::max(1u, std::min(cfg.k_init ? cfg.k_init : c_.k_init, c_.k_max));
}

void AcceptanceGovernor::seed_raw_ms(double ms) {
    if (ms > 0.0 && raw_ms_ <= 0.0) raw_ms_ = ms;
}

void AcceptanceGovernor::set_batch(uint32_t sequences) { batch_ = std::max(1u, sequences); }

double AcceptanceGovernor::accept_rate() const {
    uint64_t proposed = 0, accepted = 0;
    for (const auto& s : win_) {
        proposed += s.proposed;
        accepted += s.accepted;
    }
    return proposed ? static_cast<double>(accepted) / static_cast<double>(proposed) : 0.0;
}

void AcceptanceGovernor::observe(uint32_t proposed, uint32_t accepted, double draft_ms, double verify_ms) {
    if (proposed == 0u) {  // a raw target step: refresh the baseline drafting has to beat
        if (verify_ms > 0.0) raw_ms_ = raw_ms_ > 0.0 ? 0.75 * raw_ms_ + 0.25 * verify_ms : verify_ms;
        return;
    }
    accepted = std::min(accepted, proposed);
    const double cycle_ms = draft_ms + verify_ms;
    if (cycle_ms <= 0.0) return;
    Sample s;
    s.proposed = proposed;
    s.accepted = accepted;
    s.cycle_ms = cycle_ms;
    win_.push_back(s);
    while (win_.size() > c_.window) win_.pop_front();
    const double a = accept_rate();
    tokens_per_ms_ = expected_tokens(a, proposed) / cycle_ms;
    if (win_.size() < c_.min_samples || raw_ms_ <= 0.0) {
        probe_in_flight_ = false;
        return;
    }
    const double raw_rate = 1.0 / raw_ms_;
    const bool wins = tokens_per_ms_ > raw_rate * c_.raw_margin && a >= c_.min_accept;
    if (disabled_) {
        if (probe_in_flight_ && wins) {  // the probe paid: speculation is back on
            disabled_ = false;
            since_disable_ = 0;
        }
        probe_in_flight_ = false;
        return;
    }
    if (!wins) {
        disabled_ = true;
        disable_reason_ = a < c_.min_accept ? Reason::kLowAccept : Reason::kLosingToRaw;
        since_disable_ = 0;
        ++disables_;
        return;
    }
    if (a >= 0.70 && k_ < c_.k_max) ++k_;
    else if (a < 0.50 && k_ > 1u) --k_;
}

Trace AcceptanceGovernor::decide() {
    Trace t;
    t.batch = batch_;
    t.samples = static_cast<uint32_t>(win_.size());
    t.accept_rate = accept_rate();
    t.tokens_per_ms = tokens_per_ms_;
    t.raw_tokens_per_ms = raw_ms_ > 0.0 ? 1.0 / raw_ms_ : 0.0;
    if (batch_ > c_.max_batch) {  // forced off while the batch stays that wide; the latch is untouched
        t.mode = DraftMode::kRaw;
        t.reason = Reason::kBatchTooWide;
        t.draft_len = 0;
        return t;
    }
    if (disabled_) {
        if (since_disable_ >= c_.probe_every) {
            since_disable_ = 0;
            probe_in_flight_ = true;
            ++probes_;
            t.mode = DraftMode::kDraft;
            t.reason = Reason::kProbe;
            t.draft_len = std::min(c_.probe_len, k_);
            t.expected_tokens = expected_tokens(t.accept_rate, t.draft_len);
            return t;
        }
        t.mode = DraftMode::kRaw;
        t.reason = disable_reason_;
        t.draft_len = 0;
        ++since_disable_;
        return t;
    }
    t.mode = DraftMode::kDraft;
    t.reason = t.samples < c_.min_samples ? Reason::kWarmup : Reason::kDraft;
    t.draft_len = k_;
    t.expected_tokens = expected_tokens(t.accept_rate, t.draft_len);
    return t;
}

}  // namespace vegajet::spec_gate
