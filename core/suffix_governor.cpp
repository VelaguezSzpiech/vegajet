// SPDX-License-Identifier: AGPL-3.0-only
#include "core/suffix_governor.hpp"

#include <algorithm>
#include <cmath>

namespace vegajet::spec {
namespace {
double clamp(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }
}  // namespace

SuffixGovernor::SuffixGovernor(GovernorConfig cfg) : cfg_(cfg) {
    if (cfg_.k_max < cfg_.k_min) cfg_.k_max = cfg_.k_min;
    if (cfg_.window == 0) cfg_.window = 1;
    if (cfg_.w_off == 0) cfg_.w_off = 1;
    if (cfg_.alpha_max < cfg_.alpha_min) cfg_.alpha_max = cfg_.alpha_min;
    if (cfg_.tau_max < cfg_.tau_min) cfg_.tau_max = cfg_.tau_min;
    if (cfg_.plain_ms <= 0.0) cfg_.plain_ms = 6.0;
}

void SuffixGovernor::observe(uint32_t proposed, uint32_t accepted, double verify_ms, double draft_ms) {
    if (accepted > proposed) accepted = proposed;
    if (verify_ms < 0.0) verify_ms = 0.0;
    if (draft_ms < 0.0) draft_ms = 0.0;
    if (probe_left_ > 0) --probe_left_;  // the probe cycle has now been reported

    win_.push_back(Sample{proposed, accepted, verify_ms, draft_ms});
    sum_proposed_ += proposed;
    sum_accepted_ += accepted;
    sum_verify_ms_ += verify_ms;
    sum_draft_ms_ += draft_ms;
    while (win_.size() > cfg_.window) {
        const Sample& old = win_.front();
        sum_proposed_ -= old.proposed;
        sum_accepted_ -= old.accepted;
        sum_verify_ms_ -= old.verify_ms;
        sum_draft_ms_ -= old.draft_ms;
        win_.pop_front();
    }
    ++cycles_;

    // Prose guard: consecutive low-acceptance cycles force alpha to 1 for w_cool cycles, counted once.
    if (cool_left_ > 0) {
        prose_streak_ = 0;
        --cool_left_;
    } else if (proposed >= cfg_.prose_min_proposed && proposed > 0 &&
               static_cast<double>(accepted) / static_cast<double>(proposed) < cfg_.prose_alpha) {
        if (++prose_streak_ >= cfg_.w_off) {
            cool_left_ = cfg_.w_cool;
            prose_streak_ = 0;
            ++prose_events_;
        }
    } else {
        prose_streak_ = 0;
    }

    // On/off gate with hysteresis; before min_cycles the prior (on) is kept.
    if (cycles_ >= cfg_.min_cycles) {
        const double eff = efficiency();
        if (eff >= cfg_.enable_ratio) {
            enabled_ = true;
            since_off_ = 0;
        } else if (eff <= cfg_.disable_ratio && enabled_) {
            enabled_ = false;
            since_off_ = 0;
        }
    }
    if (!enabled_) {
        if (++since_off_ >= cfg_.probe_every) {
            probe_left_ = 1;
            since_off_ = 0;
        }
    } else {
        since_off_ = 0;
    }
}

void SuffixGovernor::observe_plain_step(double ms) {
    if (ms > 0.0) cfg_.plain_ms = ms;
}

double SuffixGovernor::alpha() const {
    if (cool_left_ > 0) return cfg_.alpha_min;
    return clamp(1.0 + cfg_.alpha_gain * acceptance(), cfg_.alpha_min, cfg_.alpha_max);
}

double SuffixGovernor::acceptance() const {
    if (sum_proposed_ == 0) return 0.0;
    return static_cast<double>(sum_accepted_) / static_cast<double>(sum_proposed_);
}

double SuffixGovernor::accepted_per_cycle() const {
    if (win_.empty()) return 0.0;
    return static_cast<double>(sum_accepted_) / static_cast<double>(win_.size());
}

double SuffixGovernor::verify_us_per_token() const {
    if (win_.empty()) return 0.0;
    const double positions = static_cast<double>(sum_proposed_) + static_cast<double>(win_.size());
    if (positions <= 0.0) return 0.0;
    return 1000.0 * sum_verify_ms_ / positions;
}

double SuffixGovernor::efficiency() const {
    if (win_.empty()) return 0.0;
    const double cost_ms = (sum_verify_ms_ + sum_draft_ms_) / static_cast<double>(win_.size());
    if (cost_ms <= 1e-9) return 0.0;  // no timing fed yet: do not claim a win
    const double expected = 1.0 + accepted_per_cycle();
    return expected * cfg_.plain_ms / cost_ms;
}

double SuffixGovernor::tau() const {
    if (cfg_.tau_override > 0.0) return clamp(cfg_.tau_override, cfg_.tau_min, cfg_.tau_max);
    const double auto_tau = 1.0 + accepted_per_cycle();
    return clamp(neural_mean_ > 0.0 ? neural_mean_ : auto_tau, cfg_.tau_min, cfg_.tau_max);
}

uint32_t SuffixGovernor::max_spec() const {
    const double p = std::max(0.0, accepted_per_cycle());
    uint32_t k = static_cast<uint32_t>(std::llround(alpha() * p));
    if (k < cfg_.k_min) k = cfg_.k_min;
    if (k > cfg_.k_max) k = cfg_.k_max;
    return k;
}

GovernorDecision SuffixGovernor::decide() const {
    GovernorDecision d;
    d.cooling = cool_left_ > 0;
    d.probe = probe_left_ > 0;
    d.enabled = enabled_ || d.probe;
    d.alpha = alpha();
    d.max_depth = cfg_.max_depth;
    d.score_threshold = tau();
    d.efficiency = efficiency();
    d.acceptance = acceptance();
    d.k = d.enabled ? max_spec() : 0;
    if (d.probe) d.k = cfg_.k_min;
    return d;
}

const char* suffix_source_name(SuffixSource source) {
    switch (source) {
        case SuffixSource::kPerRequest: return "per_request";
        case SuffixSource::kGlobal: return "global";
        case SuffixSource::kNone: break;
    }
    return "none";
}

SuffixDraftRouter::SuffixDraftRouter(RouterConfig cfg)
    : cfg_(cfg), pool_(cfg.pool), governor_(cfg.governor) {}

void SuffixDraftRouter::begin_request() {
    pool_.begin_request();
    governor_ = SuffixGovernor(cfg_.governor);
}

void SuffixDraftRouter::commit(int32_t token) { pool_.commit(token); }

void SuffixDraftRouter::commit(const std::vector<int32_t>& tokens) {
    for (int32_t t : tokens) pool_.commit(t);
}

void SuffixDraftRouter::observe_cycle(uint32_t proposed, uint32_t accepted, double verify_ms, double draft_ms) {
    governor_.observe(proposed, accepted, verify_ms, draft_ms);
}

void SuffixDraftRouter::on_cycle_end(const std::vector<int32_t>& committed, uint32_t proposed, uint32_t accepted,
                                     double verify_ms, double draft_ms) {
    commit(committed);
    observe_cycle(proposed, accepted, verify_ms, draft_ms);
}

RouterStep SuffixDraftRouter::decide() { return decide(pool_.request_history()); }

RouterStep SuffixDraftRouter::decide(const std::vector<int32_t>& context) {
    RouterStep step;
    const GovernorDecision d = governor_.decide();
    step.enabled = d.enabled;
    step.probe = d.probe;
    step.score_threshold = d.score_threshold;
    step.max_spec = d.k;
    if (!cfg_.enabled) {  // default-OFF adapter: the engine keeps its current drafter route
        step.enabled = false;
        step.max_spec = 0;
        return step;
    }
    if (!d.enabled || d.k == 0) return step;

    sfx::DraftLimits limits = cfg_.limits;
    limits.max_spec_tokens = d.k;
    if (limits.max_depth == 0 || (d.max_depth != 0 && limits.max_depth > d.max_depth))
        limits.max_depth = d.max_depth;
    const sfx::DraftTree tree = pool_.draft(context, limits);
    if (tree.empty()) return step;
    step.match_length = tree.match_length;
    step.score = tree.score;
    // The paper's handoff: only use the suffix tree when SCORE(T) reaches tau (otherwise the neural drafter
    // runs). Equality matters for k = 1: a deterministic single token has score exactly 1.0.
    if (tree.score + 1e-12 < d.score_threshold) return step;
    step.source = tree.source == sfx::TreeSource::kGlobal ? SuffixSource::kGlobal : SuffixSource::kPerRequest;
    step.draft = tree.best_chain();
    if (step.draft.size() > d.k) step.draft.resize(d.k);
    return step;
}

}  // namespace vegajet::spec
