// SPDX-License-Identifier: AGPL-3.0-only
#include "core/spec_cascade.hpp"
#include "core/ds41_defaults.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <string_view>
#include <unordered_map>

namespace vegajet::spec_cascade {

namespace {

bool fail(std::string* err, const std::string& m) {
    if (err) *err = m;
    return false;
}

inline uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    return h;
}

void append(std::string* note, const std::string& m) {
    if (!note) return;
    if (!note->empty()) *note += "; ";
    *note += m;
}

} // namespace

const char* draft_source_name(DraftSource s) {
    return s == DraftSource::SUFFIX_ONLY ? "SUFFIX_ONLY" : "NEURAL_DRAFTER";
}

AdaptiveSuffixGovernor::AdaptiveSuffixGovernor(SuffixGovernorConfig cfg) : cfg_(cfg) {
    if (cfg_.window == 0) cfg_.window = 1;
    if (cfg_.min_attempts == 0) cfg_.min_attempts = 1;
    if (cfg_.probe_k == 0) cfg_.probe_k = 1;
    if (cfg_.backoff_cycles == 0) cfg_.backoff_cycles = 1;
    if (cfg_.min_accept_rate < 0.0) cfg_.min_accept_rate = 0.0;
    if (cfg_.min_accept_rate > 1.0) cfg_.min_accept_rate = 1.0;
}

void AdaptiveSuffixGovernor::clear_window() {
    win_proposed_.clear();
    win_accepted_.clear();
    sum_proposed_ = 0;
    sum_accepted_ = 0;
}

void AdaptiveSuffixGovernor::reset() {
    clear_window();
    fail_streak_ = 0;
    cooling_left_ = 0;
    enabled_ = true;
    probe_next_ = false;
    suffix_cycles_ = suffix_proposed_ = suffix_accepted_ = backoffs_ = probes_ = 0;
}

double AdaptiveSuffixGovernor::acceptance() const {
    if (sum_proposed_ == 0) return 0.0;
    return static_cast<double>(sum_accepted_) / static_cast<double>(sum_proposed_);
}

void AdaptiveSuffixGovernor::enter_backoff() {
    enabled_ = false;
    probe_next_ = false;
    cooling_left_ = cfg_.backoff_cycles;
    fail_streak_ = 0;
    clear_window();
    ++backoffs_;
}

void AdaptiveSuffixGovernor::observe_cycle(bool suffix_only, uint32_t proposed, uint32_t accepted,
                                            double /*verify_ms*/, double /*draft_ms*/) {
    if (!cfg_.enabled) return;
    if (accepted > proposed) accepted = proposed;
    // A probe is consumed only by a real SUFFIX_ONLY attempt: skipping a cycle with no suffix match keeps the
    // pending probe armed until the next candidate arrives.
    if (!enabled_ && probe_next_ && suffix_only) {
        ++probes_;
        probe_next_ = false;
        if (accepted > 0u) {
            enabled_ = true;
            fail_streak_ = 0;
            clear_window();
        } else {
            enter_backoff();
        }
        return;
    }
    if (!enabled_) {
        if (cooling_left_ > 0) {
            --cooling_left_;
            if (cooling_left_ == 0) probe_next_ = true;
        } else {
            probe_next_ = true;
        }
        return;
    }
    if (!suffix_only) return;
    ++suffix_cycles_;
    suffix_proposed_ += proposed;
    suffix_accepted_ += accepted;
    if (accepted == 0u) ++fail_streak_;
    else fail_streak_ = 0;
    win_proposed_.push_back(proposed);
    win_accepted_.push_back(accepted);
    sum_proposed_ += proposed;
    sum_accepted_ += accepted;
    while (win_proposed_.size() > cfg_.window) {
        sum_proposed_ -= win_proposed_.front();
        sum_accepted_ -= win_accepted_.front();
        win_proposed_.pop_front();
        win_accepted_.pop_front();
    }
    const bool fail_streak_hit = cfg_.fail_streak > 0 && fail_streak_ >= cfg_.fail_streak;
    const bool acceptance_low = win_proposed_.size() >= cfg_.min_attempts && acceptance() < cfg_.min_accept_rate;
    if (fail_streak_hit || acceptance_low) enter_backoff();
}

SuffixGovernorDecision AdaptiveSuffixGovernor::decide(uint32_t max_draft) const {
    SuffixGovernorDecision d;
    d.acceptance = acceptance();
    d.backoffs = backoffs_;
    d.probes = probes_;
    d.backoff_left = cooling_left_;
    if (!cfg_.enabled || max_draft == 0u) {
        d.enabled = true;
        d.k = max_draft;
        return d;
    }
    if (!enabled_) {
        if (probe_next_ && cooling_left_ == 0u) {
            d.enabled = true;
            d.probe = true;
            d.k = std::min<uint32_t>(std::max<uint32_t>(1u, cfg_.probe_k), max_draft);
        } else {
            d.enabled = false;
            d.k = 0u;
        }
        return d;
    }
    d.enabled = true;
    d.k = max_draft;
    return d;
}

CascadeConfig config_from_env(CascadeConfig base, std::string* note) {
    if (note) note->clear();
    if (const char* v = std::getenv("VEGAJET_SPEC_CASCADE")) {  // == kCascadeEnv
        const std::string s(v);
        if (s == "1") {
            base.enabled = true;
            // Zero-Tax match mode: when explicitly enabled, a suffix match is drafted even when its earlier
            // context has only a single (or few) prior occurrences. The confidence gate is kept off by default
            // and can be re-enabled by raising VEGAJET_SPEC_CASCADE_MIN above the chain length or by callers
            // constructing CascadeConfig directly with min_confidence > 0.
            base.min_confidence = 0.0;
        } else if (s == "0" || s.empty()) {
            base.enabled = false;
        } else {
            append(note, std::string(kCascadeEnv) + "='" + s + "' ignored (use 0 or 1)");
        }
    }
    if (const char* v = std::getenv("VEGAJET_SPEC_CASCADE_MIN")) {  // == kCascadeMinEnv
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        if (end != v && *end == '\0' && n >= 1 && n <= 64) base.min_confident = static_cast<uint32_t>(n);
        else append(note, std::string(kCascadeMinEnv) + "='" + v + "' ignored (use 1..64)");
    }
    // With a batched verify width announced (Ling up to 8, DS41 up to 12), the
    // default suffix draft budget is verify_max - 1 (5 rows of drafts at M<=6, 7 at M<=8); an explicit
    // VEGAJET_SPEC_CASCADE_MAX still overrides it.
    const uint32_t verify_rows = cascade_verify_rows_from_env();
    if (const char* ds = ds41_verify_setting()) {
        char* end = nullptr;
        long n = std::strtol(ds, &end, 10);
        if (*end == '\0' && n > kSafeBurstRows && n <= kMaxBurstRows) {
            base.single_pass_rows = static_cast<uint32_t>(n);
            if (base.max_draft == CascadeConfig{}.max_draft) base.max_draft = base.single_pass_rows - 1;
            base.max_burst_rows = base.single_pass_rows;
        }
    }
    if (verify_rows >= 2u && base.max_draft > verify_rows - 1u) base.max_draft = verify_rows - 1u;
    if (const char* v = std::getenv("VEGAJET_SPEC_CASCADE_MAX")) {
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        if (end != v && *end == '\0' && n >= 1 && n <= static_cast<long>(kMaxBurstRows)) {
            base.max_draft = static_cast<uint32_t>(n);
            base.explicit_max = true;
            // Default stays at the safe single lean pass (M <= 6); explicit MAX=7..12 opts into chained m4/m6
            // suffix bursts up to M=12 verify rows (MAX itself is the row budget M for the burst schedule).
            base.max_burst_rows = n <= static_cast<long>(kSafeBurstRows) ? kSafeBurstRows : static_cast<uint32_t>(n);
        } else {
            append(note, std::string(kCascadeMaxEnv) + "='" + v + "' ignored (use 1.." +
                            std::to_string(kMaxBurstRows) + ")");
        }
    }
    if (const char* v = std::getenv("VEGAJET_SPEC_MIN_MATCH")) {
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        if (end != v && *end == '\0' && n >= 1 && n <= 64) base.min_match = static_cast<uint32_t>(n);
        else append(note, std::string(kMinMatchEnv) + "='" + v + "' ignored (use 1..64)");
    }
    if (const char* v = std::getenv(kSpliceEnv)) {
        const std::string s(v);
        if (s == "1" || s == "on" || s == "true" || s == "yes" || s == "ON" || s == "TRUE" || s == "YES") {
            base.splice = true;
        } else if (s.empty() || s == "0" || s == "off" || s == "false" || s == "no" ||
                   s == "OFF" || s == "FALSE" || s == "NO") {
            base.splice = false;
        } else {
            append(note, std::string(kSpliceEnv) + "='" + s + "' ignored (use 0 or 1)");
        }
    }
    return base;
}


uint32_t cascade_verify_rows_from_env() {
    uint32_t rows = 0u;
    for (const char* env : {"VEGAJET_LING_VERIFY", "VEGAJET_DS41_VERIFY"}) {
        const char* v = std::string_view(env) == kDs41VerifyEnv ? ds41_verify_setting() : std::getenv(env);
        if (!v || !*v) continue;
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        const long limit = std::string_view(env) == kDs41VerifyEnv ? kMaxBurstRows : 8;
        if (end != v && *end == '\0' && n >= 2 && n <= limit)
            rows = std::max(rows, static_cast<uint32_t>(n));
    }
    return rows;
}

BurstPlan plan_burst(uint32_t verify_rows, uint32_t single_pass_rows) {
    BurstPlan p;
    if (verify_rows == 0u) return p;
    uint32_t rem = std::min(verify_rows, kMaxBurstRows);
    p.rows = rem;
    if (rem <= std::max(kSafeBurstRows, single_pass_rows)) {
        p.passes.push_back(rem);
        return p;
    }
    // M=7..12: chain two passes. Prefer a 6-row m6 pass when the remainder still fits a lean pass (>=4 rows),
    // otherwise use 4 rows so the tail never becomes a 1..3-row mop-up pass: 8->4+4, 10->6+4, 12->6+6.
    while (rem > kSafeBurstRows) {
        const uint32_t rest = rem - kLeanPassMaxRows;
        const uint32_t take = (rest >= 4u) ? kLeanPassMaxRows : 4u;
        p.passes.push_back(take);
        rem -= take;
    }
    if (rem > 0u) p.passes.push_back(rem);
    return p;
}

AdaptiveKConfig adaptive_k_from_env(AdaptiveKConfig base, std::string* note) {
    if (note) note->clear();
    if (const char* v = std::getenv("VEGAJET_MTP_P_MIN")) {
        const std::string s(v);
        if (s.empty() || s == "0") {
            base.p_min = 0.0;
        } else {
            char* end = nullptr;
            const double p = std::strtod(v, &end);
            if (end != v && *end == '\0' && std::isfinite(p) && p > 0.0 && p <= 1.0) base.p_min = p;
            else append(note, std::string(kMtpPMinEnv) + "='" + s + "' ignored (use (0,1] or 0)");
        }
    }
    return base;
}

double top1_pair_probability(float top1_logit, float top2_logit) {
    if (!std::isfinite(top1_logit) || !std::isfinite(top2_logit)) return -1.0;
    const double gap = static_cast<double>(top1_logit) - static_cast<double>(top2_logit);
    if (gap >= 0.0) return 1.0 / (1.0 + std::exp(-gap));
    const double e = std::exp(gap);
    return e / (1.0 + e);
}

namespace {

bool dspark_env_on(const char* v) {
    if (!v || !*v) return false;
    const std::string s(v);
    return s == "1" || s == "on" || s == "true" || s == "yes" || s == "ON" || s == "TRUE" || s == "YES";
}

bool dspark_env_off(const char* v) {
    if (!v) return false;
    const std::string s(v);
    return s.empty() || s == "0" || s == "off" || s == "false" || s == "no" || s == "OFF" || s == "FALSE" || s == "NO";
}

}  // namespace

bool verify_lean_m2_from_env() { return dspark_env_on(std::getenv(kVerifyLeanM2Env)); }

DsparkConfidenceConfig dspark_confidence_from_env(DsparkConfidenceConfig base, std::string* note) {
    if (note) note->clear();
    if (base.max_keep == 0u) base.max_keep = 1u;
    const bool lean_m2 = verify_lean_m2_from_env();

    // VJ_DS41_DSPARK_DYN_DEPTH: explicit 0/1 wins; default ON when VJ_DS41_DSPARK=1.
    bool dyn_seen = false, dyn_on = false;
    if (const char* dv = std::getenv(kDsparkDynDepthEnv)) {
        if (dspark_env_on(dv)) { dyn_seen = true; dyn_on = true; }
        else if (dspark_env_off(dv)) { dyn_seen = true; dyn_on = false; }
        else append(note, std::string(kDsparkDynDepthEnv) + "='" + std::string(dv) + "' ignored (use 0 or 1)");
    }
    const bool dspark_on = dspark_env_on(std::getenv("VJ_DS41_DSPARK"));
    const bool dyn = dyn_seen ? dyn_on : (dspark_on || base.dyn_depth);
    const bool kill = dyn_seen && !dyn_on;

    bool pmin_seen = false;
    if (const char* v = std::getenv(kDsparkPMinEnv)) {
        const std::string s(v);
        if (dspark_env_off(v)) {
            base.p_min = 0.0;
            pmin_seen = true;
        } else {
            char* end = nullptr;
            const double p = std::strtod(v, &end);
            if (end != v && *end == '\0' && std::isfinite(p) && p > 0.0 && p <= 1.0) {
                base.p_min = p;
                pmin_seen = true;
            } else {
                append(note, std::string(kDsparkPMinEnv) + "='" + s + "' ignored (use (0,1] or 0)");
            }
        }
    }

    bool kmin_seen = false;
    if (const char* v = std::getenv(kDsparkKMinEnv)) {
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        if (end != v && *end == '\0' && n >= 1 &&
            n <= static_cast<long>(std::max(1u, base.max_keep))) {
            base.min_keep = static_cast<uint32_t>(n);
            kmin_seen = true;
        } else {
            append(note, std::string(kDsparkKMinEnv) + "='" + std::string(v) + "' ignored (use 1.." +
                            std::to_string(std::max(1u, base.max_keep)) + ")");
        }
    }

    if (kill) {  // VJ_DS41_DSPARK_DYN_DEPTH=0: hard kill switch for confidence truncation on this path.
        base.p_min = 0.0;
        base.dyn_depth = false;
        base.lean_m2 = false;
        return base;
    }

    base.lean_m2 = lean_m2;
    if (lean_m2 && !pmin_seen && !(base.p_min > 0.0)) base.p_min = kDsparkDefaultPMin;
    if (dyn) {
        if (!pmin_seen && !(base.p_min > 0.0)) base.p_min = kDsparkDefaultPMin;
        // K_min=1 (M=2) under the opt-in lean path; default stays K_min=2 (M>=3).
        if (!kmin_seen && base.min_keep <= 1u) base.min_keep = lean_m2 ? 1u : kDsparkDefaultKMin;
    }
    if (base.max_keep == 0u) base.max_keep = 1u;
    if (base.min_keep < 1u) base.min_keep = 1u;
    if (base.min_keep > base.max_keep) base.min_keep = base.max_keep;
    base.dyn_depth = dyn;
    return base;
}

double dspark_confidence_probability(float conf_logit) {
    if (!std::isfinite(conf_logit)) return 0.0;
    const double x = static_cast<double>(conf_logit);
    if (x >= 0.0) return 1.0 / (1.0 + std::exp(-x));
    const double e = std::exp(x);
    return e / (1.0 + e);
}

DsparkDepthChoice dspark_lean_m2_choose(const float* probs, uint32_t n, const DsparkConfidenceConfig& cfg) {
    DsparkDepthChoice best{};
    if (n == 0u || probs == nullptr) return best;
    const uint32_t max_keep = std::min(n, std::max(1u, cfg.max_keep));
    const uint32_t min_keep = std::min(max_keep, std::max(1u, cfg.min_keep));
    const double lean_ver = (cfg.lean_m2_verify_ms > 0.0 && std::isfinite(cfg.lean_m2_verify_ms))
                                ? cfg.lean_m2_verify_ms : kLeanM2VerifyMs;
    const double draft = (cfg.draft_ms > 0.0 && std::isfinite(cfg.draft_ms)) ? cfg.draft_ms : kDsparkDraftMs;
    auto verify_m = [lean_ver](uint32_t m) -> double {
        switch (m) {
        case 2u: return lean_ver;
        case 3u: return 19.8;
        case 4u: return 21.6;
        case 5u: return 24.3;
        case 6u: return 25.4;
        default: return 25.4 + static_cast<double>(m > 6u ? m - 6u : 0u) * 1.1;
        }
    };
    double prod = 1.0, sum = 1.0;
    best.k = min_keep;
    best.expected = 1.0;
    best.cost_ms = verify_m(min_keep + 1u) + draft;
    best.rate = -1.0;
    for (uint32_t k = 1u; k <= max_keep; ++k) {
        double p = static_cast<double>(probs[k - 1u]);
        if (!std::isfinite(p) || p < 0.0) p = 0.0;
        if (p > 1.0) p = 1.0;
        prod *= p;
        sum += prod;
        if (k < min_keep) continue;
        const double cost = verify_m(k + 1u) + draft;
        const double rate = cost > 0.0 ? sum / cost : 0.0;
        if (rate > best.rate * (1.0 + 1e-12)) {
            best.k = k;
            best.expected = sum;
            best.cost_ms = cost;
            best.rate = rate;
        }
    }
    return best;
}

uint32_t dspark_confidence_keep_probs(const float* probs, uint32_t n, const DsparkConfidenceConfig& cfg) {
    if (n == 0u || probs == nullptr) return 0u;
    const uint32_t max_keep = std::min(n, std::max(1u, cfg.max_keep));
    const uint32_t min_keep = std::min(max_keep, std::max(1u, cfg.min_keep));
    if (!(cfg.p_min > 0.0) || !std::isfinite(cfg.p_min)) return max_keep;
    if (cfg.lean_m2) return dspark_lean_m2_choose(probs, n, cfg).k;
    double run = 1.0;
    for (uint32_t i = 0; i < max_keep; ++i) {
        double p = static_cast<double>(probs[i]);
        if (!std::isfinite(p) || p < 0.0) p = 0.0;
        if (p > 1.0) p = 1.0;
        run *= p;
        if (run < cfg.p_min) return std::max(min_keep, i);
    }
    return max_keep;
}

uint32_t dspark_confidence_keep_logits(const float* conf_logits, uint32_t n, const DsparkConfidenceConfig& cfg) {
    if (n == 0u || conf_logits == nullptr) return 0u;
    const uint32_t max_keep = std::min(n, std::max(1u, cfg.max_keep));
    std::vector<float> p(max_keep);
    for (uint32_t i = 0; i < max_keep; ++i)
        p[i] = static_cast<float>(dspark_confidence_probability(conf_logits[i]));
    return dspark_confidence_keep_probs(p.data(), max_keep, cfg);
}

std::vector<int32_t> dspark_truncate_draft(const std::vector<int32_t>& draft, const float* conf_logits,
                                           const DsparkConfidenceConfig& cfg) {
    if (draft.empty()) return {};
    const uint32_t want_cap = std::min<uint32_t>(static_cast<uint32_t>(draft.size()), std::max(1u, cfg.max_keep));
    const uint32_t keep = conf_logits ? dspark_confidence_keep_logits(conf_logits, want_cap, cfg) : want_cap;
    return std::vector<int32_t>(draft.begin(), draft.begin() + static_cast<std::ptrdiff_t>(keep));
}

// ---------------------------------------------------------------------------------------------------------
// Throughput-aware dynamic draft depth (cost-aware k* with the k = 0 raw M = 1 fallback).
// ---------------------------------------------------------------------------------------------------------
namespace {

// Measured M = 3..6 verify table (ms): ver(3)=19.8, ver(4)=21.6, ver(5)=24.3, ver(6)=25.4.
// M = 2 (one neural draft) is interpolated from C(0)=9.37 and ver(3); M > 6 extends the last slope.
inline double depth_seed_ver(uint32_t m, double raw_ms) {
    if (m == 2u) return 0.5 * (raw_ms + 19.8);
    if (m == 3u) return 19.8;
    if (m == 4u) return 21.6;
    if (m == 5u) return 24.3;
    if (m == 6u) return 25.4;
    if (m > 6u) return 25.4 + static_cast<double>(m - 6u) * 1.1;
    return raw_ms;
}

// Also used for callers constructing a fixed governor without parsing the environment.
void seed_fixed_costs(DepthCostConfig& cfg) {
    cfg.draft_ms = kFixedDraftMs;
    if (cfg.seed_ver_ms[2] <= 0.0) {
        cfg.seed_ver_ms[2] = kLeanM2VerifyMs;
        cfg.auto_lean_seed = true;
    }
}

}  // namespace

CostAwareDepthGovernor::CostAwareDepthGovernor(DepthCostConfig cfg) : cfg_(cfg) {
    if (cfg_.k_max > 12u) cfg_.k_max = 12u;
    if (cfg_.probe_k == 0u) cfg_.probe_k = 1u;
    if (cfg_.reprobe_every == 0u) cfg_.reprobe_every = 1u;
    if (!(cfg_.raw_ms > 0.0) || !std::isfinite(cfg_.raw_ms)) cfg_.raw_ms = 9.37;
    if (!(cfg_.draft_ms > 0.0) || !std::isfinite(cfg_.draft_ms)) cfg_.draft_ms = 2.7;
    if (!std::isfinite(cfg_.hysteresis) || cfg_.hysteresis < 0.0) cfg_.hysteresis = 0.0;
    if (!(cfg_.ema > 0.0) || cfg_.ema > 1.0) cfg_.ema = 0.25;
    if (cfg_.suffix_probe_match == 0u) cfg_.suffix_probe_match = 8u;
    if (cfg_.fixed_cost) seed_fixed_costs(cfg_);
    cfg_.smart_v2 = cfg_.smart_v2 && cfg_.k0_verify_row && cfg_.k0_m1 && !cfg_.raw_step && !cfg_.fixed_cost;
    cfg_.recover_stale = cfg_.enabled && cfg_.recover_stale && cfg_.smart_v2;
    if (cfg_.smart_v2) {
        // A verify root is not the scalar 9.37 ms plan. Use the existing
        // verify calibration until the first M=1 observation replaces it.
        if (!(cfg_.seed_ver_ms[1] > 0))
            cfg_.seed_ver_ms[1] = cfg_.raw_ms_override ? cfg_.raw_ms : kFixedM1VerifyMs;
        if (cfg_.seed_ver_ms[2] == kLeanM2VerifyMs)
            cfg_.seed_ver_ms[2] = depth_seed_ver(2, cfg_.seed_ver_ms[1]);
        if (cfg_.draft_ms == kDsparkDraftMs) cfg_.draft_ms = kFixedDraftMs;
    }
    reset();
}

void CostAwareDepthGovernor::reset() {
    for (uint32_t m = 0; m < 13u; ++m) { ver_ms_[m] = 0.0; ver_n_[m] = 0u; ver_seed_[m] = 0.0; }
    for (uint32_t m = 2u; m <= 12u; ++m) {
        const double seed = cfg_.seed_ver_ms[m] > 0.0 ? cfg_.seed_ver_ms[m] : depth_seed_ver(m, cfg_.raw_ms);
        ver_ms_[m] = seed;
        ver_seed_[m] = seed;
        // V2 seeds are forecasts, not samples. Replace each width on its
        // first completed verify; never rescale M1 from a faster M2 kernel.
        ver_n_[m] = cfg_.smart_v2 ? 0u : 21u;
    }
    draft_ms_ = cfg_.draft_ms;
    draft_n_ = 0;
    for (float& p : probs_ema_) p = 0.0f;
    probs_n_ema_ = 0;
    accept_ema_ = 0;
    accept_samples_ = last_accept_ = recent_sum_ = 0;
    cur_k_ = 0;
    zero_pinned_ = false;
    probe_due_ = false;
    zero_streak_ = 0;
    since_reprobe_ = 0;
    raw_steps_ = probe_steps_ = reprobes_ = 0;
    decision_step_ = last_recovery_ = 0;
    recovery_attempts_ = recovery_measured_ = recovery_profitable_ = 0;
    for (uint64_t& step : verify_step_) step = 0;
    recovery_interval_ = std::max(8u, cfg_.reprobe_every);
    pending_recovery_m_ = 0;
}

void CostAwareDepthGovernor::observe_verify(uint32_t m, double ms) {
    if (cfg_.fixed_cost || m < (cfg_.k0_m1 ? 1u : 2u) || m > 12u || !(ms > 0.0) || !std::isfinite(ms)) return;
    // A real, paced recovery verify can replace a stale high sample. Never
    // discount a slow result or artificially age a measurement toward a guess.
    const bool recovered = cfg_.recover_stale && pending_recovery_m_ == m &&
        decision_step_ - verify_step_[m] >= recovery_interval_ && ms < ver_ms_[m];
    if (ver_n_[m] == 0u || recovered) {
        ver_ms_[m] = ms;
    } else if (ver_ms_[m] <= 0.0) {
        ver_ms_[m] = ms;
    } else {
        ver_ms_[m] = (1.0 - cfg_.ema) * ver_ms_[m] + cfg_.ema * ms;
    }
    if (ver_n_[m] < 0xFFFFFFFFu) ++ver_n_[m];
    if (cfg_.recover_stale) verify_step_[m] = decision_step_;
}

double CostAwareDepthGovernor::verify_ms(uint32_t m) const {
    if (m == 1u && cfg_.k0_m1 && cfg_.fixed_cost) return kFixedM1VerifyMs;
    if (m == 1u && cfg_.k0_m1 && ver_n_[1]) return ver_ms_[1];
    if (m <= 1u) return m && cfg_.smart_v2 ? cfg_.seed_ver_ms[1] : cfg_.raw_ms;
    if (m > 12u) m = 12u;
    // Smart short verifies share a kernel family. Use the nearest sampled
    // width's measured/seed ratio until this width gets its own observation.
    // Otherwise an M2 sample of 20 ms loses to a stale M3 seed of 19.8 ms
    // even on near-certain misses. Do not extrapolate into M1 or M5+.
    if (cfg_.smart_v2 && m <= 4 && !ver_n_[m]) {
        for (unsigned delta = 1; delta <= 2; ++delta)
            for (unsigned i : {m - delta, m + delta})
                if (i >= 2 && i <= 4 && ver_n_[i]) return ver_seed_[m] * (ver_ms_[i] / ver_seed_[i]);
    }
    if (ver_ms_[m] > 0.0) return ver_ms_[m];
    // Unseen M: interpolate between the nearest known widths; M > 6 extrapolates the last slope.
    uint32_t lo = 0, hi = 0;
    for (uint32_t k = 2u; k <= 12u; ++k) {
        if (ver_ms_[k] <= 0.0) continue;
        if (k <= m) lo = k;
        else if (hi == 0u) hi = k;
    }
    if (lo && hi) {
        const double t = static_cast<double>(m - lo) / static_cast<double>(hi - lo);
        return ver_ms_[lo] + (ver_ms_[hi] - ver_ms_[lo]) * t;
    }
    if (lo) return ver_ms_[lo] + static_cast<double>(m - lo) * 1.1;
    if (hi) return ver_ms_[hi] * static_cast<double>(m) / static_cast<double>(hi);
    return depth_seed_ver(m, cfg_.raw_ms);
}

double CostAwareDepthGovernor::cycle_cost_ms(uint32_t k) const {
    if (k == 0u) return cfg_.k0_verify_row ? verify_ms(cfg_.k0_m1 ? 1u : 2u) : cfg_.raw_ms;
    return verify_ms(k + 1u) + draft_ms_;
}

double CostAwareDepthGovernor::expected_tokens(uint32_t k, const float* probs, uint32_t n_probs) const {
    if (k == 0u) return 1.0;
    double prod = 1.0, sum = 1.0;
    for (uint32_t j = 0; j < k; ++j) {
        double p = (probs && j < n_probs) ? static_cast<double>(probs[j]) : 0.0;
        if (!std::isfinite(p) || p < 0.0) p = 0.0;
        if (p > 1.0) p = 1.0;
        prod *= p;
        sum += prod;
    }
    return sum;
}

double CostAwareDepthGovernor::cycle_rate(uint32_t k, const float* probs, uint32_t n_probs) const {
    const double c = cycle_cost_ms(k);
    return c > 0.0 ? expected_tokens(k, probs, n_probs) / c : 0.0;
}

DepthGovDecision CostAwareDepthGovernor::evaluate(uint32_t cap, const float* probs, uint32_t n_probs, bool paid) const {
    DepthGovDecision d;
    const uint32_t hard_cap = std::min<uint32_t>(cap, cfg_.k_max);
    const uint32_t cap_eff = (probs && n_probs) ? std::min<uint32_t>(hard_cap, n_probs) : 0u;
    d.table.reserve(cap_eff + 1u);
    for (uint32_t k = 0; k <= cap_eff; ++k) {
        DepthGovRow row;
        row.k = k;
        row.expected = expected_tokens(k, probs, n_probs);
        // After readback the draft cost is sunk, even if only the root is verified.
        row.cost_ms = cycle_cost_ms(k) + (paid && !k ? draft_ms_ : 0.0);
        row.rate = row.cost_ms > 0.0 ? row.expected / row.cost_ms : 0.0;
        d.table.push_back(row);
    }
    // argmax over k in [k_min, cap_eff]; strict comparison keeps the shorter depth on ties (k = 0 wins).
    uint32_t best = 0;
    double best_rate = -1.0;
    const uint32_t start = std::min<uint32_t>(cfg_.k_min, cap_eff);
    for (uint32_t k = start; k <= cap_eff; ++k) {
        const double r = d.table[k].rate;
        if (r > best_rate * (1.0 + 1e-12)) { best = k; best_rate = r; }
    }
    d.k = best;
    d.raw_step = (best == 0u);
    d.expected = d.table[best].expected;
    d.cost_ms = d.table[best].cost_ms;
    d.rate = d.table[best].rate;
    return d;
}

DepthGovDecision CostAwareDepthGovernor::choose(uint32_t cap, const float* probs, uint32_t n_probs) {
    if (cfg_.recover_stale) { ++decision_step_; pending_recovery_m_ = 0; }
    DepthGovDecision d = evaluate(cap, probs, n_probs, cfg_.smart_v2);
    const bool was_probe = probe_due_;
    if (was_probe) { probe_due_ = false; ++probe_steps_; }
    // Cache the per-slot confidence EMA so a zero-pinned policy can re-argmax without a GPU launch.
    if (probs && n_probs) {
        const uint32_t m = std::min<uint32_t>(n_probs, static_cast<uint32_t>(sizeof(probs_ema_) / sizeof(probs_ema_[0])));
        for (uint32_t j = 0; j < m; ++j) {
            double p = static_cast<double>(probs[j]);
            if (!std::isfinite(p) || p < 0.0) p = 0.0;
            if (p > 1.0) p = 1.0;
            probs_ema_[j] = static_cast<float>(probs_n_ema_ == 0u ? p : (1.0 - cfg_.ema) * probs_ema_[j] + cfg_.ema * p);
        }
        probs_n_ema_ = std::max(probs_n_ema_, m);
    }
    const bool ignore_hyst = was_probe || (++since_reprobe_ >= cfg_.reprobe_every);
    if (since_reprobe_ >= cfg_.reprobe_every) { since_reprobe_ = 0; ++reprobes_; }
    const uint32_t best_k = d.k;
    uint32_t pick = best_k;
    if (!ignore_hyst && cur_k_ != best_k && cur_k_ < d.table.size()) {
        const double cur_rate = d.table[cur_k_].rate;
        if (d.table[best_k].rate <= cur_rate * (1.0 + cfg_.hysteresis)) pick = cur_k_;
    }
    // Confidence can be pessimistic on code. When the cost model (or hysteresis)
    // prefers zero without rejection evidence, verify the available draft instead.
    if (!pick && cap && !allow_zero()) {
        pick = std::min(cap, cfg_.k_max);
        if (cfg_.smart_v2 && d.table.size() > 1) {
            // Insufficient rejection evidence for zero is not evidence for K=max.
            pick = std::max_element(d.table.begin() + 1, d.table.end(),
                [](const auto& a, const auto& b) { return a.rate < b.rate; })->k;
        } else if (d.table.size() > 1) pick = std::min(pick, uint32_t(d.table.size() - 1));
        else if (pick) {
            d.cost_ms = cycle_cost_ms(pick);
            d.expected = 1.0;
            d.rate = 1.0 / d.cost_ms;
        }
    }
    // A confidence-only probe can pay for proposals repeatedly without ever
    // obtaining new speculative timing evidence. On a confident paid probe,
    // occasionally verify a bounded real prefix even if the old table says zero.
    if (cfg_.recover_stale && ver_n_[1] && was_probe && pick == 0u && d.table.size() > 1u &&
        probs && n_probs && std::isfinite(probs[0]) && probs[0] >= 0.8f && probs[0] <= 1.0f &&
        decision_step_ - last_recovery_ >= recovery_interval_) {
        const uint32_t k = std::min({std::max(1u, cfg_.probe_k), 3u, uint32_t(d.table.size() - 1u)});
        const uint32_t m = k + 1u;
        if (!ver_n_[m] || decision_step_ - verify_step_[m] >= recovery_interval_) {
            pick = k;
            d.recovery = true;
            ++recovery_attempts_;
            pending_recovery_m_ = m;
            last_recovery_ = decision_step_;
        }
    }
    cur_k_ = pick;
    zero_pinned_ = pick == 0u;
    zero_streak_ = 0;
    if (zero_pinned_ && cfg_.raw_step) {
        // Entry and an unsuccessful probe each commit one scalar root. Count
        // that root too: probe on every Nth interval, not every N+1 steps.
        ++raw_steps_;
        zero_streak_ = 1;
        if (cfg_.force_probe && cfg_.reprobe_every == 1) probe_due_ = true;
    }
    d.k = pick;
    d.raw_step = (pick == 0u);
    d.probe = was_probe;
    if (pick < d.table.size()) {
        d.expected = d.table[pick].expected;
        d.cost_ms = d.table[pick].cost_ms;
        d.rate = d.table[pick].rate;
    }
    return d;
}

void CostAwareDepthGovernor::note_weak_misses() {
    if (!cfg_.smart_v2 || cfg_.k_min || !allow_zero() || recent_sum_) return;
    // A weak miss cannot justify skipping a proposal when even one
    // guaranteed token via M2 + draft is cheaper than the measured root.
    if (cycle_cost_ms(1) <= cycle_cost_ms(0)) return;
    zero_pinned_ = true;
    cur_k_ = zero_streak_ = 0;
}

DepthGovDecision CostAwareDepthGovernor::choose_raw() {
    if (cfg_.recover_stale) { ++decision_step_; pending_recovery_m_ = 0; }
    ++raw_steps_;
    ++zero_streak_;
    ++since_reprobe_;
    if (since_reprobe_ >= cfg_.reprobe_every) {
        since_reprobe_ = 0;
        ++reprobes_;
        // Periodic zero-cost re-probe: clear hysteresis and re-argmax the cached confidence EMA.
        // A scheduled raw-floor probe uses fresh confidence; a stale high
        // EMA from a preceding easy span must not shorten that interval.
        if (!(cfg_.raw_step && cfg_.force_probe) && probs_n_ema_ > 0u) {
            const DepthGovDecision e = evaluate(std::min<uint32_t>(probs_n_ema_, cfg_.k_max), probs_ema_, probs_n_ema_);
            if (e.k > 0u && e.rate > (1.0 / cycle_cost_ms(0u)) * (1.0 + cfg_.hysteresis)) probe_due_ = true;
        }
    }
    // A cold confidence EMA cannot discover a new easy span by itself.
    if ((cfg_.smart_v2 && zero_streak_ >= std::min(2u, cfg_.reprobe_every)) ||
        (cfg_.force_probe && zero_streak_ >= cfg_.reprobe_every)) {
        probe_due_ = true;
        zero_streak_ = 0;
    }
    DepthGovDecision d;
    d.k = 0u;
    d.raw_step = true;
    d.probe = false;
    d.expected = 1.0;
    d.cost_ms = cycle_cost_ms(0u);
    d.rate = 1.0 / d.cost_ms;
    d.table.push_back(DepthGovRow{0u, 1.0, d.cost_ms, d.rate});
    return d;
}

void CostAwareDepthGovernor::observe_accept(uint32_t proposed, uint32_t accepted) {
    if (!proposed) return;
    accepted = std::min(proposed, accepted);
    accept_ema_ = accept_samples_ ? (1.0 - cfg_.ema) * accept_ema_ + cfg_.ema * accepted : accepted;
    ++accept_samples_;
    recent_sum_ = last_accept_ + accepted;
    last_accept_ = accepted;
    if (!allow_zero()) {
        zero_pinned_ = false;
        zero_streak_ = 0;
    }
}

void CostAwareDepthGovernor::observe_cycle(bool raw_step, uint32_t k_proposed, uint32_t accepted,
                                            double verify_ms_obs, double draft_ms,
                                            uint32_t suffix_match_len, bool comparable_verify) {
    if (suffix_match_len) note_suffix_match(suffix_match_len);
    if (!cfg_.fixed_cost && draft_ms > 0.0 && std::isfinite(draft_ms) && (!raw_step || k_proposed == 0u)) {
        draft_ms_ = cfg_.smart_v2 && !draft_n_ ? draft_ms : (1.0 - cfg_.ema) * draft_ms_ + cfg_.ema * draft_ms;
        ++draft_n_;
    }
    if (raw_step) return;  // C(0) stays the seeded raw M=1 step cost
    observe_accept(k_proposed, accepted);
    if (pending_recovery_m_) {
        // A shorter smart-exit width, a serial fallback, a tree or a missing timer is not
        // a measurement of the requested linear batch. Never refresh the stale bin from it.
        const bool observed = comparable_verify && k_proposed + 1u == pending_recovery_m_ &&
            verify_ms_obs > 0.0 && std::isfinite(verify_ms_obs) && draft_ms > 0.0 && std::isfinite(draft_ms);
        bool profitable = false;
        if (observed) {
            observe_verify(pending_recovery_m_, verify_ms_obs);
            ++recovery_measured_;
            const double cost = verify_ms_obs + draft_ms;
            profitable = cost < (1.0 + std::min(k_proposed, accepted)) * cycle_cost_ms(0u);
            if (profitable) ++recovery_profitable_;
        }
        const uint32_t base = std::max(8u, cfg_.reprobe_every);
        recovery_interval_ = profitable ? base : std::max(base, std::min(256u, 2u * std::min(256u, recovery_interval_)));
        pending_recovery_m_ = 0;
    } else if (k_proposed <= cfg_.k_max && verify_ms_obs > 0.0) {
        observe_verify(k_proposed + 1u, verify_ms_obs);
    }
}

void CostAwareDepthGovernor::note_suffix_match(uint32_t match_len) {
    if (zero_pinned_ && match_len >= cfg_.suffix_probe_match) probe_due_ = true;
}

void CostAwareDepthGovernor::note_easy_cycle(uint32_t accepted) {
    if (zero_pinned_ && accepted > 0u) probe_due_ = true;
    if (accepted) observe_accept(accepted, accepted);
}

DepthCostConfig depth_gov_from_env(DepthCostConfig base, std::string* note) {
    if (note) note->clear();
    if (const char* v = std::getenv(kDepthGovEnv)) {
        if (dspark_env_on(v)) base.enabled = true;
        else if (dspark_env_off(v)) base.enabled = false;
        else append(note, std::string(kDepthGovEnv) + "='" + std::string(v) + "' ignored (use 0 or 1)");
    }
    // Match the engine's exact opt-in for the numerically distinct TargetSeed path.
    if (const char* v = std::getenv(kDepthGovRawStepEnv)) base.raw_step = std::string_view(v) == "1";
    if (base.raw_step) base.fixed_cost = base.force_probe = true;
    if (const char* v = std::getenv(kDepthGovFixedCostEnv); v && *v) {
        if (dspark_env_on(v)) base.fixed_cost = true;
        else if (dspark_env_off(v)) base.fixed_cost = false;
        else append(note, std::string(kDepthGovFixedCostEnv) + "='" + v + "' ignored (use 0 or 1)");
    }
    if (const char* v = std::getenv(kDepthGovReprobeEnv)) {
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        if (end != v && *end == '\0' && n >= 1 && n <= 4096) base.reprobe_every = static_cast<uint32_t>(n);
        else append(note, std::string(kDepthGovReprobeEnv) + "='" + v + "' ignored (use 1..4096)");
    }
    if (const char* v = std::getenv(kDepthGovHystEnv)) {
        char* end = nullptr;
        const double x = std::strtod(v, &end);
        if (end != v && *end == '\0' && std::isfinite(x) && x >= 0.0 && x <= 10.0) base.hysteresis = x;
        else append(note, std::string(kDepthGovHystEnv) + "='" + v + "' ignored (use 0..10)");
    }
    if (const char* v = std::getenv(kDepthGovProbeEnv)) {
        if (dspark_env_on(v)) base.force_probe = true;
        else if (dspark_env_off(v)) base.force_probe = false;
        else append(note, std::string(kDepthGovProbeEnv) + "='" + v + "' ignored (use 0 or 1)");
    }
    if (const char* v = std::getenv(kDepthGovRecoveryEnv)) {
        if (dspark_env_on(v)) base.recover_stale = true;
        else if (dspark_env_off(v)) base.recover_stale = false;
        else append(note, std::string(kDepthGovRecoveryEnv) + "='" + v + "' ignored (use 0 or 1)");
    }
    if (const char* v = std::getenv(kDepthGovProbeKEnv)) {
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        if (end != v && *end == '\0' && n >= 1 && n <= static_cast<long>(base.k_max)) base.probe_k = static_cast<uint32_t>(n);
        else append(note, std::string(kDepthGovProbeKEnv) + "='" + v + "' ignored (use 1.." + std::to_string(base.k_max) + ")");
    }
    if (const char* v = std::getenv(kDepthGovRawMsEnv)) {
        char* end = nullptr;
        const double x = std::strtod(v, &end);
        if (end != v && *end == '\0' && std::isfinite(x) && x > 0.0 && x <= 1000.0) {
            base.raw_ms = x;
            base.raw_ms_override = true;
        }
        else append(note, std::string(kDepthGovRawMsEnv) + "='" + v + "' ignored (use (0,1000])");
    }
    if (base.fixed_cost) {
        seed_fixed_costs(base);
    } else if (verify_lean_m2_from_env()) {
        if (base.seed_ver_ms[2] <= 0.0) {
            base.seed_ver_ms[2] = kLeanM2VerifyMs;
            base.auto_lean_seed = true;
        }
        if (std::fabs(base.draft_ms - 2.7) < 1e-12) base.draft_ms = kDsparkDraftMs;
    }
    return base;
}

ds41round::Config round_config(const DepthCostConfig& cfg, uint32_t giga_width) {
    ds41round::Config c;
    constexpr double giga[] = {0, 17.97, 19.04, 21.30, 23.60, 26.50, 28.46,
                               30.50, 32.50, 34.50, 36.50, 38.20, 39.94};
    if (giga_width) {
        c.verify_ms.fill(0);
        for (uint32_t m = 1; m <= std::min(giga_width, ds41round::max_m); ++m)
            c.verify_ms[m] = giga[m];
    }
    c.raw_seed_ms = cfg.raw_ms;
    c.draft_ms = cfg.draft_ms;
    c.hysteresis = cfg.hysteresis;
    c.reprobe = cfg.reprobe_every;
    c.ema = cfg.ema;
    c.fixed = cfg.fixed_cost;
    // Never use the legacy extrapolated slope beyond the measured table.
    for (uint32_t m = 1; m <= ds41round::max_m; ++m)
        if (cfg.seed_ver_ms[m] > 0 && (!giga_width || (m <= giga_width && !(m == 2 && cfg.auto_lean_seed))))
            c.verify_ms[m] = cfg.seed_ver_ms[m];
    return c;
}

ZeroTaxCascade::ZeroTaxCascade(CascadeConfig cfg)
    : cfg_(cfg), governor_(cfg.governor) {
    cfg_.support_order = std::min(16u, std::max(1u, cfg_.support_order));
    cfg_.min_match = std::max(1u, cfg_.min_match);
    cfg_.adaptive_min_match = std::min(cfg_.min_match, std::max(1u, cfg_.adaptive_min_match));
    if (cfg_.short_match_window == 0u) cfg_.short_match_window = kShortMatchWindow;
    if (!std::isfinite(cfg_.adaptive_min_ema) || cfg_.adaptive_min_ema < 0.0 || cfg_.adaptive_min_ema > 1.0)
        cfg_.adaptive_min_ema = kAdaptiveMinMatchEma;
    if (cfg_.short_match_rearm == 0u) cfg_.short_match_rearm = 1u;
}

void ZeroTaxCascade::observe_cycle(bool suffix_only, uint32_t proposed, uint32_t accepted,
                                   double verify_ms, double draft_ms) {
    if (accepted > proposed) accepted = proposed;
    if (proposed > 0u) {
        const double ratio = static_cast<double>(accepted) / static_cast<double>(proposed);
        ema_accept_ = 0.75 * ema_accept_ + 0.25 * ratio;
        if (ema_accept_ < 0.0) ema_accept_ = 0.0;
        if (ema_accept_ > 1.0) ema_accept_ = 1.0;
    }
    if (cfg_.splice && (suffix_only || proposed > 0u)) {
        const bool short_miss = last_cycle_short_ && accepted <= last_cycle_short_prefix_;
        if (short_miss) {
            if (!short_backoff_) {
                short_backoff_ = true;
                ++st_.short_match_backoffs;
            }
            short_ok_streak_ = 0u;
        } else if (accepted > 0u) {
            if (short_backoff_ && ++short_ok_streak_ >= cfg_.short_match_rearm) {
                short_backoff_ = false;
                short_ok_streak_ = 0u;
            }
        } else {
            short_ok_streak_ = 0u;
        }
        last_cycle_short_ = false;
        last_cycle_short_prefix_ = 0u;
    }
    governor_.observe_cycle(suffix_only, proposed, accepted, verify_ms, draft_ms);
}

void ZeroTaxCascade::reserve(size_t tokens) {
    idx_.reserve(tokens);
    ctx_total_.reserve(tokens + 1);
    ctx_follow_.reserve(tokens + 1);
}

void ZeroTaxCascade::clear() {
    idx_.clear();
    governor_.reset();
    st_ = {};
    ctx_total_.clear();
    ctx_follow_.clear();
    ctx_total_short_.clear();
    ctx_follow_short_.clear();
    ema_accept_ = 0.70;
    short_backoff_ = false;
    short_ok_streak_ = 0u;
    last_cycle_short_ = false;
    last_cycle_short_prefix_ = 0u;
}

uint32_t ZeroTaxCascade::effective_max_draft() const {
    if (cfg_.max_draft == 0u) return 0u;
    if (!cfg_.splice || cfg_.explicit_max) return cfg_.max_draft;
    uint32_t budget = cfg_.max_draft;
    if (cfg_.max_burst_rows > 1u) {
        const uint32_t wide = std::min<uint32_t>(cfg_.max_burst_rows - 1u, kMaxBurstRows - 1u);
        budget = std::max(budget, wide);
    }
    return std::min<uint32_t>(budget, kMaxBurstRows - 1u);
}

ZeroTaxCascade::RecentSuffixMatch ZeroTaxCascade::recent_suffix_match(const std::vector<int32_t>& tail,
                                                                      uint32_t length) const {
    RecentSuffixMatch rm;
    // Reject ineligible lengths before walking the recency window. Both callers
    // use this private search only for adaptive short matches.
    if (!cfg_.splice || length < cfg_.adaptive_min_match || length >= cfg_.min_match ||
        short_backoff_ || !(ema_accept_ >= cfg_.adaptive_min_ema)) return rm;
    const auto& h = idx_.history();
    const int64_t n = static_cast<int64_t>(h.size());
    if (length == 0u || n < 2 || n < static_cast<int64_t>(length)) return rm;
    const int64_t window = static_cast<int64_t>(std::max<uint32_t>(1u, cfg_.short_match_window));
    const int64_t min_start = n > window ? n - window : 0;
    const int64_t min_end = std::max<int64_t>(static_cast<int64_t>(length) - 1,
                                              min_start + static_cast<int64_t>(length) - 1);
    auto q_tok = [&](size_t back) -> int32_t {
        if (back < tail.size()) return tail[tail.size() - 1u - back];
        const size_t hi = back - tail.size();
        if (hi >= h.size()) return 0;
        return h[h.size() - 1u - hi];
    };
    for (int64_t e = n - 2; e >= min_end; --e) {
        bool match = true;
        for (uint32_t k = 0; k < length; ++k) {
            if (q_tok(k) != h[static_cast<size_t>(e - static_cast<int64_t>(k))]) {
                match = false;
                break;
            }
        }
        if (!match) continue;
        ++rm.occurrences;
        if (rm.end < 0) {
            rm.end = e;  // scanning backwards: the first hit is the most recent occurrence
            rm.newest_distance = static_cast<uint32_t>(n - 1 - e);
        }
    }
    rm.ok = rm.end >= 0 && rm.occurrences > 0u;
    return rm;
}

std::vector<int32_t> ZeroTaxCascade::recent_continuation(const RecentSuffixMatch& rm, uint32_t max_tokens) const {
    if (rm.end < 0 || max_tokens == 0u) return {};
    const auto& h = idx_.history();
    const size_t start = static_cast<size_t>(rm.end) + 1u;
    const auto first = h.begin() + start;
    return {first, first + std::min<size_t>(max_tokens, h.size() - start)};
}

bool ZeroTaxCascade::adaptive_short_allowed(const RecentSuffixMatch& rm, uint32_t length) const {
    if (!rm.ok) return false;
    // 2-token matches must be unique in the recent window; 3-token matches may be unique or very recent
    // (<= 64 tokens back) so a repeating code/prose phrase still qualifies.
    if (length <= 2u) return rm.occurrences == 1u;
    return rm.occurrences == 1u || rm.newest_distance <= 64u;
}

uint64_t ZeroTaxCascade::ctx_hash(const std::vector<int32_t>& seq, size_t end, uint32_t order) const {
    uint64_t h = 0xCBF29CE484222325ull ^ order;
    for (size_t i = end - order; i < end; ++i) h = mix(h, static_cast<uint32_t>(seq[i]));
    return h;
}

void ZeroTaxCascade::commit(int32_t token) {
    idx_.push(token);
    const auto& h = idx_.history();
    if (cfg_.splice) {
        for (uint32_t ord = 1u; ord < cfg_.support_order; ++ord) {
            if (h.size() <= ord) continue;
            const uint64_t sc = mix(ctx_hash(h, h.size() - 1u, ord), ord);
            ++ctx_total_short_[sc];
            ++ctx_follow_short_[mix(sc, static_cast<uint32_t>(token))];
        }
    }
    if (h.size() <= cfg_.support_order) return;
    const uint64_t c = ctx_hash(h, h.size() - 1u, cfg_.support_order);
    ++ctx_total_[c];
    ++ctx_follow_[mix(c, static_cast<uint32_t>(token))];
}

SuffixDraft ZeroTaxCascade::suffix_draft() const {
    SuffixDraft d;
    d.match_length = idx_.longest_match().length;
    const uint32_t budget = effective_max_draft();
    if (d.match_length == 0u || budget == 0u) return d;
    uint32_t eff_min = cfg_.min_match;
    bool adaptive = false;
    RecentSuffixMatch rm;
    if (cfg_.splice && d.match_length < cfg_.min_match) {
        rm = recent_suffix_match({}, d.match_length);
        if (adaptive_short_allowed(rm, d.match_length)) {
            adaptive = true;
            eff_min = d.match_length;
        }
    }
    d.effective_min_match = eff_min;
    d.adaptive_short = adaptive;
    // A chain shorter than the effective floor can never be confident (confident stays 0, source stays
    // NEURAL_DRAFTER): skip the degree/confidence walk and its per-step vector allocations on the hot path.
    if (d.match_length < eff_min) return d;
    if (adaptive) {
        d.tokens = recent_continuation(rm, budget);
        d.recent_end = rm.end;
    } else {
        d.tokens = idx_.draft(budget);
    }
    score_suffix(d, {});
    return d;
}

void ZeroTaxCascade::score_suffix(SuffixDraft& d, const std::vector<int32_t>& tail) const {
    d.degree = tail.empty() ? idx_.continuation_degrees(d.tokens) : idx_.continuation_degrees_after(tail, d.tokens);
    d.tokens.resize(d.degree.size());  // a draft() chain always walks fully; keep the two in step regardless
    const size_t K = d.tokens.size();
    const auto& h = idx_.history();
    const uint32_t N = d.adaptive_short ? std::max(1u, std::min<uint32_t>(cfg_.support_order, d.match_length))
                                        : cfg_.support_order;
    const auto& total_map = (N == cfg_.support_order) ? ctx_total_ : ctx_total_short_;
    const auto& follow_map = (N == cfg_.support_order) ? ctx_follow_ : ctx_follow_short_;
    const uint32_t key_order = (N == cfg_.support_order) ? cfg_.support_order : N;
    std::vector<int32_t> seq;  // last N history tokens followed by the chain
    if (h.size() + tail.size() >= N) {
        const auto nt = std::min<size_t>(tail.size(), N);
        seq.reserve(size_t(N) + K);
        seq.assign(h.end() - static_cast<std::ptrdiff_t>(N - nt), h.end());
        seq.insert(seq.end(), tail.end() - static_cast<std::ptrdiff_t>(nt), tail.end());
        seq.insert(seq.end(), d.tokens.begin(), d.tokens.end());
    }
    d.support.reserve(K);
    d.prob.reserve(K);
    d.confidence.reserve(K);
    double c = 1.0;
    bool run = d.match_length >= d.effective_min_match;
    for (size_t j = 0; j < K; ++j) {
        uint32_t n = 0, f = 0;
        if (!seq.empty()) {
            const uint64_t ch = ctx_hash(seq, N + j, N);
            const uint64_t look = (N == cfg_.support_order) ? ch : mix(ch, key_order);
            const auto it = total_map.find(look);
            if (it != total_map.end()) {
                n = it->second;
                const auto jt = follow_map.find(mix(look, static_cast<uint32_t>(d.tokens[j])));
                if (jt != follow_map.end()) f = jt->second;
            }
        }
        const double p = static_cast<double>(f) / static_cast<double>(n + 1u);
        c *= std::min(1.0 / static_cast<double>(std::max(1u, d.degree[j])), p);
        d.support.push_back(n);
        d.prob.push_back(static_cast<float>(p));
        d.confidence.push_back(static_cast<float>(c));
        if (run && c >= cfg_.min_confidence && c > 0.0) ++d.confident;
        else run = false;
    }
}

// Keep probabilities conditional here. The legacy confidence vector already
// contains a cumulative product; multiplying those entries would double-cut.
static void append_suffix(ds41round::Draft& out, const SuffixDraft& s, uint32_t take) {
    out.match = s.match_length;
    out.adaptive_short = s.adaptive_short;
    for (uint32_t j = 0; j < take && out.n < out.ids.size(); ++j) {
        out.ids[out.n] = s.tokens[j];
        out.p[out.n++] = std::min(s.prob[j], 1.f / std::max(1u, s.degree[j]));
    }
}

ds41round::Draft ZeroTaxCascade::round_suffix() const {
    const auto candidate = peek();
    ds41round::Draft out;
    append_suffix(out, candidate.suffix, static_cast<uint32_t>(candidate.draft.size()));
    return out;
}

std::vector<ds41round::Draft> ZeroTaxCascade::round_splices(const ds41round::Draft& neural, uint32_t room,
                                                           bool weak_tail) const {
    if (!cfg_.enabled || (!cfg_.splice && !weak_tail) || neural.n > neural.ids.size()) return {};
    const auto cap = std::min(room, cfg_.splice ? effective_max_draft() : neural.n);
    std::vector<ds41round::Draft> choices;
    std::vector<int32_t> tail;
    // Consider continuations after each eligible neural prefix BEFORE picking K.
    // A changed ID invalidates all subsequent Markov confidences and IDs.
    for (uint32_t prefix = 1; prefix <= neural.n && prefix < cap; ++prefix) {
        tail.push_back(neural.ids[prefix - 1]);
        if (!cfg_.splice && neural.p[prefix] >= 0.5f) continue;
        auto ext = extension_after(tail, cap - prefix);
        if (ext.tokens.empty() || (prefix < neural.n && ext.match_length < prefix + 2)) continue;
        // If this just repeats the next neural ID, the next prefix covers it.
        if (prefix < neural.n && ext.tokens.front() == neural.ids[prefix]) continue;
        SuffixDraft suffix;
        suffix.tokens = std::move(ext.tokens);
        suffix.match_length = ext.match_length;
        suffix.effective_min_match = ext.effective_min_match;
        suffix.adaptive_short = ext.adaptive_short;
        score_suffix(suffix, tail);
        if (!suffix.confident) continue;
        choices.push_back(neural);
        auto& out = choices.back();
        out.neural = out.n = prefix;
        append_suffix(out, suffix, suffix.confident);
    }
    return choices;
}

void ZeroTaxCascade::observe_round(const ds41round::Choice& c, uint32_t accepted, bool censored) {
    if (!cfg_.enabled) return;
    const bool suffix = c.source == ds41round::Source::Suffix;
    const bool splice = c.source == ds41round::Source::Splice;
    const auto tested = std::min(c.k, accepted + uint32_t(!censored));
    last_cycle_short_ = (suffix || (splice && tested > c.draft.neural)) && c.draft.adaptive_short;
    last_cycle_short_prefix_ = splice ? c.draft.neural : 0u;
    if (c.k) {
        ++st_.steps;
        if (suffix) {
            ++st_.suffix_only;
            st_.suffix_tokens += c.k;
            st_.adaptive_short_steps += last_cycle_short_;
        } else ++st_.neural;
        if (splice) {
            ++st_.splice_steps;
            st_.splice_tokens += c.k - c.draft.neural;
        }
    }
    if (tested || !c.k) observe_cycle(suffix, tested, accepted);
}

SuffixExtension ZeroTaxCascade::extension_after(const std::vector<int32_t>& tail, uint32_t max_tokens) const {
    SuffixExtension e;
    if (tail.empty() || max_tokens == 0u) return e;
    const auto m = idx_.longest_match_after(tail);
    e.match_length = m.length;
    uint32_t eff_min = cfg_.min_match;
    bool adaptive = false;
    RecentSuffixMatch rm;
    if (cfg_.splice && m.length > 0u && m.length < cfg_.min_match) {
        rm = recent_suffix_match(tail, m.length);
        if (adaptive_short_allowed(rm, m.length)) {
            adaptive = true;
            eff_min = m.length;
        }
    }
    e.effective_min_match = eff_min;
    e.adaptive_short = adaptive;
    if (m.length == 0u || m.length < eff_min) return e;
    if (adaptive) {
        e.tokens = recent_continuation(rm, max_tokens);
        e.recent_end = rm.end;
    } else {
        e.tokens = idx_.draft_after(tail, max_tokens);
    }
    return e;
}

uint32_t ZeroTaxCascade::splice_after_neural(std::vector<int32_t>& draft, uint32_t max_total_drafts) {
    if (!cfg_.enabled || !cfg_.splice || draft.empty()) return 0u;
    const uint32_t cap = std::min<uint32_t>(max_total_drafts, kMaxBurstRows - 1u);
    if (draft.size() >= cap) return 0u;
    const uint32_t extra = cap - static_cast<uint32_t>(draft.size());
    const uint32_t prefix = static_cast<uint32_t>(draft.size());
    const SuffixExtension ext = extension_after(draft, extra);
    if (ext.tokens.empty()) return 0u;
    const uint32_t add = std::min<uint32_t>(static_cast<uint32_t>(ext.tokens.size()), extra);
    draft.insert(draft.end(), ext.tokens.begin(),
                 ext.tokens.begin() + static_cast<std::ptrdiff_t>(add));
    ++st_.splice_steps;
    st_.splice_tokens += add;
    if (ext.adaptive_short) {
        last_cycle_short_ = true;
        last_cycle_short_prefix_ = prefix;
    } else {
        last_cycle_short_ = false;
        last_cycle_short_prefix_ = 0u;
    }
    return add;
}

uint32_t ZeroTaxCascade::splice_weak_tail(std::vector<int32_t>& draft, const float* probs) const {
    return splice_weak_tail_impl(draft, probs, cfg_.max_draft);
}

uint32_t ZeroTaxCascade::splice_weak_tail_impl(std::vector<int32_t>& draft, const float* probs, uint32_t cap) const {
    const auto n = static_cast<uint32_t>(draft.size());
    if (!cfg_.enabled || !probs || n < 2 || n > cap) return n;
    for (uint32_t j = 0; j < n; ++j) {
        if (!std::isfinite(probs[j]) || probs[j] < 0.f || probs[j] > 1.f) return n;
        if (probs[j] >= 0.5f) continue;
        if (!j) return n;  // never replace the anchor-conditioned first prediction
        const auto ext = extension_after({draft.begin(), draft.begin() + j}, n - j);
        // Require two committed tokens in the match and a complete replacement.
        // A Markov chain cannot resume after changing one of its input IDs.
        if (ext.match_length < j + 2 || ext.tokens.size() != n - j) return n;
        const auto diff = std::mismatch(ext.tokens.begin(), ext.tokens.end(), draft.begin() + j);
        if (diff.first == ext.tokens.end()) return n;
        const auto keep = static_cast<uint32_t>(diff.second - draft.begin());
        if (probs[keep] >= 0.5f) return n;
        std::copy(diff.first, ext.tokens.end(), diff.second);
        return keep;
    }
    return n;
}

uint32_t ZeroTaxCascade::splice_m12_tail(std::vector<int32_t>& draft, float* probs,
                                        ds41tree::Alternatives& runner) const {
    // Replacing already-budgeted tree rows does not extend the linear cascade.
    const uint32_t keep = splice_weak_tail_impl(draft, probs, runner.id.size());
    if (keep < draft.size()) {
        // The entire replacement comes from the suffix match. Never rank it
        // with the old neural scores or attach children conditioned on old IDs.
        // Ranking only: a complete match should retain reach across a long tail.
        constexpr float suffix_prior = .95f;
        std::fill(probs + keep, probs + draft.size(), suffix_prior);
        std::fill(runner.id.begin() + keep, runner.id.end(), -1);
    }
    return keep;
}

CascadeStep ZeroTaxCascade::peek() const {
    CascadeStep s;
    if (!cfg_.enabled) return s;
    const uint32_t budget = effective_max_draft();
    const SuffixGovernorDecision gd = governor_.decide(budget);
    s.governor_enabled = gd.enabled;
    s.governor_probe = gd.probe;
    s.governor_k = gd.k;
    s.suffix = suffix_draft();
    const uint32_t need_conf = std::max(1u, s.suffix.adaptive_short ? 1u : cfg_.min_confident);
    if (s.suffix.confident >= need_conf) {
        // Adaptive SuffixGovernor: while backed off (novel prose) the caller gets NEURAL_DRAFTER so the
        // DSpark neural draft (and any splice/extension tail) runs instead of spending verify rows on a
        // failing suffix continuation. A probe cycle is granted a lean k=1 prefix. With splice enabled, a
        // long confident repeat/code suffix (>=8 tokens) bypasses a stale prose backoff so a turning-easy
        // stream is not throttled for the remaining cool-down.
        const bool long_repeat_override = cfg_.splice && !gd.enabled && !gd.probe &&
                                          s.suffix.match_length >= 8u && budget > 0u;
        if ((gd.enabled && gd.k > 0u) || long_repeat_override) {
            const uint32_t grant = (gd.enabled && gd.k > 0u) ? gd.k : budget;
            const uint32_t take = std::min<uint32_t>(s.suffix.confident, grant);
            if (take > 0u) {
                s.source = DraftSource::SUFFIX_ONLY;
                s.draft.assign(s.suffix.tokens.begin(), s.suffix.tokens.begin() + take);
                // The row budget and hardware single-pass limit are independent.
                if (cfg_.max_burst_rows >= 2u && !s.draft.empty()) {
                    const uint32_t cap = std::min(cfg_.max_burst_rows, kMaxBurstRows);
                    const uint32_t rows = std::min<uint32_t>(static_cast<uint32_t>(s.draft.size()) + 1u, cap);
                    if (rows >= 2u) s.burst = plan_burst(rows, cfg_.single_pass_rows);
                }
            }
        }
    }
    return s;
}

ds41tree::Tree ZeroTaxCascade::prose_tree(int32_t root, const std::vector<int32_t>& primary,
                                         const std::array<int32_t, 2>& runner, const std::array<float, 2>& confidence,
                                         const SuffixDraft& suffix, uint32_t rows, float tau) const {
    static_assert(kMaxBurstRows == vjds41tree::kMaxRows);
    rows = std::min(rows, kMaxBurstRows);
    if (rows < 3 || primary.empty() || root < 0) return {};
    ds41tree::Tree t;
    t.M = 1;
    t.token[0] = root;
    t.parent[0] = -1;
    // Intern edges, not tokens: different parents require different target rows.
    const auto child = [&](uint32_t parent, int32_t token) {
        for (uint32_t i = parent + 1; i < t.M; ++i)
            if (t.parent[i] == int(parent) && t.token[i] == token) return i;
        if (t.M == rows) return 0u;
        t.parent[t.M] = int8_t(parent);
        t.token[t.M] = token;
        return t.M++;
    };
    uint32_t main = 0;
    std::array<uint32_t, 2> alt{};
    for (size_t j = 0; j < primary.size() && t.M < rows; ++j) {
        const auto parent = main;
        main = child(parent, primary[j]);
        if (j < 2 && confidence[j] >= 0 && confidence[j] < tau && runner[j] >= 0 && runner[j] != primary[j])
            alt[j] = child(parent, runner[j]);
    }
    if (!alt[0] && !alt[1] && (!cfg_.enabled || t.M == rows)) return {};
    const uint32_t base_rows = t.M;
    // Share remaining rows across root, rescued prefixes and primary tail. Query the
    // committed automaton read-only; a speculative sibling must never seed another.
    std::array<uint32_t, 4> tail{0, alt[0], alt[1], main};
    std::array<std::vector<int32_t>, 4> paths;
    if (cfg_.enabled && t.M < rows) {
        paths[0] = suffix.tokens;
        const uint32_t cap = std::min(rows - 1, effective_max_draft());
        if (alt[0]) paths[1] = extension_after({runner[0]}, cap).tokens;
        if (alt[1]) paths[2] = extension_after({primary[0], runner[1]}, cap).tokens;
        paths[3] = extension_after(primary, cap).tokens;
    }
    const auto extend = [&] {
        for (size_t j = 0; j < rows && t.M < rows; ++j) {
            bool any = false;
            for (size_t i = 0; i < paths.size() && t.M < rows; ++i) {
                if (j >= paths[i].size()) continue;
                tail[i] = child(tail[i], paths[i][j]);
                any = true;
            }
            if (!any) break;
        }
    };
    extend();
    // No cache hit? Spend spare rows on rejoining the primary continuation after
    // a one-token substitution. These are guesses only, never conditional q draws.
    if (t.M < rows && (alt[0] || alt[1])) {
        paths = {};
        for (size_t i = 0; i < alt.size(); ++i)
            if (alt[i] && tail[i + 1] == alt[i]) paths[i + 1].assign(primary.begin() + i + 1, primary.end());
        extend();
    }
    if ((!alt[0] && !alt[1] && t.M == base_rows) || !ds41tree::finalize(t)) return {};
    return t;
}

ds41tree::Proposal ZeroTaxCascade::m12_tree(int32_t root, const std::vector<int32_t>& primary,
                                            const ds41tree::Alternatives& runner, const float* confidence,
                                            const SuffixDraft& suffix, uint32_t room) const {
    constexpr uint32_t limit = vjds41tree::kMaxRows;
    const uint32_t rows = 1 + std::min(room, limit - 1);
    const uint32_t n = std::min<size_t>(primary.size(), rows - 1);
    if (root < 0 || !n || !confidence) return {};
    ds41tree::Proposal t;
    t.M = 1;
    t.parent[0] = -1;
    t.token[0] = root;
    // Intern only identical edges. A rejoin under a different prefix needs its own KV row.
    const auto child = [&](uint32_t parent, int32_t tok) {
        for (uint32_t i = parent + 1; i < t.M; ++i)
            if (t.parent[i] == int(parent) && t.token[i] == tok) return i;
        t.parent[t.M] = int8_t(parent);
        t.token[t.M] = tok;
        return t.M++;
    };
    std::array<uint32_t, limit> trunk{}, side{};
    std::array<float, limit> reach{1.f}, fork{};
    for (uint32_t i = 0; i < n; ++i) {
        if (primary[i] < 0) return {};
        // Bound only the ranking estimate: a saturated sigmoid (or the zero
        // sentinel) must not erase every later fork from the frontier.
        const float p = std::isfinite(confidence[i]) ? std::clamp(confidence[i], .001f, .999f) : .001f;
        reach[i + 1] = reach[i] * p;
        if (runner.id[i] >= 0 && runner.id[i] != primary[i]) fork[i] = reach[i] * (1.f - p);
    }
    // Compare the next trunk row with reachable weak forks by estimated prefix mass.
    // Always include the primary edge before its sibling. Ties favor depth.
    uint32_t k = 0;
    while (t.M < rows) {
        uint32_t best = n;
        float score = k < n ? reach[k + 1] : -1.f;
        for (uint32_t j = 0; j < k; ++j)
            if (!side[j] && fork[j] > 0 && confidence[j] < ds41tree::kForkThreshold && fork[j] > score) {
                best = j;
                score = fork[j];
            }
        if (best != n) side[best] = child(trunk[best], runner.id[best]);
        else if (k < n) { trunk[k + 1] = child(trunk[k], primary[k]); ++k; }
        else break;
    }
    // Prefer actual suffix matches over guessed rejoins. Each lookup starts from
    // committed history; no speculative row ever advances the automaton.
    const auto append = [&](uint32_t parent, const std::vector<int32_t>& ids) {
        for (int32_t id : ids) {
            if (t.M == rows || id < 0) break;
            parent = child(parent, id);
        }
    };
    if (t.M < rows && cfg_.enabled && k == primary.size())
        append(trunk[k], extension_after(primary, rows - t.M).tokens);
    append(0, suffix.tokens);
    if (cfg_.enabled) {
        for (uint32_t j = 0; j < k && t.M < rows; ++j) if (side[j]) {
            std::vector<int32_t> prefix(primary.begin(), primary.begin() + j);
            prefix.push_back(runner.id[j]);
            append(side[j], extension_after(prefix, rows - t.M).tokens);
        }
    }
    // If all heads were confident, spend residual space on the best spare runner.
    while (t.M < rows) {
        uint32_t best = n;
        for (uint32_t j = 0; j < k; ++j)
            if (!side[j] && fork[j] > 0 && (best == n || fork[j] > fork[best])) best = j;
        if (best == n) break;
        side[best] = child(trunk[best], runner.id[best]);
    }
    // Reuse the primary continuation one level at a time across rescued prefixes.
    for (uint32_t d = 1; d < k && t.M < rows; ++d)
        for (uint32_t j = 0; j + d < k && t.M < rows; ++j)
            if (side[j]) side[j] = child(side[j], primary[j + d]);
    return ds41tree::finalize(t) ? t : ds41tree::Proposal{};
}

CascadeStep ZeroTaxCascade::decide(bool hybrid) {
    CascadeStep s = peek();
    if (hybrid) {
        s.source = DraftSource::NEURAL_DRAFTER;
        s.draft.clear();
        s.burst = {};
    }
    last_cycle_short_ = false;
    last_cycle_short_prefix_ = 0u;
    ++st_.steps;
    if (s.source == DraftSource::SUFFIX_ONLY) {
        ++st_.suffix_only;
        st_.suffix_tokens += s.draft.size();
        if (s.suffix.adaptive_short) {
            ++st_.adaptive_short_steps;
            last_cycle_short_ = true;
            last_cycle_short_prefix_ = 0u;
        }
        if (s.burst.chained()) {
            ++st_.burst_steps;
            st_.burst_tokens += s.burst.rows;
        }
    } else {
        ++st_.neural;
    }
    st_.governor_backoffs = governor_.backoffs();
    st_.governor_probes = governor_.probes();
    return s;
}

// ---------------------------------------------------------------------------------------------------------
bool expert_union_truncate(const std::vector<Routing>& candidates, uint32_t n_layers, uint32_t n_experts,
                           const UnionBudget& budget, ExpertUnion* out, std::string* err) {
    if (!out) return fail(err, "null output");
    if (n_layers == 0 || n_experts == 0 || n_experts > 65536u) return fail(err, "bad layer / expert count");
    const size_t M = candidates.size();
    for (size_t i = 0; i < M; ++i) {
        if (candidates[i].size() != n_layers)
            return fail(err, "candidate " + std::to_string(i) + " has a routing for " + std::to_string(candidates[i].size()) +
                                 " layers, expected " + std::to_string(n_layers));
        for (const auto& layer : candidates[i])
            for (uint16_t e : layer)
                if (e >= n_experts) return fail(err, "candidate " + std::to_string(i) + " routes to expert " + std::to_string(e));
    }
    const size_t words = (n_experts + 63u) / 64u;
    std::vector<uint64_t> seen(static_cast<size_t>(n_layers) * words, 0);
    std::vector<uint32_t> per_layer(n_layers, 0);
    ExpertUnion u;
    u.unique_after.resize(M);
    u.max_layer_after.resize(M);
    const uint32_t floor_keep = static_cast<uint32_t>(std::min<size_t>(M, budget.min_keep));
    uint64_t total = 0, root = 0;
    uint32_t max_layer = 0;
    bool over = false;
    u.keep = static_cast<uint32_t>(M);
    for (size_t i = 0; i < M; ++i) {
        for (uint32_t l = 0; l < n_layers; ++l) {
            uint64_t* bits = seen.data() + static_cast<size_t>(l) * words;
            for (uint16_t e : candidates[i][l]) {
                const uint64_t m = uint64_t{1} << (e & 63u);
                if (bits[e >> 6] & m) continue;
                bits[e >> 6] |= m;
                ++total;
                max_layer = std::max(max_layer, ++per_layer[l]);
            }
        }
        if (i == 0) root = total;
        u.unique_after[i] = total;
        u.max_layer_after[i] = max_layer;
        const bool exceeds = (budget.max_unique_total && total > budget.max_unique_total) ||
                             (budget.max_unique_per_layer && max_layer > budget.max_unique_per_layer);
        if (exceeds && !over) {
            over = true;
            u.keep = std::max(static_cast<uint32_t>(i), floor_keep);
        }
    }
    u.truncated = u.keep < M;
    // Union of the kept prefix (a second pass: the running sets above may include tokens past the cut).
    std::fill(seen.begin(), seen.end(), 0);
    for (uint32_t i = 0; i < u.keep; ++i)
        for (uint32_t l = 0; l < n_layers; ++l)
            for (uint16_t e : candidates[i][l]) seen[static_cast<size_t>(l) * words + (e >> 6)] |= uint64_t{1} << (e & 63u);
    u.experts.assign(n_layers, {});
    for (uint32_t l = 0; l < n_layers; ++l) {
        for (size_t w = 0; w < words; ++w) {
            uint64_t b = seen[static_cast<size_t>(l) * words + w];
            while (b) {
                const unsigned bit = static_cast<unsigned>(__builtin_ctzll(b));
                u.experts[l].push_back(static_cast<uint16_t>(w * 64u + bit));
                b &= b - 1u;
            }
        }
        u.unique_kept += u.experts[l].size();
    }
    u.fan_out = root ? static_cast<double>(u.unique_kept) / static_cast<double>(root) : 0.0;
    *out = std::move(u);
    return true;
}

std::vector<int32_t> truncate_draft(const std::vector<int32_t>& draft, const ExpertUnion& u) {
    const size_t n = u.keep > 0 ? std::min<size_t>(draft.size(), u.keep - 1u) : 0u;
    return std::vector<int32_t>(draft.begin(), draft.begin() + static_cast<std::ptrdiff_t>(n));
}


// ---------------------------------------------------------------------------------------------------------
bool expert_union_dedup(const std::vector<Routing>& candidates, uint32_t n_layers, uint32_t n_experts, uint32_t keep,
                        const DedupConfig& cfg, ExpertDedup* out, std::string* err) {
    if (!out) return fail(err, "null output");
    if (n_layers == 0 || n_experts == 0 || n_experts > 65536u) return fail(err, "bad layer / expert count");
    const size_t M = candidates.size();
    for (size_t i = 0; i < M; ++i) {
        if (candidates[i].size() != n_layers)
            return fail(err, "candidate " + std::to_string(i) + " has a routing for " + std::to_string(candidates[i].size()) +
                                 " layers, expected " + std::to_string(n_layers));
        for (const auto& layer : candidates[i])
            for (uint16_t e : layer)
                if (e >= n_experts) return fail(err, "candidate " + std::to_string(i) + " routes to expert " + std::to_string(e));
    }
    if (keep > M) return fail(err, "keep " + std::to_string(keep) + " exceeds " + std::to_string(M) + " candidates");

    ExpertDedup d;
    d.keep = keep;
    d.n_layers = n_layers;
    std::unordered_map<uint32_t, uint32_t> hit;  // (layer, expert) -> verify tokens that routed to it
    hit.reserve(static_cast<size_t>(n_layers) * 16u);
    for (uint32_t i = 0; i < keep; ++i)
        for (uint32_t l = 0; l < n_layers; ++l)
            for (uint16_t e : candidates[i][l]) {
                ++hit[l * n_experts + e];
                ++d.routed;
            }
    d.layers.assign(n_layers, {});
    for (const auto& kv : hit) {
        ExpertSlot s;
        s.expert = static_cast<uint16_t>(kv.first % n_experts);
        s.hits = kv.second;
        const bool shared = s.hits >= 2u;
        // Shared pairs are reused within the pass: keep them cached. Only a single-use pair may stream.
        s.glc = shared ? 0u : (cfg.stream_single_use ? 1u : 0u);
        s.slc = 0u;
        d.layers[kv.first / n_experts].push_back(s);
        if (shared) ++d.shared;
        else ++d.single;
    }
    for (auto& layer : d.layers)
        std::sort(layer.begin(), layer.end(), [](const ExpertSlot& a, const ExpertSlot& b) { return a.expert < b.expert; });
    d.loads = static_cast<uint64_t>(d.shared) + static_cast<uint64_t>(d.single);
    *out = std::move(d);
    return true;
}

} // namespace vegajet::spec_cascade
