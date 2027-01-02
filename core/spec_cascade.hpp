// SPDX-License-Identifier: AGPL-3.0-only
// Zero-Tax Cascade Hybrid Router (host only, 0 B VRAM).
//
// Per speculative cycle the runner asks one question: is the CPU suffix draft good enough to skip the GPU
// neural drafter (blk.48 MTP / DFlash) entirely? Every neural cycle pays the drafter's launches and LM-head
// pass before verification even starts; a SUFFIX_ONLY cycle pays nothing on the GPU before verification.
//
// What this adds on top of core/suffix_trie.hpp (sfx::SuffixIndex, the online suffix automaton):
//   * a per-token CONFIDENCE for the suffix chain. sfx::CascadeHybrid gates on match length and chain length
//     only, so a long match whose context was continued five different ways earlier, or that occurred exactly
//     once, still counts as a sure thing. Here
//         confidence[j] = prod_{i<=j} min(1 / degree_i, prob_i)
//     degree_i: distinct tokens that followed (match + chain[0..i-1]) earlier in the history
//               (SuffixIndex::continuation_degrees, O(K) automaton walk) -> ambiguity of the long context;
//     prob_i:   count(ctx_i -> chain[i]) / (count(ctx_i) + 1) over the last `support_order` tokens ctx_i
//               (online n-gram follower counts, O(1) per commit) -> evidence: a context seen once scores 0.5;
//   * the explicit decision: >= min_confident tokens with confidence >= min_confidence (and a match of
//     >= min_match tokens) -> DraftSource::SUFFIX_ONLY with that confident prefix as the draft; otherwise
//     DraftSource::NEURAL_DRAFTER. Off by default (VEGAJET_SPEC_CASCADE=1 enables it and sets the confidence
//     floor to 0.0 so any >= min_match suffix with a continuation chain is used); when off, every cycle is
//     NEURAL_DRAFTER and the index is not queried. Verification is unchanged, so routing is lossless;
//   * EVICT expert-union truncation with a HARD budget: deduplicates the (layer, expert) sets of the M tokens
//     of a verify batch and returns the exact prefix that keeps the unique fan-out within budget (the
//     probabilistic score-based truncation lives in core/evict_controller.hpp; this is the cap that must hold
//     regardless of acceptance estimates, e.g. the routed experts that fit the per-pass VRAM/LRU window).
//     Truncation is lossless: greedy verification of a shorter prefix commits a prefix of the same stream.
//   * M=8..12 SUFFIX_ONLY bursts on high-confidence code/edit streaks (opt-in behind VEGAJET_SPEC_CASCADE_MAX,
//     default capped at one lean M<=6 pass): the default cascade width stays safe at max_burst_rows <= 6; an
//     explicit VEGAJET_SPEC_CASCADE_MAX=7..12 raises the burst row budget and CascadeStep::burst splits the
//     M verify rows into chained lean m4/m6 passes (M=8 -> 4+4, M=10 -> 6+4, M=12 -> 6+6; 0.00 ms CPU draft cost).
//     Each chained pass continues from the previous pass's accepted bonus token; verification remains greedy
//     and lossless (a shorter accepted prefix commits the same token prefix).
// Cost per step: push O(1) amortized + O(K * N) lookups; the test holds it under 100 us at a 16K history.
#pragma once

#include "core/ds41_round_policy.hpp"
#include "core/suffix_trie.hpp"
#include "core/ds41_verify_tree.hpp"

#include <array>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace vegajet::spec_cascade {

constexpr const char* kCascadeEnv    = "VEGAJET_SPEC_CASCADE";      // "1" = on (default off)
constexpr const char* kCascadeMinEnv = "VEGAJET_SPEC_CASCADE_MIN";  // optional min_confident override (1..64)
constexpr const char* kCascadeMaxEnv = "VEGAJET_SPEC_CASCADE_MAX";  // optional max_draft / burst override (1..12)
constexpr const char* kMinMatchEnv   = "VEGAJET_SPEC_MIN_MATCH";    // optional min_match override (1..64)
// Hybrid suffix+neural splice + adaptive min_match (opt-in, default off): VJ_DS41_SPEC_SPLICE=1 enables
//   * adaptive min_match down to 2..3 on unique/recent suffix matches in the last 256 tokens while the cascade
//     acceptance EMA is healthy, with immediate backoff to the configured floor (4) on a short-match miss;
//   * suffix-after-neural tail splicing up to verify_max - 1 drafts (M=6 -> 5, M=12 -> 11) at zero GPU draft cost.
constexpr const char* kSpliceEnv     = "VJ_DS41_SPEC_SPLICE";       // 1 = hybrid splice + adaptive min_match (default 0)
constexpr uint32_t    kAdaptiveMinMatchFloor = 2u;
constexpr uint32_t    kShortMatchWindow      = 256u;
constexpr double      kAdaptiveMinMatchEma   = 0.50;
constexpr uint32_t    kShortMatchRearm       = 4u;
constexpr const char* kMtpPMinEnv    = "VEGAJET_MTP_P_MIN";         // adaptive neural K threshold (0..1, 0/off)
constexpr const char* kDsparkPMinEnv = "VEGAJET_DSPARK_P_MIN";      // DSpark cumulative draft survival floor (0..1, 0/off)
// Confidence-gated dynamic draft depth (K_min..K_max, M = K + 1): default ON when VJ_DS41_DSPARK=1.
constexpr const char* kDsparkDynDepthEnv = "VJ_DS41_DSPARK_DYN_DEPTH";  // 0/1 kill switch / explicit opt-in
constexpr const char* kDsparkKMinEnv     = "VJ_DS41_DSPARK_K_MIN";      // minimum draft slots kept (1..5)
// Ultra-lean M=2 (MaxM=2) verify path opt-in. Default 0 keeps the promoted K_min=2 (M>=3) behaviour.
constexpr const char* kVerifyLeanM2Env   = "VJ_DS41_VERIFY_LEAN_M2";    // 1 = K_min=1 (M=2) cost-aware selection
constexpr double      kDsparkDefaultPMin = 0.20;                        // calibrated cumulative survival floor
constexpr uint32_t    kDsparkDefaultKMin = 2u;                          // M >= 3 when dynamic depth is active
constexpr double      kLeanM2VerifyMs    = 13.5;                        // lean M=2 verify cost seed (12.5..14.5 ms)
constexpr double      kDsparkDraftMs     = 2.0;                         // DSpark proposal cost seed on the lean path
constexpr const char* kDs41VerifyEnv = "VEGAJET_DS41_VERIFY";        // 2..12: DS41 verify rows, including the root
// Throughput-aware dynamic draft depth (lever 1): k* maximises expected tokens / cost over k = 0..K_max,
// where k = 0 is a raw M = 1 step (C(0) = 9.37 ms, NO DSpark launch) and k >= 1 pays the per-M verify
// EMA ver(k+1) plus the DSpark proposal ds (seeded 2.7 ms). Promoted ON under VJ_DS41_DSPARK=1.
constexpr const char* kDepthGovEnv        = "VJ_DS41_DEPTH_GOV";           // 0/1 kill switch / explicit opt-in
constexpr const char* kDepthGovReprobeEnv = "VJ_DS41_DEPTH_GOV_REPROBE";  // hysteresis re-probe period N (default 8)
constexpr const char* kDepthGovHystEnv    = "VJ_DS41_DEPTH_GOV_HYST";     // relative rate margin (default 0.05)
constexpr const char* kDepthGovProbeEnv   = "VJ_DS41_DEPTH_GOV_PROBE";    // 1 = forced DSpark probe every N zero steps
constexpr const char* kDepthGovRecoveryEnv = "VJ_DS41_DEPTH_GOV_RECOVERY"; // opt-in measured smart-v2 recovery
constexpr const char* kDepthGovProbeKEnv  = "VJ_DS41_DEPTH_GOV_PROBE_K";  // probe depth (default 1)
constexpr const char* kDepthGovRawMsEnv   = "VJ_DS41_DEPTH_GOV_RAW_MS";   // raw M=1 step cost override (default 9.37)
constexpr const char* kDepthGovRawStepEnv = "VJ_DS41_DEPTH_GOV_RAW_STEP"; // 1 = scalar TargetSeed instead of verify
constexpr const char* kDepthGovFixedCostEnv = "VJ_DS41_DEPTH_GOV_FIXED_COST";
constexpr double kFixedDraftMs = 2.66;
constexpr double kFixedM1VerifyMs = 17.97;  // measured GIGA FITQ root-only verify, NOT scalar M=1

enum class DraftSource : uint8_t { SUFFIX_ONLY = 0, NEURAL_DRAFTER = 1 };
const char* draft_source_name(DraftSource s);

// Adaptive SuffixGovernor: the Zero-Tax cascade's prose guard. Suffix-only cycles are cheap when they hit
// (0.00 ms GPU draft) but a recurring low-acceptance suffix match on novel prose wastes verify rows. The
// governor observes every cascade cycle, keeps a rolling suffix-only acceptance window, and backs off to the
// neural drafter (DSpark MTP + optional tail-splice) after a short failure streak or below the rolling floor.
// While backed off it counts neural cycles and then emits one lean probe cycle; a probe that accepts a token
// re-arms suffix-only immediately, a failed probe starts another cool-down. High-confidence code/JSON/agent
// suffix hits remain SUFFIX_ONLY whenever the governor is armed.
struct SuffixGovernorConfig {
    bool     enabled         = true;
    uint32_t window          = 8;    // suffix-only cycles in the rolling acceptance window
    uint32_t min_attempts    = 2;    // min window samples before the rolling floor can fire
    uint32_t fail_streak     = 2;    // consecutive zero-accept suffix-only cycles -> backoff
    double   min_accept_rate = 0.25; // rolling accepted / proposed floor
    uint32_t backoff_cycles  = 8;    // neural cycles to back off before a probe is allowed
    uint32_t probe_k         = 1;    // lean draft width used by a probe cycle (1..max_draft)
};

struct SuffixGovernorDecision {
    bool     enabled     = true;  // suffix-only drafting allowed this cycle
    bool     probe       = false; // one-cycle lean probe after a backoff cool-down
    uint32_t k           = 0;     // suffix draft budget (0 = backed off)
    uint32_t backoff_left = 0;    // neural cycles remaining in the cool-down
    double   acceptance  = 0.0;   // rolling suffix-only acceptance
    uint64_t backoffs    = 0;
    uint64_t probes      = 0;
};

class AdaptiveSuffixGovernor {
public:
    explicit AdaptiveSuffixGovernor(SuffixGovernorConfig cfg = {});
    // One verification cycle. `suffix_only` distinguishes a SUFFIX_ONLY attempt from a neural cycle.
    void observe_cycle(bool suffix_only, uint32_t proposed, uint32_t accepted,
                       double verify_ms = 0.0, double draft_ms = 0.0);
    SuffixGovernorDecision decide(uint32_t max_draft) const;
    void reset();
    const SuffixGovernorConfig& config() const { return cfg_; }
    bool enabled() const { return enabled_; }
    uint32_t backoff_left() const { return cooling_left_; }
    double acceptance() const;
    uint64_t suffix_cycles() const { return suffix_cycles_; }
    uint64_t suffix_proposed() const { return suffix_proposed_; }
    uint64_t suffix_accepted() const { return suffix_accepted_; }
    uint64_t backoffs() const { return backoffs_; }
    uint64_t probes() const { return probes_; }
private:
    void clear_window();
    void enter_backoff();
    SuffixGovernorConfig cfg_;
    std::deque<uint32_t> win_proposed_, win_accepted_;
    uint32_t sum_proposed_ = 0, sum_accepted_ = 0;
    uint64_t suffix_cycles_ = 0, suffix_proposed_ = 0, suffix_accepted_ = 0, backoffs_ = 0, probes_ = 0;
    uint32_t fail_streak_ = 0, cooling_left_ = 0;
    bool enabled_ = true, probe_next_ = false;
};

// Largest verify-row burst the chained lean m4/m6 schedule accepts (M = 1 committed root row + M-1 drafts).
constexpr uint32_t kMaxBurstRows   = 12;
// Default safe cap: one lean pass (m4 for <=4 rows, m6 for 5..6 rows) with no chaining.
constexpr uint32_t kSafeBurstRows  = 6;
constexpr uint32_t kLeanPassMaxRows = 6;

struct CascadeConfig {
    bool     enabled        = false;
    uint32_t max_draft      = 8;    // K: suffix tokens looked at per step
    uint32_t min_match      = 4;    // matched suffix tokens before the chain is considered at all
    uint32_t min_confident  = 4;    // >= this many confident tokens -> SUFFIX_ONLY
    double   min_confidence = 0.3;  // cumulative confidence a token needs to count as confident
    uint32_t support_order  = 4;    // n-gram context length of the follower counts (1..16)
    SuffixGovernorConfig governor;  // adaptive prose backoff for SUFFIX_ONLY cycles
    // Max verify rows M for a SUFFIX_ONLY burst (M = root + drafts). Defaults to the safe single-pass cap;
    // Without a wide verifier, larger budgets still chain lean passes.
    uint32_t max_burst_rows = kSafeBurstRows;
    uint32_t single_pass_rows = kSafeBurstRows;
    // VJ_DS41_SPEC_SPLICE=1: hybrid suffix+neural splice and adaptive min_match (opt-in, default off).
    bool     splice              = false;  // master switch for splice + adaptive short matches
    uint32_t adaptive_min_match  = kAdaptiveMinMatchFloor;  // lowest match length admitted by the adaptive gate
    uint32_t short_match_window  = kShortMatchWindow;       // recency window in committed tokens (last N)
    double   adaptive_min_ema    = kAdaptiveMinMatchEma;    // healthy cascade acceptance EMA floor
    uint32_t short_match_rearm   = kShortMatchRearm;        // accepted cycles to re-arm after a short miss
    bool     explicit_max        = false;  // a valid CASCADE_MAX overrides automatic wide splice expansion
};
// `base` with VEGAJET_SPEC_CASCADE ("1"/"0"), VEGAJET_SPEC_CASCADE_MIN, VEGAJET_SPEC_CASCADE_MAX and
// VEGAJET_SPEC_MIN_MATCH applied; invalid values are ignored and reported in *note.
CascadeConfig config_from_env(CascadeConfig base = {}, std::string* note = nullptr);
// Ling supports up to 8 rows; DS41 supports up to 12. The root consumes one row.
uint32_t cascade_verify_rows_from_env();

// Chained verify schedule for a suffix burst of `rows` verify rows (M = 1 root + M-1 draft tokens).
// Rows are split into lean passes of at most kLeanPassMaxRows (=6): M<=6 is one pass; M=7..12 chains two
// passes preferring 6+4 / 4+4 / 6+6 partitions (e.g. M=8 -> 4+4, M=10 -> 6+4, M=12 -> 6+6). Each pass after
// the first continues from the previous pass's accepted bonus token (greedy, lossless).
struct BurstPlan {
    uint32_t rows = 0;               // total verify rows M (0 = no burst plan)
    std::vector<uint32_t> passes;    // per-pass row widths; sum == rows
    bool empty() const { return rows == 0 || passes.empty(); }
    bool chained() const { return passes.size() > 1u; }
    size_t n_passes() const { return passes.size(); }
    uint32_t max_pass_rows() const {
        uint32_t mx = 0;
        for (uint32_t r : passes) mx = r > mx ? r : mx;
        return mx;
    }
    uint32_t drafts() const { return rows > 0 ? rows - 1u : 0u; }  // draft tokens verified by the burst
};
// Prefer one pass when supported; otherwise split into lean m4/m6 passes.
BurstPlan plan_burst(uint32_t verify_rows, uint32_t single_pass_rows = kSafeBurstRows);

struct SuffixDraft {
    std::vector<int32_t>  tokens;      // linear continuation chain, up to max_draft tokens
    std::vector<uint32_t> degree;      // distinct earlier continuations per position (long context)
    std::vector<uint32_t> support;     // earlier occurrences of the order-N context per position
    std::vector<float>    prob;        // count(context -> token) / (support + 1) per position
    std::vector<float>    confidence;  // cumulative, non-increasing, in [0, 1]
    uint32_t match_length = 0;
    uint32_t confident = 0;            // leading tokens with confidence >= min_confidence (0 if match < min_match)
    bool     adaptive_short = false;   // admitted below cfg.min_match by the recency+EMA adaptive gate
    uint32_t effective_min_match = 0;  // min_match floor actually applied (cfg.min_match or the adaptive floor)
    int64_t  recent_end = -1;          // end position of the recency-weighted occurrence used (adaptive only)
};

struct CascadeStep {
    DraftSource source = DraftSource::NEURAL_DRAFTER;
    std::vector<int32_t> draft;  // SUFFIX_ONLY: the confident prefix to verify after the last committed token
    SuffixDraft suffix;          // the suffix view (empty when the cascade is disabled)
    BurstPlan burst;             // SUFFIX_ONLY: chained m4/m6 schedule for min(draft+1, max_burst_rows) rows
    bool     governor_enabled = true;   // Adaptive SuffixGovernor allowed suffix-only this cycle
    bool     governor_probe   = false;  // lean probe cycle after a prose backoff
    uint32_t governor_k       = 0;      // suffix draft budget granted by the governor
};

struct CascadeStats {
    uint64_t steps = 0, suffix_only = 0, neural = 0;
    uint64_t suffix_tokens = 0;  // draft tokens handed out by SUFFIX_ONLY steps
    uint64_t burst_steps = 0;    // SUFFIX_ONLY steps carrying a burst plan across >=2 lean passes
    uint64_t burst_tokens = 0;   // verify rows covered by those chained burst plans
    uint64_t governor_backoffs = 0, governor_probes = 0;
    uint64_t splice_steps = 0;      // neural drafts extended by suffix-after-neural splice
    uint64_t splice_tokens = 0;     // tokens appended by those splices
    uint64_t adaptive_short_steps = 0;  // SUFFIX_ONLY cycles using an adaptive (< min_match) suffix match
    uint64_t short_match_backoffs = 0;  // short-match miss -> immediate backoff to the configured min_match
};

// Hybrid neural+suffix extension: after the neural drafter proposed `tail`, look up the longest suffix of
// history + tail that already occurred earlier and return the tokens that followed that earlier occurrence.
// Free (0.0 ms host) continuation tokens appended into the same M<=6 verify batch; verification is unchanged.
struct SuffixExtension {
    std::vector<int32_t> tokens;  // continuation after the earlier occurrence, up to the requested cap
    uint32_t match_length = 0;    // tokens of history + tail that matched earlier history
    bool     adaptive_short = false;   // matched below cfg.min_match via the recency+EMA adaptive gate
    uint32_t effective_min_match = 0;  // min_match floor actually applied
    int64_t  recent_end = -1;          // end position of the recency-weighted earlier occurrence (adaptive only)
};

class ZeroTaxCascade {
public:
    explicit ZeroTaxCascade(CascadeConfig cfg = {});
    void reserve(size_t tokens);
    void commit(int32_t token);
    void commit(const std::vector<int32_t>& tokens) { for (int32_t t : tokens) commit(t); }
    // Feed one finished verify cycle to the Adaptive SuffixGovernor and the adaptive-min-match EMA/backoff.
    void observe_cycle(bool suffix_only, uint32_t proposed, uint32_t accepted,
                       double verify_ms = 0.0, double draft_ms = 0.0);
    void observe_cycle(DraftSource source, uint32_t proposed, uint32_t accepted,
                       double verify_ms = 0.0, double draft_ms = 0.0) {
        observe_cycle(source == DraftSource::SUFFIX_ONLY, proposed, accepted, verify_ms, draft_ms);
    }
    SuffixDraft suffix_draft() const;
    // Query the suffix automaton as if `tail` (e.g. the K neural draft tokens) were appended to history.
    SuffixExtension extension_after(const std::vector<int32_t>& tail, uint32_t max_tokens) const;
    // Suffix-after-neural splice (zero extra GPU cost): append suffix continuation tokens after a neural draft
    // tail up to `max_total_drafts` total drafts (e.g. 5 at M=6, 11 at M=12). Returns tokens appended; when
    // cfg.splice is off this is a no-op (the legacy extension path stays unchanged). Greedy verify is lossless.
    uint32_t splice_after_neural(std::vector<int32_t>& draft, uint32_t max_total_drafts);
    // Replace a weak neural tail, retaining a prefix and the exact verifier budget.
    // Returns the number of neural rows still carrying valid confidence scores.
    uint32_t splice_weak_tail(std::vector<int32_t>& draft, const float* probs) const;
    // Replace stale neural scores with a suffix ranking prior and invalidate alternatives.
    uint32_t splice_m12_tail(std::vector<int32_t>& draft, float* probs, ds41tree::Alternatives& runner) const;
    // V2 candidates are read-only: only the selected source updates the governor.
    ds41round::Draft round_suffix() const;
    std::vector<ds41round::Draft> round_splices(const ds41round::Draft& neural, uint32_t room, bool weak_tail) const;
    void observe_round(const ds41round::Choice& choice, uint32_t accepted, bool censored);
    CascadeStep peek() const;  // the decision, without touching the stats
    // A hybrid cycle keeps the suffix as a candidate instead of skipping the neural proposal.
    CascadeStep decide(bool hybrid = false);
    // Greedy only. runner[1] is the runner-up conditioned on primary[0], NOT W88's Markov(b1).
    // Return M=0 when there is no useful alternative or extension; verify the primary linearly.
    ds41tree::Tree prose_tree(int32_t root, const std::vector<int32_t>& primary,
                              const std::array<int32_t, 2>& runner, const std::array<float, 2>& confidence,
                              const SuffixDraft& suffix, uint32_t rows, float tau = 0.70f) const;
    ds41tree::Proposal m12_tree(int32_t root, const std::vector<int32_t>& primary,
                                const ds41tree::Alternatives& runner, const float* confidence,
                                const SuffixDraft& suffix, uint32_t room) const;
    const CascadeConfig& config() const { return cfg_; }
    const CascadeStats& stats() const { return st_; }
    const AdaptiveSuffixGovernor& governor() const { return governor_; }
    const sfx::SuffixIndex& index() const { return idx_; }
    // Effective suffix draft budget: cfg.max_draft, or (splice mode) the wider of max_draft and the burst row
    // budget (max_burst_rows - 1, capped at kMaxBurstRows - 1) so a wide M=12 arena is not throttled at 5.
    uint32_t effective_max_draft() const;
    double ema_acceptance() const { return ema_accept_; }
    bool short_match_backoff() const { return short_backoff_; }
    void clear();

private:
    uint32_t splice_weak_tail_impl(std::vector<int32_t>& draft, const float* probs, uint32_t cap) const;
    void score_suffix(SuffixDraft& d, const std::vector<int32_t>& tail) const;
    struct RecentSuffixMatch {
        bool ok = false;
        int64_t end = -1;             // most recent earlier occurrence end in history (<= n-2)
        uint32_t occurrences = 0;     // occurrences of the suffix within the recency window
        uint32_t newest_distance = 0; // tokens from end of history back to `end` (n-1-end)
    };
    uint64_t ctx_hash(const std::vector<int32_t>& seq, size_t end, uint32_t order) const;  // hash of seq[end-order, end)
    RecentSuffixMatch recent_suffix_match(const std::vector<int32_t>& tail, uint32_t length) const;
    std::vector<int32_t> recent_continuation(const RecentSuffixMatch& rm, uint32_t max_tokens) const;
    bool adaptive_short_allowed(const RecentSuffixMatch& rm, uint32_t length) const;
    CascadeConfig cfg_;
    sfx::SuffixIndex idx_;
    AdaptiveSuffixGovernor governor_;
    CascadeStats st_;
    std::unordered_map<uint64_t, uint32_t> ctx_total_;   // order-N context -> occurrences with a follower
    std::unordered_map<uint64_t, uint32_t> ctx_follow_;  // (context, follower) -> count
    // Short-context (order < N) follower counts, maintained only in splice mode for adaptive short matches.
    std::unordered_map<uint64_t, uint32_t> ctx_total_short_;
    std::unordered_map<uint64_t, uint32_t> ctx_follow_short_;
    double ema_accept_ = 0.70;           // rolling draft acceptance EMA for the adaptive-min-match gate
    bool short_backoff_ = false;         // short-match miss: back off to cfg.min_match immediately
    uint32_t short_ok_streak_ = 0;       // consecutive accepted cycles since the last short-match miss
    bool last_cycle_short_ = false;      // current cycle used an adaptive short match (suffix or splice)
    uint32_t last_cycle_short_prefix_ = 0;  // neural prefix length preceding an adaptive short splice
};

// ---------------------------------------------------------------------------------------------------------
// Adaptive neural draft width (VEGAJET_MTP_P_MIN): stop the blk.<nextn> chain early when the head's top-1
// token is not confidently ahead of top-2, or allow extension up to k_high (3) when it is. The head kernels
// publish the top-2 logit next to the top-1 logit (IoBlock reserved[8..11]); p = sigmoid(top1 - top2) is the
// pairwise top-1 probability over the two best candidates (a cheap, monotone confidence proxy).
// ---------------------------------------------------------------------------------------------------------
struct AdaptiveKConfig {
    double p_min = 0.0;    // 0 = disabled; otherwise minimum pairwise top-1 probability to keep drafting
    uint32_t k_high = 3;   // draft width ceiling when confidence is high (bounded by verify_max - 1)
};
AdaptiveKConfig adaptive_k_from_env(AdaptiveKConfig base = {}, std::string* note = nullptr);
// Pairwise top-1 probability from the two best head logits; negative when either logit is non-finite.
double top1_pair_probability(float top1_logit, float top2_logit);

// ---------------------------------------------------------------------------------------------------------
// DSpark confidence-gated dynamic draft depth (VEGAJET_DSPARK_P_MIN + VJ_DS41_DSPARK_DYN_DEPTH /
// VJ_DS41_DSPARK_K_MIN): the DSpark confidence head (vj_dspark_confidence_batch) is a dot product emitting one
// RAW confidence LOGIT per draft slot (not a probability). The host converts each slot with the stable sigmoid
// p_i = sigmoid(conf_i) in (0, 1); the cumulative draft survival probability is S_i = prod_{j<=i} p_j.
// Stop the draft chain at the first slot whose cumulative survival drops below p_min, always keeping at least
// min_keep and at most max_keep slots (K = 2..5 => verifier width M = K + 1 = 3..6 by default). Off when
// p_min <= 0, leaving the full draft width unchanged. Because verification is greedy, truncating K is lossless:
// the committed token stream is identical for every K.
//   * VJ_DS41_DSPARK_DYN_DEPTH=1 enables dynamic depth; when VJ_DS41_DSPARK=1 it defaults ON. Explicit 0 is a
//     kill switch that disables confidence truncation even if p_min was defaulted.
//   * VJ_DS41_DSPARK_K_MIN=N sets the floor K_min (default 2 when dynamic depth is active, legacy 1 otherwise).
//   * VEGAJET_DSPARK_P_MIN=P sets the cumulative survival floor (default 0.20 when dynamic depth is active).
// ---------------------------------------------------------------------------------------------------------
struct DsparkConfidenceConfig {
    bool     dyn_depth = false; // explicit dynamic-depth policy marker (promoted under VJ_DS41_DSPARK=1)
    double   p_min    = 0.0;  // 0 = disabled; (0, 1] = cumulative survival floor
    uint32_t min_keep = 1;    // never truncate below K = min_keep (legacy 1; dynamic default 2 => M >= 3)
    uint32_t max_keep = 5;    // DSpark block_size = 5 => M <= 6
    // VJ_DS41_VERIFY_LEAN_M2=1 (default 0): K_min=1 (M=2) allowed and k* chosen by expected tokens / cycle cost
    // using the dedicated MaxM=2 verify timing instead of the cumulative p_min threshold alone.
    bool     lean_m2 = false;
    double   lean_m2_verify_ms = kLeanM2VerifyMs;
    double   draft_ms = kDsparkDraftMs;
};
// Parse VEGAJET_DSPARK_P_MIN, VJ_DS41_DSPARK_DYN_DEPTH, VJ_DS41_DSPARK_K_MIN and VJ_DS41_VERIFY_LEAN_M2 into
// `base`. Unset p_min keeps `base.p_min` unless dynamic depth is active (VJ_DS41_DSPARK=1 or DYN_DEPTH=1), where
// the default floor is kDsparkDefaultPMin and K_min defaults to kDsparkDefaultKMin (1 when VJ_DS41_VERIFY_LEAN_M2=1).
// Explicit "0"/off p_min disables truncation; an explicit DYN_DEPTH=0 kill switch overrides any defaulted or
// inherited p_min. Invalid values are ignored/reported.
DsparkConfidenceConfig dspark_confidence_from_env(DsparkConfidenceConfig base = {}, std::string* note = nullptr);
// True when VJ_DS41_VERIFY_LEAN_M2 is 1/on/true/yes (default false).
bool verify_lean_m2_from_env();
// Cost-aware draft-depth choice for the lean M=2 path: maximize expected tokens / cycle cost over
// k in [min_keep, max_keep], with C(k) = verify_ms(k+1) + draft_ms and verify_ms(2) = lean_m2_verify_ms.
struct DsparkDepthChoice {
    uint32_t k = 1;
    double expected = 1.0;   // tokens per cycle including the root token
    double cost_ms = 0.0;
    double rate = 0.0;       // expected / cost_ms (tokens per ms)
};
DsparkDepthChoice dspark_lean_m2_choose(const float* probs, uint32_t n, const DsparkConfidenceConfig& cfg = {});
// Stable sigmoid of one raw confidence logit (NaN / non-finite => 0).
double dspark_confidence_probability(float conf_logit);
// Number of leading draft slots to keep (K in [min_keep, min(n, max_keep)]) from per-slot raw confidence logits.
uint32_t dspark_confidence_keep_logits(const float* conf_logits, uint32_t n,
                                       const DsparkConfidenceConfig& cfg = {});
// Same from per-slot acceptance probabilities directly (clamped to [0, 1]); cumulative product must stay >= p_min.
uint32_t dspark_confidence_keep_probs(const float* probs, uint32_t n,
                                      const DsparkConfidenceConfig& cfg = {});
// Applies the same truncation to a draft token vector whose slots correspond to `conf_logits` (null = no confidence:
// only the max_keep cap is applied). Returns the kept prefix.
std::vector<int32_t> dspark_truncate_draft(const std::vector<int32_t>& draft, const float* conf_logits,
                                           const DsparkConfidenceConfig& cfg = {});

// ---------------------------------------------------------------------------------------------------------
// Throughput-aware dynamic draft depth (cost-aware k* incl. k=0 raw M=1 fallback).
//
// For a neural DSpark proposal with per-slot acceptance probabilities p_i (p_i = sigmoid(conf_logit_i)) the
// expected committed tokens of a k-draft verify cycle are
//     E(k) = 1 + sum_{j=1..k} prod_{i=1..j} p_i          (E(0) = 1, the raw M=1 token)
// and the throughput cost is
//     C(0) = raw_ms = 9.37 ms                              (raw M=1 step, NO DSpark launch)
//     C(k) = ver_ms(k + 1) + ds_ms                         (verify M = k+1 rows + DSpark proposal)
// ver_ms is an online per-M EMA seeded from the measured M = 3..6 table (19.8, 21.6, 24.3, 25.4 ms; M=2 is
// interpolated from C(0) and ver(3)) and ds_ms is seeded at 2.7 ms. The chosen depth
//     k* = argmax_{k in [0, cap]} E(k) / C(k)
// is applied with hysteresis: the policy keeps its previous depth unless the new candidate beats it by more
// than `hysteresis` (relative margin). Every `reprobe_every` decisions the hysteresis is cleared and the cached
// per-slot confidence EMA is re-argmaxed, so a prompt that turns easy is rediscovered even while the policy is
// pinned at k = 0 (the raw M=1 fallback, which pays no DSpark launch and no verify).
//   * VJ_DS41_DEPTH_GOV=1 arms the governor; under VJ_DS41_DSPARK=1 the promoted defaults arm it (explicit 0
//     wins, VJ_DS41_NO_DEFAULTS=1 leaves it off).
//   * Engine default k=0 uses a verify row for parity. RAW_STEP=1 instead uses the DSpark plan's scalar
//     TargetSeed (not necessarily bit-identical to verify or as fast as a standalone raw plan). It advances
//     the same committed window and defaults FIXED_COST and PROBE on; explicit 0 overrides each separately.
//   * FIXED_COST freezes the timing table (draft 2.66, M=2 lean, M=3..6 measured above). Confidence and
//     acceptance still adapt. PROBE samples fresh DSpark confidence after N scalar roots, counting entry.
// ---------------------------------------------------------------------------------------------------------
struct DepthCostConfig {
    bool     enabled         = false;
    uint32_t k_min           = 0;      // 0 allows the raw M=1 fallback
    uint32_t k_max           = 5;      // DSpark block size 5 => M = k + 1 <= 6
    double   raw_ms          = 9.37;   // C(0): raw M=1 step (no DSpark launch)
    double   draft_ms        = 2.7;    // ds: DSpark proposal cost (EMA updated online when measured)
    double   hysteresis      = 0.05;   // keep the current k unless best_rate > current_rate * (1 + margin)
    uint32_t reprobe_every   = 8;      // periodic re-probe / hysteresis reset every N decisions
    uint32_t probe_k         = 1;      // lean depth tried by an explicit/forced probe
    bool     force_probe     = false;  // VJ_DS41_DEPTH_GOV_PROBE=1: probe every N zero steps with a DSpark launch
    // The engine runs k=0 as row 0 of an M=2 batched verify (bit-exact with DEPTH_GOV=0), not as a raw M=1 step:
    // C(0) is then the (online) M=2 verify cost without a DSpark launch instead of raw_ms.
    bool     k0_verify_row   = false;
    bool     k0_m1           = false;  // root-only verify; independent EMA, no draft cost
    uint32_t suffix_probe_match = 8;   // a suffix match >= this length arms one neural probe (turn-easy signal)
    double   ema             = 0.25;   // online per-M verify EMA smoothing
    // Seeded verify table (index M). 0 = derive: M=3..6 from the measured table, M=2 from raw/ver(3).
    double   seed_ver_ms[13] = {};
    bool     auto_lean_seed = false;
    bool     raw_step        = false;  // opt-in scalar k=0, including the root that enters zero
    bool     fixed_cost      = false;  // wall times are diagnostics only
    bool     smart_v2        = false;  // linear greedy M=1 verify only, armed by the engine
    bool     recover_stale   = false;  // smart-v2 only: occasionally verify a confident paid probe to refresh stale costs
    bool     raw_ms_override = false;  // preserve an explicit RAW_MS even for the smart M=1 seed
};
struct DepthGovRow {
    uint32_t k = 0;            // drafts verified
    double expected = 1.0;     // E(k) tokens
    double cost_ms = 0.0;      // C(k)
    double rate = 0.0;         // tok/ms
};
struct DepthGovDecision {
    uint32_t k = 0;            // chosen verify draft count; 0 => raw M=1 fallback
    bool     raw_step = false; // k=0: run the raw M=1 step (no DSpark launch, no verify)
    bool     probe = false;    // this decision came from a re-probe (confidence sampled)
    double   expected = 1.0, cost_ms = 9.37, rate = 0.0;
    std::vector<DepthGovRow> table;
    bool recovery = false;     // actually overriding a zero decision, not an ordinary confidence probe
};
class CostAwareDepthGovernor {
public:
    explicit CostAwareDepthGovernor(DepthCostConfig cfg = {});
    // Called once per decode step BEFORE deciding whether to launch DSpark: false => pin at k=0 raw M=1.
    bool wants_dspark_proposal() const { return !zero_pinned_ || probe_due_; }
    bool zero_pinned() const { return zero_pinned_; }
    uint32_t zero_streak() const { return zero_streak_; }
    bool probe_due() const { return probe_due_; }
    // Full k* table (pure, no state mutation) over k = 0..min(cap, k_max, n_probs).
    DepthGovDecision evaluate(uint32_t cap, const float* probs, uint32_t n_probs, bool paid = false) const;
    // Two completed low-confidence misses, not a forecast or a censored root.
    void note_weak_misses();
    // Engine decision after the DSpark confidence readback (or replay trace) supplies per-slot probs.
    DepthGovDecision choose(uint32_t cap, const float* probs, uint32_t n_probs);
    // Decision for a zero-pinned step that skips the DSpark proposal entirely (raw M=1).
    DepthGovDecision choose_raw();
    // Observation after a verify pass (m rows = k+1, wall ms) / a raw M=1 step (raw_step=true, m=1).
    void observe_verify(uint32_t m, double ms);
    void observe_accept(uint32_t proposed, uint32_t accepted);
    void observe_cycle(bool raw_step, uint32_t k_proposed, uint32_t accepted, double verify_ms,
                       double draft_ms, uint32_t suffix_match_len = 0, bool comparable_verify = true);
    // Cheap regime signals: a long suffix match or an accepted suffix cycle un-pins zero for one probe.
    void note_suffix_match(uint32_t match_len);
    void note_easy_cycle(uint32_t accepted);
    void reset();
    double raw_ms() const { return cfg_.raw_ms; }
    double draft_ms() const { return draft_ms_; }
    double verify_ms(uint32_t m) const;
    double cycle_cost_ms(uint32_t k) const;
    double expected_tokens(uint32_t k, const float* probs, uint32_t n_probs) const;
    double cycle_rate(uint32_t k, const float* probs, uint32_t n_probs) const;
    uint32_t current_k() const { return cur_k_; }
    uint64_t raw_steps() const { return raw_steps_; }
    uint64_t probe_steps() const { return probe_steps_; }
    uint64_t reprobes() const { return reprobes_; }
    uint64_t recovery_attempts() const { return recovery_attempts_; }
    uint64_t recovery_measured() const { return recovery_measured_; }
    uint64_t recovery_profitable() const { return recovery_profitable_; }
    const DepthCostConfig& config() const { return cfg_; }
private:
    // Only completed verifies count: a raw step is not a rejected draft.
    bool allow_zero() const {
        return accept_samples_ >= 2 && accept_ema_ < (cfg_.raw_step ? 0.90 : 0.75) &&
               last_accept_ < 2 && recent_sum_ < 3;
    }
    double accept_ema_ = 0;
    uint32_t accept_samples_ = 0, last_accept_ = 0, recent_sum_ = 0;
    void note_probe_signal();
    DepthGovDecision finish(const DepthGovDecision& d);
    DepthCostConfig cfg_;
    double ver_ms_[13] = {};      // online EMA per M
    uint32_t ver_n_[13] = {};     // update count per M
    double ver_seed_[13] = {};    // constructor seed per M (for first-sample EMA)
    double draft_ms_ = 2.7;
    uint32_t draft_n_ = 0;
    float  probs_ema_[8] = {};    // cached per-slot confidence EMA (<= k_max)
    uint32_t probs_n_ema_ = 0;
    uint32_t cur_k_ = 0;          // hysteresis anchor
    bool zero_pinned_ = false;    // cold start runs one neural proposal first
    bool probe_due_ = false;
    uint32_t zero_streak_ = 0, since_reprobe_ = 0;
    uint64_t raw_steps_ = 0, probe_steps_ = 0, reprobes_ = 0;
    uint64_t decision_step_ = 0, verify_step_[13] = {}, last_recovery_ = 0;
    uint32_t recovery_interval_ = 0, pending_recovery_m_ = 0;
    uint64_t recovery_attempts_ = 0, recovery_measured_ = 0, recovery_profitable_ = 0;
};
// Parse VJ_DS41_DEPTH_GOV (+ REPROBE / HYST / PROBE / PROBE_K / RECOVERY / RAW_MS / RAW_STEP / FIXED_COST). Off unless set; the
// zero-flag DS4.1 defaults promote VJ_DS41_DEPTH_GOV=1 under VJ_DS41_DSPARK=1 (explicit 0 still wins).
DepthCostConfig depth_gov_from_env(DepthCostConfig base = {}, std::string* note = nullptr);
ds41round::Config round_config(const DepthCostConfig& cfg, uint32_t giga_width = 0);

// ---------------------------------------------------------------------------------------------------------
// EVICT expert union + prefix truncation.
// ---------------------------------------------------------------------------------------------------------
using Routing = std::vector<std::vector<uint16_t>>;  // [layer] -> routed expert ids of one token

struct UnionBudget {
    uint64_t max_unique_total     = 0;  // unique (layer, expert) pairs over the kept prefix; 0 = unlimited
    uint32_t max_unique_per_layer = 0;  // unique experts in any single layer; 0 = unlimited
    uint32_t min_keep             = 1;  // never keep fewer tokens than this (token 0 = the verified root)
};

struct ExpertUnion {
    uint32_t keep = 0;                           // candidates [0, keep) are verified
    bool truncated = false;                      // keep < M because of the budget
    std::vector<uint64_t> unique_after;          // [M] unique pairs over candidates [0, i]
    std::vector<uint32_t> max_layer_after;       // [M] largest per-layer unique count over candidates [0, i]
    std::vector<std::vector<uint16_t>> experts;  // [layer] ascending unique experts of the kept prefix
    uint64_t unique_kept = 0;
    double fan_out = 0.0;                        // unique_kept / unique pairs of candidate 0 alone
};

// candidates[i] = routing of the i-th token of the verify batch (0 = the root token, then the drafts in
// order; predicted routings are fine). Each routing must have n_layers entries with ids < n_experts
// (duplicates inside one token are counted once). keep = the largest prefix within budget, but at least
// min(min_keep, M).
bool expert_union_truncate(const std::vector<Routing>& candidates, uint32_t n_layers, uint32_t n_experts,
                           const UnionBudget& budget, ExpertUnion* out, std::string* err);
// The drafts that survive: candidates 1..keep-1 correspond to draft[0..keep-2].
std::vector<int32_t> truncate_draft(const std::vector<int32_t>& draft, const ExpertUnion& u);

// ---------------------------------------------------------------------------------------------------------
// EVICT expert-union dedup with per-expert cache hints.
//
// Verification of M = K + 1 tokens loads the union of the routed experts once per distinct (layer, expert)
// pair instead of once per token. Each surviving pair carries the hint its weight load must use:
//   hits >= 2 (shared by two or more verify tokens): glc = 0, slc = 0 -- the pair is reused in the same
//       pass, so it stays cached; a non-temporal hint here is a measured regression and is never set;
//   hits == 1 (single use): glc = 1, slc = 0 -- evict-first, so a stream of one-shot experts does not push
//       the shared ones out of L2. DedupConfig::stream_single_use turns that off.
// The bits are the load instruction's own (GLC = global/L2 bit, SLC = scalar/L1 bit), so the caller copies
// them straight into the expert weight loads of the verify pass.
// ---------------------------------------------------------------------------------------------------------
struct ExpertSlot {
    uint16_t expert = 0;
    uint32_t hits = 0;  // verify tokens that routed to the pair
    uint8_t glc = 0;    // 0 = cache in L2, 1 = evict-first
    uint8_t slc = 0;    // 0 = no L1 promotion
};

struct DedupConfig {
    bool stream_single_use = true;  // hits == 1 loads evict-first; shared pairs never do
};

struct ExpertDedup {
    uint32_t keep = 0;    // verify tokens covered (candidates [0, keep))
    uint32_t n_layers = 0;
    std::vector<std::vector<ExpertSlot>> layers;  // [layer] ascending expert id
    uint32_t shared = 0;  // pairs with hits >= 2
    uint32_t single = 0;  // pairs with hits == 1
    uint64_t loads = 0;   // weight loads after dedup (shared + single)
    uint64_t routed = 0;  // (layer, expert) occurrences before dedup
    // Fraction of the routed occurrences the dedup removes.
    double saved_fraction() const { return routed ? 1.0 - static_cast<double>(loads) / static_cast<double>(routed) : 0.0; }
};

// candidates[i] = routing of verify token i (0 = the committed root, then the drafts); keep <= candidates
// size. Same validation as expert_union_truncate: every routing needs n_layers entries, ids < n_experts.
bool expert_union_dedup(const std::vector<Routing>& candidates, uint32_t n_layers, uint32_t n_experts, uint32_t keep,
                        const DedupConfig& cfg, ExpertDedup* out, std::string* err);


} // namespace vegajet::spec_cascade
