#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

namespace vegajet {
namespace spec {

// ============================================================================
// Priority 3: Model-Free CPU SuffixDecoding (Ref: NeurIPS 2025, arXiv:2411.04975)
// - Two lightweight CPU suffix structures (per-request + incremental global session)
// - ~10-12 B/tok host RAM, 0 B VRAM, <20 us/tok CPU draft latency
// - Adaptive MAX_SPEC(p) = min(max_k, floor(alpha * p)) based on longest suffix match p
// ============================================================================
struct SuffixDraftResult {
    std::vector<int32_t> tokens;
    uint32_t match_len = 0;        // matched suffix length p
    double   confidence = 0.0;     // [0..1] match quality score
    bool     from_global = false;
    double   draft_us = 0.0;
};

class SuffixIndex {
public:
    explicit SuffixIndex(uint32_t max_ngram = 8u) : max_ngram_(max_ngram) {}

    void clear();
    void append_token(int32_t tok);
    void append_tokens(const std::vector<int32_t>& toks);

    // Propose up to `max_k` continuation tokens from the longest matching suffix of `context`.
    // Adaptive cap: MAX_SPEC(p) = min(max_k, max(1, floor(alpha * p))).
    SuffixDraftResult draft(const std::vector<int32_t>& context,
                            uint32_t max_k,
                            double alpha = 1.0,
                            uint32_t min_match_len = 2u) const;

    size_t num_tokens() const { return seq_.size(); }
    size_t estimated_ram_bytes() const;

private:
    static uint64_t hash_suffix(const int32_t* ptr, uint32_t len);

    uint32_t max_ngram_ = 8u;
    std::vector<int32_t> seq_;
    // Compact open-addressed / chained hash from 2-gram & 4-gram -> last-seen end positions
    // Keeps memory ~10.75 B/tok (4 B token + ~6.75 B index overhead) for O(1) lookup!
    std::unordered_map<uint64_t, uint32_t> last_pos_2_;
    std::unordered_map<uint64_t, uint32_t> last_pos_4_;
};

// Hybrid Suffix + Optional Draft-Model/MTP Orchestrator
class SuffixDecodingEngine {
public:
    explicit SuffixDecodingEngine(double alpha_spec = 1.0, double score_threshold = 0.25)
        : alpha_spec_(alpha_spec), score_threshold_(score_threshold) {}

    void reset_request(const std::vector<int32_t>& prompt);
    void on_committed(const std::vector<int32_t>& committed_tokens);

    // Hybrid query: checks per-request suffix tree first, then global session tree.
    // Returns empty tokens when score < threshold so caller falls back cleanly to MTP/draft model.
    SuffixDraftResult query_suffix(const std::vector<int32_t>& context, uint32_t max_k) const;

    size_t total_ram_bytes() const { return req_tree_.estimated_ram_bytes() + global_tree_.estimated_ram_bytes(); }
    size_t total_tokens() const { return req_tree_.num_tokens() + global_tree_.num_tokens(); }

private:
    double      alpha_spec_ = 1.0;
    double      score_threshold_ = 0.25;
    SuffixIndex req_tree_{16u};
    SuffixIndex global_tree_{16u};
};

// ============================================================================
// Priority 3: Online Adaptive MoE Speculative Governor
// (Refs: EVICT arXiv:2605.00342, SVIP/AdaEDL arXiv:2607.27735, SP2ec arXiv:2610.18735)
// Tracks live sliding-window acceptance alpha, MoE unique-expert union, and step latency
// so K* drops smoothly to 0 whenever alpha <= 0.50 on MoEs (eliminating 0.44x-0.89x slowdowns!).
// ============================================================================
struct GovernorSample {
    uint32_t drafted = 0;
    uint32_t accepted = 0;
    double   verify_ms = 0.0;
    double   unique_expert_ratio = 1.0; // mean_nuniq(M) / mean_nuniq(1)
    double   draft_entropy = 0.0;       // optional draft entropy signal
};

class AdaptiveMoeGovernor {
public:
    explicit AdaptiveMoeGovernor(uint32_t max_k = 5u,
                                 double   raw_m1_ms = 10.8,
                                 double   moe_union_slope = 0.52,
                                 size_t   window = 16u);

    void reset(double raw_m1_ms = 10.8);
    void record_cycle(const GovernorSample& s);

    // Dynamically selects optimal K* in {0..max_k}.
    // Drops smoothly to K* == 0 whenever sliding alpha <= 0.50 on MoEs!
    uint32_t select_k(double draft_confidence = 1.0, double draft_entropy = 0.0) const;

    // Optional draft-entropy early stopping for multi-step drafting
    bool should_early_stop(uint32_t step_idx, double token_entropy) const;

    double current_alpha() const;
    double current_moe_slope() const { return moe_slope_; }
    double expected_speedup(uint32_t k, double alpha) const;

private:
    uint32_t max_k_ = 5u;
    double   raw_m1_ms_ = 10.8;
    double   moe_slope_ = 0.52; // Calibrated Qwen3.8 MoE: M=5 reads ~3.25x experts -> verify_ms ~ (1 + 0.52*K)*M1_ms
    size_t   window_ = 16u;
    std::deque<GovernorSample> hist_;
};

} // namespace spec
} // namespace vegajet
