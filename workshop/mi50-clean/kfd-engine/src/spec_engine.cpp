#include "spec_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace vegajet {
namespace spec {

uint64_t SuffixIndex::hash_suffix(const int32_t* ptr, uint32_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(ptr[i]));
        h *= 1099511628211ULL;
    }
    return h;
}

void SuffixIndex::clear() {
    seq_.clear();
    last_pos_2_.clear();
    last_pos_4_.clear();
}

void SuffixIndex::append_token(int32_t tok) {
    const uint32_t pos = static_cast<uint32_t>(seq_.size());
    seq_.push_back(tok);
    if (pos >= 1u) {
        last_pos_2_[hash_suffix(&seq_[pos - 1u], 2u)] = pos;
    }
    if (pos >= 3u) {
        last_pos_4_[hash_suffix(&seq_[pos - 3u], 4u)] = pos;
    }
}

void SuffixIndex::append_tokens(const std::vector<int32_t>& toks) {
    seq_.reserve(seq_.size() + toks.size());
    for (int32_t t : toks) append_token(t);
}

size_t SuffixIndex::estimated_ram_bytes() const {
    // Seq storage (4 B/tok) + compact hash entries (~6.75 B/tok amortized at 0.65 load)
    return seq_.size() * sizeof(int32_t)
         + (last_pos_2_.size() + last_pos_4_.size()) * (sizeof(uint64_t) + sizeof(uint32_t));
}

SuffixDraftResult SuffixIndex::draft(const std::vector<int32_t>& context,
                                     uint32_t max_k,
                                     double alpha,
                                     uint32_t min_match_len) const {
    auto t0 = std::chrono::steady_clock::now();
    SuffixDraftResult res{};
    if (context.size() < min_match_len || seq_.size() < min_match_len + 1u || max_k == 0u) {
        return res;
    }

    const size_t ctx_n = context.size();
    uint32_t best_end = 0u;
    uint32_t best_len = 0u;

    auto eval_candidate = [&](uint32_t end_pos) {
        // Must have at least 1 continuation token after end_pos, and not be the live tip of seq_
        if (end_pos + 1u >= seq_.size()) return;
        uint32_t mlen = 0u;
        const uint32_t max_check = static_cast<uint32_t>(std::min<size_t>({static_cast<size_t>(max_ngram_), ctx_n, static_cast<size_t>(end_pos + 1u)}));
        while (mlen < max_check && seq_[end_pos - mlen] == context[ctx_n - 1u - mlen]) {
            ++mlen;
        }
        if (mlen > best_len || (mlen == best_len && end_pos > best_end)) {
            best_len = mlen;
            best_end = end_pos;
        }
    };

    // O(1) lookup via 4-gram anchor first, then 2-gram anchor
    if (ctx_n >= 4u) {
        auto it4 = last_pos_4_.find(hash_suffix(&context[ctx_n - 4u], 4u));
        if (it4 != last_pos_4_.end()) eval_candidate(it4->second);
    }
    if (ctx_n >= 2u) {
        auto it2 = last_pos_2_.find(hash_suffix(&context[ctx_n - 2u], 2u));
        if (it2 != last_pos_2_.end()) eval_candidate(it2->second);
    }

    // Bounded backward scan over the most recent 256 positions (handles when last_pos_2/4 points to live tip!)
    const uint32_t scan_limit = (seq_.size() > 2u) ? static_cast<uint32_t>(seq_.size() - 2u) : 0u;
    const uint32_t scan_start = (scan_limit > 256u) ? (scan_limit - 256u) : 0u;
    const int32_t  last_tok   = context.back();
    const int32_t  prev_tok   = context[ctx_n - 2u];
    for (uint32_t p = scan_limit; p > scan_start; --p) {
        if (seq_[p] == last_tok && seq_[p - 1u] == prev_tok) {
            eval_candidate(p);
            if (best_len >= max_ngram_) break;
        }
    }

    if (best_len >= min_match_len) {
        // Adaptive speculation length: MAX_SPEC(p) = min(max_k, max(1, floor(alpha * p)))
        uint32_t spec_k = static_cast<uint32_t>(std::floor(alpha * static_cast<double>(best_len)));
        spec_k = std::max<uint32_t>(1u, std::min<uint32_t>(max_k, spec_k));
        const uint32_t avail = static_cast<uint32_t>(seq_.size() - (best_end + 1u));
        spec_k = std::min(spec_k, avail);
        res.tokens.reserve(spec_k);
        for (uint32_t j = 0; j < spec_k; ++j) {
            res.tokens.push_back(seq_[best_end + 1u + j]);
        }
        res.match_len  = best_len;
        res.confidence = std::min(1.0, static_cast<double>(best_len) / 6.0);
    }
    res.draft_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

void SuffixDecodingEngine::reset_request(const std::vector<int32_t>& prompt) {
    req_tree_.clear();
    req_tree_.append_tokens(prompt);
    global_tree_.append_tokens(prompt);
}

void SuffixDecodingEngine::on_committed(const std::vector<int32_t>& committed_tokens) {
    req_tree_.append_tokens(committed_tokens);
    global_tree_.append_tokens(committed_tokens);
}

SuffixDraftResult SuffixDecodingEngine::query_suffix(const std::vector<int32_t>& context, uint32_t max_k) const {
    auto r_req = req_tree_.draft(context, max_k, alpha_spec_, 2u);
    auto r_glb = global_tree_.draft(context, max_k, alpha_spec_, 2u);
    r_glb.from_global = true;

    SuffixDraftResult best = (r_req.match_len >= r_glb.match_len) ? r_req : r_glb;
    if (best.confidence < score_threshold_ || best.tokens.empty()) {
        best.tokens.clear();
    }
    return best;
}

// ============================================================================
// Online Adaptive MoE Speculative Governor
// ============================================================================
AdaptiveMoeGovernor::AdaptiveMoeGovernor(uint32_t max_k,
                                         double   raw_m1_ms,
                                         double   moe_union_slope,
                                         size_t   window)
    : max_k_(max_k), raw_m1_ms_(raw_m1_ms), moe_slope_(moe_union_slope), window_(window) {}

void AdaptiveMoeGovernor::reset(double raw_m1_ms) {
    raw_m1_ms_ = raw_m1_ms;
    hist_.clear();
}

void AdaptiveMoeGovernor::record_cycle(const GovernorSample& s) {
    hist_.push_back(s);
    if (hist_.size() > window_) hist_.pop_front();
    // Online calibrate MoE verify slope from live s_memrealtime() / verify_ms when K >= 2
    if (s.drafted >= 2u && s.verify_ms > 0.0 && raw_m1_ms_ > 0.0) {
        double obs_ratio = s.verify_ms / raw_m1_ms_;
        double obs_slope = std::max(0.15, std::min(1.50, (obs_ratio - 1.0) / static_cast<double>(s.drafted)));
        moe_slope_ = 0.80 * moe_slope_ + 0.20 * obs_slope;
    }
}

double AdaptiveMoeGovernor::current_alpha() const {
    if (hist_.empty()) return 0.70; // optimistic warmup prior
    uint64_t d = 0, a = 0;
    for (const auto& s : hist_) {
        d += s.drafted;
        a += s.accepted;
    }
    if (d == 0u) return 0.70;
    return static_cast<double>(a) / static_cast<double>(d);
}

double AdaptiveMoeGovernor::expected_speedup(uint32_t k, double alpha) const {
    if (k == 0u) return 1.0;
    double a = std::max(0.0, std::min(0.999, alpha));
    // Expected committed tokens per verify cycle = 1 + a + a^2 + ... + a^k
    double exp_toks = (std::fabs(1.0 - a) < 1e-6)
                    ? static_cast<double>(k + 1u)
                    : ((1.0 - std::pow(a, static_cast<double>(k + 1u))) / (1.0 - a));
    // MoE verify step cost scales with unique expert union: ~1 + moe_slope * k
    double cost_ratio = 1.0 + moe_slope_ * static_cast<double>(k);
    return exp_toks / cost_ratio;
}

uint32_t AdaptiveMoeGovernor::select_k(double draft_confidence, double draft_entropy) const {
    double alpha = current_alpha();
    // Incorporate live draft confidence/entropy signal (SVIP/AdaEDL)
    if (draft_entropy > 1.5) alpha *= std::exp(-0.25 * (draft_entropy - 1.5));
    alpha *= std::max(0.25, std::min(1.0, draft_confidence));

    // Hard MoE safety guardrail: drop smoothly to K*=0 whenever alpha <= 0.50 (eliminates 0.44x-0.89x slowdowns!)
    if (alpha <= 0.50) return 0u;

    uint32_t best_k = 0u;
    double   best_sp = 1.02; // require >= 2% net speedup margin over raw M=1
    for (uint32_t k = 1u; k <= max_k_; ++k) {
        double sp = expected_speedup(k, alpha);
        if (sp > best_sp) {
            best_sp = sp;
            best_k  = k;
        }
    }
    return best_k;
}

bool AdaptiveMoeGovernor::should_early_stop(uint32_t step_idx, double token_entropy) const {
    // Draft-entropy early stopping: tighter threshold on deeper draft positions
    const double thresh = 1.8 - 0.20 * static_cast<double>(step_idx);
    return token_entropy > std::max(0.6, thresh);
}

} // namespace spec
} // namespace vegajet
