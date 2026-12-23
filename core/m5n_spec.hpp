// NemoChonk-Nano depth-3 MTP speculative greedy loop (host control only, backend-agnostic).
//
// Invariant: between steps the backend state covers every committed token except `pending`, the last
// emitted token, which has not been fed to the trunk yet. One step drafts K tokens from `pending`,
// verifies [pending, d1..dK] (M = K+1 rows, weight-once), emits a+1 tokens where a is the number of
// leading drafts that equal the trunk argmax, and rolls the state back to a+1 fed rows. Output is
// token-identical to raw greedy decode whenever verify() is row-for-row identical to raw decode.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace vegajet::m5n {

inline constexpr int kMtpDepth = 3;

// Backend contract (engine lane implements it; see INTERFACES.md):
//   void mtp_draft(int32_t pending, int k, int32_t* out);
//       Chain the MTP block k times. Step 1 uses (embed(pending), trunk h of the previous committed
//       position); step i>1 uses (embed(out[i-2]), MTP output hidden of step i-1). MTP KV rows that it
//       appends beyond the committed length are discarded by rollback().
//   void verify(std::span<const int32_t> in, int32_t* argmax);
//       Trunk forward of in.size() rows (1..4); argmax[i] is the greedy token after row i. Must keep
//       enough per-row state (GDP recurrent state, conv history) to restore any row prefix.
//   void rollback(int keep);
//       Keep the first `keep` rows of the last verify (1 <= keep <= rows): GDP state, conv history,
//       sparse-attention KV length, and MTP KV rows for exactly those rows with their trunk h.

struct SpecConfig {
    int min_k = 1;          // 0 allows falling back to plain decode
    int max_k = kMtpDepth;
    int probe_every = 32;   // periodically draft max_k so deep acceptance stays measured
    double ema = 0.05;
    // Cost priors in ms; replaced by measurements as steps run. Forecast values, not measured.
    std::array<double, kMtpDepth + 1> step_ms{3.3, 4.4, 5.0, 5.6};
};

// Picks K maximising expected emitted tokens per ms from measured acceptance and step time.
class AdaptiveK {
public:
    explicit AdaptiveK(SpecConfig cfg = {}) : cfg_(cfg) {
        if (cfg_.min_k < 0 || cfg_.max_k > kMtpDepth || cfg_.min_k > cfg_.max_k)
            throw std::invalid_argument("m5n: need 0 <= min_k <= max_k <= 3");
    }
    int choose() {
        ++steps_;
        if (cfg_.probe_every > 0 && steps_ % cfg_.probe_every == 0) return cfg_.max_k;
        int best = cfg_.min_k;
        double best_rate = -1;
        for (int k = cfg_.min_k; k <= cfg_.max_k; ++k) {
            const double rate = expected_tokens(k) / cfg_.step_ms[k];
            if (rate > best_rate) best = k, best_rate = rate;
        }
        return best;
    }
    double expected_tokens(int k) const {
        double reach = 1, sum = 1;
        for (int i = 0; i < k; ++i) reach *= p_[i], sum += reach;
        return sum;
    }
    // accepted = leading drafts that matched; step_ms <= 0 means "not timed".
    void observe(int k, int accepted, double step_ms) {
        for (int i = 0; i < k && i <= accepted; ++i)
            p_[i] += cfg_.ema * ((i < accepted ? 1.0 : 0.0) - p_[i]);
        if (step_ms > 0) cfg_.step_ms[k] += cfg_.ema * (step_ms - cfg_.step_ms[k]);
    }
    double probability(int depth) const { return p_.at(depth); }

private:
    SpecConfig cfg_;
    std::array<double, kMtpDepth> p_{0.6, 0.6, 0.6};
    uint64_t steps_ = 0;
};

// Decides draft by draft, from the draft head's own confidence (top-1 margin), whether the drafted token is worth a
// verify row and whether to draft another one. Acceptance per (depth, margin bucket) and all costs are learned online;
// the true token at the first unverified position is always known after the step, so rejected drafts teach it too.
class DraftGate {
public:
    static constexpr int kBuckets = 9;
    int bucket(float m) const { return int(std::upper_bound(edge_.begin(), edge_.end(), m) - edge_.begin()); }
    // fast: the 1-bit draft screen with the fast verify step. Its margin is best minus second-best exact logit, so the
    // scale is finer. Odds and times are measured on real prose (mtpfast real.log, 964 drafts); both adapt while running.
    explicit DraftGate(bool fast = false) : fast_(fast) {
        std::array<double, kBuckets> prior{0.3, 0.3, 0.35, 0.5, 0.6, 0.75, 0.85, 0.9, 0.95};
        if (fast) {
            edge_ = {0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, 10.0f};
            prior = {0.21, 0.34, 0.45, 0.45, 0.57, 0.66, 0.88, 0.97, 0.99};
            verify_ = {0, 4.84, 6.07, 6.88, 7.58};
            draft_ = 0.36, rate_ = 0.25, tok_ = 12.5;
        }
        for (auto& d : hit_)
            for (int b = 0; b < kBuckets; ++b) d[b] = 4 * prior[b];
        for (auto& d : seen_) d.fill(4);
    }
    double p(int depth, float margin) const { return hit_[depth][bucket(margin)] / seen_[depth][bucket(margin)]; }
    double mean(int depth) const {
        double h = 0, n = 0;
        for (int b = 0; b < kBuckets; ++b) h += hit_[depth][b], n += seen_[depth][b];
        return h / n;
    }
    // `reach`: probability that all drafts up to this one hold. rows = verify rows so far without it.
    bool keep(double reach, int rows) const { return reach > rate_ * std::max(0.0, verify_[rows + 1] - verify_[rows]); }
    bool more(double reach, int depth, int rows) const {
        if (fast_) {  // value of drafting = what a draft worth keeping gains on average, since a weak one can still be dropped
            const double cost = rate_ * std::max(0.0, verify_[rows + 1] - verify_[rows]);
            double gain = 0, n = 0;
            for (int b = 0; b < kBuckets; ++b) {
                const double seen = seen_[depth][b];
                gain += seen * std::max(0.0, reach * hit_[depth][b] / seen - cost), n += seen;
            }
            return gain / n > rate_ * draft_;
        }
        return reach * mean(depth) > rate_ * (std::max(0.0, verify_[rows + 1] - verify_[rows]) + draft_);
    }
    // Mean gain in tokens of a draft that is only verified if its odds exceed `cost` tokens.
    double gain(int depth, double reach, double cost) const {
        double g = 0, n = 0;
        for (int b = 0; b < kBuckets; ++b) g += std::max(0.0, reach * hit_[depth][b] - cost * seen_[depth][b]), n += seen_[depth][b];
        return g / n;
    }
    void learn(int depth, float margin, bool ok) {
        const int b = bucket(margin);
        hit_[depth][b] = hit_[depth][b] * 0.995 + ok;
        seen_[depth][b] = seen_[depth][b] * 0.995 + 1;
    }
    void time(int drafts, double draft_ms, int rows, double verify_ms, int emitted) {
        if (!(verify_ms > 0)) return;
        if (drafts) draft_ += 0.05 * (draft_ms / drafts - draft_);
        verify_[rows] += 0.05 * (verify_ms - verify_[rows]);
        tok_ = tok_ * 0.98 + emitted, ms_ = ms_ * 0.98 + draft_ms + verify_ms;
        rate_ = tok_ / ms_;
    }

private:
    bool fast_ = false;
    std::array<float, kBuckets - 1> edge_{1.0f, 2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 13.0f, 17.0f};
    std::array<std::array<double, kBuckets>, kMtpDepth> hit_{}, seen_{};
    std::array<double, kMtpDepth + 2> verify_{0, 4.7, 6.3, 7.5, 8.7};  // ms by rows; measured from the first step on
    double draft_ = 0.8, rate_ = 0.22, tok_ = 11, ms_ = 50;
};

struct SpecStats {
    uint64_t steps = 0, drafted = 0, accepted = 0, emitted = 0;
    std::array<uint64_t, kMtpDepth + 1> k_hist{};
    std::array<uint64_t, kMtpDepth> depth_tried{}, depth_hit{};
    struct Seen { int depth; float margin; bool ok; };
    std::vector<Seen> log;     // gated runs: every draft whose true token is known
    uint64_t unverified = 0;   // drafts made but judged not worth a verify row
    double acceptance() const { return drafted ? double(accepted) / double(drafted) : 0.0; }
};

// `first` is the greedy token produced by prefill (already counted as output, not yet fed).
// now_ms() may return 0 to disable timing. Stops after max_new tokens or an EOS token.
template <class Backend, class Clock>
std::vector<int32_t> spec_decode(Backend& be, int32_t first, size_t max_new,
                                 std::span<const int32_t> eos, AdaptiveK& policy, SpecStats& st,
                                 Clock&& now_ms, DraftGate* gate = nullptr) {
    auto is_eos = [&](int32_t t) { return std::find(eos.begin(), eos.end(), t) != eos.end(); };
    std::vector<int32_t> out;
    if (!max_new) return out;
    out.push_back(first);
    st.emitted = 1;
    int32_t pending = first;
    while (out.size() < max_new && !is_eos(pending)) {
        // Never draft past what can still be emitted (a step emits at most K+1).
        int k = std::min<int>(policy.choose(), int(std::min<size_t>(max_new - out.size() - 1, kMtpDepth)));
        const double t0 = now_ms();
        std::array<int32_t, kMtpDepth + 1> in{pending}, pred{};
        std::array<float, kMtpDepth> margin{};
        int made = k;  // drafts made; the last one may stay out of the verify
        bool gated = false;
        if constexpr (requires { be.mtp_draft_one(pending, 0, margin[0]); }) {
            if (gate && k) {
                gated = true;
                double reach = 1;
                const int limit = k;
                for (made = k = 0; made < limit;) {
                    in[made + 1] = be.mtp_draft_one(in[made], made, margin[made]);
                    reach *= gate->p(made, margin[made]);
                    ++made;
                    if (!gate->keep(reach, made)) break;
                    k = made;
                    if (made == limit || !gate->more(reach, made, made + 1)) break;
                }
            }
        }
        if (k && !gated) be.mtp_draft(pending, k, in.data() + 1);
        const double tv = now_ms();
        be.verify(std::span<const int32_t>(in.data(), size_t(k) + 1), pred.data());
        int a = 0;
        while (a < k && in[a + 1] == pred[a]) ++a;
        be.rollback(a + 1);
        const double t1 = now_ms();
        for (int i = 0; i <= a && out.size() < max_new; ++i) {
            out.push_back(pred[i]);
            pending = pred[i];
            ++st.emitted;
            if (is_eos(pending)) break;
        }
        policy.observe(k, a, t1 - t0);
        if (gated) {
            for (int i = 0; i < made && i <= a; ++i) gate->learn(i, margin[i], in[i + 1] == pred[i]);
            gate->time(made, tv - t0, k + 1, t1 - tv, a + 1);
            st.unverified += uint64_t(made - k);
            for (int i = 0; i < made && i <= a; ++i) st.log.push_back({i, margin[i], in[i + 1] == pred[i]});
        }
        ++st.steps;
        ++st.k_hist[k];
        st.drafted += uint64_t(k);
        st.accepted += uint64_t(a);
        for (int i = 0; i < k && i <= a; ++i) ++st.depth_tried[i], st.depth_hit[i] += (i < a);
    }
    return out;
}

// Prefill schedule: the trunk consumes the prompt in chunks of at most `chunk` rows; only the last
// chunk computes the LM head, for its final row. The MTP block needs KV rows (not logits) for every
// prompt position, fed with that chunk's trunk h, so it is appended chunk by chunk.
struct PrefillChunk {
    size_t begin, rows;
    bool lm_head;
};

inline std::vector<PrefillChunk> prefill_plan(size_t prompt, size_t chunk, size_t cached = 0) {
    if (!chunk || cached >= prompt) throw std::invalid_argument("m5n: empty prefill or zero chunk");
    std::vector<PrefillChunk> plan;
    for (size_t p = cached; p < prompt; p += chunk) {
        const size_t rows = std::min(chunk, prompt - p);
        plan.push_back({p, rows, p + rows == prompt});
    }
    return plan;
}

}  // namespace vegajet::m5n
