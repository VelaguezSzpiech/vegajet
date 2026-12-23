// SPDX-License-Identifier: AGPL-3.0-only
// Implementation of the model-universal speculative-decoding orchestrator. See spec_decode.hpp for the
// two invariants every path here preserves (lossless emission, exact rollback) and for the contract each
// external drafter / verifier has to honour.
#include "spec_decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>

namespace vegajet::spec_decode {
namespace {

// Prior survival before a slot has been observed: the reference acceptance rate the verify governor in
// core/spec_engine.hpp starts from. Only reachable while steps() < min_steps, where pick_k() returns the
// configured block anyway.
constexpr double kPriorSurvival = 0.6;

double clamp01(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }

// Inverse-CDF sample of one (already normalised) distribution. `u` in [0, 1).
int32_t sample_from(const float* probs, uint32_t vocab, double u) {
    if (probs == nullptr || vocab == 0) return -1;
    double acc = 0.0;
    for (uint32_t v = 0; v < vocab; ++v) {
        const double p = probs[v];
        if (!(p > 0.0)) continue;
        acc += p;
        if (u < acc) return static_cast<int32_t>(v);
    }
    for (uint32_t v = vocab; v > 0; --v) { // numerical tail
        if (probs[v - 1] > 0.0f) return static_cast<int32_t>(v - 1);
    }
    return -1;
}

} // namespace

const char* family_name(DrafterFamily family) {
    switch (family) {
        case DrafterFamily::kEmbeddedMtp: return "embedded_mtp";
        case DrafterFamily::kBlockDiffusion: return "block_diffusion";
        case DrafterFamily::kEagle3: return "eagle3";
        case DrafterFamily::kMedusa: return "medusa";
        case DrafterFamily::kSuffixTrie: return "suffix_trie";
        case DrafterFamily::kCustom: return "custom";
    }
    return "unknown";
}

bool DraftProposal::confident(uint32_t j) const {
    if (j >= kMaxDraft) return false;
    const float c = conf[j];
    return std::isfinite(c) && c > 0.0f;
}

// ---------------------------------------------------------------------------------------------------
// Position book
// ---------------------------------------------------------------------------------------------------
bool PositionBook::rewind_to(uint32_t target) {
    if (target < committed) return false; // would drop an emitted token from the cache
    kv_pos = rope_pos = engram_pos = target;
    return true;
}

// ---------------------------------------------------------------------------------------------------
// Cost model
// ---------------------------------------------------------------------------------------------------
double CostModel::verify_ms(uint32_t m) const {
    if (m == 0) return 0.0;
    // Exact at both anchors: M = 1 is a plain decode, M = 6 is the measured verify. Extra verified rows
    // cost the same marginal slice, which is the linear region the 3x MI50 sweep shows.
    const double span = static_cast<double>(kMaxVerify - 1);
    return decode_ms + (verify_ms_at_max - decode_ms) * (static_cast<double>(m) - 1.0) / span;
}

double CostModel::draft_ms(uint32_t slots) const {
    if (slots == 0) return 0.0;
    // A parallel block pass pays its dense core once and its per-slot tail per emitted slot; a sequential
    // head pays a full pass per slot.
    if (parallel_block) return draft_ms_fixed + draft_ms_per_slot * static_cast<double>(slots);
    return static_cast<double>(slots) * (draft_ms_fixed + draft_ms_per_slot);
}

double CostModel::step_ms(uint32_t slots) const { return draft_ms(slots) + verify_ms(slots + 1); }

// ---------------------------------------------------------------------------------------------------
// Block planner
// ---------------------------------------------------------------------------------------------------
BlockPlanner::BlockPlanner(CostModel cost, AdaptivePolicy policy) { configure(cost, policy); }

void BlockPlanner::configure(CostModel cost, AdaptivePolicy policy) {
    cost_ = cost;
    pol_ = policy;
    reset();
}

void BlockPlanner::reset() {
    surv_.fill(kPriorSurvival);
    seen_.fill(false);
    steps_ = 0;
}

void BlockPlanner::observe(uint32_t proposed, uint32_t accepted) {
    const uint32_t n = std::min(proposed, kMaxDraft);
    const double w = clamp01(pol_.ema > 0.0 ? pol_.ema : 0.0);
    for (uint32_t j = 0; j < n; ++j) {
        // Only verified slots are informative: the slot that rejected the chain is the last compared one,
        // and slots after it were never judged.
        const double hit = (j < accepted) ? 1.0 : 0.0;
        surv_[j] = seen_[j] ? (1.0 - w) * surv_[j] + w * hit : hit;
        seen_[j] = true;
    }
    ++steps_;
}

double BlockPlanner::survival(uint32_t slot) const { return slot < kMaxDraft ? clamp01(surv_[slot]) : 0.0; }

double BlockPlanner::expected_tokens(uint32_t k) const {
    const uint32_t n = std::min(k, kMaxDraft);
    double prod = 1.0;
    double total = 1.0; // the token the target always emits
    for (uint32_t j = 0; j < n; ++j) {
        prod *= survival(j);
        total += prod;
    }
    return total;
}

double BlockPlanner::rate(uint32_t k) const {
    const double ms = cost_.step_ms(std::min(k, kMaxDraft));
    return ms > 0.0 ? expected_tokens(k) / ms : 0.0;
}

uint32_t BlockPlanner::pick_k(uint32_t cap, uint32_t remaining) const {
    uint32_t k_cap = std::min(cap, kMaxDraft);
    if (remaining == 0) return 0;
    // A step emits at most k + 1 tokens, so a budget of R remaining tokens allows k <= R - 1.
    if (remaining - 1 < k_cap) k_cap = remaining - 1;
    const uint32_t warm = std::min(pol_.block, k_cap);
    if (!pol_.adaptive_block || steps_ < pol_.min_steps) return warm;
    uint32_t best = 0;
    double best_rate = rate(0);
    for (uint32_t k = 1; k <= k_cap; ++k) {
        const double r = rate(k);
        if (r > best_rate) { // strict: a tie keeps the shorter block (same tokens, less verify work)
            best_rate = r;
            best = k;
        }
    }
    return best;
}

// ---------------------------------------------------------------------------------------------------
// Confidence cut
// ---------------------------------------------------------------------------------------------------
uint32_t truncate_by_confidence(const DraftProposal& p, const AdaptivePolicy& pol, bool* cut) {
    if (cut != nullptr) *cut = false;
    const uint32_t n = std::min(p.n, kMaxDraft);
    bool any_floor = pol.exit_below > 0.0f;
    for (uint32_t j = 0; j < kMaxDraft && !any_floor; ++j) any_floor = pol.exit_below_slot[j] > 0.0f;
    if (!pol.early_exit || !any_floor) return n;
    for (uint32_t j = 0; j < n; ++j) {
        const float floor = pol.floor_for(j);
        if (floor <= 0.0f) continue; // this slot is not gated
        if (!p.confident(j)) {
            // Without confidence the slot cannot be judged. Skipping (rather than stopping) keeps the
            // judged slots of a partially confident proposal and never trusts an unjudged tail.
            if (pol.exit_needs_confidence) continue;
            break;
        }
        if (p.conf[j] < floor) {
            if (cut != nullptr) *cut = true;
            return j; // verify j slots (M = j + 1); j == 0 means a plain M = 1 decode
        }
    }
    return n;
}

// ---------------------------------------------------------------------------------------------------
// Environment gate
// ---------------------------------------------------------------------------------------------------
AdaptivePolicy policy_from_env(AdaptivePolicy base) {
    const char* v = std::getenv("VJ_SPEC_EXIT_BELOW");
    if (v == nullptr || v[0] == '\0') return base; // unset: the caller's policy, unchanged
    char* end = nullptr;
    const double f = std::strtod(v, &end);
    if (end == v || *end != '\0') return base; // not a bare number: refuse the setting, stay off
    if (!(f > 0.0)) return base;               // 0, negative or NaN: off
    base.exit_below = static_cast<float>(f > 1.0 ? 1.0 : f); // a probability floor
    return base;
}

// ---------------------------------------------------------------------------------------------------
// Verification kernels
// ---------------------------------------------------------------------------------------------------
uint32_t greedy_accepted(const DraftProposal& p, uint32_t k, const TargetRow* rows) {
    uint32_t acc = 0;
    const uint32_t n = std::min(k, kMaxDraft);
    while (acc < n && p.tokens[acc] == rows[acc].greedy) ++acc;
    return acc;
}

SampleOutcome sample_verify(const DraftProposal& p, uint32_t k, const TargetRow* rows,
                            const float* const* draft_probs, const Truncation& trunc,
                            std::function<double()> uniform) {
    SampleOutcome out;
    const uint32_t n = std::min(k, kMaxDraft);
    // One draw per decision: the acceptance test, the residual draw and the closing draw must be
    // independent or the emitted stream stops being distributed as the target.
    const auto next_u = [&uniform]() { return uniform ? clamp01(uniform()) : 0.0; };
    std::vector<float> head;  // truncated target row (scratch, reused per row)
    std::vector<float> qhead; // truncated draft row (scratch, reused per row)
    std::vector<float> delta; // p - q residual
    for (uint32_t j = 0; j < n; ++j) {
        const TargetRow& row = rows[j];
        if (row.probs == nullptr || row.vocab == 0) break; // no target distribution: keep nothing
        const uint32_t vocab = row.vocab;
        const float* pt = row.probs;
        if (trunc.active()) {
            head.assign(pt, pt + vocab);
            truncate_dist(head.data(), vocab, trunc);
            pt = head.data();
        }
        const int32_t tok = p.tokens[j];
        if (tok < 0 || static_cast<uint32_t>(tok) >= vocab) break;
        const float* qt = (draft_probs != nullptr) ? draft_probs[j] : nullptr;
        if (qt == nullptr) {
            // The drafter cannot state q, so slot j cannot be tested for acceptance. Reject it and take
            // the target's own draw: this is plain M = 1 sampling, not a lossy shortcut.
            out.accepted = j;
            out.token = sample_from(pt, vocab, next_u());
            return out;
        }
        // q is truncated in exactly the same space as p, so the acceptance ratio stays valid.
        const float* qs = qt;
        if (trunc.active()) {
            qhead.assign(qt, qt + vocab);
            truncate_dist(qhead.data(), vocab, trunc);
            qs = qhead.data();
        }
        const double px = pt[tok];
        const double qx = qs[tok];
        double ratio = 1.0;
        if (qx > 0.0) ratio = px / qx;
        else ratio = (px > 0.0) ? 1.0 : 0.0;
        if (ratio > 1.0) ratio = 1.0;
        if (next_u() < ratio) {
            out.accepted = j + 1;
            continue;
        }
        // Rejection: draw from normalise(max(0, p - q)).
        delta.assign(vocab, 0.0f);
        double total = 0.0;
        for (uint32_t v = 0; v < vocab; ++v) {
            const double d = static_cast<double>(pt[v]) - static_cast<double>(qs[v]);
            if (d > 0.0) {
                delta[v] = static_cast<float>(d);
                total += d;
            }
        }
        out.accepted = j;
        if (total <= 0.0) {
            out.token = sample_from(pt, vocab, next_u()); // q dominates p: fall back to the target
        } else {
            for (uint32_t v = 0; v < vocab; ++v) delta[v] = static_cast<float>(delta[v] / total);
            out.token = sample_from(delta.data(), vocab, next_u());
        }
        return out;
    }
    // Every proposable slot was accepted: the closing token comes from the target's own last row.
    const TargetRow& last = rows[std::min(n, kMaxVerify - 1)];
    if (last.probs != nullptr && last.vocab > 0) {
        const float* pt = last.probs;
        if (trunc.active()) {
            head.assign(pt, pt + last.vocab);
            truncate_dist(head.data(), last.vocab, trunc);
            pt = head.data();
        }
        out.token = sample_from(pt, last.vocab, next_u());
    } else {
        out.token = last.greedy;
    }
    return out;
}

void truncate_dist(float* probs, uint32_t vocab, const Truncation& trunc) {
    if (probs == nullptr || vocab == 0 || !trunc.active()) return;
    std::vector<uint32_t> idx(vocab);
    std::iota(idx.begin(), idx.end(), 0u);
    std::stable_sort(idx.begin(), idx.end(),
                     [probs](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });
    uint32_t keep = vocab;
    if (trunc.top_k > 0 && trunc.top_k < keep) keep = trunc.top_k;
    if (trunc.top_p < 1.0f) {
        double total = 0.0;
        for (uint32_t v = 0; v < vocab; ++v) total += (probs[v] > 0.0f) ? probs[v] : 0.0;
        const double need = static_cast<double>(trunc.top_p) * total;
        double mass = 0.0;
        uint32_t n = 0;
        for (; n < keep; ++n) {
            mass += (probs[idx[n]] > 0.0f) ? probs[idx[n]] : 0.0;
            if (mass >= need) { ++n; break; }
        }
        if (n == 0) n = 1; // always keep the head
        if (n < keep) keep = n;
    }
    std::vector<char> kept(vocab, 0);
    for (uint32_t v = 0; v < keep; ++v) kept[idx[v]] = 1;
    double new_total = 0.0;
    for (uint32_t v = 0; v < vocab; ++v) {
        if (!kept[v] || !(probs[v] > 0.0f)) probs[v] = 0.0f;
        else new_total += probs[v];
    }
    if (new_total > 0.0) {
        for (uint32_t v = 0; v < vocab; ++v) probs[v] = static_cast<float>(probs[v] / new_total);
    }
}

// ---------------------------------------------------------------------------------------------------
// Telemetry
// ---------------------------------------------------------------------------------------------------
double SpecCounters::mean_accept() const {
    return steps > 0 ? static_cast<double>(accepted + bonus) / static_cast<double>(steps) : 0.0;
}

double SpecCounters::acceptance_rate() const {
    return drafted > 0 ? static_cast<double>(accepted) / static_cast<double>(drafted) : 0.0;
}

double SpecCounters::spec_tok_s() const {
    const double ms = total_ms();
    return ms > 0.0 ? static_cast<double>(emitted) * 1000.0 / ms : 0.0;
}

double SpecCounters::raw_tok_s() const {
    return raw_m1_ms > 0.0 ? static_cast<double>(emitted) * 1000.0 / raw_m1_ms : 0.0;
}

double SpecCounters::speedup() const {
    const double ms = total_ms();
    return ms > 0.0 ? raw_m1_ms / ms : 0.0;
}

std::string SpecCounters::json() const {
    char buf[1200];
    std::snprintf(buf, sizeof(buf),
                  "{\"steps\":%llu,\"drafted\":%llu,\"accepted\":%llu,\"bonus\":%llu,\"emitted\":%llu,"
                  "\"rejected\":%llu,\"early_exits\":%llu,\"ring_clamps\":%llu,\"prefetch_hits\":%llu,"
                  "\"prefetch_misses\":%llu,\"kv_rollbacks\":%llu,\"drafter_fallbacks\":%llu,"
                  "\"eos_steps\":%llu,\"tau\":%.4f,\"accept_rate\":%.4f,\"draft_ms\":%.3f,"
                  "\"verify_ms\":%.3f,\"raw_m1_ms\":%.3f,\"spec_tok_s\":%.2f,\"raw_tok_s\":%.2f,"
                  "\"speedup\":%.4f}",
                  static_cast<unsigned long long>(steps), static_cast<unsigned long long>(drafted),
                  static_cast<unsigned long long>(accepted), static_cast<unsigned long long>(bonus),
                  static_cast<unsigned long long>(emitted), static_cast<unsigned long long>(rejected),
                  static_cast<unsigned long long>(early_exits), static_cast<unsigned long long>(ring_clamps),
                  static_cast<unsigned long long>(prefetch_hits),
                  static_cast<unsigned long long>(prefetch_misses),
                  static_cast<unsigned long long>(kv_rollbacks),
                  static_cast<unsigned long long>(drafter_fallbacks),
                  static_cast<unsigned long long>(eos_steps), mean_accept(), acceptance_rate(), draft_ms,
                  verify_ms, raw_m1_ms, spec_tok_s(), raw_tok_s(), speedup());
    return std::string(buf);
}

// ---------------------------------------------------------------------------------------------------
// Controller
// ---------------------------------------------------------------------------------------------------
SpeculativeController::SpeculativeController(SpecConfig cfg, IDrafter* drafter, IVerifier* verifier)
    : cfg_(cfg), drafter_(drafter), verifier_(verifier) {
    if (cfg_.policy.block > kMaxDraft) {
        cfg_.policy.block = kMaxDraft;
        ring_clamps_init_ = 1;
    }
    if (drafter_ != nullptr) {
        const DrafterTraits t = drafter_->traits();
        cfg_.cost.parallel_block = t.parallel_block;
        if (t.max_draft < cfg_.policy.block) cfg_.policy.block = t.max_draft;
    }
    planner_.configure(cfg_.cost, cfg_.policy);
}

double SpeculativeController::now_ms() const { return cfg_.clock ? cfg_.clock() : 0.0; }

double SpeculativeController::next_uniform() {
    rng_ ^= rng_ << 13;
    rng_ ^= rng_ >> 7;
    rng_ ^= rng_ << 17;
    return static_cast<double>(rng_ >> 11) / 9007199254740992.0;
}

bool SpeculativeController::begin(const std::vector<int32_t>& prompt, std::string* err) {
    if (drafter_ == nullptr || verifier_ == nullptr) {
        if (err) *err = "spec: null drafter or verifier";
        return false;
    }
    if (prompt.empty()) {
        if (err) *err = "spec: empty prompt (a step needs an anchor token)";
        return false;
    }
    const uint32_t kv = verifier_->kv_pos();
    if (kv != prompt.size()) {
        if (err) {
            *err = "spec: prompt not prefilled (verifier kv_pos " + std::to_string(kv) + " != prompt " +
                   std::to_string(prompt.size()) + ")";
        }
        return false;
    }
    ctx_ = prompt;
    counters_ = SpecCounters{};
    counters_.ring_clamps = ring_clamps_init_;
    planner_.configure(cfg_.cost, cfg_.policy);
    pos_ = PositionBook{};
    pos_.sync_to(kv);
    pos_.committed = static_cast<uint32_t>(prompt.size());
    pending_ = DraftProposal{};
    pending_ctx_len_ = 0;
    pending_valid_ = false;
    done_ = false;
    generated_ = 0;
    return true;
}

bool SpeculativeController::propose_for(DraftRequest* request, DraftProposal* out, StepResult* r,
                                        std::string* err) {
    request->ctx = ctx_.data();
    request->ctx_len = ctx_.size();
    request->anchor_pos = static_cast<uint32_t>(ctx_.size() - 1);
    request->conf_floor = cfg_.policy.early_exit ? cfg_.policy.exit_below : 0.0f;

    // Zero-bubble reuse. The pending chain was issued against a frontier ending at token X, so its slot 0
    // is that drafter's guess for the token after X. If that guess is exactly the anchor the current step
    // starts from, its slot 1 onwards is conditioned on the real, committed context and is a valid draft
    // for the positions this step needs. Anything else is stale and re-drafted.
    if (pending_valid_) {
        pending_valid_ = false;
        DraftProposal got;
        std::string perr;
        const bool collected = drafter_->ready() && drafter_->collect(&got, &perr);
        if (collected) pending_ = got;
        const bool anchor_matches =
            collected && pending_.n >= 2 && !ctx_.empty() && pending_.tokens[0] == ctx_.back();
        if (anchor_matches) {
            DraftProposal shifted;
            shifted.n = pending_.n - 1;
            for (uint32_t j = 1; j < pending_.n; ++j) {
                shifted.tokens[j - 1] = pending_.tokens[j];
                shifted.conf[j - 1] = pending_.conf[j];
                shifted.probs[j - 1] = pending_.probs[j];
            }
            *out = shifted;
            r->prefetch_hit = true;
            return true;
        }
    }
    if (!drafter_->propose(*request, out, err)) {
        ++counters_.drafter_fallbacks;
        out->n = 0;
        if (err != nullptr && err->empty()) *err = "spec: drafter failed";
        return false;
    }
    return true;
}

uint32_t SpeculativeController::emit_row_tokens(const TargetRow& row, uint32_t accepted, const DraftProposal& p,
                                                uint32_t k, std::vector<int32_t>* out, bool* hit_eos) {
    // The drafted ids of an accepted prefix ARE the target's own argmax at their rows (that is what
    // acceptance meant), and the pass closes on the target's value for the first rejected slot: the
    // emitted stream is therefore a subsequence of the target's own greedy stream.
    const uint32_t n = std::min(accepted, k);
    for (uint32_t j = 0; j < n; ++j) {
        const int32_t tok = p.tokens[j];
        out->push_back(tok);
        if (cfg_.eos >= 0 && tok == cfg_.eos) {
            *hit_eos = true;
            return j + 1;
        }
    }
    if (row.greedy >= 0) {
        out->push_back(row.greedy);
        if (cfg_.eos >= 0 && row.greedy == cfg_.eos) {
            *hit_eos = true;
            return n + 1;
        }
        return n + 1;
    }
    return n;
}

bool SpeculativeController::step(std::vector<int32_t>* out, StepResult* result, std::string* err) {
    StepResult local;
    StepResult& r = result != nullptr ? *result : local;
    r = StepResult{};
    if (out == nullptr) {
        if (err) *err = "spec: null output";
        return false;
    }
    if (done_) {
        r.ok = true;
        return true;
    }
    uint32_t remaining = std::numeric_limits<uint32_t>::max();
    if (cfg_.max_new_tokens > 0) {
        remaining = cfg_.max_new_tokens > generated_ ? cfg_.max_new_tokens - generated_ : 0;
        if (remaining == 0) {
            done_ = true;
            r.ok = true;
            return true;
        }
    }

    const DrafterTraits traits = drafter_->traits();
    const uint32_t cap = std::min({kMaxDraft, traits.max_draft, cfg_.policy.block});
    const uint32_t planned = planner_.pick_k(cap, remaining);
    r.planned = planned;

    DraftRequest req;
    req.max_draft = planned;
    DraftProposal proposal;
    const bool had_pending = pending_valid_;
    const double t0 = now_ms();
    if (planned > 0) {
        if (!propose_for(&req, &proposal, &r, err)) {
            if (err != nullptr) r.error = *err;
            return false; // a drafter error is a real failure; "no proposal" is not
        }
    }
    const double t1 = now_ms();
    proposal.n = std::min(proposal.n, kMaxDraft);
    r.proposed = proposal.n;
    if (!r.prefetch_hit && had_pending) ++counters_.prefetch_misses;

    // Confidence cut: verify a smaller M instead of paying for the whole block when it is already lost.
    bool cut = false;
    uint32_t k = planned > 0 ? truncate_by_confidence(proposal, cfg_.policy, &cut) : 0;
    k = std::min(k, proposal.n);
    // A reused prefetch chain may be longer than this step's budget allows (it was issued against a
    // different frontier), so the budget caps the block, not the proposal.
    if (cfg_.max_new_tokens > 0 && k > remaining - 1) k = remaining - 1;
    r.verified = k;
    r.cut = cut;
    if (cut) ++counters_.early_exits;

    // Zero-bubble: issue the next chain against the frontier this pass assumes accepted, before verify
    // blocks. A stale chain costs one synchronous draft on the next step; it can never change the output,
    // because emission reads target rows only.
    const bool may_prefetch = cfg_.overlap_draft_verify && drafter_->supports_async() && k > 0 &&
                              (cfg_.max_new_tokens == 0 || generated_ + k + 2 <= cfg_.max_new_tokens);
    if (may_prefetch) {
        std::vector<int32_t> frontier = ctx_;
        for (uint32_t j = 0; j < k; ++j) frontier.push_back(proposal.tokens[j]);
        DraftRequest nreq;
        nreq.ctx = frontier.data();
        nreq.ctx_len = frontier.size();
        nreq.anchor_pos = static_cast<uint32_t>(frontier.size() - 1);
        nreq.max_draft = cap;
        nreq.conf_floor = cfg_.policy.exit_below;
        std::string perr;
        pending_valid_ = drafter_->issue(nreq, &perr);
        pending_ctx_len_ = static_cast<uint32_t>(frontier.size());
    }

    // One verification pass over the anchor plus the k drafts: tokens[0] is the anchor (the last
    // committed token, at pass_pos), tokens[j] the j-th draft. The pass writes the rows for all of them,
    // so rows[0] is the anchor's own distribution -- the one that decides the first draft.
    std::array<int32_t, kMaxVerify> vtoks{};
    vtoks[0] = ctx_.back();
    for (uint32_t j = 0; j < k; ++j) vtoks[1 + j] = proposal.tokens[j];
    const uint32_t m = k + 1;
    const uint32_t pass_pos = static_cast<uint32_t>(ctx_.size() - 1);
    for (auto& row : rows_) row = TargetRow{};
    const double t2 = now_ms();
    if (!verifier_->verify(vtoks.data(), m, pass_pos, rows_.data(), err)) {
        if (err != nullptr) r.error = *err;
        return false;
    }
    const double t3 = now_ms();

    // Outcome: greedy prefix match, or lossless rejection sampling.
    uint32_t accepted = 0;
    int32_t tail_token = -1;
    if (cfg_.sampling) {
        // The drafter's per-slot distribution is what makes rejection sampling testable. A slot without
        // one is rejected, which keeps the step exactly at the target distribution instead of accepting a
        // token the target never endorsed.
        const float* q[kMaxVerify] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
        for (uint32_t j = 0; j < k; ++j) q[j] = proposal.probs[j];
        SampleOutcome so = sample_verify(proposal, k, rows_.data(), q, cfg_.trunc, [this]() { return next_uniform(); });
        accepted = std::min(so.accepted, k);
        tail_token = so.token;
    } else {
        accepted = greedy_accepted(proposal, k, rows_.data());
        tail_token = rows_[accepted].greedy;
    }

    std::vector<int32_t> emitted;
    bool hit_eos = false;
    uint32_t committed = 0;
    if (cfg_.sampling) {
        for (uint32_t j = 0; j < accepted; ++j) {
            const int32_t tok = proposal.tokens[j];
            emitted.push_back(tok);
            ++committed;
            if (cfg_.eos >= 0 && tok == cfg_.eos) { hit_eos = true; break; }
        }
        if (!hit_eos && tail_token >= 0) {
            emitted.push_back(tail_token);
            ++committed;
            if (cfg_.eos >= 0 && tail_token == cfg_.eos) hit_eos = true;
        }
    } else {
        TargetRow row;
        row.greedy = tail_token;
        committed = emit_row_tokens(row, accepted, proposal, k, &emitted, &hit_eos);
    }
    if (emitted.empty()) {
        if (err) *err = "spec: verification produced no token";
        r.error = "spec: verification produced no token";
        return false;
    }
    if (committed > emitted.size()) committed = static_cast<uint32_t>(emitted.size());
    const uint32_t accepted_committed = std::min(accepted, committed > 0 ? committed - 1 : 0u);

    // Exact rollback: keep the anchor row plus the accepted drafts, drop the rest. One position move,
    // no copy: the rejected rows stay in place and the next pass overwrites them.
    const uint32_t keep = accepted_committed + 1;
    verifier_->rollback(keep);
    if (m > keep) ++counters_.kv_rollbacks;
    if (traits.owns_kv || traits.family == DrafterFamily::kEmbeddedMtp || traits.family == DrafterFamily::kEagle3) {
        drafter_->on_rollback(accepted_committed);
    }
    for (int32_t tok : emitted) drafter_->on_commit(tok);

    // The verifier owns the row count; the book follows it and the invariant is checked, never assumed.
    pos_.sync_to(verifier_->kv_pos());
    pos_.committed = static_cast<uint32_t>(ctx_.size() + emitted.size());
    if (cfg_.strict_positions) {
        if (pos_.kv_pos + 1 != pos_.committed) {
            if (err) {
                *err = "spec: position desync (kv " + std::to_string(pos_.kv_pos) + ", committed " +
                       std::to_string(pos_.committed) + ", want committed == kv + 1)";
            }
            r.error = "spec: position desync";
            return false;
        }
        if (!pos_.in_sync()) {
            if (err) *err = "spec: position book left sync (kv/rope/engram diverge)";
            r.error = "spec: position book left sync";
            return false;
        }
    }

    ++counters_.steps;
    counters_.drafted += k;
    counters_.accepted += accepted_committed;
    if (committed > accepted_committed) ++counters_.bonus;
    counters_.emitted += emitted.size();
    if (k > accepted_committed) counters_.rejected += k - accepted_committed;
    if (k == 0) ++counters_.drafter_fallbacks; // ran as a plain M = 1 decode
    if (hit_eos) {
        ++counters_.eos_steps;
        done_ = true;
        r.eos = true;
    }
    if (r.prefetch_hit) ++counters_.prefetch_hits;

    if (cfg_.clock) {
        counters_.draft_ms += t1 - t0;
        counters_.verify_ms += t3 - t2;
    } else {
        // Modelled: a drafter that ran concurrently with verify is charged to verify, so the step costs
        // the longer phase instead of their sum -- that is the bubble the overlap removes.
        const double dms = cfg_.cost.draft_ms(proposal.n);
        const double vms = cfg_.cost.verify_ms(m);
        if (cfg_.overlap_draft_verify && r.prefetch_hit) counters_.verify_ms += std::max(dms, vms);
        else {
            counters_.draft_ms += dms;
            counters_.verify_ms += vms;
        }
    }
    counters_.raw_m1_ms += static_cast<double>(emitted.size()) * cfg_.cost.decode_ms;

    ctx_.insert(ctx_.end(), emitted.begin(), emitted.end());
    generated_ += static_cast<uint32_t>(emitted.size());
    planner_.observe(k, accepted_committed);
    out->insert(out->end(), emitted.begin(), emitted.end());

    r.accepted = accepted_committed;
    r.emitted = static_cast<uint32_t>(emitted.size());
    r.ok = true;
    if (cfg_.max_new_tokens > 0 && generated_ >= cfg_.max_new_tokens) done_ = true;
    return true;
}

bool SpeculativeController::run(std::vector<int32_t>* out, std::string* err) {
    if (drafter_ == nullptr || verifier_ == nullptr) {
        if (err) *err = "spec: null drafter or verifier";
        return false;
    }
    if (cfg_.max_new_tokens == 0 && cfg_.eos < 0) {
        if (err) *err = "spec: run() needs max_new_tokens or an eos id to terminate";
        return false;
    }
    while (!done_) {
        StepResult r;
        const size_t before = out != nullptr ? out->size() : 0;
        if (!step(out, &r, err)) return false;
        const size_t after = out != nullptr ? out->size() : 0;
        if (after == before && done_) break;
    }
    return true;
}

} // namespace vegajet::spec_decode
