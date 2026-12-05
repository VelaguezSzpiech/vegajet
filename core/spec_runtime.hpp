// SPDX-License-Identifier: AGPL-3.0-only
// Runtime speculative cascade: the decode loop that drafts, verifies, commits and rolls back.
//
// Composes the existing pieces instead of re-implementing them:
//   core/spec_cascade  ZeroTaxCascade: CPU suffix trie with per-token confidence; >= min_confident tokens -> the
//                      draft is verified directly and the neural drafter is skipped (SUFFIX_ONLY);
//                      expert_union_truncate: EVICT hard budget on the verify batch's unique (layer, expert) pairs;
//   core/fr_spec       the neural drafter proposes from an FR-Spec shortlist head; IdMap maps its rows to full ids;
//   core/server.hpp    speculation_allowed(): B >= 3 never drafts.
// What it adds:
//   * the verify / accept / commit step with exact greedy semantics (output is identical to plain greedy decode);
//   * rollback of a partial accept: attention KV and the indexer pool truncate, recurrent (GDN) state restores from a
//     16-slot FP32 ring (StateRing); max_draft is clamped to kMaxVerify - 1 = 12;
//   * automatic disable when speculation is measured slower than raw decode (EWMA of tokens per second for both
//     modes on the injected clock), with a periodic re-probe.
#pragma once

#include "core/fr_spec.hpp"
#include "core/spec_cascade.hpp"
#include "core/verify_cache_policy.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vegajet::spec {

constexpr uint32_t kStateRingSlots = 16;  // slot s = recurrent state s tokens before the end of the last forward
constexpr uint32_t kMaxVerify = 13;       // pending token + up to 12 drafts per verify (M = 5..12)
static_assert(kMaxVerify <= kStateRingSlots - 1, "every verified token must be undoable");

// FP32 snapshot ring for recurrent state (GDN / SSM). push() after each token of a forward; slot(s) is the state
// s tokens back (slot 0 = current).
class StateRing {
public:
    explicit StateRing(size_t state_floats = 0) : slots_(kStateRingSlots, std::vector<float>(state_floats)) {}
    void push(const std::vector<float>& state);
    const std::vector<float>& slot(uint32_t s) const;
    uint32_t depth() const { return depth_; }  // valid slots since the last reset
    void reset() { depth_ = 0; }
private:
    std::vector<std::vector<float>> slots_;
    uint32_t head_ = 0, depth_ = 0;
};

// The target model as the runtime sees it.
class Target {
public:
    virtual ~Target() = default;
    // Appends tok[0..n) to the context and writes the greedy next token after each into argmax[0..n).
    virtual void forward(const int32_t* tok, uint32_t n, int32_t* argmax) = 0;
    // Undoes the last `drop` tokens (drop <= kMaxVerify - 1): KV + indexer pool truncate, state ring restore.
    virtual bool rollback(uint32_t drop) = 0;
    // Optional: predicted routing of each verify token (EVICT). false = not available.
    virtual bool predicted_routing(const int32_t*, uint32_t, std::vector<spec_cascade::Routing>*) { return false; }
    // Per-expert cache flags for the coming verify forward (keep = 0 for >= 2-hit / shared experts, stream = 3 for
    // 1-hit experts, 0xFF unused). Called right before forward() whenever routing is predicted.
    virtual void set_cache_policy(const VerifyCachePolicy&) {}
    virtual std::vector<std::vector<uint16_t>> shared_experts() const { return {}; }
    virtual uint32_t n_layers() const { return 0; }
    virtual uint32_t n_experts() const { return 0; }
};

// A neural drafter (embedded MTP or companion block drafter) proposing from a shortlist head.
class Drafter {
public:
    virtual ~Drafter() = default;
    // Up to k proposals as shortlist rows; the runtime maps them through ids().
    virtual std::vector<int32_t> draft(int32_t last, uint32_t k) = 0;
    virtual const fr_spec::IdMap* ids() const { return nullptr; }  // nullptr = rows are full ids
};

struct RuntimeConfig {
    uint32_t max_draft = 5;               // clamped to kMaxVerify - 1 = 12
    uint32_t batch_width = 1;             // B >= 3 never drafts
    spec_cascade::CascadeConfig cascade;  // enabled defaults on here (the runtime owns the decision)
    spec_cascade::UnionBudget evict;      // EVICT budget (0 = unlimited)
    uint32_t min_samples = 8;             // cycles of each mode before the speed comparison may disable drafting
    double margin = 0.98;                 // disable when spec rate < margin * raw rate
    uint32_t reprobe_every = 256;         // tokens of raw decode before drafting is tried again
};

struct RuntimeStats {
    uint64_t tokens = 0, cycles = 0, raw_steps = 0, drafted = 0, accepted = 0, suffix_cycles = 0, neural_cycles = 0;
    uint64_t rollbacks = 0, evict_truncations = 0, cache_policies = 0, width_blocked = 0, speed_disables = 0, reprobes = 0;
    double spec_rate = 0.0, raw_rate = 0.0;  // EWMA tokens per clock unit
    bool speed_disabled = false;
};

class Runtime {
public:
    Runtime(Target& t, RuntimeConfig cfg, Drafter* drafter = nullptr, std::function<double()> clock = {});
    // Runs the prompt; the next token becomes pending. Returns false on an empty prompt.
    bool prefill(const std::vector<int32_t>& prompt);
    // Decodes until `n` more tokens are committed (the last cycle may overshoot by its accepted drafts; the extra
    // tokens are returned too, they are valid greedy output).
    std::vector<int32_t> generate(uint32_t n);
    const RuntimeStats& stats() const { return st_; }
    std::string last_error() const { return err_; }
private:
    bool step(std::vector<int32_t>& out);
    bool drafting_allowed();
    void record(bool spec, double tokens, double elapsed);
    Target& t_;
    RuntimeConfig cfg_;
    Drafter* drafter_;
    std::function<double()> clock_;
    spec_cascade::ZeroTaxCascade cascade_;
    RuntimeStats st_;
    int32_t pending_ = -1;
    uint64_t spec_n_ = 0, raw_n_ = 0, raw_since_disable_ = 0;
    std::string err_;
};

}  // namespace vegajet::spec
