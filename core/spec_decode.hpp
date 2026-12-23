// SPDX-License-Identifier: AGPL-3.0-only
// Model-universal speculative-decoding orchestrator: adaptive block planning, confidence early exit,
// lossless verification (greedy and rejection sampling), zero-copy KV rollback and step telemetry.
//
// The stage owns no model code. A drafter enters through IDrafter (an external DFly2 / Eagle-3 / Medusa
// head, an embedded GGUF nextn MTP head, or a model-free suffix trie); the target enters through
// IVerifier (one M = k + 1 verification pass over the target's own graph). Everything between them --
// how many tokens to propose, where to stop, what survives of the pass, and where every position counter
// ends up -- is decided here, from the drafter's confidence and from measured cost, never from a model
// name.
//
// Two invariants hold for every path in this file, and the unit test proves them against a scripted
// target model:
//
//   * LOSSLESS. The emitted stream is token-identical to a raw M = 1 greedy decode of the same target,
//     whatever the drafter proposes. Row j of a verification pass is the target's own distribution
//     after the accepted prefix, so the token that ends a rejected (or fully accepted) pass is exactly
//     the token plain decoding would have chosen. Nothing here may invent a token: the only source of
//     emitted ids is TargetRow::greedy (greedy mode) or a sample from TargetRow::probs (sampling mode).
//
//   * EXACT ROLLBACK. A pass appends M rows and keeps accepted + 1 of them; the drafter's rejected tail
//     never reaches live state. The rollback is a position move (kv_pos = accepted_pos + 1) plus the
//     drafter's own state restore, which is why the position book below is the single authority for
//     every counter a step touches (KV rows, RoPE, Engram, committed count).
//
// Pure host code: standard library only, no GPU, no file I/O, no environment reads (policy_from_env() is the
// one opt-in exception, and it changes nothing until VJ_SPEC_EXIT_BELOW is set).
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vegajet::spec_decode {

// ---------------------------------------------------------------------------------------------------
// Bounds. M = k + 1 verification rows land in the target's recurrent state ring; the ring is the hard
// limit on the block, not a policy preference. kRingSlots mirrors vegajet::spec::kVerifyStateSlots.
// ---------------------------------------------------------------------------------------------------
constexpr uint32_t kRingSlots = 6;
constexpr uint32_t kMaxVerify = kRingSlots;          // M
constexpr uint32_t kMaxDraft = kMaxVerify - 1;       // k

// ---------------------------------------------------------------------------------------------------
// Drafter capability record. A new drafter kind is a new traits value plus an IDrafter, not a branch in
// the stage: the stage only reads behaviour (does one pass emit all slots? is per-slot confidence
// available? does the drafter keep its own KV?) to decide what it may skip.
// ---------------------------------------------------------------------------------------------------
enum class DrafterFamily : uint8_t {
    kEmbeddedMtp = 0,     // GGUF nextn / MTP head (DeepSeek-V3/R1, Qwen3-Next, GLM-4.5): sequential slots
    kBlockDiffusion = 1,  // DFly2 / DFlash2 / HY4DFlyDraftModel: one pass fills every slot in parallel
    kEagle3 = 2,          // Eagle-3 autoregressive head (sequential, resumable)
    kMedusa = 3,          // Medusa heads (parallel per head, independent candidates)
    kSuffixTrie = 4,      // model-free suffix match, no confidence
    kCustom = 255,
};
const char* family_name(DrafterFamily family);

struct DrafterTraits {
    DrafterFamily family = DrafterFamily::kEmbeddedMtp;
    uint32_t max_draft = kMaxDraft;   // clamped to kMaxDraft by the controller
    bool parallel_block = false;      // one pass fills all slots: truncating a draft saves no draft time
    bool per_slot_confidence = false; // conf[j] carries the slot's p_max
    bool full_probs = false;          // per-slot distribution available (rejection sampling only)
    bool owns_kv = false;             // drafter keeps its own KV pages / recurrent slots
    bool resumable = false;           // a stopped draft can be extended later without re-running slot 0
};

// ---------------------------------------------------------------------------------------------------
// One proposal. slots are a linear chain: tokens[j] continues tokens[j - 1].
// ---------------------------------------------------------------------------------------------------
struct DraftProposal {
    uint32_t n = 0;
    std::array<int32_t, kMaxDraft> tokens{};
    std::array<float, kMaxDraft> conf{};         // p_max of tokens[j]; <= 0 or non-finite = unknown
    std::array<const float*, kMaxDraft> probs{}; // optional [vocab] per-slot distribution (sampling)

    bool confident(uint32_t j) const;
};

struct DraftRequest {
    const int32_t* ctx = nullptr; // committed tokens, oldest first, ending at the anchor
    size_t ctx_len = 0;
    uint32_t anchor_pos = 0;      // absolute position of the token the draft continues
    uint32_t max_draft = 0;       // upper bound for this request
    float conf_floor = 0.0f;      // stop proposing once p_max falls below this (0 = no floor)
};

// ---------------------------------------------------------------------------------------------------
// Target-side view of one verification row: the distribution the target produced after consuming the
// tokens before it. greedy is the lossless source of every emitted token in greedy mode.
// ---------------------------------------------------------------------------------------------------
struct TargetRow {
    int32_t greedy = -1;
    const float* probs = nullptr; // [vocab], null when sampling is off
    uint32_t vocab = 0;
};

struct Truncation {
    uint32_t top_k = 0;      // 0 = off
    float top_p = 1.0f;      // 1 = off
    bool active() const { return top_k > 0 || top_p < 1.0f; }
};

// ---------------------------------------------------------------------------------------------------
// The two external surfaces.
// ---------------------------------------------------------------------------------------------------
class IDrafter {
public:
    virtual ~IDrafter() = default;
    virtual DrafterTraits traits() const = 0;
    // Fills out->n slots (<= request.max_draft). True with out->n == 0 means "no proposal", which the
    // controller treats exactly like a disabled drafter: the step becomes a plain M = 1 decode.
    virtual bool propose(const DraftRequest& request, DraftProposal* out, std::string* err) = 0;
    // Optional: the target committed a token (drafter KV / recurrent state catch-up).
    virtual void on_commit(int32_t /*token*/) {}
    // Optional: keep the first `keep` proposed slots, drop the rest (drafter-owned state only).
    virtual void on_rollback(uint32_t /*keep*/) {}

    // Zero-bubble hooks. A drafter that can run a proposal without blocking may implement these; the
    // controller issues the next block before the verify returns and collects it afterwards.
    virtual bool supports_async() const { return false; }
    virtual bool issue(const DraftRequest& /*request*/, std::string* /*err*/) { return false; }
    virtual bool ready() const { return false; }
    virtual bool collect(DraftProposal* /*out*/, std::string* /*err*/) { return false; }
};

class IVerifier {
public:
    virtual ~IVerifier() = default;
    // One pass over m = k + 1 tokens: tokens[0] is the anchor (the last committed token, at position
    // `pos`), tokens[j] is the j-th draft at pos + j. rows[j] is the target distribution after feeding
    // tokens[0..j], i.e. the distribution for position pos + j + 1, and must not depend on tokens[j+1..]
    // (causality). rows[0] is the anchor's own row, so it decides draft 0; m == 1 is the plain decode case
    // (no drafts, rows[0] only), which is also how the last token of a request is produced.
    virtual bool verify(const int32_t* tokens, uint32_t m, uint32_t pos, TargetRow* rows, std::string* err) = 0;
    // Zero-copy rollback: keep the first `keep` rows of the pass (the anchor plus the accepted drafts)
    // and drop the rest. After the call kv_pos() == pos + keep. No data moves: the tail rows stay in place
    // and are simply overwritten by the next pass, which is why a rejection costs no copy.
    virtual void rollback(uint32_t keep) = 0;
    // Cached rows. Invariant after a step: kv_pos() + 1 == tokens committed so far (the closing token of
    // a pass is emitted but not fed; it is the anchor of the next pass, and its row is written by the next
    // pass as the row of position kv_pos() - 1 ... i.e. it is fed as the first draft-adjacent token).
    virtual uint32_t kv_pos() const = 0;
};

// ---------------------------------------------------------------------------------------------------
// Position book. Engram hashing, RoPE (including M-RoPE sections) and the KV cache read the same three
// counters, so a rejected tail cannot leave one of them ahead of the others. in_sync() is the invariant
// a step checks before it returns; a debug build treats a violation as a step failure.
// ---------------------------------------------------------------------------------------------------
struct PositionBook {
    uint32_t kv_pos = 0;      // cached rows == index of the next token to feed
    uint32_t rope_pos = 0;    // RoPE position of the next token to feed (M-RoPE sections included)
    uint32_t engram_pos = 0;  // Engram hash cursor, kept equal to the RoPE position
    uint32_t committed = 0;   // prompt + emitted tokens

    bool in_sync() const { return kv_pos == rope_pos && rope_pos == engram_pos; }
    // One authority: the verifier's row count drives all three counters, so a rejected tail cannot leave
    // Engram or RoPE ahead of the cache.
    void sync_to(uint32_t rows) {
        kv_pos = rope_pos = engram_pos = rows;
    }
    void advance(uint32_t n) {
        kv_pos += n;
        rope_pos += n;
        engram_pos += n;
        committed += n;
    }
    // Moves the cache counters to `target` (never backwards past committed). Returns false when the
    // target is below the committed count, which would mean emitting a token out of the cache.
    bool rewind_to(uint32_t target);
};

// ---------------------------------------------------------------------------------------------------
// Cost model. Two anchors define the verify curve exactly: a raw M = 1 decode step and one M = 6
// verify. Everything between is linear in the number of verified rows, which is what the measurement in
// the summary shows on 3x MI50. Draft cost is per drafter shape: a parallel block pass pays for the
// slots it emits in one go, a sequential head pays per slot.
// ---------------------------------------------------------------------------------------------------
struct CostModel {
    double decode_ms = 12.61;       // raw M = 1 target step (measured)
    double verify_ms_at_max = 18.0; // T_verify(6) (measured, or the modelled scenario)
    double draft_ms_fixed = 0.20;   // per draft pass (launch + dense core)
    double draft_ms_per_slot = 0.25;
    bool parallel_block = false;

    double verify_ms(uint32_t m) const;
    double draft_ms(uint32_t slots) const;
    double step_ms(uint32_t slots) const; // draft + verify, no overlap
};

// ---------------------------------------------------------------------------------------------------
// Policy: how big a block to ask for, and where to cut it by confidence.
// ---------------------------------------------------------------------------------------------------
struct AdaptivePolicy {
    uint32_t block = kMaxDraft;   // requested drafts (B - 1); clamped to the ring and to the drafter
    bool early_exit = true;       // cut the block where confidence collapses
    float exit_below = 0.0f;      // cut before slot j when conf[j - 1] < exit_below (0 = off)
    // Per-slot override of exit_below; 0 means "use exit_below". Later slots are worth less (their
    // acceptance is conditioned on the whole prefix) while each one still costs a verify row, so the
    // measured optimum is usually asymmetric: a low floor early, a higher one late.
    std::array<float, kMaxDraft> exit_below_slot{};
    bool exit_needs_confidence = true; // no confidence -> never early-exit on it
    bool adaptive_block = true;   // let BlockPlanner size the block from measured acceptance
    uint32_t min_steps = 4;       // steps before the planner overrides `block`
    double ema = 0.25;            // acceptance survival EMA weight

    float floor_for(uint32_t slot) const {
        const float f = slot < kMaxDraft ? exit_below_slot[slot] : 0.0f;
        return f > 0.0f ? f : exit_below;
    }
};

// Per-slot survival EMA: s[j] estimates P(draft slot j accepted | slots 0..j-1 accepted). It is what
// both the block planner and the expected-token model need, and it is the only state the stage learns.
class BlockPlanner {
public:
    BlockPlanner() = default;
    explicit BlockPlanner(CostModel cost, AdaptivePolicy policy = {});
    void configure(CostModel cost, AdaptivePolicy policy);

    // One verification outcome: `proposed` drafts, `accepted` of them kept.
    void observe(uint32_t proposed, uint32_t accepted);
    void reset();

    double survival(uint32_t slot) const;         // P(accept slot | prefix accepted)
    double expected_tokens(uint32_t k) const;     // 1 + sum_{j<=k} prod_{i<=j} s[i]
    double rate(uint32_t k) const;                // expected_tokens / step_ms

    // k in [0, cap] maximising expected tokens per millisecond. Falls back to `cap` before min_steps.
    uint32_t pick_k(uint32_t cap, uint32_t remaining) const;
    uint32_t steps() const { return steps_; }

private:
    CostModel cost_{};
    AdaptivePolicy pol_{};
    std::array<double, kMaxDraft> surv_{};
    std::array<bool, kMaxDraft> seen_{};
    uint32_t steps_ = 0;
};

// A confidence cut applied to one proposal. Returns the number of leading slots to verify (0 allowed:
// verifying M = 1 is a plain decode and is the right answer when slot 0 is already uncertain).
uint32_t truncate_by_confidence(const DraftProposal& p, const AdaptivePolicy& pol, bool* cut);

// The only environment read in this stage, kept out of every algorithm above: VJ_SPEC_EXIT_BELOW=<float> sets
// AdaptivePolicy::exit_below (a probability in [0, 1]) so the confidence cut can be switched on from the
// engine without a rebuild. Unset, empty, unparsable, zero or negative leaves `base` exactly as passed in --
// exit_below stays 0.0f, truncate_by_confidence() returns the whole block, and the step is byte-identical to
// the pipeline-less path. Deploy at the floor (0.0) first, then raise it to a re-swept value.
AdaptivePolicy policy_from_env(AdaptivePolicy base = {});

// ---------------------------------------------------------------------------------------------------
// Verification kernels. Both return the accepted prefix length; the token that ends the pass is the
// target's own row[accepted], which is what makes them lossless.
// ---------------------------------------------------------------------------------------------------
uint32_t greedy_accepted(const DraftProposal& p, uint32_t k, const TargetRow* rows);
// Lossless rejection sampling: accept slot j with probability min(1, p_j(x_j) / q_j(x_j)); on the first
// rejection draw from normalise(max(0, p - q)) at that row, which is exactly what keeps the emitted
// stream distributed as the target.
//
// draft_probs[j] is the drafter's distribution for slot j in the same (truncated) space as the row.
// A null entry means the drafter cannot supply it: the slot is then rejected unconditionally and the
// token comes from the target row, so the step degrades to plain M = 1 sampling instead of accepting a
// token the target never endorsed.
struct SampleOutcome {
    uint32_t accepted = 0;
    int32_t token = -1;
};
// rows must hold m = k + 1 entries: rows[k] supplies the closing token when every draft is accepted.
SampleOutcome sample_verify(const DraftProposal& p, uint32_t k, const TargetRow* rows,
                            const float* const* draft_probs, const Truncation& trunc,
                            std::function<double()> uniform);

// Truncation applied to a distribution in place (renormalised). Both the target and the draft
// distribution are truncated identically, so the sampling contract stays lossless with respect to the
// truncated target distribution.
void truncate_dist(float* probs, uint32_t vocab, const Truncation& trunc);

// ---------------------------------------------------------------------------------------------------
// Telemetry. Counters are cumulative over a request; the derived fields are the ones the bench prints.
// ---------------------------------------------------------------------------------------------------
struct SpecCounters {
    uint64_t steps = 0;
    uint64_t drafted = 0;
    uint64_t accepted = 0;
    uint64_t bonus = 0;            // target tokens emitted past the accepted prefix (1 per step)
    uint64_t emitted = 0;
    uint64_t rejected = 0;         // drafted - accepted
    uint64_t early_exits = 0;      // steps whose block was cut by confidence
    uint64_t ring_clamps = 0;      // requested k reduced to kMaxDraft
    uint64_t prefetch_hits = 0;    // zero-bubble: prefetched block was usable
    uint64_t prefetch_misses = 0;
    uint64_t kv_rollbacks = 0;     // steps that dropped at least one accepted-capable row
    uint64_t drafter_fallbacks = 0;// steps that ran as a plain M = 1 decode
    uint64_t eos_steps = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double raw_m1_ms = 0.0;        // what the emitted tokens would have cost at M = 1

    double mean_accept() const;      // tau = (accepted + bonus) / steps: tokens per step
    double acceptance_rate() const;  // accepted / drafted
    double total_ms() const { return draft_ms + verify_ms; }
    double spec_tok_s() const;
    double raw_tok_s() const;
    double speedup() const;
    std::string json() const;        // flat object for bench_json
};

struct SpecConfig {
    AdaptivePolicy policy{};
    CostModel cost{};
    Truncation trunc{};
    bool sampling = false;             // false: greedy (default, lossless vs raw greedy decode)
    bool overlap_draft_verify = false; // zero-bubble: issue the next block before verify returns
    bool strict_positions = true;      // fail a step whose position book left sync
    uint32_t max_new_tokens = 0;       // 0 = unbounded
    int32_t eos = -1;
    // Optional wall clock in milliseconds (integration supplies a real one). Null -> the cost model is
    // used for telemetry, which is what a planning call or a unit test wants.
    std::function<double()> clock;
};

struct StepResult {
    uint32_t planned = 0;       // k the planner asked for
    uint32_t proposed = 0;      // slots the drafter returned
    uint32_t verified = 0;      // k actually verified after the confidence cut (M = verified + 1)
    uint32_t accepted = 0;
    uint32_t emitted = 0;
    bool cut = false;           // confidence early exit applied
    bool eos = false;
    bool prefetch_hit = false;
    bool ok = false;
    std::string error;
};

// ---------------------------------------------------------------------------------------------------
// The orchestrator.
// ---------------------------------------------------------------------------------------------------
class SpeculativeController {
public:
    SpeculativeController(SpecConfig cfg, IDrafter* drafter, IVerifier* verifier);

    // Starts a request: copies the prompt, resets telemetry and the planner, syncs the position book to
    // the verifier's kv_pos(). Refuses a null drafter/verifier or a prompt longer than the position
    // budget.
    bool begin(const std::vector<int32_t>& prompt, std::string* err);
    // Runs one step and appends emitted tokens to out. Returns false only on a real failure (drafter or
    // verifier error, position desync in strict mode); a drafter with no proposal is not a failure. If the
    // verifier fails mid-pass the controller does not roll back -- the pass state belongs to the caller
    // then (VerifyTransaction::abort), because only the engine knows what the device did.
    bool step(std::vector<int32_t>* out, StepResult* result, std::string* err);
    // Convenience: steps until done(). Requires a stop condition (max_new_tokens or an eos id), so an
    // unbounded call is refused instead of looping forever.
    bool run(std::vector<int32_t>* out, std::string* err);

    bool done() const { return done_; }
    const SpecCounters& counters() const { return counters_; }
    const PositionBook& positions() const { return pos_; }
    const std::vector<int32_t>& context() const { return ctx_; }
    const BlockPlanner& planner() const { return planner_; }

private:
    bool propose_for(DraftRequest* request, DraftProposal* out, StepResult* r, std::string* err);
    uint32_t emit_row_tokens(const TargetRow& row, uint32_t accepted, const DraftProposal& p, uint32_t k,
                             std::vector<int32_t>* out, bool* hit_eos);
    double now_ms() const;
    double next_uniform(); // xorshift64* stream; integration supplies its own by seeding rng state

    SpecConfig cfg_{};
    IDrafter* drafter_ = nullptr;
    IVerifier* verifier_ = nullptr;
    BlockPlanner planner_{};
    SpecCounters counters_{};
    PositionBook pos_{};
    std::vector<int32_t> ctx_;
    std::array<TargetRow, kMaxVerify> rows_{};
    DraftProposal pending_{};
    uint32_t pending_ctx_len_ = 0;
    bool pending_valid_ = false;
    bool done_ = false;
    uint32_t generated_ = 0;
    uint32_t ring_clamps_init_ = 0; // clamps applied at construction, restored by begin()
    uint64_t rng_ = 0x9E3779B97F4A7C15ULL;
};

} // namespace vegajet::spec_decode
