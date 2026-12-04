// SPDX-License-Identifier: AGPL-3.0-only
// CPU speculative-decoding helpers:
//  * SuffixTree: model-free SuffixDecoding drafts. Every window of the token history (prompt + output) is
//    inserted into a depth-bounded suffix trie; the longest suffix of the live context that matches is
//    expanded best-first into a draft tree scored by empirical continuation frequency.
//  * MoeKGovernor: online draft-length controller for MoE targets. Verifying K drafts touches the union of
//    the experts routed by K+1 tokens, so verification cost grows almost linearly in K; the governor picks
//    K* = argmax E[accepted+1] / cost(K) from the observed acceptance rate and returns 0 when speculation
//    cannot pay off.
//  * DrafterDescriptor + DrafterRegistry: one versioned record per drafting strategy (embedded MTP/NextN,
//    DFlash2/DFly2 block diffusion, CPU suffix trie) binding target hash, tokenizer, tapped layers, state
//    ownership and max draft length; the registry is the dispatch table, so a new kind is a registration.
//  * VerifyTransaction: the M = K + 1 verification contract over the 6-slot GDN/SSM FP32 ring, with exact
//    byte-identical rollback of a rejected batch and the KV page trim.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace vegajet::spec {

struct DraftNode {
    int32_t token = -1;
    int32_t parent = -1;   // index into the draft vector, -1 = root (continues the live context)
    double score = 0.0;    // product of empirical continuation probabilities along the path
};

class SuffixTree {
public:
    explicit SuffixTree(uint32_t max_depth = 24) : max_depth_(max_depth) { nodes_.emplace_back(); }
    // Appends tokens to the history and inserts all new windows.
    void extend(const std::vector<int32_t>& tokens);
    void push(int32_t token);
    // Longest context suffix found in the trie (0 if none).
    uint32_t match_length(const std::vector<int32_t>& context) const;
    // Draft tree with at most max_nodes nodes and branching <= max_branch; nodes are in BFS-compatible
    // order (parents before children). Empty if no suffix of the context occurs earlier with a continuation.
    std::vector<DraftNode> draft(const std::vector<int32_t>& context, uint32_t max_nodes, uint32_t max_branch = 2,
                                 double min_score = 0.05) const;
    size_t node_count() const { return nodes_.size(); }
    const std::vector<int32_t>& history() const { return history_; }

private:
    struct Node { std::unordered_map<int32_t, uint32_t> next; uint32_t count = 0; };
    int64_t walk(const int32_t* toks, size_t n) const;  // node id or -1
    uint32_t max_depth_;
    std::vector<Node> nodes_;
    std::vector<int32_t> history_;
};

struct MoeCostModel {
    uint32_t n_experts = 256;
    uint32_t experts_per_token = 8;
    double moe_byte_fraction = 0.7;   // share of per-token decode bytes that are routed-expert weights
    double draft_cost_per_token = 0.02;  // draft cost relative to one target decode step
    // Expected distinct experts touched by n tokens (uniform routing approximation).
    double unique_experts(uint32_t n_tokens) const;
    // Cost of verifying k drafts (k+1 tokens) relative to a single-token decode, plus drafting.
    double step_cost(uint32_t k) const;
};


// M = K + 1 is bounded by the GDN/SSM FP32 state ring: 6 slots per layer set, so a cycle drafts at most 5
// tokens. The descriptor and the verification contract below both read this bound.
constexpr uint32_t kVerifyStateSlots = 6;                     // GDN/SSM FP32 ring slots per layer set
constexpr uint32_t kMaxVerifyTokens = kVerifyStateSlots;       // M = K + 1
constexpr uint32_t kMaxDraftTokens = kVerifyStateSlots - 1;    // K

// ---------------------------------------------------------------------------------------------------------
// Versioned drafter descriptor.
//
// Every drafting strategy is described by the same record: which target it belongs to (model hash,
// tokenizer id, tapped layers), who owns the state a draft writes (KV pages, recurrent state), which kind
// it is and how many drafts it may propose. The verifier, the suffix short-circuit and the acceptance
// governor read only this record. A new drafter kind is a new DrafterKindSpec added to the registry at
// startup: no dispatch code changes, and a kind that reuses an existing route needs no engine work at all.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kDrafterAbiVersion = 1;

enum class DrafterKind : uint8_t {
    kNone = 0,            // drafting disabled
    kMtpEmbedded = 1,     // NextN / embedded MTP head (blk.48)
    kBlockDiffusion = 2,  // DFlash2 / DFly2 block-diffusion drafter
    kSuffixTrie = 3,      // CPU suffix trie / automaton, model-free
    kCustom = 255,        // reserved for out-of-tree kinds registered by name
};
const char* drafter_kind_name(DrafterKind kind);

// How a proposal reaches the caller: the host runs the chain (suffix trie), or the engine submits the
// device chain the kind spec plans (MTP / block diffusion). Dispatch is on the route, never on the kind,
// so registering another kind that reuses a route touches no other file.
enum class DraftRoute : uint8_t { kHostChain = 0, kDeviceChain = 1 };
const char* draft_route_name(DraftRoute route);

// Which runner owns the state a draft writes. Rejecting a draft must leave the target exact, so the
// verifier rolls back only the state the drafter's owner does not restore itself; a drafter that keeps
// its own KV pages or recurrent slots has to say so here or the target's state goes inconsistent.
struct StateOwnership {
    uint32_t owner_runner = 0;   // opaque runner ordinal (0 = the request's target runner)
    bool owns_kv = false;        // drafter keeps KV pages of its own (MTP head cache, block cache)
    bool owns_recurrent = false; // drafter keeps its own GDN/SSM state
};

// One proposal request: the committed context tail the drafter conditions on.
struct DraftRequest {
    const int32_t* context = nullptr;  // committed tokens, oldest first
    size_t context_len = 0;
    uint32_t max_draft = 0;            // upper bound, never above the descriptor's max_draft
};
struct DraftOutput {
    std::vector<int32_t> tokens;  // linear chain: tokens[j] continues tokens[j - 1]
    double score = 0.0;           // drafter's own confidence, 0 when it has no ordering
};
struct DrafterOps {
    // Fill out->tokens with at most request.max_draft tokens. False + *err on failure; no proposal is an
    // empty token list with true, which the caller treats exactly like a disabled drafter.
    bool (*propose)(void* self, const DraftRequest& request, DraftOutput* out, std::string* err) = nullptr;
    void (*commit)(void* self, int32_t token) = nullptr;  // a token was committed to the target
    void (*reset)(void* self) = nullptr;                  // new request
};

struct DrafterDescriptor {
    uint32_t abi_version = kDrafterAbiVersion;
    DrafterKind kind = DrafterKind::kNone;
    DraftRoute route = DraftRoute::kHostChain;
    std::string name;                  // registry name of the kind
    uint64_t target_model_hash = 0;    // target identity the drafter was built for
    std::string tokenizer_id;          // tokenizer the draft ids are expressed in
    uint64_t tokenizer_hash = 0;       // 0 = not supplied
    std::vector<uint32_t> tapped_layers;  // target layers the drafter conditions on (empty = none)
    StateOwnership state;
    uint32_t max_draft = kMaxDraftTokens;  // <= kMaxDraftTokens, the verify ring is the hard limit
    const DrafterOps* ops = nullptr;       // null only for a device chain the engine submits
    void* self = nullptr;                  // drafter instance handed to ops
};

// What the runner knows about its target when it builds a descriptor.
struct DrafterBinding {
    uint64_t target_model_hash = 0;
    std::string tokenizer_id;
    uint64_t tokenizer_hash = 0;
    std::vector<uint32_t> tapped_layers;
    StateOwnership state;
};

// One registered kind: the data the dispatch reads instead of a switch.
struct DrafterKindSpec {
    std::string name;               // unique
    DrafterKind kind = DrafterKind::kNone;
    DraftRoute route = DraftRoute::kHostChain;
    uint32_t max_draft = kMaxDraftTokens;
    const DrafterOps* ops = nullptr;
    const char* owner = "";         // module that registers it, for refusal messages
};

class DrafterRegistry {
public:
    // False + *err when the name is empty, already taken, the kind is kNone, or max_draft exceeds the
    // verify ring. Registration order is preserved and lookups are stable across later registrations.
    bool add(const DrafterKindSpec& spec, std::string* err);
    const DrafterKindSpec* find(DrafterKind kind) const;  // first registered entry of that kind
    const DrafterKindSpec* find(const std::string& name) const;
    std::vector<std::string> names() const;
    size_t size() const;

private:
    mutable std::mutex mu_;
    std::deque<DrafterKindSpec> specs_;
};
// Process-wide table. The runtime registers the kinds it links; tests register their own fixtures.
DrafterRegistry& drafter_registry();

// Binds a registered kind to one target. Refuses with a reason when the kind is not registered, the
// binding has no target hash or no tokenizer, max_draft is 0 or above the ring, or a host-chain kind has
// no propose() (it could never produce a draft). max_draft == 0 keeps the kind's own default.
// Two kinds share a DrafterKind (DFlash2 and DFly2 are both block diffusion), so the name overload is the
// exact selector; the kind overload takes the first entry registered for that kind.
bool bind_descriptor(DrafterKind kind, const DrafterBinding& binding, uint32_t max_draft, const DrafterOps* ops,
                     void* self, DrafterDescriptor* out, std::string* err);
bool bind_descriptor(const std::string& name, const DrafterBinding& binding, uint32_t max_draft, const DrafterOps* ops,
                     void* self, DrafterDescriptor* out, std::string* err);

// Refuses a draft that belongs to another target: ABI, model hash, tokenizer id/hash. Run before the first
// verification of a cycle so a mismatched drafter cannot poison the target's state.
bool descriptor_matches(const DrafterDescriptor& d, const DrafterBinding& binding, std::string* err);

class MoeKGovernor {
public:
    explicit MoeKGovernor(MoeCostModel m = {}, uint32_t k_max = 8, double ema = 0.1)
        : model_(m), k_max_(k_max), ema_(ema) {}
    // Expected tokens per step with k drafts at per-token acceptance alpha: (1 - a^(k+1)) / (1 - a).
    static double expected_tokens(double alpha, uint32_t k);
    // Best k in [0, k_max] for a given alpha; 0 when no k beats plain decoding.
    uint32_t best_k(double alpha) const;
    // Online update from one verification: `proposed` drafts, `accepted` of them taken.
    void observe(uint32_t proposed, uint32_t accepted);
    double alpha() const { return alpha_; }
    uint32_t k_star() const { return best_k(alpha_); }

private:
    MoeCostModel model_;
    uint32_t k_max_;
    double ema_;
    double alpha_ = 0.6;  // prior
};


// ---------------------------------------------------------------------------------------------------------
// Unified M = K + 1 verification contract.
//
// Every drafter hands the engine the same object: a linear draft of K tokens verified in one target pass
// that covers M = K + 1 tokens. A pass writes three kinds of state a rejection has to undo:
//
//   * recurrent state (GDN / SSM), FP32, written after EVERY verified token into a ring of
//     kVerifyStateSlots slots -- the 6-slot ring the GDN verify kernel fills. Slot j holds the state after
//     verify token j, so committing 'accepted' drafts only has to keep slot 'accepted': no replay, no
//     requantisation, and the rejected tail never reaches the live state;
//   * KV pages: the batch appends M rows; a rejection keeps kv_tokens_before + accepted + 1;
//   * the routed-expert union: EVICT dedup (spec_cascade::expert_union_dedup), recomputed from the
//     accepted prefix rather than rolled back.
//
// VerifyTransaction journals what a pass writes and restores it, so a rejected draft leaves the state
// byte-identical to the pre-draft state. restores() is the list the engine enqueues on the device; the ring
// slots hold scratch, so a device path that overwrites a slot next batch may skip that entry.
// ---------------------------------------------------------------------------------------------------------
struct SlotRestore {
    uint32_t slot = 0;
    size_t offset = 0;   // byte offset inside the slot
    size_t bytes = 0;
};

struct VerifyReport {
    uint32_t verify_tokens = 0;   // M = K + 1
    uint32_t accepted = 0;        // drafts the target accepted (0 .. M - 1)
    uint32_t keep_slot = 0;       // ring slot holding the live state (== accepted; unset if nothing survives)
    uint32_t restored_slots = 0;  // slots restored to their pre-image
    uint64_t restored_bytes = 0;
    uint32_t kv_tokens_before = 0, kv_tokens_after = 0;
    bool exact = false;           // every restored slot read back byte-identical to its pre-image
    std::string reason;           // empty on success, otherwise why the batch was refused
};

// What a rejection has to undo for this drafter. State the drafter owns is restored by its owner, so the
// target verifier only rolls back the rest: a drafter that owns its KV pages must not have the target's
// pages trimmed, and one that owns its recurrent slots must not have the target ring restored.
struct RollbackPlan {
    bool restore_recurrent = true;   // FP32 ring slots of the target
    bool restore_kv = true;          // target KV pages the batch appended
    uint32_t max_verify_tokens = kVerifyStateSlots;  // M = K + 1 bound of the target's ring
};
RollbackPlan rollback_plan(const DrafterDescriptor& d);

class VerifyTransaction {
public:
    // ring: n_slots * slot_bytes bytes, slot j at ring + j * slot_bytes (one GDN layer set per GPU).
    bool bind(void* ring, uint32_t n_slots, size_t slot_bytes, std::string* err);
    // Starts a verification pass over m = K + 1 tokens; refuses m == 0 or m > kVerifyStateSlots.
    bool begin(uint32_t m, uint32_t kv_tokens_before, std::string* err);
    // The verify path writes token j's state through here: the slot pre-image is kept once per batch.
    bool write(uint32_t j, const void* state, std::string* err);
    // Keeps slots 0..accepted, restores every later written slot byte-exactly, trims KV to
    // kv_tokens_before + accepted + 1 tokens. A refused accept (accepted >= M) changes nothing and leaves the
    // batch active, so the caller can still abort() or commit a legal value.
    VerifyReport commit(uint32_t accepted);
    // A rejection of the whole batch (device fault, aborted request): every written slot is restored.
    VerifyReport abort();
    const std::vector<SlotRestore>& restores() const { return restores_; }
    uint32_t verify_tokens() const { return m_; }
    uint32_t kv_tokens_before() const { return kv_before_; }
    bool active() const { return active_; }

private:
    // keep_slots = leading ring slots that survive (accepted + 1 after a commit, 0 for a full rejection).
    VerifyReport restore(uint32_t keep_slots, uint32_t kv_after, const std::string& why);
    uint8_t* slot_ptr(uint32_t j) const;

    uint8_t* ring_ = nullptr;
    uint32_t n_slots_ = 0;
    size_t slot_bytes_ = 0;
    uint32_t m_ = 0;
    uint32_t kv_before_ = 0;
    bool active_ = false;
    std::vector<uint8_t> pre_image_;  // n_slots_ * slot_bytes_, filled on first write
    std::vector<uint8_t> written_;    // per slot: written by this batch
    std::vector<SlotRestore> restores_;
};

} // namespace vegajet::spec
