// SPDX-License-Identifier: AGPL-3.0-only
#include "core/spec_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <queue>

namespace vegajet::spec {

void SuffixTree::push(int32_t token) {
    history_.push_back(token);
    // The new token extends every window that started within the last max_depth positions; re-inserting
    // only the windows ending here keeps counts consistent: each (start, length) prefix counted once.
    const size_t n = history_.size();
    const size_t first = n > max_depth_ ? n - max_depth_ : 0;
    for (size_t s = first; s < n; ++s) {
        // Walk the existing prefix [s, n-1) then add the final token.
        uint32_t node = 0;
        bool ok = true;
        for (size_t i = s; i + 1 < n; ++i) {
            auto it = nodes_[node].next.find(history_[i]);
            if (it == nodes_[node].next.end()) { ok = false; break; }
            node = it->second;
        }
        if (!ok) continue;
        auto it = nodes_[node].next.find(token);
        uint32_t child;
        if (it == nodes_[node].next.end()) {
            child = static_cast<uint32_t>(nodes_.size());
            nodes_[node].next.emplace(token, child);
            nodes_.emplace_back();
        } else {
            child = it->second;
        }
        nodes_[child].count++;
    }
}

void SuffixTree::extend(const std::vector<int32_t>& tokens) {
    for (int32_t t : tokens) push(t);
}

int64_t SuffixTree::walk(const int32_t* toks, size_t n) const {
    uint32_t node = 0;
    for (size_t i = 0; i < n; ++i) {
        auto it = nodes_[node].next.find(toks[i]);
        if (it == nodes_[node].next.end()) return -1;
        node = it->second;
    }
    return node;
}

uint32_t SuffixTree::match_length(const std::vector<int32_t>& ctx) const {
    const size_t max_m = std::min<size_t>(ctx.size(), max_depth_ - 1);
    for (size_t m = max_m; m > 0; --m) {
        const int64_t node = walk(ctx.data() + ctx.size() - m, m);
        if (node >= 0 && !nodes_[node].next.empty()) return static_cast<uint32_t>(m);
    }
    return 0;
}

std::vector<DraftNode> SuffixTree::draft(const std::vector<int32_t>& ctx, uint32_t max_nodes, uint32_t max_branch,
                                         double min_score) const {
    std::vector<DraftNode> out;
    const uint32_t m = match_length(ctx);
    if (m == 0 || max_nodes == 0) return out;
    const int64_t start = walk(ctx.data() + ctx.size() - m, m);
    struct Item { double score; uint32_t trie; int32_t token; int32_t parent; uint32_t depth; };
    auto cmp = [](const Item& a, const Item& b) { return a.score < b.score; };
    std::priority_queue<Item, std::vector<Item>, decltype(cmp)> pq(cmp);
    auto push_children = [&](uint32_t trie, double base, int32_t parent, uint32_t depth) {
        const auto& nd = nodes_[trie];
        uint32_t total = 0;
        for (const auto& kv : nd.next) total += nodes_[kv.second].count;
        std::vector<std::pair<uint32_t, std::pair<int32_t, uint32_t>>> kids;
        for (const auto& kv : nd.next) kids.push_back({nodes_[kv.second].count, {kv.first, kv.second}});
        std::sort(kids.begin(), kids.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second.first < b.second.first;
        });
        for (size_t i = 0; i < kids.size() && i < max_branch; ++i)
            pq.push({base * kids[i].first / std::max(1u, total), kids[i].second.second, kids[i].second.first, parent, depth + 1});
    };
    push_children(static_cast<uint32_t>(start), 1.0, -1, m);
    while (!pq.empty() && out.size() < max_nodes) {
        Item it = pq.top();
        pq.pop();
        if (it.score < min_score) break;
        out.push_back({it.token, it.parent, it.score});
        if (it.depth < max_depth_ - 1)
            push_children(it.trie, it.score, static_cast<int32_t>(out.size() - 1), it.depth);
    }
    return out;
}

double MoeCostModel::unique_experts(uint32_t n) const {
    if (n_experts == 0) return 0;
    const double p = static_cast<double>(experts_per_token) / n_experts;
    return n_experts * (1.0 - std::pow(1.0 - p, static_cast<double>(n)));
}

double MoeCostModel::step_cost(uint32_t k) const {
    const double growth = unique_experts(k + 1) / std::max(1e-9, unique_experts(1));
    return (1.0 - moe_byte_fraction) + moe_byte_fraction * growth + draft_cost_per_token * k;
}

double MoeKGovernor::expected_tokens(double a, uint32_t k) {
    if (a >= 1.0) return k + 1.0;
    return (1.0 - std::pow(a, static_cast<double>(k + 1))) / (1.0 - a);
}

uint32_t MoeKGovernor::best_k(double a) const {
    uint32_t best = 0;
    double best_rate = 1.0;  // plain decoding: 1 token per unit cost
    for (uint32_t k = 1; k <= k_max_; ++k) {
        const double rate = expected_tokens(a, k) / model_.step_cost(k);
        if (rate > best_rate + 1e-9) { best_rate = rate; best = k; }
    }
    return best;
}

void MoeKGovernor::observe(uint32_t proposed, uint32_t accepted) {
    if (proposed == 0) return;
    accepted = std::min(accepted, proposed);
    // Geometric acceptance MLE for one step: accepted successes, one failure unless all were accepted.
    const double sample = accepted == proposed ? 1.0 : static_cast<double>(accepted) / (accepted + 1.0);
    alpha_ = (1.0 - ema_) * alpha_ + ema_ * sample;
}


// ---------------------------------------------------------------------------------------------------------
// Versioned drafter descriptor.
// ---------------------------------------------------------------------------------------------------------
const char* drafter_kind_name(DrafterKind kind) {
    switch (kind) {
        case DrafterKind::kNone: return "none";
        case DrafterKind::kMtpEmbedded: return "mtp";
        case DrafterKind::kBlockDiffusion: return "block-diffusion";
        case DrafterKind::kSuffixTrie: return "suffix-trie";
        case DrafterKind::kCustom: return "custom";
    }
    return "unknown";
}

const char* draft_route_name(DraftRoute route) {
    return route == DraftRoute::kDeviceChain ? "device-chain" : "host-chain";
}

namespace {
bool refuse(std::string* err, const std::string& m) {
    if (err) *err = m;
    return false;
}
}  // namespace

bool DrafterRegistry::add(const DrafterKindSpec& spec, std::string* err) {
    if (spec.name.empty()) return refuse(err, "drafter kind has no name");
    if (spec.kind == DrafterKind::kNone) return refuse(err, "drafter kind '" + spec.name + "' is kNone");
    if (spec.max_draft == 0u || spec.max_draft > kMaxDraftTokens)
        return refuse(err, "drafter kind '" + spec.name + "' asks for " + std::to_string(spec.max_draft) +
                               " drafts, the verify ring allows 1.." + std::to_string(kMaxDraftTokens));
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& s : specs_)
        if (s.name == spec.name) return refuse(err, "drafter kind '" + spec.name + "' is already registered");
    specs_.push_back(spec);
    return true;
}

const DrafterKindSpec* DrafterRegistry::find(DrafterKind kind) const {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& s : specs_)
        if (s.kind == kind) return &s;
    return nullptr;
}

const DrafterKindSpec* DrafterRegistry::find(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& s : specs_)
        if (s.name == name) return &s;
    return nullptr;
}

std::vector<std::string> DrafterRegistry::names() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> out;
    out.reserve(specs_.size());
    for (const auto& s : specs_) out.push_back(s.name);
    return out;
}

size_t DrafterRegistry::size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return specs_.size();
}

DrafterRegistry& drafter_registry() {
    static DrafterRegistry registry;
    return registry;
}

namespace {
bool bind_spec(const DrafterKindSpec* spec, const DrafterBinding& binding, uint32_t max_draft, const DrafterOps* ops,
               void* self, DrafterDescriptor* out, std::string* err) {
    const uint32_t want = max_draft ? max_draft : spec->max_draft;
    if (want == 0u || want > kMaxDraftTokens)
        return refuse(err, "drafter '" + spec->name + "' asks for " + std::to_string(want) + " drafts, the verify ring allows 1.." +
                               std::to_string(kMaxDraftTokens));
    const DrafterOps* use = ops ? ops : spec->ops;
    if (spec->route == DraftRoute::kHostChain && !(use && use->propose))
        return refuse(err, "host-chain drafter '" + spec->name + "' has no propose()");
    DrafterDescriptor d;
    d.abi_version = kDrafterAbiVersion;
    d.kind = spec->kind;
    d.route = spec->route;
    d.name = spec->name;
    d.target_model_hash = binding.target_model_hash;
    d.tokenizer_id = binding.tokenizer_id;
    d.tokenizer_hash = binding.tokenizer_hash;
    d.tapped_layers = binding.tapped_layers;
    d.state = binding.state;
    d.max_draft = want;
    d.ops = use;
    d.self = self;
    *out = std::move(d);
    return true;
}
}  // namespace

bool bind_descriptor(DrafterKind kind, const DrafterBinding& binding, uint32_t max_draft, const DrafterOps* ops,
                     void* self, DrafterDescriptor* out, std::string* err) {
    if (!out) return refuse(err, "null descriptor");
    if (binding.target_model_hash == 0u) return refuse(err, "binding has no target model hash");
    if (binding.tokenizer_id.empty()) return refuse(err, "binding has no tokenizer id");
    const DrafterKindSpec* spec = drafter_registry().find(kind);
    if (!spec) return refuse(err, std::string("drafter kind '") + drafter_kind_name(kind) + "' is not registered");
    return bind_spec(spec, binding, max_draft, ops, self, out, err);
}

bool bind_descriptor(const std::string& name, const DrafterBinding& binding, uint32_t max_draft, const DrafterOps* ops,
                     void* self, DrafterDescriptor* out, std::string* err) {
    if (!out) return refuse(err, "null descriptor");
    if (binding.target_model_hash == 0u) return refuse(err, "binding has no target model hash");
    if (binding.tokenizer_id.empty()) return refuse(err, "binding has no tokenizer id");
    const DrafterKindSpec* spec = drafter_registry().find(name);
    if (!spec) return refuse(err, "drafter '" + name + "' is not registered");
    return bind_spec(spec, binding, max_draft, ops, self, out, err);
}

bool descriptor_matches(const DrafterDescriptor& d, const DrafterBinding& binding, std::string* err) {
    if (d.abi_version != kDrafterAbiVersion)
        return refuse(err, "drafter ABI " + std::to_string(d.abi_version) + " != " + std::to_string(kDrafterAbiVersion));
    if (d.target_model_hash != binding.target_model_hash)
        return refuse(err, "drafter '" + d.name + "' was built for another target model hash");
    if (d.tokenizer_id != binding.tokenizer_id)
        return refuse(err, "drafter '" + d.name + "' drafts in tokenizer '" + d.tokenizer_id + "', target is '" +
                               binding.tokenizer_id + "'");
    if (d.tokenizer_hash && binding.tokenizer_hash && d.tokenizer_hash != binding.tokenizer_hash)
        return refuse(err, "drafter '" + d.name + "' tokenizer hash differs from the target's");
    if (d.max_draft == 0u || d.max_draft > kMaxDraftTokens)
        return refuse(err, "drafter '" + d.name + "' max_draft " + std::to_string(d.max_draft) + " is outside the verify ring");
    return true;
}

// ---------------------------------------------------------------------------------------------------------
// Unified M = K + 1 verification contract.
// ---------------------------------------------------------------------------------------------------------
RollbackPlan rollback_plan(const DrafterDescriptor& d) {
    RollbackPlan p;
    p.restore_recurrent = !d.state.owns_recurrent;
    p.restore_kv = !d.state.owns_kv;
    p.max_verify_tokens = kVerifyStateSlots;
    return p;
}

uint8_t* VerifyTransaction::slot_ptr(uint32_t j) const {
    return ring_ + static_cast<size_t>(j) * slot_bytes_;
}

bool VerifyTransaction::bind(void* ring, uint32_t n_slots, size_t slot_bytes, std::string* err) {
    if (!ring) return refuse(err, "no ring buffer");
    if (n_slots == 0u || n_slots > kVerifyStateSlots)
        return refuse(err, "ring holds " + std::to_string(n_slots) + " slots, the contract is 1.." +
                               std::to_string(kVerifyStateSlots));
    if (slot_bytes == 0u) return refuse(err, "state slot has no bytes");
    if (active_) return refuse(err, "ring rebound in the middle of a verification");
    ring_ = static_cast<uint8_t*>(ring);
    n_slots_ = n_slots;
    slot_bytes_ = slot_bytes;
    pre_image_.assign(static_cast<size_t>(n_slots) * slot_bytes, 0u);
    written_.assign(n_slots, 0u);
    restores_.clear();
    return true;
}

bool VerifyTransaction::begin(uint32_t m, uint32_t kv_tokens_before, std::string* err) {
    if (!ring_) return refuse(err, "ring not bound");
    if (active_) return refuse(err, "a verification is already in flight");
    if (m == 0u || m > n_slots_)
        return refuse(err, "verify batch of " + std::to_string(m) + " tokens does not fit a " + std::to_string(n_slots_) +
                               "-slot ring (M = K + 1)");
    m_ = m;
    kv_before_ = kv_tokens_before;
    active_ = true;
    std::fill(written_.begin(), written_.end(), 0u);
    restores_.clear();
    return true;
}

bool VerifyTransaction::write(uint32_t j, const void* state, std::string* err) {
    if (!active_) return refuse(err, "state write outside a verification batch");
    if (j >= m_) return refuse(err, "slot " + std::to_string(j) + " is past the batch of " + std::to_string(m_));
    if (!state) return refuse(err, "null state");
    if (!written_[j]) {
        std::memcpy(pre_image_.data() + static_cast<size_t>(j) * slot_bytes_, slot_ptr(j), slot_bytes_);
        written_[j] = 1u;
    }
    std::memcpy(slot_ptr(j), state, slot_bytes_);
    return true;
}

VerifyReport VerifyTransaction::restore(uint32_t keep_slots, uint32_t kv_after, const std::string& why) {
    VerifyReport rep;
    rep.verify_tokens = m_;
    rep.accepted = keep_slots ? keep_slots - 1u : 0u;
    rep.keep_slot = keep_slots ? keep_slots - 1u : 0u;
    rep.kv_tokens_before = kv_before_;
    rep.kv_tokens_after = kv_after;
    rep.reason = why;
    bool exact = true;
    // The leading slots hold the accepted prefix and stay; the tail goes back to its pre-image bytes.
    for (uint32_t j = 0; j < m_; ++j) {
        if (j < keep_slots || written_[j] == 0u) continue;
        const uint8_t* pre = pre_image_.data() + static_cast<size_t>(j) * slot_bytes_;
        std::memcpy(slot_ptr(j), pre, slot_bytes_);
        // Read back instead of trusting the copy: an aliased or short restore must not report exact.
        if (std::memcmp(slot_ptr(j), pre, slot_bytes_) != 0) exact = false;
        restores_.push_back(SlotRestore{j, 0u, slot_bytes_});
        rep.restored_bytes += slot_bytes_;
        ++rep.restored_slots;
    }
    rep.exact = exact;
    if (!exact) rep.reason = "restored bytes differ from the pre-image";
    active_ = false;
    m_ = 0u;
    return rep;
}

VerifyReport VerifyTransaction::commit(uint32_t accepted) {
    if (!active_) {
        VerifyReport rep;
        rep.reason = "no verification in flight";
        return rep;
    }
    if (accepted >= m_) {
        // A batch of M verified tokens can accept at most M - 1 drafts: token M - 1 is the target's own.
        VerifyReport rep;
        rep.verify_tokens = m_;
        rep.kv_tokens_before = kv_before_;
        rep.accepted = accepted;
        rep.reason = "cannot accept " + std::to_string(accepted) + " drafts from " + std::to_string(m_) +
                     " verified tokens (max " + std::to_string(m_ - 1u) + ")";
        return rep;
    }
    return restore(accepted + 1u, kv_before_ + accepted + 1u, "");
}

VerifyReport VerifyTransaction::abort() {
    if (!active_) {
        VerifyReport rep;
        rep.reason = "no verification in flight";
        return rep;
    }
    return restore(0u, kv_before_, "rejected");
}

} // namespace vegajet::spec
