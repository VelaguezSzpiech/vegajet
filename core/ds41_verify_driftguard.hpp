// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ops/kernels/vj_coprune.hpp"
#include "ops/kernels/vj_ds41_driftguard_abi.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>
#include <vector>

namespace ds41::driftguard {

constexpr uint32_t kRateScale = 1'000'000;
constexpr uint32_t kDefaultBudget = 50'000;  // 5%, in parts per million

struct Config {
    bool enabled = false;
    bool adaptive_coprune = false;
    uint32_t budget_ppm = kDefaultBudget;
};

inline Config config_from_env(const char* (*gv)(const char*) = nullptr) {
    const auto get = [gv](const char* name) { return gv ? gv(name) : std::getenv(name); };
    Config c;
    c.enabled = vjcoprune::env_truthy(get("VJ_DS41_VERIFY_DRIFTGUARD"));
    c.adaptive_coprune = vjcoprune::env_truthy(get("VJ_DS41_ADAPTIVE_COPRUNE"));
    if (const char* s = get("VJ_DS41_DRIFTGUARD_BUDGET")) {
        char* end = nullptr;
        const double n = std::strtod(s, &end);
        if (end != s && std::isfinite(n) && n >= 0.0) {
            while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
            if (*end == '\0') c.budget_ppm = static_cast<uint32_t>(std::min(n, 0.05) * kRateScale);
        }
    }
    return c;
}

// Only the verify launcher consumes this decision. Boundary and non-backbone layers are
// still protected; adaptive only changes the residual cap, never k_min or shared experts.
struct Routing {
    uint32_t flags = 0;
    uint32_t cap = 0;
};

inline Routing routing(const vjcoprune::Config& cp, bool adaptive, uint32_t M,
                       int32_t layer, uint32_t layers, uint32_t experts, uint32_t top_k) {
    Routing r{0, cp.max_unique};
    if (M < 2 || !cp.enabled || vjcoprune::layer_protected(cp, layer, layers)) return r;
    r.flags = vjcoprune::kFlagEnabled;
    if (adaptive && layers && experts && top_k) {
        const uint64_t depth = 3ull * static_cast<uint32_t>(layer);
        const uint32_t flank = depth < layers || depth >= 2ull * layers ? 1u : 0u;
        const uint64_t base = cp.max_unique ? cp.max_unique : uint64_t(top_k) + vjcoprune::effective_k_min(cp.k_min, top_k);
        const uint64_t slack = std::min(2u, (M - 2u) / 3u + flank);
        r.cap = static_cast<uint32_t>(std::min({base + slack, uint64_t(experts), uint64_t(M) * top_k}));
    }
    return r;
}

// Fail closed for unknown/special tokens, UTF-8/byte fragments, punctuation (even in a
// merged piece), digits, operators and formatting. A single BPE word-leading space is
// normal prose, not indentation. Protect common bare syntax keywords/literals too.
inline bool protected_piece(std::string_view piece) {
    if (!piece.empty() && piece.front() == ' ') piece.remove_prefix(1);
    if (piece.empty()) return true;
    for (const unsigned char c : piece)
        if (!(c >= 'a' && c <= 'z') && !(c >= 'A' && c <= 'Z')) return true;
    constexpr std::string_view syntax[] = {
        "true", "false", "null", "True", "False", "None", "NaN", "Infinity", "nil", "undefined",
        "if", "else", "elif", "then", "endif", "for", "while", "do", "in", "is", "and", "or", "not",
        "def", "class", "function", "return", "yield", "async", "await", "let", "var", "const", "new",
        "import", "from", "as", "with", "try", "catch", "except", "finally", "raise", "throw", "match",
        "switch", "case", "default", "break", "continue", "pass", "lambda", "end", "begin"
    };
    for (auto k : syntax) if (piece == k) return true;
    return false;
}

class ProtectedVocab {
public:
    template <class Decode>
    bool contains(int32_t id, size_t vocab, Decode&& decode) {
        if (id < 0 || size_t(id) >= vocab) return true;
        if (mask_.size() < vocab) mask_.resize(vocab);
        uint8_t& slot = mask_[size_t(id)];
        if (!slot) slot = protected_piece(decode(id)) ? 2 : 1;
        return slot == 2;
    }
private:
    std::vector<uint8_t> mask_;  // request-local; each looked-up ID is classified once
};

// One response owns one ledger. A tentative pass updates a copy and commits only when
// the entire window (including its bonus) is safe. For every relaxed token, charge a
// disjoint group of prior non-relaxed tokens: 1/(anchors+1) must be strictly < budget.
// This also imposes a minimum separation between relaxations across window boundaries.
// This measures extra acceptance relative to the active verifier, NOT CoPrune's own
// top-1 error versus a verifier with all experts, nor downstream task accuracy.
class Ledger {
public:
    explicit Ledger(uint32_t budget_ppm = kDefaultBudget) : budget_(std::min(budget_ppm, kDefaultBudget)) {}
    void anchor() {
        consecutive_ = 0;
        deficit_ *= kGamma;
        if (anchors_ < kRateScale) ++anchors_;
    }
    bool can_relax() const {
        return consecutive_ < kConsecutiveCap && uint64_t(anchors_ + 1u) * budget_ > kRateScale;
    }
    bool relax(const Probe& p) {
        if (!can_relax() || !(p.p_y > 0.0 && p.p_y < kSharpness) || p.rank < 2 || p.rank > kRankMax ||
            !std::isfinite(p.p_d) || p.p_d > p.p_y || p.p_d < std::max(kMinProbability, kMinRatio * p.p_y))
            return false;
        const double next = kGamma * deficit_ + std::max(0.0, std::log(p.p_y / p.p_d));
        if (next > kMaxDeficit) return false;
        deficit_ = next;
        ++consecutive_;
        anchors_ = 0;
        return true;
    }
    double deficit() const { return deficit_; }
    static constexpr double kGamma = 0.95;
    static constexpr double kSharpness = 0.5;
    static constexpr double kMinProbability = 0.01;
    static constexpr double kMinRatio = 0.5;
    static constexpr double kMaxDeficit = 0.6;
    static constexpr uint32_t kRankMax = 4;
    static constexpr uint32_t kConsecutiveCap = 1;
private:
    uint32_t budget_, anchors_ = 0, consecutive_ = 0;
    double deficit_ = 0.0;
};

// An unsharded head exposes logits only on rank 0. Keep TP probe dispatches
// all-ranks-or-none; a single-rank replica can always use its whole head.
inline size_t probe_rank_count(size_t ranks, bool head_sharded) {
    return ranks == 1 || head_sharded ? ranks : 0;
}

// Fold shards relative to the global winner; rank ties favor the smaller token id.
struct ProbeReduction {
    double mass = 0.0;
    uint64_t ahead = 0, winner_seen = 0;
    bool valid = true;
    void add(const ShardProbe& s) {
        valid = valid && !s.invalid && std::isfinite(s.mass) && s.mass >= 0.0f;
        mass += s.mass;
        ahead += s.ahead;
        winner_seen += s.winner_seen;
    }
    bool finish(float d, float y, Probe* out) const {
        if (!valid || winner_seen != 1 || !(mass >= 1.0) || ahead == 0 || ahead >= UINT32_MAX ||
            !std::isfinite(d) || !std::isfinite(y) || d > y) return false;
        *out = {std::exp(double(d) - y) / mass, 1.0 / mass, static_cast<uint32_t>(ahead + 1u)};
        return true;
    }
};

struct Request {
    Config config;
    Ledger ledger;
    ProtectedVocab vocab;
    bool tool = false;
    uint64_t pruned_windows = 0, rejected_windows = 0, bypassed_windows = 0, relaxed_tokens = 0;
};

template <class Protected>
bool can_prune(const Config& cfg, bool tool, const int32_t* tokens, uint32_t M, Protected&& red) {
    if (M < 2) return false;
    if (!cfg.enabled) return true;  // Phase 1 behavior (no vocab lookups)
    if (tool || !cfg.budget_ppm) return false;
    for (uint32_t i = 0; i < M; ++i) if (red(tokens[i])) return false;
    return true;
}

// preds[i] predicts toks[i+1]; preds[M-1] is the verifier's own bonus. Protect both
// directions, even a matching protected token, and ask for evidence only on mismatch.
// Invalid/missing evidence or a failed gate rejects the whole tentative pass.
template <class Protected, class ProbeRow>
bool commit_window(Ledger& ledger, const int32_t* toks, const int32_t* preds, uint32_t M,
                   Protected&& red, ProbeRow&& probe_row) {
    if (M < 2) return false;
    for (uint32_t i = 0; i < M; ++i)
        if (red(preds[i]) || (i + 1u < M && red(toks[i + 1u]))) return false;
    Ledger trial = ledger;
    for (uint32_t i = 0; i < M; ++i) {
        if (i + 1u == M || preds[i] == toks[i + 1u]) {
            trial.anchor();
        } else {
            if (!trial.can_relax()) return false;
            Probe p{};
            if (!probe_row(i, toks[i + 1u], &p) || !trial.relax(p)) return false;
        }
    }
    ledger = trial;
    return true;
}

}  // namespace ds41::driftguard
