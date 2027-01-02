// SPDX-License-Identifier: AGPL-3.0-only
// D07: Maya-style shadow KV versus direct target sharing.
//
// CPU/event model of TP3 target KV rows read by draft layers. Every (layer, pos)
// row lives on a home card; a draft card reading another card's row pays a modeled
// peer transfer. The shadow cache keeps a replicated copy on the reader card,
// tagged with the target row generation, so later reads are local. Writes bump the
// generation and rollback truncates rows; any shadow copy whose generation or
// committed range no longer matches is rejected and refetched, never served stale.
// The peer latency and byte accounting are explicit models, not hardware results.
#pragma once
#include "common.hpp"
#include "trial_config.hpp"
#include <array>
#include <cstdint>
#include <unordered_map>
#include <stdexcept>
#include <vector>

namespace vegajet::hy41::trials {

using KVRow = std::array<float, 8>;

struct ShadowConfig {
    bool striped = false; // opt-in cache_owner layout, not replicated packed far
    double trace_wall_ns = 0; // measured direct wall required for a decision
    uint64_t row_bytes = 1152;       // logical 576 FP16 values, not packed far bytes
    double base_latency_ns = 1200.0; // modeled per remote fetch
    double bytes_per_ns = 2.0;       // modeled transfer rate
    double shadow_write_cost = 0.0;  // optional copy cost per replicated row
    bool enabled = false;            // default off: direct target sharing only
    double min_wait_fraction = 0.05; // skip if remote peer wait is not a real bottleneck
    double min_remote_reads_per_100 = 1.0;
};

enum class ReadSource : uint8_t { LocalHome, RemoteFetch, ShadowHit, StaleRejected, RolledBack };

struct ShadowStats {
    uint64_t local_home_reads = 0;
    uint64_t remote_fetches = 0;
    uint64_t shadow_hits = 0;
    uint64_t stale_rejections = 0;
    uint64_t rolled_back_reads = 0;
    uint64_t rollback_invalidations = 0;
    uint64_t write_invalidations = 0;
    double peer_wait_ns = 0.0;
    uint64_t replica_bytes_peak = 0;
    uint64_t replica_bytes_loaded = 0;
    uint64_t remote_reads = 0;
};

struct Key {
    uint32_t card = 0, layer = 0, pos = 0;
    bool operator==(const Key& o) const = default;
};
struct KeyHash {
    size_t operator()(const Key& k) const {
        uint64_t x = (uint64_t(k.card) << 48) ^ (uint64_t(k.layer) << 32) ^ k.pos;
        x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; return size_t(x);
    }
};

class ShadowKv {
public:
    explicit ShadowKv(ShadowConfig cfg, uint32_t layers = kDraftLayers) : cfg_(cfg), layers_(layers) {
        if (!cfg.row_bytes || !(cfg.bytes_per_ns>0 && cfg.base_latency_ns>=0 && cfg.shadow_write_cost>=0 &&
            std::isfinite(transfer_ns()+cfg.shadow_write_cost))) throw std::invalid_argument("shadow transfer costs");
    }

    uint32_t owner_of(uint32_t, uint32_t pos) const {
        return !cfg_.striped || pos < kMirrored ? kCards : (pos-kMirrored)/kPool%kCards;
    }

    // Target write on the home card. Invalidates any stale shadow copies of this key.
    void write(uint32_t layer, uint32_t pos, const KVRow& row, uint64_t gen) {
        if (layer >= layers_) throw std::invalid_argument("shadow layer");
        Key k{owner_of(layer, pos), layer, pos};
        Target& t = target_[k];
        t.present = true; t.gen = gen; t.row = row;
        // Any shadow copy for this key on any card is stale now.
        for (auto it = shadow_.begin(); it != shadow_.end();) {
            if (it->first.layer == layer && it->first.pos == pos && it->first.card != k.card) {
                shadow_bytes_ -= (shadow_bytes_ >= cfg_.row_bytes ? cfg_.row_bytes : shadow_bytes_);
                if (cfg_.enabled) ++stats_.write_invalidations;
                it = shadow_.erase(it);
            } else ++it;
        }
        if (cfg_.enabled) stats_.replica_bytes_peak = std::max(stats_.replica_bytes_peak, shadow_bytes_);
    }

    // Rollback on all cards: drop committed rows >= new_len and every shadow copy of them.
    void rollback_to(uint32_t new_len, uint64_t gen_bump) {
        // Any target row with pos >= new_len becomes absent (rolled back).
        for (auto it = target_.begin(); it != target_.end();) {
            if (it->first.pos >= new_len) {
                // Keep absence tombstone with updated generation semantics via dims/epoch.
                it->second.present = false;
                it->second.gen = gen_bump;
                ++it;
            } else ++it;
        }
        for (auto it = shadow_.begin(); it != shadow_.end();) {
            if (it->first.pos >= new_len) {
                shadow_bytes_ -= (shadow_bytes_ >= cfg_.row_bytes ? cfg_.row_bytes : shadow_bytes_);
                ++stats_.rollback_invalidations;
                it = shadow_.erase(it);
            } else ++it;
        }
    }
    // Invalidate both target and replica suffix.
    void invalidate_from(uint32_t new_len) { rollback_to(new_len, 0); }

    uint32_t read(uint32_t reader_card, uint32_t layer, uint32_t pos, KVRow& out) {
        if (reader_card >= kCards || layer >= layers_) return UINT32_MAX;
        const uint32_t owner = owner_of(layer, pos);
        Key tk{owner, layer, pos};
        auto tit = target_.find(tk);
        if (tit == target_.end() || !tit->second.present) {
            // Rolled back or never written: never serve old data.
            Key sk{reader_card, layer, pos};
            auto sit = shadow_.find(sk);
            if (sit != shadow_.end()) {
                shadow_bytes_ -= (shadow_bytes_ >= cfg_.row_bytes ? cfg_.row_bytes : shadow_bytes_);
                shadow_.erase(sit);
                ++stats_.stale_rejections;
            }
            ++stats_.rolled_back_reads;
            return UINT32_MAX;
        }
        const Target& tgt = tit->second;
        if (owner == kCards || owner == reader_card) {
            out = tgt.row;
            ++stats_.local_home_reads;
            return 0;
        }
        ++stats_.remote_reads;
        if (!cfg_.enabled) {
            // Direct target sharing: every remote read pays the peer transfer.
            out = tgt.row;
            ++stats_.remote_fetches;
            stats_.peer_wait_ns += transfer_ns();
            return 1;
        }
        Key sk{reader_card, layer, pos};
        auto sit = shadow_.find(sk);
        if (sit != shadow_.end()) {
            if (sit->second.gen == tgt.gen) {
                out = sit->second.row;
                ++stats_.shadow_hits;
                return 2;
            }
            // Stale shadow: reject, drop, refetch current version.
            ++stats_.stale_rejections;
            shadow_bytes_ -= (shadow_bytes_ >= cfg_.row_bytes ? cfg_.row_bytes : 0);
            shadow_.erase(sit);
        }
        out = tgt.row;
        ++stats_.remote_fetches;
        stats_.peer_wait_ns += transfer_ns();
        if (cfg_.shadow_write_cost > 0) stats_.peer_wait_ns += cfg_.shadow_write_cost;
        Shadow s; s.row = tgt.row; s.gen = tgt.gen;
        shadow_.emplace(sk, s);
        shadow_bytes_ += cfg_.row_bytes;
        stats_.replica_bytes_loaded += cfg_.row_bytes;
        stats_.replica_bytes_peak = std::max(stats_.replica_bytes_peak, shadow_bytes_);
        return 3;
    }

    void reset_stats() { stats_ = {}; stats_.replica_bytes_peak=shadow_bytes_; }
    const ShadowStats& stats() const { return stats_; }
    uint64_t shadow_bytes() const { return shadow_bytes_; }
    const ShadowConfig& config() const { return cfg_; }
    size_t shadow_entries() const { return shadow_.size(); }

private:
    struct Target { bool present = false; uint64_t gen = 0; KVRow row{}; };
    struct Shadow { KVRow row{}; uint64_t gen = 0; };
    double transfer_ns() const { return cfg_.base_latency_ns + double(cfg_.row_bytes) / cfg_.bytes_per_ns; }
    ShadowConfig cfg_;
    uint32_t layers_;
    std::unordered_map<Key, Target, KeyHash> target_;
    std::unordered_map<Key, Shadow, KeyHash> shadow_;
    uint64_t shadow_bytes_ = 0;
    ShadowStats stats_;
};

struct ShadowDecision {
    bool enable_shadow = false;
    double wait_fraction = 0.0;
    double estimated_wait_saving_ns = 0.0;
    const char* reason = "";
};

// The explicit comparison below always exercises both paths. Actual selection
// also requires the opt-in flag and a positive trace decision.
inline ShadowConfig shadow_config(const TrialFlags& flags, ShadowConfig cfg, const ShadowDecision& decision) {
    cfg.enabled=flags.d07 && cfg.enabled && decision.enable_shadow;
    return cfg;
}

// Compare direct sharing (shadow off) vs shadow on over the same event trace.
struct ShadowComparison {
    ShadowStats direct;
    ShadowStats shadow;
    ShadowDecision decision;
    uint64_t replica_bytes_peak = 0;
    double peer_wait_saved_ns = 0.0;
    double byte_amplification = 0.0;
};

struct ShadowTraceOp {
    enum class Kind : uint8_t { Write, Read, Rollback } kind = Kind::Read;
    uint32_t card = 0, layer = 0, pos = 0;
    KVRow row{};
    uint64_t gen = 0;
    uint32_t new_len = 0;
};

inline uint64_t row_hash(const KVRow& r) {
    uint64_t h = 0;
    for (float f : r) h = fnv1a64(&f, sizeof f, h);
    return h;
}

inline ShadowComparison run_shadow_trace(const std::vector<ShadowTraceOp>& ops, ShadowConfig base_cfg,
                                         uint64_t* value_digest = nullptr) {
    ShadowConfig direct_cfg = base_cfg; direct_cfg.enabled = false;
    ShadowConfig shadow_cfg = base_cfg; shadow_cfg.enabled = true;
    ShadowKv direct(direct_cfg), shadow(shadow_cfg);
    uint64_t digest_shadow = 1469598103934665603ull;
    uint64_t digest_direct = 1469598103934665603ull;
    for (const ShadowTraceOp& op : ops) {
        if (op.kind == ShadowTraceOp::Kind::Read && (op.card>=kCards || op.layer>=kDraftLayers))
            throw std::invalid_argument("shadow read index");
        if (op.kind == ShadowTraceOp::Kind::Write) {
            direct.write(op.layer, op.pos, op.row, op.gen);
            shadow.write(op.layer, op.pos, op.row, op.gen);
        } else if (op.kind == ShadowTraceOp::Kind::Rollback) {
            direct.rollback_to(op.new_len, op.gen);
            shadow.rollback_to(op.new_len, op.gen);
        } else {
            KVRow a{}, b{};
            const uint32_t rs = direct.read(op.card, op.layer, op.pos, a);
            const uint32_t ss = shadow.read(op.card, op.layer, op.pos, b);
            if ((rs == UINT32_MAX) != (ss == UINT32_MAX) || std::memcmp(a.data(),b.data(),sizeof a))
                throw std::logic_error("shadow read mismatch");
            if (rs != UINT32_MAX) {
                digest_direct = fnv1a64(&a, sizeof a, digest_direct);
                digest_shadow = fnv1a64(&b, sizeof b, digest_shadow);
            }
        }
    }
    ShadowComparison c;
    c.direct = direct.stats();
    c.shadow = shadow.stats();
    c.replica_bytes_peak = shadow.stats().replica_bytes_peak;
    c.peer_wait_saved_ns = c.direct.peer_wait_ns - c.shadow.peer_wait_ns;
    c.byte_amplification = c.direct.remote_reads ? double(c.shadow.replica_bytes_loaded) / (double(c.direct.remote_reads)*base_cfg.row_bytes) : 0;
    const double reads = double(c.direct.remote_reads+c.direct.local_home_reads);
    c.decision.wait_fraction = base_cfg.trace_wall_ns>0 ? c.direct.peer_wait_ns/base_cfg.trace_wall_ns : 0;
    if (c.direct.remote_reads == 0) {
        c.decision.enable_shadow = false;
        c.decision.reason = "no remote KV reads in trace";
    } else if (!base_cfg.enabled || !(base_cfg.trace_wall_ns >= c.direct.peer_wait_ns) ||
               100.*c.direct.remote_reads < reads*base_cfg.min_remote_reads_per_100 ||
               c.shadow.peer_wait_ns >= c.direct.peer_wait_ns ||
               c.peer_wait_saved_ns <= 0.0 ||
               c.decision.wait_fraction < base_cfg.min_wait_fraction) {
        c.decision.enable_shadow = false;
        c.decision.reason = "peer wait is not a measured bottleneck";
    } else {
        c.decision.enable_shadow = true;
        c.decision.reason = "remote peer wait reduced by shadow replicas";
    }
    c.decision.estimated_wait_saving_ns = c.peer_wait_saved_ns;
    if (value_digest) { *value_digest = digest_shadow ^ (digest_direct << 1); }
    return c;
}

}  // namespace vegajet::hy41::trials
