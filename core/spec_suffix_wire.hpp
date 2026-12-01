// SPDX-License-Identifier: AGPL-3.0-only
// Host-side adapter between the VJ-302 suffix pool/governor (core/suffix_pool, core/suffix_governor) and the
// serving engine's drafter seam (`sched::Drafter` in core/request_scheduler.hpp):
//
//   Drafter = vector<int32_t>(req, ctx, k)   // up to k tokens continuing `ctx`, verified by the target
//
// One instance owns the per-request suffix pools and the shared cross-request (global) pool, so the same
// speculation path works for 1..N concurrent sequences. The target verifies, so the committed token stream is
// independent of what the adapter proposes: speculation is lossless by construction.
//
// Lifecycle
//   * propose() creates the per-request tree on first sight of `req` (seeded with the whole prompt + any output
//     already committed), appends every newly committed token to the per-request tree and to the global tree, and
//     infers the previous cycle's accepted count from the committed context growth (the target always emits the
//     accepted drafts plus one bonus token). No scheduler change is needed for acceptance accounting.
//   * finish(req) drops that request's tree; the global tree survives. A bound on live trees evicts the oldest.
//
// Modes (CLI `--spec`, env `VJ_SPEC`, file `spec`; default off)
//   * off    - no drafts; the caller must not install the drafter.
//   * suffix - always draft from the tree; the governor only sizes k (no measured-cost on/off gate).
//   * auto   - the governor decides per step: drafts only while the measured verify efficiency pays, probes
//              periodically while off, and forces alpha = 1 on a prose streak.
//
// Pure CPU and single-threaded: the serving loop calls propose()/finish() from one thread. No device, model or IR
// types, so the model is testable with a deterministic CPU target.
#pragma once

#include "core/suffix_governor.hpp"
#include "core/suffix_pool.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vegajet::spec {

enum class SpecMode : uint8_t { kOff = 0, kSuffix = 1, kAuto = 2 };

const char* spec_mode_name(SpecMode mode);            // "off" | "suffix" | "auto"
bool parse_spec_mode(const std::string& text, SpecMode& out);

// One completed verify cycle (the drafts proposed by the previous propose() call and what the target accepted).
struct CycleReport {
    uint64_t req = 0;
    uint32_t proposed = 0;   // draft tokens submitted to verification
    uint32_t accepted = 0;   // drafts the target reproduced
    bool drafted = false;    // this cycle proposed at least one token
    bool governor_enabled = true;
    uint32_t governor_k = 0;
};

struct SuffixWireStats {
    uint64_t requests_started = 0;
    uint64_t requests_finished = 0;
    uint64_t live_requests = 0;
    uint64_t steps = 0;             // decode steps the drafter was consulted
    uint64_t proposals = 0;         // steps that returned >= 1 draft (per-request or global)
    uint64_t global_proposals = 0;  // of those, served by the shared cross-request tree
    uint64_t drafted = 0;           // draft tokens proposed (cumulative)
    uint64_t accepted = 0;          // draft tokens accepted (cumulative, inferred)
    uint64_t governor_off_steps = 0;  // auto mode: steps gated off by the governor
    bool governor_enabled = true;   // last decision
    uint32_t governor_k = 0;        // last MAX_SPEC
    double acceptance = 0.0;        // accepted / drafted
    double efficiency = 0.0;        // last measured committed tokens per plain-step equivalent
    // Shared cross-request pool (bounded by RouterConfig::pool global caps).
    uint64_t global_tokens = 0;
    uint64_t global_nodes = 0;
    uint64_t global_compactions = 0;
    uint64_t global_evicted = 0;
};

struct SuffixWireConfig {
    SpecMode mode = SpecMode::kOff;
    RouterConfig router;             // pool limits, draft limits, governor; router.enabled is ignored (mode owns it)
    uint32_t max_live_requests = 64; // hard bound on per-request trees (oldest is evicted)
    // Optional sink for /metrics: called once per completed verify cycle.
    std::function<void(const CycleReport&)> on_cycle;
};

class SuffixSpecDrafter {
public:
    explicit SuffixSpecDrafter(SuffixWireConfig cfg = SuffixWireConfig());

    // sched::Drafter-compatible. `ctx` is the request's full prompt + committed output. Returns up to `k` draft
    // tokens (may be fewer, may be empty). Timing for the just-finished cycle is measured from the wall clock.
    std::vector<int32_t> propose(uint64_t req, const std::vector<int32_t>& ctx, uint32_t k);
    // Same, with explicit timing for the just-finished verify cycle (tests, engines with precise timers).
    std::vector<int32_t> propose(uint64_t req, const std::vector<int32_t>& ctx, uint32_t k, double verify_ms,
                                 double draft_ms);

    void finish(uint64_t req);   // request ended: drop its per-request tree (global tree survives)
    void set_mode(SpecMode mode);
    SpecMode mode() const { return cfg_.mode; }
    SuffixWireStats stats() const;
    size_t live_requests() const { return reqs_.size(); }
    // Exposed for tests / engine diagnostics.
    const sfx::SuffixPool& global_pool() const { return global_; }

private:
    struct Req {
        Req(const RouterConfig& rc) : pool(rc.pool), governor(rc.governor) {}
        sfx::SuffixPool pool;            // per-request tree only (global_pool_ owns the shared tree)
        SuffixGovernor governor;
        std::vector<int32_t> seen;       // prompt + committed output already inserted
        uint32_t last_proposed = 0;
        double pending_draft_ms = 0.0;
        bool have_return = false;
        std::chrono::steady_clock::time_point last_return{};
        uint64_t seq = 0;
    };

    Req* find_or_create(uint64_t req, const std::vector<int32_t>& ctx);
    std::vector<int32_t> propose_impl(uint64_t req, const std::vector<int32_t>& ctx, uint32_t k,
                                      const double* verify_ms, const double* draft_ms);
    void commit_new(Req& r, uint64_t req, const std::vector<int32_t>& ctx, const double* verify_ms,
                    const double* draft_ms);
    void evict_oldest();

    SuffixWireConfig cfg_;
    sfx::SuffixPool global_;   // cross-request tree, bounded by cfg_.router.pool global caps
    std::map<uint64_t, std::unique_ptr<Req>> reqs_;
    uint64_t next_seq_ = 0;
    SuffixWireStats st_;
};

}  // namespace vegajet::spec
