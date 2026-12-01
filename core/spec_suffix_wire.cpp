// SPDX-License-Identifier: AGPL-3.0-only
#include "core/spec_suffix_wire.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace vegajet::spec {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point then) {
    return std::chrono::duration<double, std::milli>(Clock::now() - then).count();
}

}  // namespace

const char* spec_mode_name(SpecMode mode) {
    switch (mode) {
        case SpecMode::kOff: return "off";
        case SpecMode::kSuffix: return "suffix";
        case SpecMode::kAuto: return "auto";
    }
    return "off";
}

bool parse_spec_mode(const std::string& text, SpecMode& out) {
    if (text == "off") { out = SpecMode::kOff; return true; }
    if (text == "suffix") { out = SpecMode::kSuffix; return true; }
    if (text == "auto") { out = SpecMode::kAuto; return true; }
    return false;
}

SuffixSpecDrafter::SuffixSpecDrafter(SuffixWireConfig cfg) : cfg_(std::move(cfg)), global_(cfg_.router.pool) {}

SuffixSpecDrafter::Req* SuffixSpecDrafter::find_or_create(uint64_t req, const std::vector<int32_t>& ctx) {
    auto it = reqs_.find(req);
    if (it != reqs_.end()) return it->second.get();
    if (reqs_.size() >= cfg_.max_live_requests) evict_oldest();
    auto slot = std::make_unique<Req>(cfg_.router);
    slot->seq = ++next_seq_;
    slot->seen = ctx;
    slot->pool.extend(ctx);
    for (int32_t tok : ctx) global_.push_global(tok);
    ++st_.requests_started;
    Req* raw = slot.get();
    reqs_.emplace(req, std::move(slot));
    return raw;
}

void SuffixSpecDrafter::evict_oldest() {
    auto oldest = reqs_.end();
    for (auto it = reqs_.begin(); it != reqs_.end(); ++it)
        if (oldest == reqs_.end() || it->second->seq < oldest->second->seq) oldest = it;
    if (oldest != reqs_.end()) reqs_.erase(oldest);
}

void SuffixSpecDrafter::finish(uint64_t req) {
    auto it = reqs_.find(req);
    if (it == reqs_.end()) return;
    reqs_.erase(it);
    ++st_.requests_finished;
}

void SuffixSpecDrafter::set_mode(SpecMode mode) { cfg_.mode = mode; }

std::vector<int32_t> SuffixSpecDrafter::propose(uint64_t req, const std::vector<int32_t>& ctx, uint32_t k) {
    return propose_impl(req, ctx, k, nullptr, nullptr);
}

std::vector<int32_t> SuffixSpecDrafter::propose(uint64_t req, const std::vector<int32_t>& ctx, uint32_t k,
                                                double verify_ms, double draft_ms) {
    return propose_impl(req, ctx, k, &verify_ms, &draft_ms);
}

void SuffixSpecDrafter::commit_new(Req& r, uint64_t req, const std::vector<int32_t>& ctx, const double* verify_ms,
                                   const double* draft_ms) {
    if (ctx.size() < r.seen.size()) {  // context rewound (caller restarted the request under the same id)
        r.seen = ctx;
        r.pool.begin_request();
        r.pool.extend(ctx);
        r.governor = SuffixGovernor(cfg_.router.governor);
        r.last_proposed = 0;
        return;
    }
    if (ctx.size() == r.seen.size()) return;
    const size_t from = r.seen.size();
    const uint32_t growth = static_cast<uint32_t>(ctx.size() - from);
    for (size_t i = from; i < ctx.size(); ++i) {
        r.pool.push(ctx[i]);
        global_.push_global(ctx[i]);
    }
    r.seen = ctx;
    if (!r.have_return) return;  // first sight: nothing was verified yet

    // The target always commits the accepted drafts plus one bonus token, so the context grew by
    // accepted + 1 (more only if a plain step happened while the governor was off: then accepted is 0).
    uint32_t accepted = growth > 1 ? growth - 1 : 0;
    if (accepted > r.last_proposed) accepted = r.last_proposed;
    const double vms = verify_ms ? *verify_ms : ms_since(r.last_return);
    const double dms = draft_ms ? *draft_ms : r.pending_draft_ms;
    r.governor.observe(r.last_proposed, accepted, vms, dms);
    st_.accepted += accepted;

    const GovernorDecision d = r.governor.decide();
    st_.governor_enabled = d.enabled;
    st_.governor_k = d.k;
    st_.efficiency = d.efficiency;
    if (cfg_.on_cycle) {
        CycleReport rep;
        rep.req = req;
        rep.proposed = r.last_proposed;
        rep.accepted = accepted;
        rep.drafted = r.last_proposed > 0;
        rep.governor_enabled = d.enabled;
        rep.governor_k = d.k;
        cfg_.on_cycle(rep);
    }
    r.last_proposed = 0;
}

std::vector<int32_t> SuffixSpecDrafter::propose_impl(uint64_t req, const std::vector<int32_t>& ctx, uint32_t k,
                                                     const double* verify_ms, const double* draft_ms) {
    ++st_.steps;
    Req& r = *find_or_create(req, ctx);
    commit_new(r, req, ctx, verify_ms, draft_ms);

    if (cfg_.mode == SpecMode::kOff || k == 0) {
        r.last_return = Clock::now();
        r.have_return = true;
        return {};
    }

    const GovernorDecision decision = r.governor.decide();
    const bool forced = cfg_.mode == SpecMode::kSuffix;
    bool enabled = forced ? true : decision.enabled;
    uint32_t spec = forced ? std::max<uint32_t>(decision.k, cfg_.router.governor.k_min) : decision.k;
    spec = std::min<uint32_t>(spec, k);
    if (!enabled || spec == 0) {
        ++st_.governor_off_steps;
        st_.governor_enabled = false;
        st_.governor_k = 0;
        st_.efficiency = decision.efficiency;
        r.last_return = Clock::now();
        r.have_return = true;
        r.pending_draft_ms = 0.0;
        return {};
    }

    sfx::DraftLimits limits = cfg_.router.limits;
    limits.max_spec_tokens = spec;
    if (limits.max_depth == 0 || (decision.max_depth != 0 && limits.max_depth > decision.max_depth))
        limits.max_depth = decision.max_depth;

    const Clock::time_point started = Clock::now();
    const sfx::DraftTree local = r.pool.draft_tree(sfx::TreeSource::kPerRequest, ctx, limits);
    const sfx::DraftTree shared = global_.draft_tree(sfx::TreeSource::kGlobal, ctx, limits);
    const sfx::DraftTree* best = &local;
    bool from_global = false;
    if (!shared.empty() && (local.empty() || shared.score > local.score + 1e-12)) {
        best = &shared;
        from_global = true;
    }

    std::vector<int32_t> draft;
    if (!best->empty() && best->score + 1e-12 >= decision.score_threshold) {
        draft = best->best_chain();
        if (draft.size() > spec) draft.resize(spec);
    }
    const double spent = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
    r.pending_draft_ms = spent;
    r.last_return = Clock::now();
    r.have_return = true;
    r.last_proposed = static_cast<uint32_t>(draft.size());

    st_.governor_enabled = decision.enabled;
    st_.governor_k = spec;
    st_.efficiency = decision.efficiency;
    if (!draft.empty()) {
        ++st_.proposals;
        st_.drafted += draft.size();
        if (from_global) ++st_.global_proposals;
    }
    return draft;
}

SuffixWireStats SuffixSpecDrafter::stats() const {
    SuffixWireStats s = st_;
    s.live_requests = reqs_.size();
    s.acceptance = s.drafted ? static_cast<double>(s.accepted) / static_cast<double>(s.drafted) : 0.0;
    const sfx::PoolStats p = global_.stats();
    s.global_tokens = p.global_tokens;
    s.global_nodes = p.global_nodes;
    s.global_compactions = p.global_compactions;
    s.global_evicted = p.global_evicted;
    return s;
}

}  // namespace vegajet::spec
