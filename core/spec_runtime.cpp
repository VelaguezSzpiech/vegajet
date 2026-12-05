// SPDX-License-Identifier: AGPL-3.0-only
#include "core/spec_runtime.hpp"

#include "core/server.hpp"

#include <algorithm>
#include <chrono>

namespace vegajet::spec {

void StateRing::push(const std::vector<float>& state) {
    head_ = (head_ + 1u) % kStateRingSlots;
    slots_[head_] = state;
    depth_ = std::min<uint32_t>(depth_ + 1u, kStateRingSlots);
}
const std::vector<float>& StateRing::slot(uint32_t s) const {
    return slots_[(head_ + kStateRingSlots - (s % kStateRingSlots)) % kStateRingSlots];
}

namespace {
double steady_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
spec_cascade::CascadeConfig enabled(spec_cascade::CascadeConfig c) {
    c.enabled = true;
    return c;
}
}  // namespace

Runtime::Runtime(Target& t, RuntimeConfig cfg, Drafter* drafter, std::function<double()> clock)
    : t_(t), cfg_(cfg), drafter_(drafter), clock_(clock ? std::move(clock) : std::function<double()>(steady_now)),
      cascade_(enabled(cfg.cascade)) {
    cfg_.max_draft = std::min(cfg_.max_draft, kMaxVerify - 1u);
}

bool Runtime::prefill(const std::vector<int32_t>& prompt) {
    if (prompt.empty()) {
        err_ = "empty prompt";
        return false;
    }
    std::vector<int32_t> am(prompt.size());
    t_.forward(prompt.data(), static_cast<uint32_t>(prompt.size()), am.data());
    cascade_.reserve(prompt.size() + 4096);
    cascade_.commit(prompt);
    pending_ = am.back();
    cascade_.commit(pending_);  // the cascade's history ends at the pending token: drafts continue after it
    return true;
}

bool Runtime::drafting_allowed() {
    if (!serve::speculation_allowed(false, cfg_.batch_width)) {
        ++st_.width_blocked;
        return false;
    }
    if (st_.speed_disabled) {
        if (raw_since_disable_ < cfg_.reprobe_every) return false;
        st_.speed_disabled = false;  // re-probe: fresh measurement of the speculative path
        spec_n_ = 0;
        st_.spec_rate = 0.0;
        ++st_.reprobes;
    }
    return true;
}

void Runtime::record(bool spec, double tokens, double elapsed) {
    if (elapsed <= 0.0) elapsed = 1e-12;
    const double rate = tokens / elapsed;
    double& r = spec ? st_.spec_rate : st_.raw_rate;
    uint64_t& n = spec ? spec_n_ : raw_n_;
    r = n == 0 ? rate : 0.8 * r + 0.2 * rate;
    ++n;
    if (spec && spec_n_ >= cfg_.min_samples && raw_n_ >= cfg_.min_samples && st_.spec_rate < cfg_.margin * st_.raw_rate) {
        st_.speed_disabled = true;
        raw_since_disable_ = 0;
        ++st_.speed_disables;
    }
}

bool Runtime::step(std::vector<int32_t>& out) {
    if (pending_ < 0) {
        err_ = "prefill first";
        return false;
    }
    std::vector<int32_t> draft;
    bool from_suffix = false;
    // Raw decode samples are needed for the speed comparison: the first min_samples steps decode raw.
    const bool try_spec = raw_n_ >= cfg_.min_samples && drafting_allowed();
    double draft_cost = 0.0;
    if (try_spec) {
        const spec_cascade::CascadeStep cs = cascade_.decide();
        if (cs.source == spec_cascade::DraftSource::SUFFIX_ONLY && !cs.draft.empty()) {
            draft = cs.draft;
            from_suffix = true;
        } else if (drafter_) {
            const double t0 = clock_();
            std::vector<int32_t> rows = drafter_->draft(pending_, cfg_.max_draft);
            draft_cost = clock_() - t0;
            const fr_spec::IdMap* ids = drafter_->ids();
            for (int32_t r : rows) {
                const int32_t full = ids ? ids->to_full(r) : r;
                if (full < 0) break;  // outside the shortlist: the draft ends there
                draft.push_back(full);
            }
        }
        if (draft.size() > cfg_.max_draft) draft.resize(cfg_.max_draft);
    }
    if (!draft.empty()) {
        // EVICT: cap the verify batch's unique (layer, expert) pairs
        std::vector<int32_t> verify = {pending_};
        verify.insert(verify.end(), draft.begin(), draft.end());
        std::vector<spec_cascade::Routing> routes;
        if ((cfg_.evict.max_unique_total || cfg_.evict.max_unique_per_layer) &&
            t_.predicted_routing(verify.data(), static_cast<uint32_t>(verify.size()), &routes)) {
            spec_cascade::ExpertUnion u;
            std::string e;
            if (spec_cascade::expert_union_truncate(routes, t_.n_layers(), t_.n_experts(), cfg_.evict, &u, &e) && u.truncated) {
                draft = spec_cascade::truncate_draft(draft, u);
                ++st_.evict_truncations;
            }
        }
    }
    if (!draft.empty()) {  // cache flags for exactly the batch that is about to be verified
        std::vector<int32_t> verify = {pending_};
        verify.insert(verify.end(), draft.begin(), draft.end());
        std::vector<spec_cascade::Routing> routes;
        VerifyCachePolicy pol;
        if (t_.n_layers() && t_.predicted_routing(verify.data(), static_cast<uint32_t>(verify.size()), &routes) &&
            verify_cache_policy(routes, t_.shared_experts(), t_.n_layers(), t_.n_experts(), &pol)) {
            t_.set_cache_policy(pol);
            ++st_.cache_policies;
        }
    }
    const double t0 = clock_();
    if (draft.empty()) {
        int32_t am = -1;
        t_.forward(&pending_, 1, &am);
        out.push_back(pending_);
        pending_ = am;
        cascade_.commit(pending_);
        ++st_.raw_steps;
        ++st_.tokens;
        ++raw_since_disable_;
        record(false, 1.0, clock_() - t0);
        return true;
    }
    std::vector<int32_t> verify = {pending_};
    verify.insert(verify.end(), draft.begin(), draft.end());
    std::vector<int32_t> am(verify.size());
    t_.forward(verify.data(), static_cast<uint32_t>(verify.size()), am.data());
    uint32_t a = 0;  // accepted drafts: draft[i] must equal the target's greedy token after verify[i]
    while (a < draft.size() && draft[a] == am[a]) ++a;
    const uint32_t drop = static_cast<uint32_t>(draft.size()) - a;
    if (drop && !t_.rollback(drop)) {
        err_ = "rollback of " + std::to_string(drop) + " tokens failed";
        return false;
    }
    if (drop) ++st_.rollbacks;
    for (uint32_t i = 0; i <= a; ++i) out.push_back(verify[i]);
    for (uint32_t i = 0; i < a; ++i) cascade_.commit(draft[i]);
    pending_ = am[a];
    cascade_.commit(pending_);
    ++st_.cycles;
    st_.drafted += draft.size();
    st_.accepted += a;
    st_.tokens += a + 1u;
    (from_suffix ? st_.suffix_cycles : st_.neural_cycles)++;
    record(true, static_cast<double>(a + 1u), clock_() - t0 + draft_cost);
    return true;
}

std::vector<int32_t> Runtime::generate(uint32_t n) {
    std::vector<int32_t> out;
    while (out.size() < n)
        if (!step(out)) break;
    return out;
}

}  // namespace vegajet::spec
