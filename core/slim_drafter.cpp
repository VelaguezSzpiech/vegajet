// SPDX-License-Identifier: AGPL-3.0-only
#include "core/slim_drafter.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace vegajet::draft {

const char* head_mode_name(HeadMode m) {
    switch (m) {
    case HeadMode::kSlim:
        return "slim";
    case HeadMode::kSlimDspark:
        return "slim_dspark";
    case HeadMode::kSlimDloop:
        return "slim_dloop";
    }
    return "slim";
}

bool parse_head_mode(const char* text, HeadMode& out) {
    if (!text) return false;
    if (std::strcmp(text, "slim") == 0) {
        out = HeadMode::kSlim;
        return true;
    }
    if (std::strcmp(text, "slim_dspark") == 0) {
        out = HeadMode::kSlimDspark;
        return true;
    }
    if (std::strcmp(text, "slim_dloop") == 0) {
        out = HeadMode::kSlimDloop;
        return true;
    }
    return false;
}

SlimDrafter::SlimDrafter(SlimDraftConfig cfg) : cfg_(std::move(cfg)) {
    if (!cfg_.head.ready()) throw std::invalid_argument("slim drafter: head not loaded");
    if (!cfg_.hidden) throw std::invalid_argument("slim drafter: missing hidden provider");
    if (cfg_.window == 0) cfg_.window = 1;
}

void SlimDrafter::charge(Req& r, const std::vector<int32_t>& ctx) {
    if (!r.drafted_before || r.proposed == 0) return;
    const int64_t growth = static_cast<int64_t>(ctx.size()) - static_cast<int64_t>(r.seen.size());
    uint32_t accepted = 0;
    if (growth > 1) accepted = static_cast<uint32_t>(std::min<int64_t>(r.proposed, growth - 1));
    win_.emplace_back(r.proposed, accepted);
    while (win_.size() > cfg_.window)
        win_.pop_front();
    stats_.accepted += accepted;
}

Acceptance SlimDrafter::acceptance() const {
    Acceptance a;
    a.cycles = static_cast<uint32_t>(win_.size());
    for (const auto& c : win_) {
        a.proposed += c.first;
        a.accepted += c.second;
    }
    return a;
}

Schedule SlimDrafter::schedule() const {
    if (cfg_.mode == HeadMode::kSlim) return default_schedule(cfg_.schedule);
    ScheduleCfg c = cfg_.schedule;
    if (cfg_.mode == HeadMode::kSlimDspark) c.loops_max = 1;
    return plan_schedule(acceptance(), c, cfg_.cost);
}

std::vector<int32_t> SlimDrafter::propose(uint64_t req, const std::vector<int32_t>& ctx, uint32_t k) {
    Req& r = reqs_[req];
    charge(r, ctx);
    std::vector<int32_t> draft;
    r.seen = ctx;
    r.proposed = 0;
    r.drafted_before = true;
    if (!cfg_.hidden || ctx.empty() || k == 0) return draft;

    const Schedule s = schedule();
    const uint32_t limit = std::min(k, s.max_tokens());
    if (limit == 0) return draft;

    const uint32_t hidden_dim = cfg_.head.spec().hidden;
    const uint32_t vocab = cfg_.head.spec().vocab;
    const uint32_t phases = s.n_seq > 0 ? 2u : 1u;
    std::vector<float> hidden, logits, probs, conf;
    bool stopped = false;
    for (uint32_t loop = 0; loop < s.loops && draft.size() < limit && !stopped; ++loop) {
        for (uint32_t phase = 0; phase < phases && draft.size() < limit && !stopped; ++phase) {
            uint32_t rows = phase == 0 ? s.n_par : s.n_seq;
            rows = std::min<uint32_t>(rows, limit - static_cast<uint32_t>(draft.size()));
            rows = std::min<uint32_t>(rows, cfg_.head.positions());
            if (rows == 0) continue;
            hidden = cfg_.hidden(req, ctx, draft, rows);
            if (hidden.size() != static_cast<size_t>(rows) * hidden_dim)
                throw std::invalid_argument("slim drafter: hidden provider returned the wrong shape");
            cfg_.head.run(hidden.data(), rows, logits, probs);
            ++stats_.passes;
            conf.assign(rows, 0.f);
            for (uint32_t p = 0; p < rows; ++p) {
                const float* row = probs.data() + static_cast<size_t>(p) * vocab;
                conf[p] = *std::max_element(row, row + vocab);
            }
            const std::vector<uint8_t> keep = plan_cycle(conf.data(), rows, s);
            for (uint32_t p = 0; p < rows; ++p) {
                if (!keep[p]) {
                    stopped = true;
                    ++stats_.truncations;
                    break;
                }
                const float* row = logits.data() + static_cast<size_t>(p) * vocab;
                uint32_t best = 0;
                for (uint32_t i = 1; i < vocab; ++i)
                    if (row[i] > row[best]) best = i;
                draft.push_back(static_cast<int32_t>(best));
                conf_sum_ += conf[p];
                budget_sum_ += acceptmoe::draft_expert_budget(conf[p], cfg_.moe);
                ++conf_rows_;
                if (draft.size() >= limit) break;
            }
        }
    }
    if (!draft.empty()) ++stats_.cycles;
    stats_.drafted += draft.size();
    stats_.acceptance =
        stats_.drafted ? static_cast<double>(stats_.accepted) / static_cast<double>(stats_.drafted) : 0.0;
    stats_.mean_confidence = conf_rows_ ? conf_sum_ / static_cast<double>(conf_rows_) : 0.0;
    stats_.mean_expert_budget = conf_rows_ ? budget_sum_ / static_cast<double>(conf_rows_) : 0.0;
    r.proposed = static_cast<uint32_t>(draft.size());
    return draft;
}

void SlimDrafter::finish(uint64_t req) {
    auto it = reqs_.find(req);
    if (it == reqs_.end()) return;
    charge(it->second, it->second.seen); // last cycle's growth, if the caller pushed tokens
    reqs_.erase(it);
    stats_.acceptance =
        stats_.drafted ? static_cast<double>(stats_.accepted) / static_cast<double>(stats_.drafted) : 0.0;
}

} // namespace vegajet::draft
