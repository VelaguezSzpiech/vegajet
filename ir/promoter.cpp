// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/promoter.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace universal {
AutoCutRuntime::AutoCutRuntime(const AutoCutGraph& p, vegajet::promo::Options o, std::optional<std::string> flag,
                               std::optional<std::string> file)
    : program_(p) {
    o.active = vegajet::promo::enabled(flag, file);
    if (!o.active) return;
    if (p.cold.empty()) throw std::invalid_argument("promoter: requires AutoCut cold FFNs");
    std::vector<vegajet::promo::Expert> inventory;
    o.layers = 0;
    for (const auto& f : p.cold) {
        o.layers = std::max(o.layers, f.layer + 1);
        uint64_t bytes = 0;
        for (auto id : {f.gate_weight, f.up_weight, f.down_weight}) {
            const auto& w = p.weights.at(id);
            bytes += w.shape[1] * w.shape[2] * sizeof(float);
        }
        for (uint32_t i = 0; i < f.original_ids.size(); ++i) {
            bool hot = std::find(f.cold_ids.begin(), f.cold_ids.end(), i) == f.cold_ids.end();
            inventory.push_back({f.layer, f.original_ids[i], bytes, 0, hot, false});
        }
    }
    promoter_ = std::make_unique<vegajet::promo::HotPromoter>(o, std::move(inventory));
    promoter_->seed([this](const auto& b) { return payload(b); });
}
void AutoCutRuntime::check_program(const AutoCutGraph& p) const {
    if (&p != &program_) throw std::invalid_argument("promoter: different program");
}
uint64_t AutoCutRuntime::begin_step() {
    if (step_ == UINT64_MAX) throw std::overflow_error("promoter: step exhausted");
    return ++step_;
}
vegajet::promo::TransferStage::Batch AutoCutRuntime::route(const ColdFfn& f, const std::vector<uint32_t>& ids,
                                                           uint64_t step) {
    std::vector<uint32_t> semantic;
    semantic.reserve(ids.size());
    for (auto i : ids)
        semantic.push_back(f.original_ids.at(i));
    promoter_->observe(f.layer, semantic, step);
    return promoter_->stage().acquire(f.layer, semantic);
}
void AutoCutRuntime::finish(uint64_t step) {
    if (promoter_) promoter_->rebalance(step, [this](const auto& b) { return payload(b); });
}
std::vector<uint8_t> AutoCutRuntime::payload(const vegajet::promo::PromotionBatch& b) const {
    auto f =
        std::find_if(program_.cold.begin(), program_.cold.end(), [&](const auto& f) { return f.layer == b.layer; });
    if (f == program_.cold.end()) throw std::invalid_argument("promoter: unknown layer");
    auto i = std::find(f->original_ids.begin(), f->original_ids.end(), b.expert);
    if (i == f->original_ids.end()) throw std::invalid_argument("promoter: unknown expert");
    const auto expert = size_t(i - f->original_ids.begin());
    std::vector<uint8_t> out;
    out.reserve(b.bytes);
    for (auto id : {f->gate_weight, f->up_weight, f->down_weight}) {
        const auto& w = program_.weights.at(id);
        size_t n = w.shape[1] * w.shape[2];
        auto bytes = reinterpret_cast<const uint8_t*>(w.f32.data() + expert * n);
        out.insert(out.end(), bytes, bytes + n * sizeof(float));
    }
    return out;
}
} // namespace universal
