// SPDX-License-Identifier: AGPL-3.0-only
#include "core/promoter_stage.hpp"
#include "core/weight_loader.hpp"
#include <algorithm>
#include <mutex>
#include <set>
#include <stdexcept>

namespace vegajet::promo {
struct TransferStage::State {
    struct Slot {
        uint64_t bytes = 0, ticket = 0;
        std::vector<uint8_t> data;
    };
    mutable std::mutex mutex;
    moeslot::sealed::SlotLedger ledger;
    std::vector<std::vector<Slot>> slots;
    std::vector<uint64_t> readers;
    uint64_t used = 0, budget;
    State(uint32_t layers, uint32_t count, uint64_t cap)
        : ledger(layers, count), slots(layers, std::vector<Slot>(count)), readers(layers), budget(cap) {}
};
TransferStage::TransferStage(uint32_t layers, uint32_t slots, uint64_t budget)
    : state_(std::make_shared<State>(layers, slots, budget)) {
    if (!layers || !slots) throw std::invalid_argument("promoter stage: empty dimensions");
}
TransferStage::Batch::~Batch() {
    release();
}
TransferStage::Batch::Batch(Batch&& other) noexcept {
    *this = std::move(other);
}
TransferStage::Batch& TransferStage::Batch::operator=(Batch&& other) noexcept {
    if (this != &other) {
        release();
        state_ = std::move(other.state_);
        snapshot_ = std::move(other.snapshot_);
        slots_ = std::move(other.slots_);
    }
    return *this;
}
void TransferStage::Batch::release() {
    if (!state_) return;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        --state_->readers[snapshot_.layer];
    }
    state_.reset();
}
bool TransferStage::Batch::valid() const {
    if (!state_) return false;
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->ledger.validate_snapshot(snapshot_);
}
const std::vector<uint8_t>* TransferStage::Batch::data(size_t route) const {
    const auto slot = slots_.at(route);
    // The read lease, not the temporary mutex, protects the returned payload.
    if (!state_ || slot < 0) return nullptr;
    return &state_->slots[snapshot_.layer][size_t(slot)].data;
}
TransferStage::Batch TransferStage::acquire(uint32_t layer, const std::vector<uint32_t>& experts) {
    auto s = state_;
    std::lock_guard<std::mutex> lock(s->mutex);
    if (layer >= s->ledger.layers()) throw std::out_of_range("promoter stage: layer");
    Batch out;
    out.slots_.assign(experts.size(), -1);
    // Do not stamp a layer snapshot across a terminal failed refill (eviction).
    for (uint32_t slot = 0; slot < s->ledger.slots(); ++slot)
        if (s->ledger.pending(layer, slot)) return out;
    std::vector<uint32_t> ready;
    for (size_t r = 0; r < experts.size(); ++r)
        for (uint32_t slot = 0; slot < s->ledger.slots(); ++slot)
            if (s->ledger.ready(layer, slot) && s->ledger.expert(layer, slot) == int64_t(experts[r])) {
                out.slots_[r] = int32_t(slot);
                ready.push_back(slot);
                break;
            }
    if (!s->ledger.snapshot(layer, ready, &out.snapshot_)) throw std::logic_error("promoter stage: snapshot");
    ++s->readers[layer];
    out.state_ = s;
    return out;
}
std::vector<SlotView> TransferStage::view() const {
    auto s = state_;
    std::lock_guard<std::mutex> lock(s->mutex);
    std::vector<SlotView> out;
    for (uint32_t l = 0; l < s->ledger.layers(); ++l)
        for (uint32_t i = 0; i < s->ledger.slots(); ++i)
            out.push_back(
                {l, i, s->ledger.expert(l, i), s->ledger.generation(l), s->slots[l][i].bytes, s->ledger.pending(l, i)});
    return out;
}
uint64_t TransferStage::enqueue(const PromotionBatch& p) {
    auto s = state_;
    std::lock_guard<std::mutex> lock(s->mutex);
    if (p.layer >= s->ledger.layers() || p.slot >= s->ledger.slots() || !p.bytes || p.expert > uint32_t(INT32_MAX) ||
        p.generation != s->ledger.generation(p.layer) || s->readers[p.layer] || s->ledger.pending(p.layer, p.slot))
        return 0;
    for (uint32_t i = 0; i < s->ledger.slots(); ++i)
        if (s->ledger.expert(p.layer, i) == int32_t(p.expert)) return 0;
    std::set<std::pair<uint32_t, uint32_t>> drop{{p.layer, p.slot}};
    uint64_t released = s->slots[p.layer][p.slot].bytes;
    for (const auto& v : p.demotions) {
        if (v.layer >= s->ledger.layers() || v.slot >= s->ledger.slots() ||
            v.generation != s->ledger.generation(v.layer) || s->readers[v.layer] || v.pending ||
            s->ledger.pending(v.layer, v.slot) || v.expert != s->ledger.expert(v.layer, v.slot) ||
            v.bytes != s->slots[v.layer][v.slot].bytes || !drop.emplace(v.layer, v.slot).second)
            return 0;
        released += v.bytes;
    }
    const uint64_t retained = s->used - released;
    if (retained > s->budget || p.bytes > s->budget - retained) return 0;
    // No downstream work has started yet. All slots are unused and all stale
    // checks have passed. Publish invalidations before allowing any refill.
    for (auto [l, i] : drop) {
        s->ledger.evict(l, i);
        s->slots[l][i] = {};
    }
    const auto ticket = s->ledger.begin_refill(p.layer, p.expert, p.slot);
    if (!ticket) throw std::logic_error("promoter stage: validated refill refused");
    s->slots[p.layer][p.slot].bytes = p.bytes;
    s->slots[p.layer][p.slot].ticket = ticket;
    s->used = retained + p.bytes;
    return ticket;
}
bool TransferStage::complete(uint64_t ticket, std::vector<uint8_t> payload, bool success) {
    auto s = state_;
    std::lock_guard<std::mutex> lock(s->mutex);
    if (!ticket) return false;
    for (uint32_t l = 0; l < s->ledger.layers(); ++l)
        for (uint32_t i = 0; i < s->ledger.slots(); ++i) {
            auto& slot = s->slots[l][i];
            if (slot.ticket != ticket || !s->ledger.pending(l, i)) continue;
            if (!success || payload.size() != slot.bytes) {
                s->used -= slot.bytes;
                s->ledger.evict(l, i);
                slot = {};
                return false;
            }
            slot.data = std::move(payload);
            return s->ledger.complete_refill(ticket);
        }
    return false;
}
bool TransferStage::load(const PromotionBatch& p, load::WeightLoader& loader, uint64_t row) {
    auto ticket = enqueue(p);
    if (!ticket) return false;
    try {
        auto view = loader.fetch(row);
        if (view.bytes != p.bytes) return complete(ticket, {}, false);
        return complete(ticket, std::vector<uint8_t>(view.data, view.data + view.bytes));
    } catch (...) {
        complete(ticket, {}, false);
        throw;
    }
}
uint64_t TransferStage::bytes() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->used;
}
bool TransferStage::check_invariants() const {
    auto s = state_;
    std::lock_guard<std::mutex> lock(s->mutex);
    uint64_t total = 0;
    for (uint32_t l = 0; l < s->ledger.layers(); ++l) {
        std::set<int32_t> seen;
        for (uint32_t i = 0; i < s->ledger.slots(); ++i) {
            auto e = s->ledger.expert(l, i);
            const auto& slot = s->slots[l][i];
            if (slot.bytes > s->budget - total) return false;
            total += slot.bytes;
            if (e < 0) {
                if (slot.bytes || !slot.data.empty()) return false;
                continue;
            }
            if (!seen.insert(e).second || !slot.bytes) return false;
            if (s->ledger.pending(l, i)) {
                if (!slot.data.empty()) return false;
            } else if (!s->ledger.ready(l, i) || slot.data.size() != slot.bytes)
                return false;
        }
    }
    return total == s->used && total <= s->budget;
}
} // namespace vegajet::promo
