// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/moe_lru_sealed.hpp"
#include <memory>
#include <vector>

namespace vegajet::load {
class WeightLoader;
}
namespace vegajet::promo {
struct SlotView {
    uint32_t layer = 0, slot = 0;
    int32_t expert = -1;
    uint64_t generation = 0, bytes = 0;
    bool pending = false;
};
struct PromotionBatch {
    uint32_t layer = 0, expert = 0, slot = 0;
    uint64_t bytes = 0, generation = 0, deadline_step = 0;
    double priority = 0;
    std::vector<SlotView> demotions;
};
// Exclusive owner of its sealed generation ledger. Never expose a mutable
// ledger: dispatch acquisition and refill reservation must share one lock.
// A layer-wide read lease conservatively preserves even layer-stamped snapshots
// while any batch is in flight. Payloads publish only on terminal completion.
class TransferStage {
    struct State;

  public:
    class Batch {
      public:
        Batch() = default;
        ~Batch();
        Batch(Batch&&) noexcept;
        Batch& operator=(Batch&&) noexcept;
        Batch(const Batch&) = delete;
        Batch& operator=(const Batch&) = delete;
        const std::vector<int32_t>& slots() const { return slots_; }
        const std::vector<uint8_t>* data(size_t route) const;
        bool valid() const;

      private:
        friend class TransferStage;
        void release();
        std::shared_ptr<State> state_;
        moeslot::sealed::SlotLedger::Snapshot snapshot_;
        std::vector<int32_t> slots_;
    };
    TransferStage(uint32_t layers, uint32_t slots, uint64_t budget);
    Batch acquire(uint32_t layer, const std::vector<uint32_t>& experts);
    std::vector<SlotView> view() const;
    // All demotions and the target generation are checked before any mutation.
    // Pending bytes count against budget. Zero = stale, busy or over budget.
    uint64_t enqueue(const PromotionBatch&);
    bool complete(uint64_t ticket, std::vector<uint8_t> payload, bool success = true);
    // Reuse VJ-400 demand loading. Copy its borrowed view BEFORE another loader
    // mutation; loader errors retire the reservation only after terminal fetch.
    bool load(const PromotionBatch&, load::WeightLoader&, uint64_t row);
    uint64_t bytes() const;
    bool check_invariants() const;

  private:
    std::shared_ptr<State> state_;
};
} // namespace vegajet::promo
