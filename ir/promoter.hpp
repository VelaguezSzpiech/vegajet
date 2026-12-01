// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hot_promoter.hpp"
#include "ir/autocut.hpp"

namespace universal {
// CPU reference adapter; the program must outlive this object and stay immutable.
// This is not GPU residency or an asynchronous GPU performance claim. Callers
// serialize executions; TransferStage independently supports concurrent batches.
class AutoCutRuntime {
  public:
    AutoCutRuntime(const AutoCutGraph&, vegajet::promo::Options = {}, std::optional<std::string> flag = {},
                   std::optional<std::string> file = {});
    bool active() const { return bool(promoter_); }
    void check_program(const AutoCutGraph&) const;
    uint64_t begin_step();
    vegajet::promo::TransferStage::Batch route(const ColdFfn&, const std::vector<uint32_t>&, uint64_t step);
    void finish(uint64_t step);
    vegajet::promo::HotPromoter* promoter() { return promoter_.get(); }

  private:
    std::vector<uint8_t> payload(const vegajet::promo::PromotionBatch&) const;
    const AutoCutGraph& program_;
    std::unique_ptr<vegajet::promo::HotPromoter> promoter_;
    uint64_t step_ = 0;
};
} // namespace universal
