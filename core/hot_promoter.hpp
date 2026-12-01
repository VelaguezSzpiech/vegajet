// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/promoter_stage.hpp"
#include <functional>
#include <limits>
#include <optional>
#include <string>

namespace vegajet::promo {
// CPU embedding flag argument > VEGAJET_PROMOTER > file setting > off.
// Unknown values fail closed instead of silently enabling an experiment.
bool enabled(std::optional<std::string> flag = {}, std::optional<std::string> file = {},
             const std::function<const char*(const char*)>& env = {});
struct Expert {
    uint32_t layer = 0, expert = 0;
    uint64_t bytes = 0;
    double prior = 0;
    bool initial = false, pinned = false;
};
struct Options {
    bool active = false;
    uint32_t layers = 1, slots_per_layer = 1;
    uint64_t budget_bytes = 0, bytes_per_step = UINT64_MAX;
    uint32_t window = 32, min_residency = 64, max_admits = 4;
    double decay = 0.98, hysteresis = 1.5, min_score = 4;
};
struct Stats {
    uint64_t routes = 0, hits = 0, promotions = 0, demotions = 0, deferred = 0;
};
// Policy calls are externally serialized; TransferStage leases and completion
// calls are thread safe. Original semantic expert IDs are never compacted here.
class HotPromoter {
  public:
    using Fill = std::function<std::vector<uint8_t>(const PromotionBatch&)>;
    HotPromoter(Options, std::vector<Expert> inventory);
    void load_prior(const std::vector<double>&);
    void seed(const Fill&);
    void observe(uint32_t layer, const std::vector<uint32_t>&, uint64_t step);
    std::optional<PromotionBatch> plan(uint64_t step, uint64_t request_end = UINT64_MAX);
    void rebalance(uint64_t step, const Fill&, uint64_t request_end = UINT64_MAX);
    double frequency(uint32_t layer, uint32_t expert, uint64_t step) const;
    const Stats& stats() const { return stats_; }
    TransferStage& stage() { return stage_; }
    const Options& options() const { return options_; }

  private:
    struct Counter {
        double count = 0;
        uint64_t step = 0, born = 0;
        uint32_t streak = 0;
    };
    size_t index(uint32_t layer, uint32_t expert) const;
    double score(size_t i, uint64_t step) const;
    Options options_;
    std::vector<Expert> inventory_;
    std::vector<Counter> counters_;
    TransferStage stage_;
    std::vector<uint64_t> admitted_step_;
    Stats stats_;
    uint64_t step_ = 0, last_window_ = UINT64_MAX, spent_step_ = UINT64_MAX, spent_ = 0;
    uint32_t admits_ = 0;
};
} // namespace vegajet::promo
