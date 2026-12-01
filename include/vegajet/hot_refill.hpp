// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vegajet::promo {

// Configuration for the GPU DMA/Repack hot-expert refill bridge (VJ-306).
struct HotRefillConfig {
    uint32_t n_layers = 1;
    uint32_t n_experts = 1;
    uint32_t slots_per_layer = 1;
    uint64_t slot_bytes = 0;            // bytes per expert slot payload (> 0)
    uint64_t budget_bytes = 0;          // 0 => n_layers * slots_per_layer * slot_bytes
    uint64_t bytes_per_step = UINT64_MAX;
    uint32_t max_swaps_per_step = 4;    // global swap cap per step
    uint32_t max_swaps_per_layer = 1;   // per-layer swap cap per step
    uint32_t window = 1;                // evaluation cadence in steps (>= 1)
    uint32_t min_residency = 16;        // minimum steps before a resident slot can be evicted
    uint32_t min_streak = 2;            // consecutive eligible evaluations before promotion
    double decay = 0.98;                // per-step EWMA decay in (0, 1)
    double hysteresis = 1.5;            // candidate score must exceed hysteresis * victim_score (> 1.0)
    double min_score = 2.0;             // minimum decayed score before admission
    bool active = true;                 // false => zero swaps
};

struct RefillOpRequest {
    uint32_t layer = 0;
    uint32_t expert = 0;
    uint32_t slot = 0;
    int32_t evicted_expert = -1;
    uint64_t generation = 0;            // ledger generation stamped at begin_refill()
    uint64_t ticket = 0;                // unique ledger ticket
    uint64_t bytes = 0;
};

struct RepackResult {
    bool ok = false;
    uint64_t dst_addr = 0;              // device/staging address produced by repack
    uint64_t bytes = 0;                 // must match request.bytes on success
    std::string error;
};

struct DmaCopyRequest {
    uint32_t layer = 0;
    uint32_t expert = 0;
    uint32_t slot = 0;
    uint64_t generation = 0;
    uint64_t ticket = 0;
    uint64_t src_addr = 0;
    uint64_t bytes = 0;
};

struct DmaCopyResult {
    bool ok = false;
    uint64_t generation = 0;            // generation observed at DMA completion; must match request.generation
    std::string error;
};

using RepackFn = std::function<RepackResult(const RefillOpRequest&)>;
using DmaCopyFn = std::function<DmaCopyResult(const DmaCopyRequest&)>;

struct RefillSwapEvent {
    uint32_t layer = 0;
    uint32_t expert = 0;
    uint32_t slot = 0;
    int32_t evicted_expert = -1;
    uint64_t generation = 0;
    uint64_t ticket = 0;
    uint64_t bytes = 0;
    bool committed = false;
    bool stale_rejected = false;
    std::string reason;
};

struct RefillStats {
    uint64_t observations = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t swaps_attempted = 0;
    uint64_t swaps_committed = 0;
    uint64_t swaps_failed = 0;
    uint64_t stale_rejections = 0;
    uint64_t evictions = 0;
    uint64_t deferred_by_lease = 0;
    uint64_t bytes_copied = 0;
};

// Bridges hot-expert promotion policy and the generation-stamped SlotLedger to
// injectable GPU repack and DMA copy callbacks. Active read Leases block slot
// mutation on their layer, and DMA completion verifies both the ledger ticket and
// generation before exposing the swapped expert as ready.
class HotRefillBridge {
public:
    class Lease {
    public:
        Lease() = default;
        ~Lease();
        Lease(Lease&&) noexcept;
        Lease& operator=(Lease&&) noexcept;
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;

        bool valid() const;
        uint32_t layer() const { return layer_; }
        uint64_t generation() const { return generation_; }
        const std::vector<int32_t>& slots() const { return slots_; }

    private:
        friend class HotRefillBridge;
        struct State;
        void release();
        std::shared_ptr<State> state_;
        uint32_t layer_ = 0;
        uint64_t generation_ = 0;
        std::vector<uint32_t> ready_slots_;
        std::vector<int32_t> slots_;
    };

    HotRefillBridge(HotRefillConfig cfg, RepackFn repack_fn, DmaCopyFn dma_fn);
    ~HotRefillBridge();
    HotRefillBridge(HotRefillBridge&&) noexcept;
    HotRefillBridge& operator=(HotRefillBridge&&) noexcept;
    HotRefillBridge(const HotRefillBridge&) = delete;
    HotRefillBridge& operator=(const HotRefillBridge&) = delete;

    // Seed an initial resident expert into an empty slot (does not count as a runtime swap).
    bool seed(uint32_t layer, uint32_t slot, uint32_t expert);
    void pin(uint32_t layer, uint32_t expert);
    void unpin(uint32_t layer, uint32_t expert);

    // Record routed expert observations for `layer` at non-decreasing `step`.
    void observe(uint32_t layer, const std::vector<uint32_t>& experts, uint64_t step);

    // Acquire a generation-checked read lease for `experts` on `layer`.
    // While any Lease is alive on `layer`, plan_and_refill() will not evict or overwrite its slots.
    Lease acquire_lease(uint32_t layer, const std::vector<uint32_t>& experts) const;

    // Plan and execute hot-expert swaps up to max_swaps_per_step & bytes_per_step.
    std::vector<RefillSwapEvent> plan_and_refill(uint64_t step);

    // Force-evict a slot (bumping the layer generation); any in-flight or stale lease becomes invalid.
    bool invalidate_slot(uint32_t layer, uint32_t slot);

    uint64_t generation(uint32_t layer) const;
    int32_t slot_of(uint32_t layer, uint32_t expert) const;
    int32_t expert_at(uint32_t layer, uint32_t slot) const;
    std::vector<int32_t> slot_table(uint32_t layer) const;
    double score(uint32_t layer, uint32_t expert, uint64_t step) const;
    const HotRefillConfig& config() const;
    const RefillStats& stats() const;
    uint64_t resident_bytes() const;
    bool check_invariants() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vegajet::promo

namespace vegajet {
using promo::DmaCopyFn;
using promo::DmaCopyRequest;
using promo::DmaCopyResult;
using promo::HotRefillBridge;
using promo::HotRefillConfig;
using promo::RefillOpRequest;
using promo::RefillStats;
using promo::RefillSwapEvent;
using promo::RepackFn;
using promo::RepackResult;
} // namespace vegajet
