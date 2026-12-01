// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/offload/cold_executor.hpp"
#include "vegajet/offload.hpp"
#include <functional>
#include <memory>

namespace vegajet::offload {
// Fixed mlock-backed activation slots; one FIFO worker runs the existing FFN.
// Calls are internally synchronized (stronger than the public contract).
class CpuRingBackend final : public cut::OffloadBackend {
public:
    struct Hooks {
        // Optional registration of the complete pinned arena, once before work.
        // False/throw must roll back any partial registration itself. Unregister
        // must not throw, and runs after the worker drains, before munlock.
        std::function<bool(void*, size_t)> register_arena;
        std::function<void(void*, size_t)> unregister_arena;
        // Synchronous completion seam, NOT just enqueue: true means destination
        // visibility. False/throw terminally fails the ticket; no automatic retry.
        // Every return/throw must retire outstanding accesses to the source.
        // Called on the FIFO worker; must not re-enter this backend. Source is a
        // pinned slot, valid until release. Default is host-to-host memcpy only.
        std::function<bool(const float*, size_t, const transport::DeviceBuffer&)> return_copy;
    };
    explicit CpuRingBackend(cut::RingConfig config,
                            cold::Isa isa = cold::Isa::Auto);
    CpuRingBackend(cut::RingConfig config, cold::Isa isa, Hooks hooks);
    ~CpuRingBackend() override;
    CpuRingBackend(const CpuRingBackend&) = delete;
    CpuRingBackend& operator=(const CpuRingBackend&) = delete;
    cut::RingConfig config() const override;
    cut::Acquisition acquire_slot() override;
    status::Error fill(cut::Slot, cut::ExpertId, const cut::WeightsView&) override;
    transport::Submission compute(cut::Slot, const cut::Compute&) override;
    transport::WaitStatus wait(transport::Ticket, transport::Timeout) override;
    status::Error release(cut::Slot) override;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace vegajet::offload
