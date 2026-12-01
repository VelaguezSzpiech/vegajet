// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/capacity_plan.hpp"
#include "core/weight_loader.hpp"
#include "vegajet/offload.hpp"
#include <memory>
#include <vector>

namespace vegajet::offload {
// Explicit expert -> fixed loader row mapping. One row holds gate[F,D], up[F,D],
// down[D,F] as contiguous F32, i.e. exactly 3*F*D*4 bytes; the loader row size
// must match that byte count.
struct ExpertRow {
    cut::ExpertId id;
    uint64_t row = 0;
};
struct DdrStats {
    uint64_t ddr_resident_bytes = 0, ddr_fills = 0, disk_fills = 0;
    uint64_t submitted = 0, completed = 0, failed = 0;
    uint64_t input_bytes = 0, output_bytes = 0, weight_bytes = 0;
    size_t in_flight = 0, peak_in_flight = 0;
    load::LoadStats loader;
};
// CPU-only F32 unbiased SwiGLU (gate/up/down contiguous row-major matrices).
// This consumes an accepted exact-byte capacity plan and explicit expert->file
// rows. VRAM experts are refused, DDR experts are preloaded once into an owned
// host arena bounded by plan.ddr_bytes, disk experts keep a bounded loader lease
// until release. It does NOT decode packed weights.
// fill implements the frozen borrowed-WeightsView contract; fill_from_loader is
// the serving adapter helper, using owned DDR or leased disk views instead of
// requiring a model-sized caller weight binding. No SDK/header change is needed.
// One fixed worker; fixed pinned scratch/queue slots. Calls may be concurrent,
// but callers still own borrowed weights/input/output until terminal wait and
// must not access the same output concurrently. Drain work before destruction.
class DdrBackend final : public cut::OffloadBackend {
  public:
    DdrBackend(const planning::CapacityPlan&, const std::vector<ExpertRow>&, std::unique_ptr<load::WeightLoader>,
               uint64_t hidden, uint64_t intermediate, cut::RingConfig config);
    ~DdrBackend() override;
    cut::RingConfig config() const override;
    cut::Acquisition acquire_slot() override;
    status::Error fill(cut::Slot, cut::ExpertId, const cut::WeightsView&) override;
    status::Error fill_from_loader(cut::Slot, cut::ExpertId);
    transport::Submission compute(cut::Slot, const cut::Compute&) override;
    transport::WaitStatus wait(transport::Ticket, transport::Timeout) override;
    status::Error release(cut::Slot) override;
    DdrStats stats() const;
    // Test hook: while held, submitted computes stay in flight (deterministic Busy/Pending checks).
    void hold_compute(bool on);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace vegajet::offload
