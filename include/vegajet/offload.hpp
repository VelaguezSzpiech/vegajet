// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vegajet/transport.hpp"
#include <cstddef>
#include <cstdint>

namespace vegajet::cut {
// Draft VJ-208 adapter contract. No CPU/KFD/NVMe backend is implemented here.
struct RingConfig {
    size_t slot_count = 0;
    uint64_t slot_bytes = 0, alignment_bytes = 1;
};
struct Slot {
    size_t index = 0;
    uint64_t generation = 0; // zero invalid; changes on reacquisition, rejects stale leases
    uint64_t issuer = 0;     // nonzero backend identity; rejects cross-instance leases
};
struct Acquisition {
    Slot slot;
    status::Error error;
};
struct ExpertId {
    uint32_t layer = 0, expert = 0;
};
struct MatrixView {
    const void* data = nullptr; // borrowed host weights, never owned by the backend
    uint64_t bytes = 0, rows = 0, cols = 0;
    transport::DType dtype = transport::DType::Q4_K;
};
// Revision-3 proposal: optional borrowed, contiguous F32 expert bias vectors.
// Absent iff data == nullptr and bytes == elements == 0; otherwise exact F/F/D
// elements and sufficient bytes are required. Lifetime matches matrix weights.
struct BiasView {
    const void* data = nullptr;
    uint64_t bytes = 0, elements = 0;
    transport::DType dtype = transport::DType::F32;
};
enum class ActivationKind : uint8_t { SwiGLU, GptOss };
struct ActivationDesc {
    ActivationKind kind = ActivationKind::SwiGLU;
    // Used only by GptOss: finite, strictly positive alpha and clamp limit.
    float alpha = 1.702f, limit = 7.0f;
};
struct WeightsView {
    MatrixView gate, up, down; // [F,D], [F,D], [D,F]; keep first for old aggregates
    BiasView gate_bias{}, up_bias{}, down_bias{};
    ActivationDesc activation{};
};
// Add gate/up biases AFTER projection, BEFORE activation. SwiGLU is unchanged.
// GptOss: g=min(g,limit), u=clamp(u,-limit,limit),
// h=g*sigmoid(alpha*g)*(u+1). Gate has NO lower clamp.
// Return down*h + down_bias BEFORE the caller applies the routing probability.
// Missing biases perform no additions (including no +0). Unknown activation or
// unsupported bias dtype is Unsupported; malformed views/parameters InvalidInput.
// fill must reject unsupported features, never silently ignore them.
struct Compute {
    transport::DeviceBuffer inputs, outputs; // one hidden-width vector each
    uint64_t hidden_elements = 0;
};
// Capabilities the caller must not infer from a modelling plan. A backend is
// "qualified on real hardware" only when it sets both:
//  - real_registration: the pinned slot arena is registered with the device ONCE
//    (re-exported as DeviceBuffer::RegisteredHandle) and unregistered after drain.
//  - sdma_return_path: compute results that leave to a device replay buffer are
//    returned by a device transfer engine (DMA) whose completion is awaited before
//    the slot is reused. Host memcpy, even into a host-mapped device buffer, is not
//    this (DeviceBuffer::host_device with a VirtualAddress never sets it).
// Callers use this to gate "measured on hardware" claims; nothing here asserts a
// bandwidth by itself. Field additions are append-only in this contract.
struct Qualifiers {
    bool real_registration = false;
    bool sdma_return_path = false;
};
// Allocate/register slot_count slots of slot_bytes ONCE at backend creation.
// Both values must be nonzero; reject overflow/alignment/pinning failures.
// Config is immutable: no ring growth, replacement or pageable fallback on exhaustion.
// Lifecycle: Free -> Acquired -> Filled -> InFlight -> Completed/Failed -> Free.
// acquire_slot never blocks: Busy means no slot and no state change.
// fill records borrowed weights + expert identity (not a copy of the full weights).
// Weight views remain alive/immutable until release. A failed fill leaves Acquired.
// compute accepts Filled only; rejection leaves Filled, success issues a ticket.
// inputs/outputs stay alive and inputs immutable until terminal wait; no aliasing.
// Output is unweighted SwiGLU FFN, not a routed-expert sum; caller combines results.
// Pending/timeout retains the slot. Failed completion permits explicit release;
// output is invalid on failure. release rejects InFlight (Busy), foreign/stale
// leases (InvalidInput); it also permits abandoning Acquired/Filled leases.
// Before releasing completed slots, caller must finish any downstream transport
// reading their data. Tickets have Transport's issuer-local/wait semantics but
// are waited on THIS backend, never passed to an unrelated Transport instance.
// Calls are externally serialized/non-reentrant; drain and release before destruction.
class OffloadBackend {
  public:
    virtual ~OffloadBackend() = default;
    virtual RingConfig config() const = 0;
    virtual Qualifiers qualifiers() const { return {}; } // not qualified unless a backend says so
    virtual Acquisition acquire_slot() = 0;
    virtual status::Error fill(Slot slot, ExpertId expert, const WeightsView& weights) = 0;
    virtual transport::Submission compute(Slot slot, const Compute& request) = 0;
    virtual transport::WaitStatus wait(transport::Ticket ticket, transport::Timeout timeout) = 0;
    virtual status::Error release(Slot slot) = 0;
};
} // namespace vegajet::cut
