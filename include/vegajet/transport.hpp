// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vegajet/error.hpp"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <variant>

namespace vegajet::transport {
// Draft C++ source contract, not a wire/SDK ABI. Enum additions are append-only.
enum class Kind { None, Bar0P2p, Sdma, UserptrStaging, Xgmi, Loopback, Tcp, Roce };
enum class DType { F32, F16, BF16, I8, U8, Q8_0, Q4_K, MXFP4, Q4_0, U32 };
enum class AddressKind { VirtualAddress, RegisteredHandle };
inline constexpr int32_t host_device = -1;
struct DeviceBuffer {
    int32_t device_index = host_device; // local device ordinal, NOT a rank or KFD id
    uint64_t address = 0; // VA or opaque registration handle, selected by address_kind
    uint64_t bytes = 0; // accessible extent, including packed block metadata
    DType dtype = DType::U8;
    uint64_t alignment_bytes = 1; // guaranteed power-of-two alignment
    AddressKind address_kind = AddressKind::VirtualAddress;
};
enum class CopyKind { H2D, D2H, D2D, Peer, H2H };
struct Copy {
    DeviceBuffer source, destination;
    uint64_t source_offset_bytes = 0, destination_offset_bytes = 0, bytes = 0;
    CopyKind kind = CopyKind::D2D;
    uint32_t source_rank = 0, destination_rank = 0; // communicator-local ranks
};
enum class Reduction { Sum };
struct AllReduce {
    DeviceBuffer buffer; // in-place; dtype comes from buffer, not an implicit FP32 cast
    uint64_t offset_bytes = 0, count_elements = 0;
    Reduction reduction = Reduction::Sum;
};
using Operation = std::variant<Copy, AllReduce>;
struct Ticket {
    uint64_t value = 0; // zero is invalid; nonzero identity is issuer-local, never reused
    uint64_t issuer = 0; // nonzero live-instance identity; reject cross-instance tickets
};
struct Submission { Ticket ticket; status::Error error; };
enum class Completion { Complete, Pending, Failed };
struct WaitStatus { Completion completion = Completion::Pending; status::Error error; };
using Timeout = std::chrono::nanoseconds; // zero polls; max() waits indefinitely
struct Capabilities {
    bool peer_access = false, userptr = false, xgmi = false;
};
// One instance per rank/communicator. Calls are externally serialized, non-reentrant.
// Storage/registrations are borrowed through terminal wait, including failed work.
// submit copies the descriptor, never waits for completion; rejection returns an
// invalid ticket + error and performs no work. Queue saturation returns Busy.
// wait drives progress: timeout returns Pending + Timeout, NOT cancellation.
// Terminal waits are repeatable until issuer destruction; foreign/invalid tickets
// return Failed + InvalidInput. Complete implies visibility to the destination.
// Caller drains work before destruction. No implicit transport fallback.
class Transport {
public:
    virtual ~Transport() = default;
    virtual Kind kind() const = 0;
    virtual size_t rank_count() const = 0;
    // Directional query for this rank's local device pair; false includes unknown.
    virtual Capabilities capabilities(int32_t source_device, int32_t destination_device) const = 0;
    virtual Submission submit(const Operation& op) = 0;
    virtual WaitStatus wait(Ticket ticket, Timeout timeout) = 0;
};
} // namespace vegajet::transport
namespace vegajet {
// Source aliases only; one interface/type, not a second transport implementation.
using Transport = transport::Transport;
using TransportKind = transport::Kind;
} // namespace vegajet
