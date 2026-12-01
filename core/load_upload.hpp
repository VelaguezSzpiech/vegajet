// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/weight_loader.hpp"
#include "vegajet/transport.hpp"
#include <mutex>

namespace vegajet::load {
struct UploadLease {
    size_t index = 0;
    uint64_t generation = 0, issuer = 0;
};
struct UploadSubmission {
    UploadLease lease;
    status::Error error;
};
struct UploadStats {
    uint64_t submitted = 0, completed = 0, failed = 0;
    uint64_t submitted_bytes = 0, completed_bytes = 0, failed_bytes = 0;
    uint64_t rejected = 0;
    size_t in_flight = 0, peak_in_flight = 0;
};
// Thread-safe owner of loader + injectable device-upload Transport. It submits
// H2D copies (H2H for an explicitly host destination); no device registration is
// implied by mlock or io_uring registration. A real adapter must register host
// buffers itself. Transport calls are serialized, including waits.
// Host row leases survive Pending/timeouts and wait exceptions. Only terminal
// wait releases host storage; explicit release then recycles the upload token.
// Destroying the queue drains accepted uploads before destroying its loader.
class UploadQueue {
  public:
    UploadQueue(std::unique_ptr<WeightLoader>, std::unique_ptr<transport::Transport>, size_t capacity);
    ~UploadQueue();
    UploadSubmission submit(uint64_t row, transport::DeviceBuffer destination);
    transport::WaitStatus wait(UploadLease, transport::Timeout);
    status::Error release(UploadLease);
    UploadStats stats() const;
    LoadStats load_stats() const;

  private:
    enum class State { Free, InFlight, Terminal };
    struct Entry {
        State state = State::Free;
        uint64_t generation = 0;
        RowLease row;
        transport::Ticket ticket;
        transport::WaitStatus result;
    };
    std::unique_ptr<WeightLoader> loader_;
    std::unique_ptr<transport::Transport> device_;
    std::vector<Entry> entries_;
    mutable std::mutex mutex_;
    uint64_t generation_ = 0;
    const uint64_t issuer_;
    UploadStats stats_;
    Entry* entry(UploadLease);
    transport::WaitStatus wait_locked(Entry&, transport::Timeout);
};
} // namespace vegajet::load
