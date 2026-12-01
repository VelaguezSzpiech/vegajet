// SPDX-License-Identifier: AGPL-3.0-only
// RoCEv2 stage link (VJ-401): the VJ-311 frame/ring/ticket face carried over a reliable-connected
// verb queue pair instead of a TCP socket, with the verbs calls injected through roce::Verbs.
//
// Two planes, on purpose:
//   * data plane -- frames travel as RDMA SEND into the peer's posted receive ring, and the
//     contract Copy face travels as single-sided RDMA WRITE into the peer's registered buffer.
//     Nothing in this plane is emulated; a zero-copy WRITE costs one CQ poll, not a round trip.
//   * control plane -- one TCP socket exchanges the QP parameters (QPN, PSN, GID, MTU) and the
//     registration table at start(), and then carries the small ACK/NACK that makes a SEND
//     ticket mean "the peer has the frame", which is the contract. That ACK is why the pipeline
//     face is lower-throughput than the WRITE face; the collective path uses write_remote() and
//     never pays it.
//
// Refusals, not fallbacks: a missing libibverbs, no RDMA device, no RoCEv2 GID or a peer MTU
// mismatch each fail start() with a VJ-E code instead of silently using something else.
#pragma once

#include "core/transport/tcp_transport.hpp"
#include "core/transport/verbs.hpp"

#include <memory>
#include <string>

namespace vegajet::transport::pp {

inline constexpr uint32_t kRoceMaxRingFrames = 64; // same ceiling as the TCP ring

struct RoceConfig {
    // Control plane (QP parameter exchange + ACK/NACK).
    Role role = Role::Connect;
    std::string host = "127.0.0.1";
    uint16_t port = 0; // Listen: 0 binds an ephemeral port (local_port()); Connect: peer port
    int connect_timeout_ms = 5000;
    // Data plane.
    std::string device; // empty: the provider must list exactly one device
    int gid_index = -1; // -1: first RoCEv2 entry in the port GID table
    uint8_t ib_port = 1;
    uint32_t mtu = 1024; // path MTU in bytes (256/512/1024/2048/4096); must equal the peer's
    uint32_t traffic_class = 0;
    uint32_t qp_depth = 64;              // posted RECVs; must be >= ring_frames
    uint32_t ring_frames = 8;            // unacknowledged outbound frames before send() returns Busy
    uint32_t max_frame_bytes = 1u << 20; // registered extent per slot: a frame must fit
    uint32_t stage = 0;
    uint32_t peer_stage = 1;
    uint32_t epoch = 1;
    std::shared_ptr<roce::Verbs> verbs; // injected; null = dlopen libibverbs
};

// What the refusal paths resolved and what the registration cache did. Kept out of LinkStats so
// the wire-facing numbers stay comparable across backends.
struct RoceStats {
    std::string device, gid;
    uint32_t gid_index = 0, qpn = 0, peer_qpn = 0, mtu = 0;
    uint64_t qp_transitions = 0;
    uint64_t mr_entries = 0, mr_registrations = 0, mr_hits = 0;
    uint64_t rnr_errors = 0; // SEND completions that failed on an empty peer receive queue
};

class RoceTransport final : public Link {
  public:
    explicit RoceTransport(RoceConfig cfg);
    ~RoceTransport() override;
    RoceTransport(const RoceTransport&) = delete;
    RoceTransport& operator=(const RoceTransport&) = delete;

    // Device -> GID -> PD/CQ/QP -> control handshake -> RTR -> RTS -> receive ring.
    // Every refusal carries a VJ-E code (VJ-E0049..VJ-E0052). Blocks until the peer's control
    // handshake arrives, so launch both ranks concurrently. One start() per instance.
    status::Error start();
    void stop();
    uint16_t local_port() const;

    Kind kind() const override { return Kind::Roce; }
    size_t rank_count() const override { return 2; }
    Capabilities capabilities(int32_t source_device, int32_t destination_device) const override;
    Submission submit(const Operation& op) override;
    WaitStatus wait(Ticket ticket, Timeout timeout) override;
    Submission send(Frame frame) override;
    WaitStatus poll(Frame& out, Timeout timeout) override;
    LinkStats stats() const override;
    uint32_t stage() const override { return cfg_.stage; }
    bool connected() const override;
    status::Error register_buffer(uint64_t handle, void* ptr, uint64_t bytes, DType dtype) override;
    void corrupt_next_frame_for_test() override;

    // Single-sided RDMA WRITE from this endpoint's registration into the peer's. Returns a ticket
    // that completes on the local CQ completion of the WRITE (the RC acknowledgment, so the bytes
    // are visible to the destination). This is the collective/data-plane entry point.
    Submission write_remote(uint64_t remote_handle, uint64_t remote_offset, uint64_t local_handle,
                            uint64_t local_offset, uint64_t bytes);

    RoceStats roce_stats() const;

  private:
    struct Impl;
    RoceConfig cfg_;
    std::unique_ptr<Impl> impl_;
};

} // namespace vegajet::transport::pp
