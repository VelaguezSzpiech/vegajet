// SPDX-License-Identifier: AGPL-3.0-only
// Pipeline-parallel (VJ-311) wire: a 64 B framed message format plus a TCP link endpoint.
//
// One frame per stage boundary per micro-batch: the payload is the hidden state (or a
// registered-buffer slice for the contract Copy face). The header carries magic, version,
// kind, dtype, stage/epoch/seq, tensor id, step and token index, and a CRC-32C over header
// and payload. Frames are length-prefixed implicitly by the header's byte count.
//
// The link is *emulated*: every frame is delayed by the LinkModel (one-way latency plus a
// token-bucket serialization term at the configured bandwidth). That is how a 10GbE hop is
// reproduced on a loopback CPU box, and it is the same model the in-memory link uses, so
// both implementations pass one conformance suite.
//
// Tickets follow the frozen transport contract: submit never blocks, wait drives progress,
// zero timeout polls, max() waits indefinitely, negative durations are InvalidInput, and
// foreign/zero tickets fail with InvalidInput. Complete means the frame is visible to the
// destination (its inbound queue, or its registered buffer for Copy). There is no reconnect
// or resync path: a CRC failure fails that frame and is counted.
#pragma once

#include "vegajet/error.hpp"
#include "vegajet/transport.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vegajet::transport::pp {

using Clock = std::chrono::steady_clock;

inline constexpr uint32_t kFrameMagic = 0x50504a56u; // 'VJPP' little-endian
inline constexpr uint16_t kFrameVersion = 1;
inline constexpr size_t kFrameHeaderBytes = 64;
inline constexpr uint64_t kMaxFrameBytes = 16ull << 20; // 16 MiB per frame
inline constexpr uint32_t kMaxRingFrames = 64;
inline constexpr double kDefaultBandwidthGbit = 10.0; // 10GbE
inline constexpr double kDefaultLatencyUs = 50.0;

enum class FrameKind : uint32_t {
    Hidden = 0,    // stage -> stage activation for a micro-batch
    Logits = 1,    // last stage output
    Control = 2,   // handshake / end of stream
    Heartbeat = 3, // liveness, no payload
    Ack = 4,       // internal: the frame with this seq reached the destination
    Nack = 5,      // internal: CRC failure or an unregistered destination handle
    Tensor = 6,    // registered-buffer copy (contract Copy face)
};
const char* frame_kind_name(FrameKind k);

inline constexpr uint32_t kFlagEos = 1u;   // Control: end of stream
inline constexpr uint32_t kFlagHello = 2u; // Control: registration-table exchange

struct Frame {
    FrameKind kind = FrameKind::Hidden;
    DType dtype = DType::F32;
    uint32_t stage = 0; // sending stage
    uint32_t epoch = 1;
    uint32_t seq = 0; // per-endpoint, starts at 1
    uint32_t flags = 0;
    uint64_t tensor_id = 0;   // pipeline: batch/request id; Copy: destination registration handle
    uint64_t step = 0;        // decode step / prefill chunk index; Copy: destination byte offset
    uint64_t token_index = 0; // first token of this micro-batch
    std::vector<uint8_t> payload;
};

// CRC-32C (Castagnoli, reflected, init/xor 0xFFFFFFFF).
uint32_t crc32c(const void* data, size_t bytes);

// Wire encoding: 64 B header (little-endian) followed by the payload.
std::vector<uint8_t> encode_frame(const Frame& f);

enum class Parse : uint8_t { Incomplete = 0, Ok = 1, Error = 2 };
// Consumes one frame from the front of `data`. Incomplete means "need more bytes and `consumed`
// is 0"; Error fills `err` and leaves the stream unusable (no resync).
Parse parse_frame(const uint8_t* data, size_t bytes, Frame& out, size_t& consumed, status::Error& err);

// One-way link model. Serialization is a token bucket: up to `burst_bytes` of a frame is free
// (a NIC can push a burst instantly), the remainder is paced at `bandwidth_gbit_s`, and every
// frame pays `latency_us`.
struct LinkModel {
    bool enabled = true;
    double bandwidth_gbit_s = kDefaultBandwidthGbit;
    double latency_us = kDefaultLatencyUs;
    uint64_t burst_bytes = 64 * 1024;
};

// Nominal one-way wire time for `bytes` (latency + paced serialization), in microseconds.
double wire_us(const LinkModel& m, uint64_t bytes);

// Advances a serialized, token-bucketed wire and returns the delivery instant.
class LinkMeter {
public:
    explicit LinkMeter(LinkModel model = {});
    Clock::time_point deliver_at(uint64_t bytes, Clock::time_point now);
    const LinkModel& model() const { return model_; }

private:
    LinkModel model_;
    double rate_per_ns_ = 0.0;
    double tokens_ = 0.0;
    Clock::time_point last_{};
    Clock::time_point busy_until_{};
};

struct LinkStats {
    uint64_t frames_sent = 0, frames_recv = 0, bytes_sent = 0, bytes_recv = 0;
    uint64_t sends_rejected = 0; // Busy (ring full / not connected)
    uint64_t timeouts = 0;
    uint64_t crc_errors = 0, nacks = 0, reordered = 0;
    double last_hop_us = 0.0, max_hop_us = 0.0; // submit -> Complete
};

// A point-to-point stage link: the contract Transport plus framed send/poll.
// Calls are externally serialized; internal state is still locked because each endpoint runs a
// progress thread (that thread is what lets a sender get ahead of a computing peer).
class Link : public Transport {
public:
    ~Link() override = default;
    // Copies `frame`, assigns seq/stage/epoch, and never blocks: Busy when the outbound ring is
    // full or the peer is not connected.
    virtual Submission send(Frame frame) = 0;
    // Next inbound frame (Complete), else Pending + Timeout.
    virtual WaitStatus poll(Frame& out, Timeout timeout) = 0;
    virtual LinkStats stats() const = 0;
    virtual uint32_t stage() const = 0;
    virtual bool connected() const = 0;
    // Registration table for the contract Copy face; must precede start().
    virtual status::Error register_buffer(uint64_t handle, void* ptr, uint64_t bytes, DType dtype) = 0;
    // Test hook: flip one payload byte of the next outbound frame *after* its CRC is computed,
    // so the peer's CRC check trips. Used by the conformance suite on every backend.
    virtual void corrupt_next_frame_for_test() = 0;
};

enum class Role : uint8_t { Connect = 0, Listen = 1 };

struct TcpConfig {
    Role role = Role::Connect;
    std::string host = "127.0.0.1";
    uint16_t port = 0; // Listen: 0 binds an ephemeral port (local_port()); Connect: peer port
    uint32_t stage = 0;
    uint32_t peer_stage = 1;
    uint32_t epoch = 1;
    uint32_t ring_frames = 8; // outbound frames in flight before Busy
    int connect_timeout_ms = 3000;
    LinkModel link;
};

// TCP endpoint for one stage boundary (frame direction: this stage -> peer stage; ACKs return
// on the same socket). Ranks in Copy descriptors are link-local: 0 = this endpoint, 1 = peer.
class TcpTransport final : public Link {
public:
    explicit TcpTransport(TcpConfig cfg);
    ~TcpTransport() override;
    TcpTransport(const TcpTransport&) = delete;
    TcpTransport& operator=(const TcpTransport&) = delete;

    // Listen: bind + listen (accept happens on the progress thread, so a connector created
    // afterwards completes the pair). Connect: connect to the peer. Returns bind/connect errors.
    status::Error start();
    void stop();
    uint16_t local_port() const;

    Kind kind() const override { return Kind::Tcp; }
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

private:
    struct Impl;
    TcpConfig cfg_;
    std::unique_ptr<Impl> impl_;
};

struct LoopbackConfig {
    uint32_t stage = 0;
    uint32_t peer_stage = 1;
    uint32_t epoch = 1;
    uint32_t ring_frames = 8;
    LinkModel link;
};

// In-memory reference link: same frame codec, ring, CRC check, ticket book and LinkModel schedule
// as the TCP endpoint, without sockets. Each endpoint runs a delivery thread, so this is a real
// conformance target and the CPU-only pipeline backend, not a shortcut.
std::pair<std::unique_ptr<Link>, std::unique_ptr<Link>> make_loopback_pair(const LoopbackConfig& a,
                                                                           const LoopbackConfig& b);

} // namespace vegajet::transport::pp
