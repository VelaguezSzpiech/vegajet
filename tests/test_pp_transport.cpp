// SPDX-License-Identifier: AGPL-3.0-only
// VJ-311 transport conformance: frame codec, wire model, and one Link suite run unchanged against
// both backends (in-memory loopback and TCP on 127.0.0.1). Also a two-process TCP check.
#include "core/transport/tcp_transport.hpp"

#include "tests/test_common.hpp"

#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace pp = vegajet::transport::pp;
using vegajet::transport::AllReduce;
using vegajet::transport::Completion;
using vegajet::transport::Copy;
using vegajet::transport::CopyKind;
using vegajet::transport::DType;
using vegajet::transport::DeviceBuffer;
using vegajet::transport::AddressKind;
using vegajet::transport::Ticket;
using vegajet::transport::Timeout;
using vegajet::transport::host_device;
namespace st = vegajet::status;

namespace {

constexpr Timeout kWait = std::chrono::seconds(3);

std::vector<uint8_t> bytes_of(std::mt19937& rng, size_t n) {
    std::vector<uint8_t> b(n);
    for (auto& x : b) x = static_cast<uint8_t>(rng() & 0xffu);
    return b;
}

void put32(std::vector<uint8_t>& v, size_t at, uint32_t x) {
    for (int i = 0; i < 4; ++i) v[at + i] = static_cast<uint8_t>((x >> (8 * i)) & 0xffu);
}

// ---------------------------------------------------------------------------------------------
// Frame codec
// ---------------------------------------------------------------------------------------------
void test_codec() {
    VJ_CHECK(pp::crc32c("123456789", 9) == 0xE3069283u); // CRC-32C check value
    VJ_CHECK(pp::crc32c("", 0) == 0u);
    VJ_CHECK(pp::kFrameHeaderBytes == 64);
    VJ_CHECK(std::string(pp::frame_kind_name(pp::FrameKind::Tensor)) == "tensor");
    VJ_CHECK(std::string(pp::frame_kind_name(pp::FrameKind::Heartbeat)) == "heartbeat");

    std::mt19937 rng(1234);
    for (int i = 0; i < 300; ++i) {
        pp::Frame f;
        f.kind = static_cast<pp::FrameKind>(i % 7);
        f.dtype = static_cast<DType>(i % 10);
        f.stage = static_cast<uint32_t>(i);
        f.epoch = 3;
        f.seq = static_cast<uint32_t>(i + 1);
        f.flags = static_cast<uint32_t>(i * 7);
        f.tensor_id = 0xabcd0000ull + static_cast<uint64_t>(i);
        f.step = static_cast<uint64_t>(i) * 3;
        f.token_index = static_cast<uint64_t>(i) * 5;
        f.payload = bytes_of(rng, static_cast<size_t>(i) * 13 % 5000);
        const auto wire = pp::encode_frame(f);
        VJ_CHECK(wire.size() == pp::kFrameHeaderBytes + f.payload.size());
        pp::Frame got;
        size_t used = 0;
        st::Error err;
        VJ_CHECK(pp::parse_frame(wire.data(), wire.size(), got, used, err) == pp::Parse::Ok);
        VJ_CHECK(used == wire.size());
        VJ_CHECK(got.kind == f.kind && got.dtype == f.dtype);
        VJ_CHECK(got.stage == f.stage && got.epoch == f.epoch && got.seq == f.seq && got.flags == f.flags);
        VJ_CHECK(got.tensor_id == f.tensor_id && got.step == f.step && got.token_index == f.token_index);
        VJ_CHECK(got.payload == f.payload);
    }

    // Framing: two frames back to back, the first parse consumes exactly one.
    pp::Frame a;
    a.kind = pp::FrameKind::Hidden;
    a.payload.assign({1, 2, 3, 4});
    pp::Frame b;
    b.kind = pp::FrameKind::Control;
    b.flags = pp::kFlagEos;
    auto stream = pp::encode_frame(a);
    const auto second = pp::encode_frame(b);
    stream.insert(stream.end(), second.begin(), second.end());
    pp::Frame got;
    size_t used = 0;
    st::Error err;
    VJ_CHECK(pp::parse_frame(stream.data(), stream.size(), got, used, err) == pp::Parse::Ok);
    VJ_CHECK(used == pp::kFrameHeaderBytes + 4);
    VJ_CHECK(pp::parse_frame(stream.data() + used, stream.size() - used, got, used, err) == pp::Parse::Ok);
    VJ_CHECK(got.flags == pp::kFlagEos);

    // Truncation is never an error: short header, then a short payload.
    const auto full = pp::encode_frame(a);
    VJ_CHECK(pp::parse_frame(full.data(), 10, got, used, err) == pp::Parse::Incomplete);
    VJ_CHECK(used == 0);
    VJ_CHECK(pp::parse_frame(full.data(), full.size() - 1, got, used, err) == pp::Parse::Incomplete);
    VJ_CHECK(used == 0);

    // Corrupt payload and corrupt header both trip the checksum.
    auto bad = full;
    bad.back() = static_cast<uint8_t>(bad.back() ^ 0x80u);
    VJ_CHECK(pp::parse_frame(bad.data(), bad.size(), got, used, err) == pp::Parse::Error);
    VJ_CHECK(err.code == st::ErrorCode::ExecutionFailed);
    VJ_CHECK(err.message.find("CRC") != std::string::npos);
    auto hdr_bad = full;
    hdr_bad[24] = static_cast<uint8_t>(hdr_bad[24] ^ 0x1u); // flags, covered by the CRC
    VJ_CHECK(pp::parse_frame(hdr_bad.data(), hdr_bad.size(), got, used, err) == pp::Parse::Error);

    // Header refusals: magic, version, kind, dtype, oversized payload.
    auto m = full;
    m[0] = static_cast<uint8_t>(m[0] ^ 0x1u);
    VJ_CHECK(pp::parse_frame(m.data(), m.size(), got, used, err) == pp::Parse::Error);
    VJ_CHECK(err.code == st::ErrorCode::InvalidInput && err.message.find("magic") != std::string::npos);
    auto ver = full;
    ver[4] = 2;
    ver[5] = 0;
    VJ_CHECK(pp::parse_frame(ver.data(), ver.size(), got, used, err) == pp::Parse::Error);
    VJ_CHECK(err.code == st::ErrorCode::Unsupported && err.message.find("version") != std::string::npos);
    auto kind = full;
    kind[6] = 9;
    kind[7] = 0;
    VJ_CHECK(pp::parse_frame(kind.data(), kind.size(), got, used, err) == pp::Parse::Error);
    VJ_CHECK(err.code == st::ErrorCode::InvalidInput && err.message.find("kind") != std::string::npos);
    auto dt = full;
    put32(dt, 20, 99);
    VJ_CHECK(pp::parse_frame(dt.data(), dt.size(), got, used, err) == pp::Parse::Error);
    VJ_CHECK(err.code == st::ErrorCode::InvalidInput && err.message.find("dtype") != std::string::npos);
    auto big = full;
    for (int i = 0; i < 8; ++i) big[32 + i] = static_cast<uint8_t>(((pp::kMaxFrameBytes + 1) >> (8 * i)) & 0xffu);
    VJ_CHECK(pp::parse_frame(big.data(), big.size(), got, used, err) == pp::Parse::Error);
    VJ_CHECK(err.code == st::ErrorCode::InvalidInput && err.message.find("cap") != std::string::npos);
}

// ---------------------------------------------------------------------------------------------
// 10GbE wire model
// ---------------------------------------------------------------------------------------------
void test_wire_model() {
    pp::LinkModel eth; // defaults: 10 Gbit/s, 50 us, 64 KiB burst
    VJ_CHECK(eth.enabled && eth.bandwidth_gbit_s == 10.0 && eth.latency_us == 50.0);
    VJ_CHECK(std::fabs(pp::wire_us(eth, 0) - 50.0) < 1e-9);
    VJ_CHECK(std::fabs(pp::wire_us(eth, 64 * 1024) - 50.0) < 1e-9); // burst is free
    // 256 KiB: (262144 - 65536) B / 1.25 B/ns = 157.286 us on the wire, plus latency.
    const double expect = 50.0 + (256.0 * 1024 - 64.0 * 1024) / 1.25 / 1000.0;
    VJ_CHECK(std::fabs(pp::wire_us(eth, 256 * 1024) - expect) < 1e-6);
    VJ_CHECK(std::fabs(pp::wire_us(eth, pp::kMaxFrameBytes) -
                      (50.0 + (static_cast<double>(pp::kMaxFrameBytes) - 65536.0) / 1.25 / 1000.0)) < 1e-6);
    pp::LinkModel off;
    off.enabled = false;
    VJ_CHECK(pp::wire_us(off, 1 << 20) == 0.0);
    pp::LinkModel slow;
    slow.bandwidth_gbit_s = 1.0;
    VJ_CHECK(pp::wire_us(slow, 64 * 1024 + 125000) > 900.0); // 1 Gbit/s: 125 KB = 1 ms

    // Meter: a disabled model delivers immediately; burst traffic shares the wire instant and
    // paced (larger-than-burst) frames serialise one after another.
    pp::LinkMeter none(off);
    const auto now = pp::Clock::now();
    VJ_CHECK(none.deliver_at(1 << 20, now) == now);
    pp::LinkMeter m(eth);
    const auto t1 = m.deliver_at(pp::kFrameHeaderBytes + 100, now);
    const auto t2 = m.deliver_at(pp::kFrameHeaderBytes + 100, now);
    VJ_CHECK(t1 >= now + std::chrono::microseconds(49));
    VJ_CHECK(t2 >= t1); // both fit in the burst: no serialisation charge
    // A payload past the burst is paced at the link rate, not dropped, and later frames queue
    // behind it on the same wire.
    pp::LinkMeter big(eth);
    const auto t3 = big.deliver_at(256 * 1024, now);
    VJ_CHECK(t3 >= now + std::chrono::microseconds(200));
    const auto t4 = big.deliver_at(256 * 1024, now);
    VJ_CHECK(t4 > t3 + std::chrono::microseconds(150));
}

// ---------------------------------------------------------------------------------------------
// Backend factories
// ---------------------------------------------------------------------------------------------
struct RegSpec {
    uint64_t handle = 0;
    void* ptr = nullptr;
    uint64_t bytes = 0;
    DType dtype = DType::F32;
};

struct Pair {
    std::unique_ptr<pp::Link> a, b;
};

using MakeFn = std::function<Pair(uint32_t ring, const pp::LinkModel& link, const std::vector<RegSpec>& ra,
                                  const std::vector<RegSpec>& rb)>;

Pair make_loopback(uint32_t ring, const pp::LinkModel& link, const std::vector<RegSpec>& ra,
                   const std::vector<RegSpec>& rb) {
    pp::LoopbackConfig ca;
    ca.stage = 0;
    ca.peer_stage = 1;
    ca.ring_frames = ring;
    ca.link = link;
    pp::LoopbackConfig cb = ca;
    cb.stage = 1;
    cb.peer_stage = 0;
    auto pair = pp::make_loopback_pair(ca, cb);
    Pair out{std::move(pair.first), std::move(pair.second)};
    for (const auto& r : ra) VJ_CHECK(!out.a->register_buffer(r.handle, r.ptr, r.bytes, r.dtype));
    for (const auto& r : rb) VJ_CHECK(!out.b->register_buffer(r.handle, r.ptr, r.bytes, r.dtype));
    return out;
}

Pair make_tcp(uint32_t ring, const pp::LinkModel& link, const std::vector<RegSpec>& ra,
              const std::vector<RegSpec>& rb) {
    pp::TcpConfig la;
    la.role = pp::Role::Listen;
    la.host = "127.0.0.1";
    la.port = 0;
    la.stage = 0;
    la.peer_stage = 1;
    la.ring_frames = ring;
    la.link = link;
    auto listener = std::make_unique<pp::TcpTransport>(la);
    // Registrations must precede start(): they are published in the hello frame.
    for (const auto& r : ra) VJ_CHECK(!listener->register_buffer(r.handle, r.ptr, r.bytes, r.dtype));
    VJ_CHECK(!listener->start());
    VJ_CHECK(listener->local_port() != 0);

    pp::TcpConfig cb = la;
    cb.role = pp::Role::Connect;
    cb.port = listener->local_port();
    cb.stage = 1;
    cb.peer_stage = 0;
    auto connector = std::make_unique<pp::TcpTransport>(cb);
    for (const auto& r : rb) VJ_CHECK(!connector->register_buffer(r.handle, r.ptr, r.bytes, r.dtype));
    VJ_CHECK(!connector->start());

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!listener->connected() || !connector->connected()) {
        VJ_CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return {std::move(listener), std::move(connector)};
}

pp::Frame hidden_frame(uint64_t tensor_id, std::vector<uint8_t> payload) {
    pp::Frame f;
    f.kind = pp::FrameKind::Hidden;
    f.dtype = DType::F32;
    f.tensor_id = tensor_id;
    f.step = tensor_id * 2;
    f.token_index = tensor_id * 3;
    f.payload = std::move(payload);
    return f;
}

// submit never blocks: a full ring is a Busy refusal, so a producer that outruns the wire retries.
vegajet::transport::Submission send_retry(pp::Link& link, const pp::Frame& frame) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (;;) {
        vegajet::transport::Submission s = link.send(frame);
        if (!s.error || s.error.code != st::ErrorCode::Busy) return s;
        VJ_CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// ---------------------------------------------------------------------------------------------
// Conformance suite (backend-independent)
// ---------------------------------------------------------------------------------------------
void test_roundtrip(const MakeFn& make, const char* name) {
    std::mt19937 rng(99);
    pp::LinkModel link;
    link.latency_us = 200.0; // fast, but late enough that Pending is observable
    auto p = make(8, link, {}, {});
    const size_t sizes[] = {0, 1, 7, 64, 255, 1024, 4096, 8191};
    std::vector<pp::Frame> sent;
    std::vector<Ticket> tickets;
    for (size_t i = 0; i < 24; ++i) {
        pp::Frame f = hidden_frame(static_cast<uint64_t>(i) + 1, bytes_of(rng, sizes[i % 8]));
        if (i % 3 == 0) f.kind = pp::FrameKind::Logits;
        f.dtype = (i % 2 == 0) ? DType::F32 : DType::U8;
        sent.push_back(f);
        const auto sub = send_retry(*p.a, f);
        VJ_CHECK(!sub.error);
        VJ_CHECK(sub.ticket.value != 0 && sub.ticket.issuer != 0);
        tickets.push_back(sub.ticket);
        VJ_CHECK(sub.ticket.issuer == tickets.front().issuer); // one issuer per live instance
    }
    for (size_t i = 0; i < sent.size(); ++i) {
        pp::Frame got;
        const auto w = p.b->poll(got, kWait);
        VJ_CHECK(w.completion == Completion::Complete);
        VJ_CHECK(got.seq == i + 1); // per-endpoint sequence, in order
        VJ_CHECK(got.stage == 0);   // stamped by the sending stage
        VJ_CHECK(got.kind == sent[i].kind && got.dtype == sent[i].dtype);
        VJ_CHECK(got.tensor_id == sent[i].tensor_id && got.step == sent[i].step);
        VJ_CHECK(got.token_index == sent[i].token_index);
        VJ_CHECK(got.payload == sent[i].payload);
    }
    for (const auto& t : tickets) VJ_CHECK(p.a->wait(t, kWait).completion == Completion::Complete);
    const auto sa = p.a->stats();
    const auto sb = p.b->stats();
    std::fprintf(stderr, "[%s] roundtrip frames=%llu/%llu max_hop=%.0fus\n", name,
                 static_cast<unsigned long long>(sb.frames_recv), static_cast<unsigned long long>(sa.frames_sent),
                 sa.max_hop_us);
    VJ_CHECK(sb.frames_recv == sent.size());
    VJ_CHECK(sb.crc_errors == 0 && sa.crc_errors == 0);
    VJ_CHECK(sb.bytes_recv == sa.bytes_sent);
}

void test_ticket_contract(const MakeFn& make) {
    pp::LinkModel link;
    link.latency_us = 0.0;
    auto p = make(4, link, {}, {});
    const auto sub = p.a->send(hidden_frame(7, {1, 2, 3, 4}));
    VJ_CHECK(!sub.error);
    // Zero-timeout wait is a poll: Pending -> Timeout, never cancellation.
    const auto early = p.a->wait(sub.ticket, Timeout(0));
    VJ_CHECK(early.completion == Completion::Pending || early.completion == Completion::Complete);
    if (early.completion == Completion::Pending) VJ_CHECK(early.error.code == st::ErrorCode::Timeout);

    pp::Frame f;
    VJ_CHECK(p.b->poll(f, kWait).completion == Completion::Complete);
    VJ_CHECK(p.a->wait(sub.ticket, kWait).completion == Completion::Complete);
    VJ_CHECK(p.a->wait(sub.ticket, Timeout(0)).completion == Completion::Complete); // repeatable

    VJ_CHECK(p.a->wait(Ticket{0, sub.ticket.issuer}, kWait).completion == Completion::Failed);
    VJ_CHECK(p.a->wait(Ticket{0, sub.ticket.issuer}, kWait).error.code == st::ErrorCode::InvalidInput);
    VJ_CHECK(p.a->wait(Ticket{sub.ticket.value, sub.ticket.issuer + 1}, kWait).completion == Completion::Failed);
    VJ_CHECK(p.a->wait(Ticket{sub.ticket.value + 100, sub.ticket.issuer}, kWait).completion == Completion::Failed);
    const auto neg = p.a->wait(sub.ticket, Timeout(-1));
    VJ_CHECK(neg.completion == Completion::Failed && neg.error.code == st::ErrorCode::InvalidInput);
    const auto negpoll = p.b->poll(f, Timeout(-1));
    VJ_CHECK(negpoll.completion == Completion::Failed && negpoll.error.code == st::ErrorCode::InvalidInput);
    const auto empty = p.b->poll(f, Timeout(0));
    VJ_CHECK(empty.completion == Completion::Pending && empty.error.code == st::ErrorCode::Timeout);

    // The link still works after all the refusals.
    const auto again = p.a->send(hidden_frame(8, {9}));
    VJ_CHECK(!again.error);
    VJ_CHECK(p.b->poll(f, kWait).completion == Completion::Complete);
    VJ_CHECK(f.tensor_id == 8);
}

void test_backpressure(const MakeFn& make) {
    pp::LinkModel slow; // 200 ms hop: nothing can retire inside the test window
    slow.latency_us = 200'000.0;
    slow.burst_bytes = 0;
    slow.bandwidth_gbit_s = 10.0;
    auto p = make(2, slow, {}, {});
    std::mt19937 rng(3);
    const auto s1 = p.a->send(hidden_frame(1, bytes_of(rng, 256)));
    const auto s2 = p.a->send(hidden_frame(2, std::vector<uint8_t>(256, 7)));
    VJ_CHECK(!s1.error && !s2.error);
    const auto s3 = p.a->send(hidden_frame(3, std::vector<uint8_t>(256, 7)));
    VJ_CHECK(!s3.error || s3.error.code == st::ErrorCode::Busy);
    VJ_CHECK(s3.error.code == st::ErrorCode::Busy);
    VJ_CHECK(p.a->stats().sends_rejected >= 1);
    // The oldest frame still retires: the ring frees and the next send is accepted.
    VJ_CHECK(p.a->wait(s1.ticket, std::chrono::seconds(2)).completion == Completion::Complete);
    pp::Frame f;
    VJ_CHECK(p.b->poll(f, std::chrono::seconds(2)).completion == Completion::Complete);
    VJ_CHECK(f.tensor_id == 1);
}

void test_crc_failure(const MakeFn& make, const char* name) {
    pp::LinkModel link;
    link.latency_us = 0.0;
    auto p = make(4, link, {}, {});
    p.a->corrupt_next_frame_for_test();
    const auto sub = p.a->send(hidden_frame(5, std::vector<uint8_t>(512, 0x5a)));
    VJ_CHECK(!sub.error);
    const auto w = p.a->wait(sub.ticket, kWait);
    VJ_CHECK(w.completion == Completion::Failed);
    VJ_CHECK(w.error.message.find("CRC") != std::string::npos);
    const auto sa = p.a->stats();
    const auto sb = p.b->stats();
    std::fprintf(stderr, "[%s] crc: send_err='%s' a(crc=%llu nack=%llu) b(crc=%llu nack=%llu)\n", name,
                 w.error.message.c_str(), static_cast<unsigned long long>(sa.crc_errors),
                 static_cast<unsigned long long>(sa.nacks), static_cast<unsigned long long>(sb.crc_errors),
                 static_cast<unsigned long long>(sb.nacks));
    // Exactly one endpoint detects it (the receiver over TCP, the sender in memory) and the
    // sending ticket fails; no frame is delivered to the destination queue.
    VJ_CHECK(sa.crc_errors + sb.crc_errors == 1);
    pp::Frame f;
    const auto after = p.b->poll(f, Timeout(0));
    VJ_CHECK(after.completion != Completion::Complete);
}

void test_emulated_hop(const MakeFn& make, const char* name) {
    pp::LinkModel eth; // 10GbE
    auto p = make(4, eth, {}, {});
    // 256 KiB: latency 50 us + 157 us of paced serialization at 10 Gbit/s.
    const auto sub = p.a->send(hidden_frame(11, std::vector<uint8_t>(256 * 1024, 0x33)));
    VJ_CHECK(!sub.error);
    pp::Frame f;
    const auto t0 = std::chrono::steady_clock::now();
    VJ_CHECK(p.b->poll(f, std::chrono::seconds(3)).completion == Completion::Complete);
    const double arrived_us =
        static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count());
    VJ_CHECK(f.payload.size() == 256 * 1024);
    VJ_CHECK(!p.a->wait(sub.ticket, kWait).error);
    const double hop = p.a->stats().last_hop_us;
    std::fprintf(stderr, "[%s] 256KiB over emulated 10GbE: hop=%.0fus (wire floor 207us, arrive %.0fus)\n", name, hop,
                 arrived_us);
    VJ_CHECK(hop >= 190.0); // never faster than the wire allows
    VJ_CHECK(hop <= 20000.0);
}

void test_latency_visible(const MakeFn& make) {
    pp::LinkModel link;
    link.latency_us = 40'000.0; // 40 ms
    auto p = make(4, link, {}, {});
    VJ_CHECK(!p.a->send(hidden_frame(3, {1})).error);
    pp::Frame f;
    const auto now = p.b->poll(f, Timeout(0));
    VJ_CHECK(now.completion == Completion::Pending);
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    VJ_CHECK(p.b->poll(f, kWait).completion == Completion::Complete);
}

DeviceBuffer hbuf(uint64_t handle, uint64_t bytes, DType dt = DType::U8) {
    DeviceBuffer b;
    b.device_index = host_device;
    b.address = handle;
    b.bytes = bytes;
    b.dtype = dt;
    b.alignment_bytes = 1;
    b.address_kind = AddressKind::RegisteredHandle;
    return b;
}

Copy copy_op(uint64_t src, uint64_t dst, uint64_t bytes, uint32_t dst_rank, CopyKind kind = CopyKind::Peer,
             DType dt = DType::U8) {
    Copy c;
    c.source = hbuf(src, 4096, dt);
    c.destination = hbuf(dst, 4096, dt);
    c.bytes = bytes;
    c.kind = kind;
    c.source_rank = 0;
    c.destination_rank = dst_rank;
    return c;
}

void test_copy_face(const MakeFn& make) {
    std::vector<uint8_t> abuf(512, 0), bbuf(512, 0), cbuf(4096, 0), dbuf(2048, 0);
    for (size_t i = 0; i < abuf.size(); ++i) abuf[i] = static_cast<uint8_t>(i * 7 + 1);
    const std::vector<RegSpec> ra{{0x1000, abuf.data(), abuf.size(), DType::U8}, {0x1001, bbuf.data(), bbuf.size(), DType::U8}};
    const std::vector<RegSpec> rb{{0x2000, cbuf.data(), cbuf.size(), DType::U8}, {0x2001, dbuf.data(), dbuf.size(), DType::F16}};
    auto p = make(8, pp::LinkModel{}, ra, rb);

    // Local copy on one endpoint.
    Copy local = copy_op(0x1000, 0x1001, abuf.size(), 0, CopyKind::H2H);
    {
        const auto sub = p.a->submit(local);
        VJ_CHECK(!sub.error);
        VJ_CHECK(p.a->wait(sub.ticket, kWait).completion == Completion::Complete);
        VJ_CHECK(bbuf == abuf);
        std::fill(bbuf.begin(), bbuf.end(), 0);
    }
    // Refusals: overlap, dtype, range, unregistered, collective, device copy.
    Copy overlap = copy_op(0x1000, 0x1000, 256, 0, CopyKind::H2H);
    VJ_CHECK(p.a->submit(overlap).error.code == st::ErrorCode::InvalidInput);
    Copy dtype_bad = copy_op(0x1000, 0x2001, 64, 1, CopyKind::Peer, DType::F16); // reg table says U8
    VJ_CHECK(p.a->submit(dtype_bad).error.code == st::ErrorCode::InvalidInput);
    Copy range_bad = copy_op(0x1000, 0x2000, 8192, 1);
    VJ_CHECK(p.a->submit(range_bad).error.code == st::ErrorCode::InvalidInput);
    Copy unreg = copy_op(0x1000, 0x9999, 64, 1);
    VJ_CHECK(p.a->submit(unreg).error.code == st::ErrorCode::InvalidInput);
    Copy zero = copy_op(0x1000, 0x2000, 0, 1);
    VJ_CHECK(p.a->submit(zero).error.code == st::ErrorCode::InvalidInput);
    Copy h2d = copy_op(0x1000, 0x2000, 64, 1, CopyKind::H2D);
    VJ_CHECK(p.a->submit(h2d).error.code == st::ErrorCode::Unsupported);
    AllReduce ar;
    ar.buffer = hbuf(0x1000, 4096);
    ar.count_elements = 16;
    VJ_CHECK(p.a->submit(vegajet::transport::Operation{ar}).error.code == st::ErrorCode::Unsupported);

    // Peer copy: lands in the peer's registered buffer with the same bytes.
    Copy remote = copy_op(0x1000, 0x2000, 300, 1);
    remote.source_offset_bytes = 40;
    remote.destination_offset_bytes = 100;
    const auto sub = p.a->submit(remote);
    VJ_CHECK(!sub.error);
    const auto w = p.a->wait(sub.ticket, kWait);
    VJ_CHECK(w.completion == Completion::Complete);
    for (size_t i = 0; i < 300; ++i) VJ_CHECK(cbuf[100 + i] == abuf[40 + i]);
    VJ_CHECK(cbuf[99] == 0 && cbuf[400] == 0);
    VJ_CHECK(p.a->capabilities(host_device, host_device).peer_access == false); // host-buffer path only
    VJ_CHECK(p.a->kind() == p.a->kind());
    VJ_CHECK(p.a->rank_count() == 2 && p.b->rank_count() == 2);
}

void test_registration_refusals(const MakeFn& make) {
    auto p = make(4, pp::LinkModel{}, {}, {});
    VJ_CHECK(p.a->register_buffer(0, nullptr, 1, DType::F32).code == st::ErrorCode::InvalidInput);
    VJ_CHECK(p.a->register_buffer(1, nullptr, 1, DType::F32).code == st::ErrorCode::InvalidInput);
    std::vector<uint8_t> buf(16, 0);
    VJ_CHECK(p.a->register_buffer(2, buf.data(), 0, DType::F32).code == st::ErrorCode::InvalidInput);
    VJ_CHECK(p.a->register_buffer(3, buf.data(), 16, static_cast<DType>(99)).code == st::ErrorCode::InvalidInput);
    // Post-start registration: TCP must refuse (the hello table is already exchanged), the in-memory
    // link reads the peer table live and accepts. Either answer is honest; silence is not.
    const auto late = p.a->register_buffer(4, buf.data(), 16, DType::F32);
    VJ_CHECK(!late || late.code == st::ErrorCode::Busy);
}

// ---------------------------------------------------------------------------------------------
// Two processes on one box: the child is the downstream stage, connected over TCP.
// ---------------------------------------------------------------------------------------------
void test_two_process_tcp() {
    pp::TcpConfig la;
    la.role = pp::Role::Listen;
    la.host = "127.0.0.1";
    la.stage = 0;
    la.peer_stage = 1;
    la.connect_timeout_ms = 5000;
    auto listener = std::make_unique<pp::TcpTransport>(la);
    VJ_CHECK(!listener->start());

    int fds[2];
    VJ_CHECK(::pipe(fds) == 0);
    const uint16_t port = listener->local_port();
    const pid_t pid = ::fork();
    VJ_CHECK(pid >= 0);
    if (pid == 0) {
        ::close(fds[0]);
        pp::TcpConfig cb = la;
        cb.role = pp::Role::Connect;
        cb.port = port;
        cb.stage = 1;
        cb.peer_stage = 0;
        pp::TcpTransport child(cb);
        struct Summary {
            uint32_t frames = 0;
            uint64_t bytes = 0;
            uint64_t sum = 0;
        } s;
        if (!child.start()) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!child.connected()) {
                if (std::chrono::steady_clock::now() > deadline) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            pp::Frame f;
            for (int i = 0; i < 4; ++i) {
                if (child.poll(f, std::chrono::seconds(5)).completion != Completion::Complete) break;
                ++s.frames;
                s.bytes += f.payload.size();
                for (auto b : f.payload) s.sum += b;
            }
        }
        const auto n = ::write(fds[1], &s, sizeof s);
        ::close(fds[1]);
        ::_exit(n == static_cast<ssize_t>(sizeof s) ? 0 : 1);
    }

    ::close(fds[1]);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!listener->connected()) {
        VJ_CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    uint64_t want_sum = 0, want_bytes = 0;
    for (uint64_t i = 0; i < 4; ++i) {
        std::vector<uint8_t> payload(1000, static_cast<uint8_t>(i + 1));
        want_sum += 1000ull * (i + 1);
        want_bytes += payload.size();
        VJ_CHECK(!listener->send(hidden_frame(i + 1, std::move(payload))).error);
    }
    pollfd pfd{fds[0], POLLIN, 0};
    int status = 0;
    const int ready = ::ppoll(&pfd, 1, nullptr, nullptr);
    VJ_CHECK(ready == 1);
    struct Summary {
        uint32_t frames = 0;
        uint64_t bytes = 0;
        uint64_t sum = 0;
    } got{};
    const auto n = ::read(fds[0], &got, sizeof got);
    VJ_CHECK(n == static_cast<ssize_t>(sizeof got));
    ::close(fds[0]);
    ::waitpid(pid, &status, 0);
    VJ_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    std::fprintf(stderr, "[tcp-2proc] child saw %u frames, %llu bytes\n", got.frames,
                 static_cast<unsigned long long>(got.bytes));
    VJ_CHECK(got.frames == 4);
    VJ_CHECK(got.bytes == want_bytes);
    VJ_CHECK(got.sum == want_sum);
    VJ_CHECK(listener->stats().frames_sent == 4);
}

} // namespace

int main() {
    test_codec();
    test_wire_model();

    const struct {
        const char* name;
        MakeFn make;
    } backends[] = {{"loopback", make_loopback}, {"tcp", make_tcp}};
    for (const auto& be : backends) {
        test_roundtrip(be.make, be.name);
        test_ticket_contract(be.make);
        test_backpressure(be.make);
        test_crc_failure(be.make, be.name);
        test_emulated_hop(be.make, be.name);
        test_latency_visible(be.make);
        test_copy_face(be.make);
        test_registration_refusals(be.make);
        std::fprintf(stderr, "[%s] ok\n", be.name);
    }
    test_two_process_tcp();
    std::fprintf(stderr, "test_pp_transport: all checks passed\n");
    return 0;
}
