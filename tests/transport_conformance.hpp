// SPDX-License-Identifier: AGPL-3.0-only
// The backend-independent Link conformance suite (VJ-311), moved out of tests/test_pp_transport.cpp
// so every backend -- loopback, TCP and RoCE -- runs exactly the same checks. A backend plugs in
// through MakeFn: given a ring size, a wire model and one registration table per endpoint it
// returns a connected Pair.
#pragma once

#include "core/transport/tcp_transport.hpp"
#include "tests/test_common.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace vjconf {

namespace pp = vegajet::transport::pp;
using vegajet::transport::AddressKind;
using vegajet::transport::AllReduce;
using vegajet::transport::Completion;
using vegajet::transport::Copy;
using vegajet::transport::CopyKind;
using vegajet::transport::DeviceBuffer;
using vegajet::transport::DType;
using vegajet::transport::host_device;
using vegajet::transport::Submission;
using vegajet::transport::Ticket;
using vegajet::transport::Timeout;
namespace st = vegajet::status;

// The wall-clock ceiling below is load-sensitive: under sanitizers or -O0 a busy host can push a
// 207 us wire hop past 20 ms. Enforce them only in optimized, unloaded-capable builds and report
// the latency instead (same policy as tests/test_spec_cascade.cpp and tests/test_suffix_trie.cpp).
#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
inline constexpr bool kTimingBuild = true;
#else
inline constexpr bool kTimingBuild = false;  // sanitizers / -O0: latency is reported, not enforced
#endif

inline constexpr Timeout kWait = std::chrono::seconds(3);

struct RegSpec {
    uint64_t handle = 0;
    void* ptr = nullptr;
    uint64_t bytes = 0;
    DType dtype = DType::U8;
};

struct Pair {
    std::unique_ptr<pp::Link> a, b;
};

// ring_frames, wire model, this endpoint's registrations, the peer's.
using MakeFn =
    std::function<Pair(uint32_t, const pp::LinkModel&, const std::vector<RegSpec>&, const std::vector<RegSpec>&)>;

inline std::vector<uint8_t> bytes_of(std::mt19937& rng, size_t n) {
    std::vector<uint8_t> b(n);
    for (auto& x : b)
        x = static_cast<uint8_t>(rng() & 0xffu);
    return b;
}

inline pp::Frame hidden_frame(uint64_t tensor_id, std::vector<uint8_t> payload) {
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
inline Submission send_retry(pp::Link& link, const pp::Frame& frame) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (;;) {
        Submission s = link.send(frame);
        if (!s.error || s.error.code != st::ErrorCode::Busy) return s;
        VJ_CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

inline DeviceBuffer hbuf(uint64_t handle, uint64_t bytes, DType dt = DType::U8) {
    DeviceBuffer b;
    b.device_index = host_device;
    b.address = handle;
    b.bytes = bytes;
    b.dtype = dt;
    b.alignment_bytes = 1;
    b.address_kind = AddressKind::RegisteredHandle;
    return b;
}

inline Copy copy_op(uint64_t src, uint64_t dst, uint64_t bytes, uint32_t dst_rank, CopyKind kind = CopyKind::Peer,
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

inline void roundtrip(const MakeFn& make, const char* name) {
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
    for (const auto& t : tickets)
        VJ_CHECK(p.a->wait(t, kWait).completion == Completion::Complete);
    const auto sa = p.a->stats();
    const auto sb = p.b->stats();
    std::fprintf(stderr, "[%s] roundtrip frames=%llu/%llu max_hop=%.0fus\n", name,
                 static_cast<unsigned long long>(sb.frames_recv), static_cast<unsigned long long>(sa.frames_sent),
                 sa.max_hop_us);
    VJ_CHECK(sb.frames_recv == sent.size());
    VJ_CHECK(sb.crc_errors == 0 && sa.crc_errors == 0);
    VJ_CHECK(sb.bytes_recv == sa.bytes_sent);
}

inline void ticket_contract(const MakeFn& make) {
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

inline void backpressure(const MakeFn& make) {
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

inline void crc_failure(const MakeFn& make, const char* name) {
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

inline void emulated_hop(const MakeFn& make, const char* name) {
    pp::LinkModel eth; // 10GbE
    auto p = make(4, eth, {}, {});
    // 256 KiB: latency 50 us + 157 us of paced serialization at 10 Gbit/s.
    const auto sub = p.a->send(hidden_frame(11, std::vector<uint8_t>(256 * 1024, 0x33)));
    VJ_CHECK(!sub.error);
    pp::Frame f;
    const auto t0 = std::chrono::steady_clock::now();
    VJ_CHECK(p.b->poll(f, std::chrono::seconds(3)).completion == Completion::Complete);
    const double arrived_us = static_cast<double>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
    VJ_CHECK(f.payload.size() == 256 * 1024);
    VJ_CHECK(!p.a->wait(sub.ticket, kWait).error);
    const double hop = p.a->stats().last_hop_us;
    std::fprintf(stderr, "[%s] 256KiB over emulated 10GbE: hop=%.0fus (wire floor 207us, arrive %.0fus)%s\n", name, hop,
                 arrived_us, kTimingBuild ? "" : " [ceiling not enforced: sanitizer / unoptimized build]");
    VJ_CHECK(hop >= 190.0); // never faster than the wire allows
    if (kTimingBuild) VJ_CHECK(hop <= 20000.0);
}

inline void latency_visible(const MakeFn& make) {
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

inline void copy_face(const MakeFn& make) {
    std::vector<uint8_t> abuf(512, 0), bbuf(512, 0), cbuf(4096, 0), dbuf(2048, 0);
    for (size_t i = 0; i < abuf.size(); ++i)
        abuf[i] = static_cast<uint8_t>(i * 7 + 1);
    const std::vector<RegSpec> ra{{0x1000, abuf.data(), abuf.size(), DType::U8},
                                  {0x1001, bbuf.data(), bbuf.size(), DType::U8}};
    const std::vector<RegSpec> rb{{0x2000, cbuf.data(), cbuf.size(), DType::U8},
                                  {0x2001, dbuf.data(), dbuf.size(), DType::F16}};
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
    for (size_t i = 0; i < 300; ++i)
        VJ_CHECK(cbuf[100 + i] == abuf[40 + i]);
    VJ_CHECK(cbuf[99] == 0 && cbuf[400] == 0);
    VJ_CHECK(p.a->capabilities(host_device, host_device).peer_access == false); // host-buffer path only
    VJ_CHECK(p.a->kind() == p.a->kind());
    VJ_CHECK(p.a->rank_count() == 2 && p.b->rank_count() == 2);
}

inline void registration_refusals(const MakeFn& make) {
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

// Every case above, in the order the VJ-311 test ran them.
inline void run_suite(const MakeFn& make, const char* name) {
    roundtrip(make, name);
    ticket_contract(make);
    backpressure(make);
    crc_failure(make, name);
    emulated_hop(make, name);
    latency_visible(make);
    copy_face(make);
    registration_refusals(make);
}

} // namespace vjconf
