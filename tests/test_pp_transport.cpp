// SPDX-License-Identifier: AGPL-3.0-only
// VJ-311 transport conformance: frame codec, wire model, and one Link suite run unchanged against
// both backends (in-memory loopback and TCP on 127.0.0.1). Also a two-process TCP check.
#include "core/transport/tcp_transport.hpp"

#include "tests/test_common.hpp"
#include "tests/transport_conformance.hpp"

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

using vjconf::hidden_frame;
using vjconf::MakeFn;
using vjconf::Pair;
using vjconf::RegSpec;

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
        vjconf::run_suite(be.make, be.name);
        std::fprintf(stderr, "[%s] ok\n", be.name);
    }
    test_two_process_tcp();
    std::fprintf(stderr, "test_pp_transport: all checks passed\n");
    return 0;
}
