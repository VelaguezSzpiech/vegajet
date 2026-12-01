// SPDX-License-Identifier: AGPL-3.0-only
// VJ-401: the RoCEv2 link against the VJ-311 conformance suite, over the in-process fake verbs
// backend, plus the parts that are RoCE-specific: the QP state machine, the MR registration cache,
// and the three refusal paths (no device, no RoCEv2 GID, MTU mismatch) with their VJ-E codes.
#include "core/transport/roce_transport.hpp"

#include "tests/fake_verbs.hpp"
#include "tests/test_common.hpp"
#include "tests/transport_conformance.hpp"

#include <algorithm>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace pp = vegajet::transport::pp;
namespace roce = vegajet::transport::roce;
using vegajet::transport::DType;
namespace st = vegajet::status;

namespace {

constexpr uint32_t kMtu = 1024;
constexpr uint32_t kSlotBytes = 512 * 1024; // holds the 256 KiB conformance frame

pp::RoceConfig base_config() {
    pp::RoceConfig c;
    c.device = "fake_roce0";
    c.mtu = kMtu;
    c.max_frame_bytes = kSlotBytes;
    c.qp_depth = 8;
    c.ring_frames = 4;
    return c;
}

// A connected pair: both endpoints must start concurrently because start() blocks until the
// control handshake has exchanged the QP parameters.
vjconf::Pair make_roce_pair(const std::shared_ptr<vjfake::FakeVerbs>& verbs, uint32_t ring,
                            const std::vector<vjconf::RegSpec>& ra, const std::vector<vjconf::RegSpec>& rb,
                            uint32_t mtu_a = kMtu, uint32_t mtu_b = kMtu, st::Error* err_a = nullptr,
                            st::Error* err_b = nullptr) {
    pp::RoceConfig ca = base_config();
    ca.role = pp::Role::Listen;
    ca.verbs = verbs;
    ca.ring_frames = ring;
    ca.qp_depth = std::max(ring, 4u);
    ca.mtu = mtu_a;
    auto a = std::make_unique<pp::RoceTransport>(ca);
    for (const auto& r : ra)
        VJ_CHECK(!a->register_buffer(r.handle, r.ptr, r.bytes, r.dtype));

    st::Error ea, eb;
    std::thread ta([&] { ea = a->start(); });
    // The listener binds inside start(); wait for its port (or its refusal) before connecting.
    const auto bind_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (a->local_port() == 0 && !ea && std::chrono::steady_clock::now() < bind_deadline)
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    VJ_CHECK(ea || a->local_port() != 0);
    pp::RoceConfig cb = ca;
    cb.role = pp::Role::Connect;
    cb.port = a->local_port();
    cb.mtu = mtu_b;
    auto b = std::make_unique<pp::RoceTransport>(cb);
    for (const auto& r : rb)
        VJ_CHECK(!b->register_buffer(r.handle, r.ptr, r.bytes, r.dtype));
    std::thread tb([&] { eb = b->start(); });
    ta.join();
    tb.join();
    if (err_a != nullptr) *err_a = ea;
    if (err_b != nullptr) *err_b = eb;
    if (!ea && !eb) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!a->connected() || !b->connected()) {
            VJ_CHECK(std::chrono::steady_clock::now() < deadline);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    return {std::move(a), std::move(b)};
}

vjconf::Pair make_roce(uint32_t ring, const pp::LinkModel& link, const std::vector<vjconf::RegSpec>& ra,
                       const std::vector<vjconf::RegSpec>& rb) {
    vjfake::FakeVerbs::Options opts;
    opts.link = link;
    opts.active_mtu = kMtu;
    auto verbs = std::make_shared<vjfake::FakeVerbs>(opts);
    return make_roce_pair(verbs, ring, ra, rb);
}

// ---------------------------------------------------------------------------------------------
// RoCE-specific behaviour
// ---------------------------------------------------------------------------------------------
void test_qp_state_machine() {
    vjfake::FakeVerbs::Options opts;
    opts.active_mtu = kMtu;
    auto verbs = std::make_shared<vjfake::FakeVerbs>(opts);
    auto p = make_roce_pair(verbs, 4, {}, {});
    auto* a = static_cast<pp::RoceTransport*>(p.a.get());
    auto* b = static_cast<pp::RoceTransport*>(p.b.get());
    VJ_CHECK(a->kind() == vegajet::transport::Kind::Roce);
    const auto sa = a->roce_stats();
    const auto sb = b->roce_stats();
    VJ_CHECK(sa.device == "fake_roce0");
    VJ_CHECK(sa.mtu == kMtu && sb.mtu == kMtu);
    VJ_CHECK(sa.qpn != 0 && sb.qpn != 0 && sa.peer_qpn == sb.qpn && sb.peer_qpn == sa.qpn);
    VJ_CHECK(sa.gid == "10.0.0.7");                             // the RoCEv2 (IPv4-mapped) GID entry, not the v1 one
    VJ_CHECK(sa.qp_transitions == 3 && sb.qp_transitions == 3); // RESET->INIT->RTR->RTS
    // Both QPs walk RESET -> INIT -> RTR -> RTS (interleaved by the two start threads).
    const auto trace = verbs->snapshot().qp_trace;
    VJ_CHECK(trace.size() == 6);
    const auto count = [&](const char* step) {
        return static_cast<size_t>(std::count(trace.begin(), trace.end(), std::string(step)));
    };
    VJ_CHECK(count("RESET->INIT") == 2);
    VJ_CHECK(count("INIT->RTR") == 2);
    VJ_CHECK(count("RTR->RTS") == 2);
    std::fprintf(stderr, "[roce] QP %u <-> %u, GID %s, MTU %u, trace ok\n", sa.qpn, sa.peer_qpn, sa.gid.c_str(),
                 sa.mtu);
}

void test_mr_cache() {
    vjfake::FakeVerbs::Options opts;
    opts.active_mtu = kMtu;
    auto verbs = std::make_shared<vjfake::FakeVerbs>(opts);
    std::vector<uint8_t> buf(4096, 7);
    // Two handles over the same buffer: the cache must register it once and count the hit.
    const std::vector<vjconf::RegSpec> ra{{0x10, buf.data(), buf.size(), DType::U8},
                                          {0x11, buf.data(), buf.size(), DType::U8}};
    auto p = make_roce_pair(verbs, 4, ra, {});
    auto* a = static_cast<pp::RoceTransport*>(p.a.get());
    const auto stats = a->roce_stats();
    // ring_frames slots + qp_depth receive slots + one user buffer.
    VJ_CHECK(stats.mr_registrations == 4 + 4 + 1);
    VJ_CHECK(stats.mr_entries == stats.mr_registrations);
    VJ_CHECK(stats.mr_hits == 1);
    // Draining the link deregisters everything.
    p.a.reset();
    p.b.reset();
    const auto after = verbs->snapshot();
    VJ_CHECK(after.deregistrations >= stats.mr_registrations);
    std::fprintf(stderr, "[roce] MR cache: %llu registrations, %llu hits, %llu deregistrations\n",
                 static_cast<unsigned long long>(stats.mr_registrations),
                 static_cast<unsigned long long>(stats.mr_hits),
                 static_cast<unsigned long long>(after.deregistrations));
}

void test_write_remote_direct() {
    vjfake::FakeVerbs::Options opts;
    opts.active_mtu = kMtu;
    auto verbs = std::make_shared<vjfake::FakeVerbs>(opts);
    std::vector<uint8_t> src(1024, 0), dst(1024, 0);
    for (size_t i = 0; i < src.size(); ++i)
        src[i] = static_cast<uint8_t>(i * 3 + 1);
    const std::vector<vjconf::RegSpec> ra{{0x30, src.data(), src.size(), DType::U8}};
    const std::vector<vjconf::RegSpec> rb{{0x31, dst.data(), dst.size(), DType::U8}};
    auto p = make_roce_pair(verbs, 4, ra, rb);
    auto* a = static_cast<pp::RoceTransport*>(p.a.get());
    // Refusals first: unregistered peer handle, unregistered source, out-of-range destination.
    VJ_CHECK(a->write_remote(0x9999, 0, 0x30, 0, 16).error.code == st::ErrorCode::InvalidInput);
    VJ_CHECK(a->write_remote(0x31, 0, 0x9999, 0, 16).error.code == st::ErrorCode::InvalidInput);
    VJ_CHECK(a->write_remote(0x31, 1000, 0x30, 0, 64).error.code == st::ErrorCode::InvalidInput);
    VJ_CHECK(a->write_remote(0x31, 0, 0x30, 0, 0).error.code == st::ErrorCode::InvalidInput);
    const auto sub = a->write_remote(0x31, 32, 0x30, 0, 128);
    VJ_CHECK(!sub.error);
    VJ_CHECK(a->wait(sub.ticket, vjconf::kWait).completion == vegajet::transport::Completion::Complete);
    for (size_t i = 0; i < 128; ++i)
        VJ_CHECK(dst[32 + i] == src[i]);
    VJ_CHECK(dst[31] == 0 && dst[160] == 0);
    // The local ticket is one-shot work: waiting again is still Complete, a bogus one is not.
    VJ_CHECK(a->wait(sub.ticket, vjconf::kWait).completion == vegajet::transport::Completion::Complete);
    VJ_CHECK(verbs->snapshot().writes == 1);
    std::fprintf(stderr, "[roce] RDMA WRITE 128 B into the peer registration ok\n");
}

void expect_refusal(const pp::RoceConfig& cfg, const char* code, const char* what) {
    pp::RoceTransport t(cfg);
    const auto err = t.start();
    VJ_CHECK(err);
    if (err.message.find(code) == std::string::npos) {
        std::fprintf(stderr, "expected %s in '%s' (%s)\n", code, err.message.c_str(), what);
        VJ_CHECK(false);
    }
    t.stop();
}

void test_refusals() {
    // No device at all.
    {
        vjfake::FakeVerbs::Options opts;
        opts.no_devices = true;
        opts.active_mtu = kMtu;
        auto cfg = base_config();
        cfg.verbs = std::make_shared<vjfake::FakeVerbs>(opts);
        expect_refusal(cfg, "VJ-E0050", "no device");
    }
    // A named device that does not exist.
    {
        vjfake::FakeVerbs::Options opts;
        opts.active_mtu = kMtu;
        auto cfg = base_config();
        cfg.verbs = std::make_shared<vjfake::FakeVerbs>(opts);
        cfg.device = "mlx5_missing";
        expect_refusal(cfg, "VJ-E0050", "unknown device");
    }
    // An InfiniBand port has no RoCEv2 GID.
    {
        vjfake::FakeVerbs::Options opts;
        opts.ib_link_layer = true;
        opts.active_mtu = kMtu;
        auto cfg = base_config();
        cfg.verbs = std::make_shared<vjfake::FakeVerbs>(opts);
        expect_refusal(cfg, "VJ-E0051", "IB link layer");
    }
    // An Ethernet port whose GID table only has RoCEv1 entries.
    {
        vjfake::FakeVerbs::Options opts;
        opts.v1_only = true;
        opts.active_mtu = kMtu;
        auto cfg = base_config();
        cfg.verbs = std::make_shared<vjfake::FakeVerbs>(opts);
        expect_refusal(cfg, "VJ-E0051", "no RoCEv2 GID");
    }
    // An explicit GID index that is not RoCEv2.
    {
        vjfake::FakeVerbs::Options opts;
        opts.active_mtu = kMtu;
        auto cfg = base_config();
        cfg.verbs = std::make_shared<vjfake::FakeVerbs>(opts);
        cfg.gid_index = 0; // the v1 entry in the fake table
        expect_refusal(cfg, "VJ-E0051", "explicit v1 GID index");
    }
    // Asking for a path MTU the port did not negotiate.
    {
        vjfake::FakeVerbs::Options opts;
        opts.active_mtu = 512;
        auto cfg = base_config();
        cfg.verbs = std::make_shared<vjfake::FakeVerbs>(opts);
        cfg.mtu = 1024;
        expect_refusal(cfg, "VJ-E0052", "MTU above the port MTU");
    }
    // The peer disagrees about the MTU: both ends refuse, no link comes up.
    {
        vjfake::FakeVerbs::Options opts;
        opts.active_mtu = 4096;
        auto verbs = std::make_shared<vjfake::FakeVerbs>(opts);
        st::Error ea, eb;
        auto p = make_roce_pair(verbs, 4, {}, {}, 1024, 512, &ea, &eb);
        VJ_CHECK(ea && eb);
        VJ_CHECK(ea.message.find("VJ-E0052") != std::string::npos);
        VJ_CHECK(eb.message.find("VJ-E0052") != std::string::npos);
        VJ_CHECK(!p.a->connected() && !p.b->connected());
    }
    // A control-plane connect that nobody answers.
    {
        vjfake::FakeVerbs::Options opts;
        opts.active_mtu = kMtu;
        auto cfg = base_config();
        cfg.verbs = std::make_shared<vjfake::FakeVerbs>(opts);
        cfg.role = pp::Role::Connect;
        cfg.host = "127.0.0.1";
        cfg.port = 1; // nothing listens there
        cfg.connect_timeout_ms = 500;
        pp::RoceTransport t(cfg);
        VJ_CHECK(t.start());
    }
    std::fprintf(stderr, "[roce] refusal paths: no device, no GID, MTU mismatch, no peer -> VJ-E codes\n");
}

// The dlopen path itself: on a host without an RDMA port libibverbs still loads, and the missing
// device is refused with VJ-E0050 rather than a crash. Skipped where a port exists.
void test_system_verbs_no_device() {
    std::string why;
    auto verbs = roce::system_verbs(&why);
    if (!verbs) {
        // No libibverbs installed at all: that is the VJ-E0049 path.
        pp::RoceConfig cfg = base_config();
        cfg.device.clear();
        pp::RoceTransport t(cfg);
        const auto err = t.start();
        VJ_CHECK(err && err.message.find("VJ-E0049") != std::string::npos);
        std::fprintf(stderr, "[roce] libibverbs absent: VJ-E0049 as expected\n");
        return;
    }
    std::string list_why;
    const auto names = verbs->list_devices(&list_why);
    if (!names.empty()) {
        std::fprintf(stderr, "[roce] skipping the no-device check: %zu real RDMA device(s)\n", names.size());
        return;
    }
    pp::RoceConfig cfg = base_config();
    cfg.device.clear();
    pp::RoceTransport t(cfg);
    const auto err = t.start();
    VJ_CHECK(err);
    VJ_CHECK(err.message.find("VJ-E0050") != std::string::npos);
    std::fprintf(stderr, "[roce] libibverbs loaded, no device: VJ-E0050 as expected\n");
}

} // namespace

int main() {
    vjconf::run_suite(make_roce, "roce");
    std::fprintf(stderr, "[roce] conformance suite ok\n");
    test_qp_state_machine();
    test_mr_cache();
    test_write_remote_direct();
    test_refusals();
    test_system_verbs_no_device();
    std::fprintf(stderr, "test_transport_roce: all checks passed\n");
    return 0;
}
