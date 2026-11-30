// SPDX-License-Identifier: AGPL-3.0-only
#include "core/transport/xgmi_peer.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <filesystem>
#include <fstream>
#include <cstdlib>

using namespace vegajet;
using namespace vegajet::transport;
using namespace vegajet::transport::xgmi;
#define CHECK(x) do { if (!(x)) throw std::runtime_error("check failed: " #x); } while (false)
namespace {
using status::Error;
using status::ErrorCode;
float decode(uint16_t h) {
    const int exponent = (h >> 10) & 31;
    const float magnitude = exponent ? std::ldexp(1.0f + static_cast<float>(h & 1023) / 1024, exponent - 15)
                                     : std::ldexp(static_cast<float>(h & 1023), -24);
    return (h & 0x8000) ? -magnitude : magnitude;
}
uint16_t encode(float value) {
    const uint16_t sign = std::signbit(value) ? 0x8000 : 0;
    value = std::fabs(value);
    if (!value) return sign;
    int exponent = 0;
    std::frexp(value, &exponent);
    if (exponent < -13) return static_cast<uint16_t>(sign | static_cast<uint16_t>(std::nearbyint(std::ldexp(value, 24))));
    const auto mantissa = static_cast<uint16_t>(std::nearbyint(std::ldexp(value, 11 - exponent)));
    return static_cast<uint16_t>(sign | static_cast<uint16_t>((exponent + 14) * 1024 + mantissa - 1024));
}
float load(const DeviceBuffer& b, size_t i) {
    const auto* p = reinterpret_cast<const unsigned char*>(b.address);
    if (b.dtype == DType::F32) { float v; std::memcpy(&v, p + 4 * i, 4); return v; }
    uint16_t h; std::memcpy(&h, p + 2 * i, 2); return decode(h);
}
void store(const DeviceBuffer& b, size_t i, float value) {
    auto* p = reinterpret_cast<unsigned char*>(b.address);
    if (b.dtype == DType::F32) std::memcpy(p + 4 * i, &value, 4);
    else { auto h = encode(value); std::memcpy(p + 2 * i, &h, 2); }
}
struct Fake final : KfdOps {
    struct Map { uint64_t handle; std::vector<uint32_t> ids; };
    std::vector<Map> maps, unmaps;
    std::vector<Copy> copies;
    size_t adds = 0;
    int partial_at = -1;
    bool fail_copy = false, throw_copy = false, fail_unmap = false, slow = false;
    bool throw_map = false, fail_add = false, throw_add = false;
    int fail_unmap_at = -1;
    Error map(uint64_t h, const std::vector<uint32_t>& ids, size_t& success) override {
        success = static_cast<int>(maps.size()) == partial_at ? 1 : ids.size();
        maps.push_back({h, std::vector<uint32_t>(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(success))});
        if (throw_map && success != ids.size()) throw std::runtime_error("injected map throw");
        return success == ids.size() ? Error{} : Error{ErrorCode::ExecutionFailed, "injected map failure"};
    }
    Error unmap(uint64_t h, const std::vector<uint32_t>& ids) override {
        if (fail_unmap || static_cast<int>(unmaps.size()) == fail_unmap_at)
            return {ErrorCode::ExecutionFailed, "injected unmap failure"};
        unmaps.push_back({h, ids}); return {};
    }
    Error copy(const Copy& c) override {
        copies.push_back(c);
        if (throw_copy) throw std::runtime_error("injected throw");
        if (fail_copy) return {ErrorCode::Timeout, "injected copy failure"};
        if (slow) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        std::memcpy(reinterpret_cast<void*>(c.destination.address + c.destination_offset_bytes),
                    reinterpret_cast<const void*>(c.source.address + c.source_offset_bytes), static_cast<size_t>(c.bytes));
        return {};
    }
    Error add(const DeviceBuffer& src, const DeviceBuffer& dst, uint64_t offset, uint64_t count) override {
        CHECK(offset == 0); ++adds;
        if (throw_add) throw std::runtime_error("injected add throw");
        if (fail_add) return {ErrorCode::Timeout, "injected add failure"};
        for (size_t i = 0; i < count; ++i) store(dst, i, load(src, i) + load(dst, i));
        return {};
    }
};
struct Memory {
    std::vector<std::vector<uint64_t>> payload, scratch;
    std::vector<Region> regions;
    Memory(size_t n, DType dtype) : payload(n, std::vector<uint64_t>(32)), scratch(n, std::vector<uint64_t>(32)) {
        for (size_t i = 0; i < n; ++i) {
            DeviceBuffer p{static_cast<int32_t>(i), reinterpret_cast<uint64_t>(payload[i].data()), 256, dtype, 8};
            DeviceBuffer s{static_cast<int32_t>(i), reinterpret_cast<uint64_t>(scratch[i].data()), 256, dtype, 8};
            regions.push_back({p, s, 2 * i + 1, 2 * i + 2});
        }
    }
};
Topology subset(Topology t, size_t n) {
    t.nodes.resize(n); t.peers.resize(n);
    for (auto& row : t.peers) row.resize(n);
    return t;
}
void topology_test(const std::string& base) {
    auto two = detect(base + "/mi50_xgmi_hive_x2");
    CHECK(two.nodes.size() == 2 && two.warnings.empty());
    CHECK(two.nodes[0].node_id == 2 && two.nodes[1].node_id == 5 && two.nodes[0].gpu_id == 100);
    CHECK(two.hives() == std::vector<std::vector<size_t>>({{0, 1}}));
    CHECK(two.peers[0][1].weight == 10 && two.peers[0][1].min_bandwidth == 46000);
    CHECK(two.peers[0][1].max_bandwidth == 46000 && two.peers[0][1].link.gbs == 0);
    CHECK(two.ring(hw::LinkKind::Xgmi) == std::vector<size_t>({0, 1}));
    auto four = detect(base + "/mi50_xgmi_hive_x4");
    CHECK(four.ring(hw::LinkKind::Xgmi) == std::vector<size_t>({0, 1, 2, 3}));
    for (auto& row : four.peers) for (auto& p : row) p.min_bandwidth = 1;
    for (size_t i = 0; i < 4; ++i) four.peers[i][(i + 3) % 4].min_bandwidth = 99;
    CHECK(four.ring(hw::LinkKind::Xgmi) == std::vector<size_t>({0, 3, 2, 1}));
    four.nodes[2].isa = 90008; CHECK(four.ring(hw::LinkKind::Xgmi).empty());
    auto pcie = detect(base + "/mi50_pcie_x2");
    CHECK(pcie.hives().empty()); CHECK(pcie.ring(hw::LinkKind::Xgmi).empty());
    CHECK(preferred_link(pcie) == hw::LinkKind::Pcie);
    CHECK(detect(base + "/missing").nodes.empty());
    std::cout << "topology: parse, hives, directed weighted ring, PCIe selection PASS\n";
}
void parser_failures(const std::string& base) {
    namespace fs = std::filesystem;
    const char* tmp = std::getenv("TMPDIR");
    const fs::path scratch = tmp && *tmp ? fs::path(tmp) : fs::current_path();
    const auto path = scratch / ("vj300-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup { fs::path path; ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); } } cleanup{path};
    fs::copy(fs::path(base) / "mi50_xgmi_hive_x2", path, fs::copy_options::recursive);
    const auto nodes = path / "sys/class/kfd/kfd/topology/nodes";
    const auto link = nodes / "2/io_links/1/properties";
    auto write = [](const fs::path& p, const std::string& text) { std::ofstream out(p); out << text; CHECK(out.good()); };
    auto text = [](int type, int flags, const std::string& extra = "") {
        return "type " + std::to_string(type) + "\nnode_from 2\nnode_to 5\nweight 10\nmin_bandwidth 20\nmax_bandwidth 30\nflags " + std::to_string(flags) + "\n" + extra;
    };
    for (const auto& contents : {text(11, 0), text(11, 17), text(1, 1), text(11, 1, "weight 9\n"),
                                 text(11, 1, "broken line extra\n"), std::string("type 11\n")}) {
        write(link, contents); auto topology = detect(path.string());
        CHECK(topology.ring(hw::LinkKind::Xgmi).empty());
        CHECK(topology.peers[1][0].link.kind == hw::LinkKind::Xgmi); // Never infer reverse access.
    }
    write(link, text(11, 1));
    write(nodes / "5/properties", "gfx_target_version 90006\nhive_id 72\n");
    CHECK(detect(path.string()).ring(hw::LinkKind::Xgmi).empty());
    write(nodes / "5/properties", "gfx_target_version 90006\nhive_id 71\n");
    fs::create_directories(nodes / "2/io_links/2");
    for (const auto& contents : {text(11, 0), text(1, 1), std::string("type 11\n")}) {
        write(nodes / "2/io_links/2/properties", contents);
        CHECK(detect(path.string()).ring(hw::LinkKind::Xgmi).empty());
    }
    fs::create_directories(nodes / "2/io_links/3");
    write(nodes / "2/io_links/2/properties", text(11, 1)); write(nodes / "2/io_links/3/properties", text(11, 1));
    CHECK(detect(path.string()).ring(hw::LinkKind::Xgmi).empty());
    std::cout << "parser: malformed, disabled, no DMA, unknown type, asymmetry, cross-hive, duplicates PASS\n";
}
void reduction_test(Topology t, size_t n, DType dtype, uint64_t count) {
    t = subset(std::move(t), n);
    Fake fake; Memory memory(n, dtype);
    auto group = std::make_shared<PeerGroup>(t, Kind::Xgmi, memory.regions, fake);
    std::vector<std::unique_ptr<PeerTransport>> ranks;
    std::vector<Ticket> tickets;
    const size_t width = dtype == DType::F32 ? 4 : 2;
    for (size_t i = 0; i < n; ++i) {
        ranks.push_back(group->rank(i));
        for (size_t j = 0; j < 256 / width; ++j) store(memory.regions[i].payload, j, -77);
        for (size_t j = 0; j < count; ++j)
            store(memory.regions[i].payload, j + 2, static_cast<float>(i + 1) * (j % 2 ? -0.5f : 0.25f));
        auto a = AllReduce{memory.regions[i].payload, 2 * width, count};
        auto submission = ranks.back()->submit(a); CHECK(!submission.error && submission.ticket.value);
        tickets.push_back(submission.ticket);
        CHECK(fake.copies.empty());
        CHECK(ranks.back()->wait(tickets.back(), Timeout::zero()).completion == Completion::Pending);
    }
    CHECK(group->close().code == ErrorCode::Busy);
    if (count) {
        fake.slow = true;
        CHECK(ranks[0]->wait(tickets[0], std::chrono::milliseconds(1)).completion == Completion::Pending);
        CHECK(!fake.copies.empty()); fake.slow = false;
    }
    CHECK(ranks[0]->wait(tickets[0], Timeout::max()).completion == Completion::Complete);
    for (size_t i = 0; i < n; ++i) {
        CHECK(ranks[i]->wait(tickets[i], Timeout::zero()).completion == Completion::Complete);
        CHECK(ranks[i]->wait(tickets[(i + 1) % n], Timeout::zero()).error.code == ErrorCode::InvalidInput);
        float expected = 0;
        for (size_t r = 0; r < n; ++r) expected += static_cast<float>(r + 1);
        for (size_t j = 0; j < count; ++j) CHECK(load(memory.regions[i].payload, j + 2) == expected * (j % 2 ? -0.5f : 0.25f));
        CHECK(load(memory.regions[i].payload, 0) == -77);
        CHECK(load(memory.regions[i].payload, count + 2) == -77);
    }
    const size_t chunks = std::min<size_t>(count, n);
    CHECK(fake.copies.size() == 2 * chunks * (n - 1)); CHECK(fake.adds == chunks * (n - 1));
    const auto ring = t.ring(hw::LinkKind::Xgmi);
    for (const auto& c : fake.copies) {
        const auto source = std::find(ring.begin(), ring.end(), c.source_rank);
        CHECK(c.kind == CopyKind::Peer && source != ring.end());
        CHECK(c.destination_rank == ring[(static_cast<size_t>(source - ring.begin()) + 1) % n]);
    }
    CHECK(fake.maps.size() == 2 * n);
    for (const auto& m : fake.maps) {
        CHECK(m.ids.size() == n);
        for (size_t i = 0; i < n; ++i) CHECK(m.ids[i] == 100 + i);
    }
    CHECK(!group->close()); CHECK(fake.unmaps.size() == fake.maps.size());
}
void contract_test(const Topology& two, const Topology& pcie) {
    Fake fake; Memory memory(2, DType::F32);
    auto group = std::make_shared<PeerGroup>(two, Kind::Xgmi, memory.regions, fake);
    auto r0 = group->rank(0), r1 = group->rank(1);
    CHECK(r0->kind() == Kind::Xgmi && r0->rank_count() == 2);
    CHECK(r0->capabilities(0, 1).xgmi && !r0->capabilities(-1, 1).peer_access);
    Copy c{memory.regions[0].payload, memory.regions[1].payload, 0, 0, 16, CopyKind::Peer, 0, 1};
    store(c.source, 0, 19);
    auto s = r0->submit(c); CHECK(!s.error && fake.copies.empty());
    CHECK(group->close().code == ErrorCode::Busy);
    CHECK(r0->submit(c).error.code == ErrorCode::Busy);
    CHECK(r1->submit(AllReduce{memory.regions[1].payload, 0, 4}).error.code == ErrorCode::Busy);
    CHECK(r0->wait(s.ticket, Timeout::max()).completion == Completion::Complete);
    CHECK(load(c.destination, 0) == 19);
    CHECK(r0->wait({}, Timeout::zero()).error.code == ErrorCode::InvalidInput);
    CHECK(r0->wait(s.ticket, Timeout(-1)).error.code == ErrorCode::InvalidInput);
    c.bytes = UINT64_MAX; CHECK(r0->submit(c).error.code == ErrorCode::InvalidInput); c.bytes = 16;
    c.source.address_kind = AddressKind::RegisteredHandle; CHECK(r0->submit(c).error.code == ErrorCode::InvalidInput);
    c.source = memory.regions[0].payload;
    c.source.dtype = c.destination.dtype = DType::Q4_K; CHECK(r0->submit(c).error.code == ErrorCode::Unsupported);
    c.source.dtype = c.destination.dtype = DType::F32;
    auto bad = AllReduce{memory.regions[0].payload, 0, UINT64_MAX}; CHECK(r0->submit(bad).error.code == ErrorCode::InvalidInput);
    bad.count_elements = 4; bad.buffer.dtype = DType::BF16; CHECK(r0->submit(bad).error.code == ErrorCode::Unsupported);
    auto a = r0->submit(AllReduce{memory.regions[0].payload, 0, 4}); CHECK(!a.error);
    CHECK(r0->wait(a.ticket, Timeout(1)).completion == Completion::Pending); // Missing participant times out.
    CHECK(r0->wait(a.ticket, Timeout::zero()).error.code == ErrorCode::Timeout);
    CHECK(r1->submit(AllReduce{memory.regions[1].payload, 0, 3}).error.code == ErrorCode::InvalidInput);
    auto b = r1->submit(AllReduce{memory.regions[1].payload, 0, 4}); CHECK(!b.error);
    fake.fail_copy = true;
    CHECK(r0->wait(a.ticket, Timeout::max()).error.code == ErrorCode::ExecutionFailed);
    CHECK(r1->wait(b.ticket, Timeout::zero()).completion == Completion::Failed);
    CHECK(r0->wait(a.ticket, Timeout::zero()).completion == Completion::Failed);
    fake.fail_copy = false; fake.throw_copy = true;
    auto thrown = r0->submit(c); CHECK(!thrown.error);
    CHECK(r0->wait(thrown.ticket, Timeout::max()).error.code == ErrorCode::ExecutionFailed);
    fake.throw_copy = false;
    fake.fail_unmap_at = 1; CHECK(group->close().code == ErrorCode::ExecutionFailed);
    CHECK(fake.unmaps.size() == 1);
    CHECK(r0->submit(c).error.code == ErrorCode::InvalidInput);
    CHECK(!r0->capabilities(0, 1).peer_access);
    fake.fail_unmap_at = -1; CHECK(!group->close());
    CHECK(fake.unmaps.size() == fake.maps.size());
    CHECK(!r0->capabilities(0, 1).xgmi); CHECK(r0->submit(c).error.code == ErrorCode::InvalidInput);
    for (bool throws : {false, true}) for (int fail_at : {0, 1, 3}) {
        Fake partial; partial.partial_at = fail_at; partial.throw_map = throws;
        bool caught = false;
        try { auto g = std::make_shared<PeerGroup>(two, Kind::Xgmi, memory.regions, partial); }
        catch (const std::runtime_error&) { caught = true; }
        CHECK(caught && partial.maps.size() == partial.unmaps.size());
        CHECK(partial.unmaps.front().ids.size() == 1);
        for (size_t i = 0; i < partial.maps.size(); ++i) {
            const auto& mapped = partial.maps[i];
            const auto& unmapped = partial.unmaps[partial.unmaps.size() - i - 1];
            CHECK(mapped.handle == unmapped.handle && mapped.ids == unmapped.ids);
        }
    }
    Fake fallback;
    bool refused = false;
    try { auto g = std::make_shared<PeerGroup>(pcie, Kind::Xgmi, memory.regions, fallback); }
    catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused && fallback.maps.empty());
    auto g = std::make_shared<PeerGroup>(pcie, Kind::Bar0P2p, memory.regions, fallback);
    auto p = g->rank(0); CHECK(!p->capabilities(0, 1).xgmi && p->capabilities(0, 1).peer_access);
    auto copy = p->submit(c); CHECK(!copy.error); CHECK(p->wait(copy.ticket, Timeout::max()).completion == Completion::Complete);
    CHECK(!g->close());
    std::cout << "contract: tickets, timeout/progress, bounds, failures, partial maps, explicit PCIe PASS\n";
}
void wait_and_failure_test(const Topology& two) {
    Fake fake; Memory memory(2, DType::F32);
    auto group = std::make_shared<PeerGroup>(two, Kind::Xgmi, memory.regions, fake);
    auto r0 = group->rank(0), r1 = group->rank(1);
    for (bool throws : {false, true}) {
        fake.fail_add = !throws; fake.throw_add = throws;
        auto a = r0->submit(AllReduce{memory.regions[0].payload, 0, 4}); CHECK(!a.error);
        Submission b;
        // Calls on distinct rank instances may overlap a blocked wait. No callback
        // runs until the missing rank submits; the group serializes backend access.
        std::thread participant([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            b = r1->submit(AllReduce{memory.regions[1].payload, 0, 4});
        });
        const auto result = r0->wait(a.ticket, Timeout::max());
        participant.join();
        CHECK(!b.error && result.completion == Completion::Failed);
        CHECK(result.error.code == ErrorCode::ExecutionFailed);
        CHECK(r1->wait(b.ticket, Timeout::zero()).completion == Completion::Failed);
    }
    fake.fail_add = fake.throw_add = false;
    auto a = r0->submit(AllReduce{memory.regions[0].payload, 0, 4});
    auto b = r1->submit(AllReduce{memory.regions[1].payload, 0, 4});
    CHECK(!a.error && !b.error);
    CHECK(r0->wait(a.ticket, Timeout::max()).completion == Completion::Complete);
    CHECK(r1->wait(b.ticket, Timeout::zero()).completion == Completion::Complete);
    CHECK(!group->close());
    std::cout << "wait: missing-rank blocking, add failures/throws, collective reuse PASS\n";
}
} // namespace
int main(int argc, char** argv) {
    try {
        CHECK(argc == 2); const std::string base = argv[1];
        topology_test(base); parser_failures(base);
        const auto two = detect(base + "/mi50_xgmi_hive_x2");
        const auto four = detect(base + "/mi50_xgmi_hive_x4");
        for (size_t n : {2, 3, 4}) for (auto dtype : {DType::F32, DType::F16})
            for (uint64_t count : {0, 1, 29}) reduction_test(n == 2 ? two : four, n, dtype, count);
        std::cout << "all-reduce: f32/f16 sums on 2/3/4 ranks; empty, short, uneven chunks; schedule PASS\n";
        contract_test(two, detect(base + "/mi50_pcie_x2"));
        wait_and_failure_test(two);
        std::cout << "VJ-300 CPU qualification PASS (no hardware claim)\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
