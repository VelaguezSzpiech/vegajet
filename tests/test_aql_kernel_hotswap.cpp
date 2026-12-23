// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU unit test for the Plasm-style AQL kernel_object hot-swap helper (core/kfd_aql.hpp).
// No device, no /dev/kfd, no gpuq: a synthetic 700-packet AQL ring is patched in place.
// Verifies (a) 700-packet in-place patching completes in < 1 ms, (b) every fence (AGENT/SYSTEM),
// kernarg address, geometry and other packet byte is preserved, and (c) fail-closed preflight on
// kernel_object == 0, mismatched kernarg_size, bad grid, and a non-matching SHA256SUMS manifest.
#include "core/kfd_aql.hpp"
#include "tests/test_common.hpp"

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace vegajet::kfd;
namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path path;
    TempDir() {
        std::string t = (fs::temp_directory_path() / "vj_aql_hotswap_XXXXXX").string();
        VJ_CHECK(mkdtemp(t.data()) != nullptr);
        path = t;
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void put(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary);
    VJ_CHECK(f.good());
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
    VJ_CHECK(f.good());
}

uint16_t acq_of(uint16_t h) { return static_cast<uint16_t>((h >> 9) & 3u); }
uint16_t rel_of(uint16_t h) { return static_cast<uint16_t>((h >> 11) & 3u); }

}  // namespace

int main() {
    TempDir tmp;
    const fs::path obj = tmp.path / "vj_hotswap_fixture.hsaco";
    const std::string body = std::string("\x7f" "ELF\x02\x01\x01", 7) + "hotswap-fixture-code-object-v2";
    put(obj, body);
    const auto digest = vegajet::bundle::sha256(reinterpret_cast<const uint8_t*>(body.data()), body.size());
    const std::string hex = vegajet::bundle::to_hex(digest);
    const fs::path manifest = tmp.path / "SHA256SUMS";
    put(manifest, hex + " " + std::to_string(body.size()) + " vj_hotswap_fixture.hsaco\n");
    const std::string path = obj.string();

    constexpr uint64_t old_ko = 0x1122334455660000ULL;
    constexpr uint64_t new_ko = 0x778899aabbcc0000ULL;
    constexpr uint32_t kernarg_size = 24u;
    constexpr size_t kPacketCount = 700u;

    // Build a 700-packet synthetic AQL ring with mixed AGENT/SYSTEM fences (two system collectives).
    std::vector<AqlDispatchPacket> ring(kPacketCount);
    std::vector<uint8_t> barriers(kPacketCount, 1u), sysc(kPacketCount, 0u);
    sysc[128] = 1u;
    sysc[512] = 1u;
    std::vector<uint16_t> acq(kPacketCount), rel(kPacketCount);
    assign_aql_batch_fences(kPacketCount, barriers.data(), sysc.data(), false, acq.data(), rel.data());
    for (size_t i = 0; i < kPacketCount; ++i) {
        auto& p = ring[i];
        std::memset(&p, 0, sizeof(p));
        p.header = make_aql_header(kPacketTypeKernelDispatch, barriers[i] != 0u, acq[i], rel[i]);
        p.setup = 3u;
        p.workgroup_size_x = 256u;
        p.workgroup_size_y = 1u;
        p.workgroup_size_z = 1u;
        p.grid_size_x = 256u * static_cast<uint32_t>((i % 4u) + 1u);
        p.grid_size_y = 1u;
        p.grid_size_z = 1u;
        p.private_segment_size = 0u;
        p.group_segment_size = static_cast<uint32_t>((i % 5u) * 256u);
        p.kernel_object = old_ko;
        p.kernarg_address = 0x90000000ULL + static_cast<uint64_t>(i) * 0x100ULL;
        p.reserved2 = 0x12340000ULL + static_cast<uint64_t>(i);
        p.completion_signal = (i % 7u == 0u) ? 0ULL : (0xabc000ULL + static_cast<uint64_t>(i));
    }
    const std::vector<AqlDispatchPacket> original = ring;

    // Confirm the fixture really carries both AGENT and SYSTEM fences.
    bool saw_agent = false, saw_system = false;
    for (const auto& p : ring) {
        if (acq_of(p.header) == kFenceScopeAgent || rel_of(p.header) == kFenceScopeAgent) saw_agent = true;
        if (acq_of(p.header) == kFenceScopeSystem || rel_of(p.header) == kFenceScopeSystem) saw_system = true;
    }
    VJ_CHECK(saw_agent && saw_system);

    // (a) In-place patch across the 700-packet ring in < 1 ms (best of 5 runs to avoid host scheduling noise).
    double best_ms = 1e9;
    AqlKernelHotswapResult r;
    for (int run = 0; run < 5; ++run) {
        ring = original;
        const auto t0 = std::chrono::steady_clock::now();
        r = patch_prebaked_kernel_object(ring.data(), ring.size(), old_ko, new_ko, kernarg_size, kernarg_size, path);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (ms < best_ms) best_ms = ms;
        VJ_CHECK(r.ok);
        VJ_CHECK(r.patched == kPacketCount);
        VJ_CHECK(r.sha256_hex == hex);
    }
    VJ_CHECK(best_ms < 1.0);
    std::printf("test_aql_kernel_hotswap: %zu-packet in-place patch = %.4f ms (< 1 ms)\n",
                kPacketCount, best_ms);

    // (b) Fences (AGENT/SYSTEM), kernargs and every other byte preserved; only kernel_object changed.
    for (size_t i = 0; i < kPacketCount; ++i) {
        AqlDispatchPacket expected = original[i];
        expected.kernel_object = new_ko;
        VJ_CHECK(std::memcmp(&expected, &ring[i], sizeof(AqlDispatchPacket)) == 0);
        VJ_CHECK(ring[i].header == original[i].header);
        VJ_CHECK(ring[i].kernarg_address == original[i].kernarg_address);
        VJ_CHECK(ring[i].kernel_object == new_ko);
    }

    // (c1) Fail closed on new kernel_object == 0, old kernel_object == 0 and a zero packet kernel_object.
    {
        ring = original;
        const auto zero_new = patch_prebaked_kernel_object(ring.data(), ring.size(), old_ko, 0ULL,
                                                           kernarg_size, kernarg_size, path);
        VJ_CHECK(!zero_new.ok && zero_new.why.find("kernel_object") != std::string::npos);
        VJ_CHECK(std::memcmp(ring.data(), original.data(), ring.size() * sizeof(AqlDispatchPacket)) == 0);

        const auto zero_old = patch_prebaked_kernel_object(ring.data(), ring.size(), 0ULL, new_ko,
                                                           kernarg_size, kernarg_size, path);
        VJ_CHECK(!zero_old.ok && zero_old.why.find("kernel_object") != std::string::npos);

        ring = original;
        ring[42].kernel_object = 0ULL;
        const std::vector<AqlDispatchPacket> zero_pkt_before = ring;
        const auto zero_pkt = patch_prebaked_kernel_object(ring.data(), ring.size(), old_ko, new_ko,
                                                           kernarg_size, kernarg_size, path);
        VJ_CHECK(!zero_pkt.ok && zero_pkt.why.find("kernel_object") != std::string::npos);
        VJ_CHECK(std::memcmp(ring.data(), zero_pkt_before.data(), ring.size() * sizeof(AqlDispatchPacket)) == 0);
    }

    // (c2) Fail closed on mismatched kernarg_size, bad grid and a non-matching SHA256SUMS manifest.
    {
        ring = original;
        const auto bad_ka = patch_prebaked_kernel_object(ring.data(), ring.size(), old_ko, new_ko,
                                                         kernarg_size, kernarg_size + 8u, path);
        VJ_CHECK(!bad_ka.ok && bad_ka.why.find("kernarg_size") != std::string::npos);
        VJ_CHECK(std::memcmp(ring.data(), original.data(), ring.size() * sizeof(AqlDispatchPacket)) == 0);

        ring = original;
        ring[17].grid_size_x = 257u;  // not a multiple of workgroup_size_x (256)
        const std::vector<AqlDispatchPacket> bad_grid_before = ring;
        const auto bad_grid = patch_prebaked_kernel_object(ring.data(), ring.size(), old_ko, new_ko,
                                                           kernarg_size, kernarg_size, path);
        VJ_CHECK(!bad_grid.ok && bad_grid.why.find("grid") != std::string::npos);
        VJ_CHECK(std::memcmp(ring.data(), bad_grid_before.data(), ring.size() * sizeof(AqlDispatchPacket)) == 0);

        ring = original;
        const fs::path bad_manifest = tmp.path / "BADSUMS";
        std::string wrong_hex = hex;
        wrong_hex[0] = (wrong_hex[0] == '0') ? '1' : '0';
        put(bad_manifest, wrong_hex + " " + std::to_string(body.size()) + " vj_hotswap_fixture.hsaco\n");
        const auto bad_sha = patch_prebaked_kernel_object(ring.data(), ring.size(), old_ko, new_ko,
                                                          kernarg_size, kernarg_size, path, bad_manifest.string());
        VJ_CHECK(!bad_sha.ok && bad_sha.why.find("SHA256SUMS") != std::string::npos);
        VJ_CHECK(std::memcmp(ring.data(), original.data(), ring.size() * sizeof(AqlDispatchPacket)) == 0);
    }

    // (d) AqlPrebakedState overload repoints the baked launch spec and preserves packet bytes/fences.
    {
        LoadedKernel old_kernel;
        old_kernel.name = "vj_hotswap_fixture";
        old_kernel.kd_gpu_va = old_ko;
        old_kernel.kernarg_size = kernarg_size;
        LoadedKernel new_kernel = old_kernel;
        new_kernel.kd_gpu_va = new_ko;

        AqlPrebakedState state;
        state.valid = true;
        state.packets = original;
        state.spec.resize(kPacketCount);
        for (auto& sp : state.spec) sp.kernel = &old_kernel;
        const auto st_res = patch_prebaked_kernel_object(state, old_kernel, new_kernel, path);
        VJ_CHECK(st_res.ok && st_res.patched == kPacketCount);
        for (size_t i = 0; i < kPacketCount; ++i) {
            VJ_CHECK(state.spec[i].kernel == &new_kernel);
            AqlDispatchPacket expected = original[i];
            expected.kernel_object = new_ko;
            VJ_CHECK(std::memcmp(&expected, &state.packets[i], sizeof(AqlDispatchPacket)) == 0);
        }
    }

    std::printf("test_aql_kernel_hotswap: PASS\n");
    return 0;
}
