// SPDX-License-Identifier: AGPL-3.0-only
// Unit tests for core/vj_preflight_guards.hpp: every mechanical host gate is proven red-then-green.
// Covers (1) AQL dispatches*M < 2048, (2) work-item grid_x % wg_x == 0, (3) VA != 0 for KFD
// upload/download, (4) staged AQL packet room fail-closed, (5) SHA-256 HSACO manifest verification
// (clean accepted + corrupt/stale/missing/unlisted refused). CPU only: no device or /dev/kfd.
#include "core/vj_preflight_guards.hpp"
#include "core/kfd_aql.hpp"
#include "tests/test_common.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace vegajet::preflight_guards;
namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path path;
    TempDir() {
        std::string t = (fs::temp_directory_path() / "vj_preflight_guards_XXXXXX").string();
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
    std::ofstream(p, std::ios::binary) << text;
}

void test_aql_packet_count() {
    // Green controls.
    VJ_CHECK(check_aql_packet_count(0, 1).ok);
    VJ_CHECK(check_aql_packet_count(1, 1).ok);
    VJ_CHECK(check_aql_packet_count(81, 12).ok);       // 972 < 2048 (persistent verify program)
    VJ_CHECK(check_aql_packet_count(kAqlMaxDispatchPackets, 1).ok);  // 2047 < 2048 boundary
    // Red controls: exactly 2048 and over must fail closed, without wrapping.
    const auto at_cap = check_aql_packet_count(2048, 1);
    VJ_CHECK(!at_cap.ok && at_cap.why.find("2048") != std::string::npos);
    const auto m64 = check_aql_packet_count(64, 64);   // the HY4 M=64 overflow shape
    VJ_CHECK(!m64.ok && m64.why.find("4096") != std::string::npos);
    VJ_CHECK(!check_aql_packet_count(32, 64).ok);      // 2048
    VJ_CHECK(!check_aql_packet_count(1, 0).ok);        // zero M is a caller bug
    const auto overflow = check_aql_packet_count(UINT64_MAX, 2);
    VJ_CHECK(!overflow.ok && overflow.why.find("overflow") != std::string::npos);
    // Custom ring capacity follows the same strict < rule.
    VJ_CHECK(check_aql_packet_count(7, 1, 8).ok);
    VJ_CHECK(!check_aql_packet_count(8, 1, 8).ok);
    VJ_CHECK(!check_aql_packet_count(4, 2, 8).ok);     // 8 >= 8
    VJ_CHECK(!check_aql_packet_count(1, 1, 0).ok);

    // Staged window guard (enqueue path): one slot reserved for the closing barrier.
    VJ_CHECK(check_staged_packet_room(0).ok);
    VJ_CHECK(check_staged_packet_room(kAqlMaxDispatchPackets - 1u).ok);
    const auto full = check_staged_packet_room(kAqlMaxDispatchPackets);
    VJ_CHECK(!full.ok && full.why.find("ring_packets") != std::string::npos);
    VJ_CHECK(!check_staged_packet_room(1, 0).ok);
}

void test_aql_chunked_submit() {
    AqlChunkPlan plan;
    // Single-chunk fast path: total <= 1536 stays one submission (no extra chunk/wait).
    VJ_CHECK(plan_aql_chunks(918, plan).ok);
    VJ_CHECK(plan.chunks == 1 && plan.chunk_cap == kAqlChunkCapPackets && plan.total_dispatches == 918);
    VJ_CHECK(plan_aql_chunks(kAqlChunkCapPackets, plan).ok && plan.chunks == 1);
    VJ_CHECK(check_aql_chunk_packet_count(918).ok);
    VJ_CHECK(check_aql_chunked_packet_count(918, 1, kAqlRingPackets, kAqlChunkCapPackets, &plan).ok);
    VJ_CHECK(plan.chunks == 1);

    // Multi-chunk path: 918 launches * M=5 = 4590 -> 3 chunks (1536, 1536, 1518), each strictly < 2048.
    VJ_CHECK(plan_aql_chunks(4590, plan).ok);
    VJ_CHECK(plan.chunks == 3 && plan.total_dispatches == 4590);
    {
        uint64_t off = 0;
        const uint64_t expect[3] = {1536, 1536, 1518};
        for (int i = 0; i < 3; ++i) {
            const uint64_t n = (4590 - off < plan.chunk_cap) ? (4590 - off) : plan.chunk_cap;
            VJ_CHECK(n == expect[i]);
            VJ_CHECK(n > 0 && n < kAqlRingPackets && n <= kAqlChunkCapPackets);
            VJ_CHECK(check_aql_chunk_packet_count(n, plan.chunk_cap, kAqlRingPackets).ok);
            off += n;
        }
        VJ_CHECK(off == 4590);
    }
    VJ_CHECK(check_aql_chunked_packet_count(918, 5, kAqlRingPackets, kAqlChunkCapPackets, &plan).ok);
    VJ_CHECK(plan.chunks == 3 && plan.total_dispatches == 4590);
    // M=6 with 400 dispatches/token = 2400 -> 2 chunks.
    VJ_CHECK(check_aql_chunked_packet_count(400, 6, kAqlRingPackets, kAqlChunkCapPackets, &plan).ok);
    VJ_CHECK(plan.chunks == 2);

    // Negative controls: forced chunk_cap >= ring_packets ALWAYS fails closed, never one huge ring fill.
    const auto bad_at_ring = plan_aql_chunks(4590, plan, 2048, 2048);
    VJ_CHECK(!bad_at_ring.ok && bad_at_ring.why.find("2048") != std::string::npos &&
             bad_at_ring.why.find("chunk_cap") != std::string::npos);
    VJ_CHECK(!plan_aql_chunks(4590, plan, 2049, 2048).ok);
    VJ_CHECK(!check_aql_chunk_packet_count(1536, 2048, 2048).ok);
    VJ_CHECK(!check_aql_chunked_packet_count(918, 5, kAqlRingPackets, 2048).ok);
    VJ_CHECK(!check_aql_chunked_packet_count(918, 5, kAqlRingPackets, 0).ok);
    // Chunk larger than cap or >= ring still refused.
    VJ_CHECK(!check_aql_chunk_packet_count(1537, 1536, kAqlRingPackets).ok);
    VJ_CHECK(!check_aql_chunk_packet_count(2048, 1536, kAqlRingPackets).ok);
    // Overflow and zero M keep failing closed.
    VJ_CHECK(!check_aql_chunked_packet_count(UINT64_MAX, 2).ok);
    VJ_CHECK(!check_aql_chunked_packet_count(1, 0).ok);
    VJ_CHECK(!check_aql_chunk_packet_count(1, 0).ok);
}

void test_aql_prebaked_fences() {
    using namespace vegajet::kfd;
    // No system collective: only the first packet acquires system scope and only the final packet releases it.
    {
        uint8_t barriers[4] = {1, 1, 1, 1}, sysc[4] = {0, 0, 0, 0};
        uint16_t acq[4] = {}, rel[4] = {};
        assign_aql_batch_fences(4, barriers, sysc, false, acq, rel);
        VJ_CHECK(acq[0] == kFenceScopeSystem);
        for (int i = 1; i < 4; ++i) VJ_CHECK(acq[i] == kFenceScopeAgent);
        for (int i = 0; i < 3; ++i) VJ_CHECK(rel[i] == kFenceScopeAgent);
        VJ_CHECK(rel[3] == kFenceScopeSystem);
    }
    // BAR0 AllReduce at index 4: prior packet releases system, collective acq/rel system, next packet acquires system,
    // final packet releases system; all ordinary intra-rank dispatches stay AGENT/AGENT.
    {
        constexpr int n = 8;
        uint8_t barriers[n], sysc[n] = {};
        for (int i = 0; i < n; ++i) barriers[i] = 1;
        sysc[4] = 1;
        uint16_t acq[n] = {}, rel[n] = {};
        assign_aql_batch_fences(n, barriers, sysc, false, acq, rel);
        VJ_CHECK(acq[0] == kFenceScopeSystem && acq[4] == kFenceScopeSystem && acq[5] == kFenceScopeSystem);
        for (int i : {1, 2, 3, 6, 7}) VJ_CHECK(acq[i] == kFenceScopeAgent);
        VJ_CHECK(rel[3] == kFenceScopeSystem && rel[4] == kFenceScopeSystem && rel[7] == kFenceScopeSystem);
        for (int i : {0, 1, 2, 5, 6}) VJ_CHECK(rel[i] == kFenceScopeAgent);
    }
    // Barrier-free wave: middle packets acquire NONE; a system collective forces its own and the next barrier bit.
    {
        uint8_t barriers[4] = {1, 0, 0, 1}, sysc[4] = {0, 0, 0, 0};
        uint16_t acq[4] = {}, rel[4] = {};
        assign_aql_batch_fences(4, barriers, sysc, false, acq, rel);
        VJ_CHECK(barriers[0] == 1 && barriers[1] == 0 && barriers[2] == 0 && barriers[3] == 1);
        VJ_CHECK(acq[0] == kFenceScopeSystem && acq[1] == kFenceScopeNone && acq[2] == kFenceScopeNone &&
                 acq[3] == kFenceScopeAgent);
        VJ_CHECK(rel[3] == kFenceScopeSystem && rel[1] == kFenceScopeAgent && rel[2] == kFenceScopeAgent);
        uint8_t barriers2[4] = {1, 0, 0, 1}, sysc2[4] = {1, 0, 0, 0};
        assign_aql_batch_fences(4, barriers2, sysc2, false, acq, rel);
        VJ_CHECK(barriers2[1] == 1 && acq[1] == kFenceScopeSystem && rel[0] == kFenceScopeSystem);
    }
}

void test_workitem_grid() {
    // Green controls: grid_x is work-items and divisible by wg_x.
    VJ_CHECK(check_batch_grid_x(2048, 256).ok);
    VJ_CHECK(check_batch_grid_x(256, 256).ok);
    VJ_CHECK(check_batch_grid_x(64, 64).ok);
    VJ_CHECK(check_workitem_grid(128, 4, 1, 64, 2, 1).ok);
    // Red controls: a workgroup count passed as grid_x, or a non-multiple / zero workgroup.
    const auto wg_count = check_batch_grid_x(8, 256);
    VJ_CHECK(!wg_count.ok && wg_count.why.find("work-items") != std::string::npos);
    VJ_CHECK(!check_batch_grid_x(2047, 256).ok);
    VJ_CHECK(!check_batch_grid_x(256, 0).ok);
    VJ_CHECK(!check_batch_grid_x(0, 256).ok);
    VJ_CHECK(!check_workitem_grid(128, 3, 1, 64, 2, 1).ok);
    VJ_CHECK(!check_workitem_grid(128, 4, 1, 64, 2, 3).ok);
}

void test_kfd_va() {
    // Green control.
    VJ_CHECK(check_kfd_va(0x100000ULL, 4096, "upload").ok);
    VJ_CHECK(check_kfd_va(UINT64_MAX - 1u, 1, "download").ok);
    // Red controls: the W05 zero-VA page fault and a wrapping range.
    const auto zero_up = check_kfd_va(0, 4096, "upload");
    VJ_CHECK(!zero_up.ok && zero_up.why.find("VA == 0") != std::string::npos);
    const auto zero_down = check_kfd_va(0, sizeof(uint64_t), "download");
    VJ_CHECK(!zero_down.ok && zero_down.why.find("download") != std::string::npos);
    VJ_CHECK(!check_kfd_va(UINT64_MAX, 2, "upload").ok);
}

void test_hsaco_manifest() {
    TempDir tmp;
    const fs::path obj = tmp.path / "vj_fixture.hsaco";
    const std::string body = std::string("\x7f""ELF\x02\x01\x01", 7) + "fixture-code-object-bytes";
    put(obj, body);
    const vegajet::bundle::Digest digest = vegajet::bundle::sha256(reinterpret_cast<const uint8_t*>(body.data()), body.size());
    const std::string hex = vegajet::bundle::to_hex(digest);
    const fs::path manifest = tmp.path / "SHA256SUMS";
    put(manifest, hex + " " + std::to_string(body.size()) + " vj_fixture.hsaco\n");

    // Green: exact digest and size accepted; the startup pair prints (resolved_path, sha256).
    const auto ok = verify_hsaco_manifest(obj.string());
    VJ_CHECK(ok.ok);
    VJ_CHECK(ok.sha256_hex == hex);
    VJ_CHECK(ok.resolved_path.find("vj_fixture.hsaco") != std::string::npos);
    VJ_CHECK(ok.pair() == "(" + ok.resolved_path + ", " + hex + ")");
    const auto ok_bytes = verify_hsaco_manifest_bytes(obj.string(), reinterpret_cast<const uint8_t*>(body.data()), body.size());
    VJ_CHECK(ok_bytes.ok && ok_bytes.sha256_hex == hex && ok_bytes.resolved_path == ok.resolved_path);

    // Red: corrupted object (same name, different content) refused with digest mismatch.
    const std::string corrupt = std::string("\x7f""ELF\x02\x01\x01", 7) + "fixture-code-object-BYTEZ";
    const auto r_corrupt = verify_hsaco_manifest_bytes(obj.string(), reinterpret_cast<const uint8_t*>(corrupt.data()),
                                                      corrupt.size());
    VJ_CHECK(!r_corrupt.ok && r_corrupt.why.find("sha256") != std::string::npos);

    // Red: stale manifest size (object replaced with a different length) refused.
    std::string wrong_size = hex + " " + std::to_string(body.size() + 1) + " vj_fixture.hsaco\n";
    put(manifest, wrong_size);
    const auto r_size = verify_hsaco_manifest(obj.string());
    VJ_CHECK(!r_size.ok && r_size.why.find("size") != std::string::npos);

    // Red: digest mismatch in manifest refused.
    std::string wrong_hex = hex;
    wrong_hex[0] = (wrong_hex[0] == '0') ? '1' : '0';
    put(manifest, wrong_hex + " " + std::to_string(body.size()) + " vj_fixture.hsaco\n");
    const auto r_digest = verify_hsaco_manifest(obj.string());
    VJ_CHECK(!r_digest.ok && r_digest.why.find("sha256") != std::string::npos);

    // Red: object not listed in manifest refused.
    put(manifest, hex + " " + std::to_string(body.size()) + " some_other.hsaco\n");
    const auto r_unlisted = verify_hsaco_manifest(obj.string());
    VJ_CHECK(!r_unlisted.ok && r_unlisted.why.find("not listed") != std::string::npos);

    // Red: missing manifest refused (fail closed: not just --warm-arms).
    fs::remove(manifest);
    const auto r_missing = verify_hsaco_manifest(obj.string());
    VJ_CHECK(!r_missing.ok && r_missing.why.find("manifest") != std::string::npos);

    // Red: malformed manifest refused.
    put(manifest, "not-a-sha badsize vj_fixture.hsaco\n");
    const auto r_bad = verify_hsaco_manifest(obj.string());
    VJ_CHECK(!r_bad.ok);

    // Explicit manifest override is honoured.
    const fs::path alt = tmp.path / "alt.sums";
    put(alt, hex + " " + std::to_string(body.size()) + " vj_fixture.hsaco\n");
    const auto r_alt = verify_hsaco_manifest(obj.string(), alt.string());
    VJ_CHECK(r_alt.ok && r_alt.manifest_path == alt.string());

    // Red: missing file.
    const auto r_nofile = verify_hsaco_manifest((tmp.path / "absent.hsaco").string());
    VJ_CHECK(!r_nofile.ok);
}

}  // namespace

int main() {
    test_aql_packet_count();
    test_aql_chunked_submit();
    test_aql_prebaked_fences();
    test_workitem_grid();
    test_kfd_va();
    test_hsaco_manifest();
    std::printf("test_preflight_guards: OK\n");
    return 0;
}
