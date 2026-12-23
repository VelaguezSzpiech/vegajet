// SPDX-License-Identifier: AGPL-3.0-only
// Mechanical host preflight guards for the KFD runtime and VM engine.
//
// Every guard in this file is pure host logic: no KFD ioctl, no device node, no GPU toolchain.
// The same functions are called by the runtime before it submits work and by the offline unit
// tests with deliberate negative-control inputs (red-then-green):
//
//   1. AQL packet count    : every individual ring submission has dispatches * M < ring_packets (2,048).
//                            Batches larger than one safe chunk are split across multiple submissions.
//                            Overflow-safe, fail closed.
//   2. Work-item grid      : BatchDispatch.grid_x is work-items, so grid_x % wg_x == 0; checked for
//                            all three dimensions (a workgroup count passed as grid_x is caught).
//   3. KFD transfer VA     : VA != 0 (and VA + bytes does not wrap) before every upload / download.
//   4. HSACO SHA-256       : every code object is verified against the directory's SHA256SUMS
//                            manifest on every launch (not only --warm-arms). Missing, unlisted,
//                            resized or digest-mismatched objects are refused. The accepted
//                            (resolved_path, sha256) pair is printed on startup.
//
// The header reuses core/hsaco_bundle.hpp for the FIPS 180-4 SHA-256 and the fail-closed manifest
// parser, so there is exactly one manifest grammar in the tree.
#pragma once

#include "core/hsaco_bundle.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace vegajet::preflight_guards {

// Must match KfdAqlQueue::ring_packets (core/kfd_device.cpp prepare_aql_queue).
constexpr uint64_t kAqlRingPackets = 2048u;
// One ring slot is reserved for the closing BARRIER_AND packet of a submission.
constexpr uint64_t kAqlMaxDispatchPackets = kAqlRingPackets - 1u;

struct GuardResult {
    bool ok = true;
    std::string why;

    static GuardResult pass() { return {}; }
    static GuardResult fail(std::string reason) { return {false, std::move(reason)}; }
};

// 1. AQL packet-count preflight: `dispatches * tokens_m` must be strictly below the ring capacity.
//    Zero tokens is a caller bug and fails closed. The multiplication never wraps: the bound is
//    computed by division, and a hypothetical overflow is reported with the literal operands.
inline GuardResult check_aql_packet_count(uint64_t dispatches, uint64_t tokens_m,
                                          uint64_t ring_packets = kAqlRingPackets) {
    if (ring_packets == 0) return GuardResult::fail("AQL packet preflight: ring_packets is 0");
    if (tokens_m == 0) return GuardResult::fail("AQL packet preflight: tokens M must be > 0");
    if (dispatches == 0) return GuardResult::pass();
    const uint64_t max_dispatches = (ring_packets - 1u) / tokens_m;
    if (dispatches > max_dispatches) {
        std::string product;
        if (dispatches > UINT64_MAX / tokens_m)
            product = "overflow";
        else
            product = std::to_string(dispatches * tokens_m);
        return GuardResult::fail("AQL packet preflight: dispatches=" + std::to_string(dispatches) + " x M=" +
                                 std::to_string(tokens_m) + " = " + product + " >= ring_packets " +
                                 std::to_string(ring_packets) + " (must be < " + std::to_string(ring_packets) +
                                 "; fail closed before submitting to the KFD ring)");
    }
    return GuardResult::pass();
}

// Chunked multi-submit: a dispatch list larger than one safe AQL window is submitted in chunks. The cap is
// strictly below ring_packets so one ring submission can never approach the 2,048-packet ring capacity
// (leaving room for the closing completion barrier and the ring-guard reserve). A forced chunk_cap >= ring_packets
// is a hard error, never a silent single huge submission.
constexpr uint64_t kAqlChunkCapPackets = 1536u;
static_assert(kAqlChunkCapPackets > 0u && kAqlChunkCapPackets < kAqlMaxDispatchPackets,
              "AQL chunk cap must stay strictly below ring_packets - 1");
// Batched speculative verify (VEGAJET_DS41_VERIFY M=4: 360 per-token launches x 4 + 162 M-token launches =
// 1,602 dispatches) fits ONE ring window with its closing completion barrier: 1,983 dispatches + 1 barrier =
// 1,984 = AqlRingGuard limit (2,048 - 64 reserve). The pre-baked verify path uses this cap so an M=4 verify
// never splits at 1,536 packets and never inserts a mid-step wait/drain between chunks. Other batch paths keep
// the conservative 1,536 cap above.
constexpr uint64_t kAqlVerifyChunkCapPackets = kAqlRingPackets - 64u - 1u;  // 1983
static_assert(kAqlVerifyChunkCapPackets > kAqlChunkCapPackets &&
              kAqlVerifyChunkCapPackets < kAqlMaxDispatchPackets,
              "AQL verify chunk cap must fit the ring guard window (dispatch + closing barrier <= 2048 - 64)");

struct AqlChunkPlan {
    uint64_t total_dispatches = 0;
    uint64_t chunk_cap = 0;
    uint64_t chunks = 0;
};

// Plans ceil(total_dispatches / chunk_cap) submissions. Fails closed when chunk_cap is zero or >= ring_packets.
inline GuardResult plan_aql_chunks(uint64_t total_dispatches, AqlChunkPlan& out,
                                   uint64_t chunk_cap = kAqlChunkCapPackets,
                                   uint64_t ring_packets = kAqlRingPackets) {
    out = {};
    if (ring_packets == 0) return GuardResult::fail("AQL chunk plan: ring_packets is 0");
    if (chunk_cap == 0) return GuardResult::fail("AQL chunk plan: chunk_cap is 0");
    if (chunk_cap >= ring_packets)
        return GuardResult::fail("AQL chunk plan: chunk_cap=" + std::to_string(chunk_cap) + " >= ring_packets " +
                                 std::to_string(ring_packets) + " (must be < " + std::to_string(ring_packets) +
                                 "; fail closed before submitting to the KFD ring)");
    out.total_dispatches = total_dispatches;
    out.chunk_cap = chunk_cap;
    out.chunks = total_dispatches == 0 ? 0u : (1u + (total_dispatches - 1u) / chunk_cap);
    return GuardResult::pass();
}

// Per-chunk guard: the chunk must respect its own cap and must strictly satisfy chunk_packets < ring_packets.
inline GuardResult check_aql_chunk_packet_count(uint64_t chunk_dispatches,
                                                uint64_t chunk_cap = kAqlChunkCapPackets,
                                                uint64_t ring_packets = kAqlRingPackets) {
    if (chunk_cap == 0) return GuardResult::fail("AQL chunk preflight: chunk_cap is 0");
    if (chunk_cap >= ring_packets)
        return GuardResult::fail("AQL chunk preflight: chunk_cap=" + std::to_string(chunk_cap) + " >= ring_packets " +
                                 std::to_string(ring_packets) + " (must be < " + std::to_string(ring_packets) +
                                 "; fail closed before submitting to the KFD ring)");
    if (chunk_dispatches > chunk_cap)
        return GuardResult::fail("AQL chunk preflight: chunk dispatches=" + std::to_string(chunk_dispatches) +
                                 " > chunk_cap=" + std::to_string(chunk_cap));
    return check_aql_packet_count(chunk_dispatches, 1u, ring_packets);
}

// Chunk-aware form of check_aql_packet_count: the total `dispatches * tokens_m` may exceed ring_packets because
// the submit path splits it into safe chunks, but every chunk still has to pass check_aql_chunk_packet_count.
// Overflow, zero M and a forced chunk_cap >= ring_packets remain hard failures.
inline GuardResult check_aql_chunked_packet_count(uint64_t dispatches, uint64_t tokens_m,
                                                  uint64_t ring_packets = kAqlRingPackets,
                                                  uint64_t chunk_cap = kAqlChunkCapPackets,
                                                  AqlChunkPlan* plan_out = nullptr) {
    if (ring_packets == 0) return GuardResult::fail("AQL packet preflight: ring_packets is 0");
    if (tokens_m == 0) return GuardResult::fail("AQL packet preflight: tokens M must be > 0");
    if (dispatches != 0 && dispatches > UINT64_MAX / tokens_m)
        return GuardResult::fail("AQL packet preflight: dispatches=" + std::to_string(dispatches) + " x M=" +
                                 std::to_string(tokens_m) + " = overflow");
    const uint64_t total = dispatches * tokens_m;
    AqlChunkPlan plan;
    if (const auto g = plan_aql_chunks(total, plan, chunk_cap, ring_packets); !g.ok) return g;
    if (total > 0) {
        const uint64_t first = total < plan.chunk_cap ? total : plan.chunk_cap;
        if (const auto g = check_aql_chunk_packet_count(first, plan.chunk_cap, ring_packets); !g.ok) return g;
        const uint64_t last = (total % plan.chunk_cap == 0u) ? plan.chunk_cap : (total % plan.chunk_cap);
        if (last != first)
            if (const auto g = check_aql_chunk_packet_count(last, plan.chunk_cap, ring_packets); !g.ok) return g;
    }
    if (plan_out) *plan_out = plan;
    return GuardResult::pass();
}

// The running "staged since last publish" window bound used by Device::enqueue_kernel. A submission
// may stage at most ring_packets - 1 dispatch packets so its closing barrier always fits.
inline GuardResult check_staged_packet_room(uint64_t staged, uint64_t ring_packets = kAqlRingPackets) {
    if (ring_packets == 0) return GuardResult::fail("AQL ring staged guard: ring_packets is 0");
    if (staged >= ring_packets - 1u)
        return GuardResult::fail("AQL ring staged guard: " + std::to_string(staged) +
                                 " packets already staged, ring_packets=" + std::to_string(ring_packets) +
                                 " (must stay < ring_packets with one slot reserved for the closing barrier)");
    return GuardResult::pass();
}

// 2. Grid is HSA work-items; workgroup size divides it exactly in every dimension.
inline GuardResult check_workitem_grid(uint32_t grid_x, uint32_t grid_y, uint32_t grid_z, uint32_t wg_x,
                                       uint32_t wg_y, uint32_t wg_z) {
    if (wg_x == 0 || wg_y == 0 || wg_z == 0)
        return GuardResult::fail("grid preflight: workgroup size is zero (" + std::to_string(wg_x) + "x" +
                                 std::to_string(wg_y) + "x" + std::to_string(wg_z) + ")");
    if (grid_x == 0 || grid_y == 0 || grid_z == 0)
        return GuardResult::fail("grid preflight: grid is zero (" + std::to_string(grid_x) + "x" +
                                 std::to_string(grid_y) + "x" + std::to_string(grid_z) + ")");
    if (grid_x % wg_x != 0)
        return GuardResult::fail("grid preflight: grid_x=" + std::to_string(grid_x) + " is not a multiple of wg_x=" +
                                 std::to_string(wg_x) + " (grid must be work-items, not workgroups)");
    if (grid_y % wg_y != 0)
        return GuardResult::fail("grid preflight: grid_y=" + std::to_string(grid_y) + " is not a multiple of wg_y=" +
                                 std::to_string(wg_y));
    if (grid_z % wg_z != 0)
        return GuardResult::fail("grid preflight: grid_z=" + std::to_string(grid_z) + " is not a multiple of wg_z=" +
                                 std::to_string(wg_z));
    return GuardResult::pass();
}

inline GuardResult check_batch_grid_x(uint32_t grid_x, uint32_t wg_x) {
    return check_workitem_grid(grid_x, 1u, 1u, wg_x, 1u, 1u);
}

// 3. VA guard before every KFD upload / download. Rejects zero VAs and wrapping ranges.
inline GuardResult check_kfd_va(uint64_t va, uint64_t bytes, const char* operation) {
    const std::string op = operation ? operation : "kfd transfer";
    if (va == 0) return GuardResult::fail(op + ": refusing transfer with VA == 0");
    if (bytes != 0 && va > UINT64_MAX - bytes)
        return GuardResult::fail(op + ": VA 0x" + std::to_string(va) + " + " + std::to_string(bytes) +
                                 " wraps the 64-bit address space");
    return GuardResult::pass();
}


// 5. BAR0 AllReduce / cross-rank system-collective preflight (DS41 verify / DSpark / decode).
//    Every BAR0 AllReduce in a submit window is checked before the KFD ring is touched:
//      * ar_tiles <= 64 (the BAR0 flag index is tile & 63; tile 64 aliases tile 0);
//      * system_collective == 1 (AMDA system fence boundary);
//      * a non-zero, monotonically increasing epoch (stale/equal/zero epochs fail closed);
//      * non-zero descriptor / primary operand VA (kernel_object and va);
//      * the submit chunk stays strictly below the 2,048-packet AQL ring capacity.
constexpr uint32_t kBar0ArFlagTiles = 64u;

inline constexpr bool bar0_epoch_advances(uint64_t previous, uint32_t epoch) {
    return epoch > previous && epoch < (1u << 29); // drain and clear before reuse, never accept wrap
}

struct Bar0DispatchCheck {
    uint64_t kernel_object = 0;  // kernel descriptor handle/VA
    uint64_t va = 0;             // primary AllReduce / mailbox VA (descriptor, partial, or peer pair)
    uint32_t ar_tiles = 0;       // ceil(rows / tile_rows) (1 for the 8 B tropical argmax mailbox)
    uint32_t epoch = 0;          // AR epoch / tropical mailbox epoch
    uint32_t epoch_stream = 0;   // independent epoch counters: 0 = AllReduce, 1 = head handoff/mailbox
    bool is_bar0 = false;        // true only for dispatches that perform a BAR0 collective
    bool system_collective = false;
    bool tropical_argmax = false;
    uint64_t rx_need_bytes = 0;    // optional receive-buffer bound (0 = not checked)
    uint64_t rx_capacity_bytes = 0;
};

inline GuardResult check_bar0_batch_safety(const Bar0DispatchCheck* dispatches, size_t count,
                                           uint64_t chunk_packets = 0,
                                           uint64_t prev_epoch_stream0 = 0,
                                           uint64_t prev_epoch_stream1 = 0,
                                           uint64_t ring_packets = kAqlRingPackets) {
    if (ring_packets == 0) return GuardResult::fail("BAR0 batch preflight: ring_packets is 0");
    if (chunk_packets >= ring_packets) {
        return GuardResult::fail("BAR0 batch preflight: chunk packets=" + std::to_string(chunk_packets) +
                                 " >= ring_packets " + std::to_string(ring_packets) +
                                 " (must be strictly below the AQL ring capacity; fail closed before KFD submission)");
    }
    uint64_t last[2] = {prev_epoch_stream0, prev_epoch_stream1};
    for (size_t i = 0; i < count; ++i) {
        const Bar0DispatchCheck& d = dispatches[i];
        if (!d.is_bar0) continue;
        // Formatting a successful dispatch's prefix allocates on every collective.
        const auto pfx = [i] { return "BAR0 dispatch " + std::to_string(i) + ": "; };
        if (d.kernel_object == 0) return GuardResult::fail(pfx() + "kernel_object VA == 0");
        if (d.va == 0) return GuardResult::fail(pfx() + "AllReduce / mailbox VA == 0");
        if (!d.system_collective)
            return GuardResult::fail(pfx() + "system_collective == 0 (BAR0 AllReduce requires SYSTEM fence scope)");
        if (!d.tropical_argmax) {
            if (d.ar_tiles == 0 || d.ar_tiles > kBar0ArFlagTiles) {
                return GuardResult::fail(pfx() + "ar_tiles=" + std::to_string(d.ar_tiles) + " > " +
                                         std::to_string(kBar0ArFlagTiles) +
                                         " (BAR0 flag index is tile & 63; tile 64 aliases tile 0)");
            }
        } else if (d.ar_tiles > kBar0ArFlagTiles) {
            return GuardResult::fail(pfx() + "ar_tiles=" + std::to_string(d.ar_tiles) + " > " +
                                     std::to_string(kBar0ArFlagTiles));
        }
        if (d.epoch == 0) return GuardResult::fail(pfx() + "epoch == 0 (non-zero required)");
        const uint32_t stream = d.epoch_stream < 2u ? d.epoch_stream : 0u;
        if (!bar0_epoch_advances(last[stream], d.epoch)) {
            return GuardResult::fail(pfx() + "non-monotonic / stale epoch=" + std::to_string(d.epoch) +
                                     " previous=" + std::to_string(last[stream]) +
                                     " (epochs must strictly increase below 2^29 on every rank)");
        }
        if (d.rx_capacity_bytes != 0 && d.rx_need_bytes > d.rx_capacity_bytes) {
            return GuardResult::fail(pfx() + "AllReduce RX payload " + std::to_string(d.rx_need_bytes) +
                                     " B exceeds receive buffer " + std::to_string(d.rx_capacity_bytes) + " B");
        }
        last[stream] = d.epoch;
    }
    return GuardResult::pass();
}

inline GuardResult check_bar0_batch_safety(const std::vector<Bar0DispatchCheck>& dispatches,
                                           uint64_t chunk_packets = 0,
                                           uint64_t prev_epoch_stream0 = 0,
                                           uint64_t prev_epoch_stream1 = 0,
                                           uint64_t ring_packets = kAqlRingPackets) {
    return check_bar0_batch_safety(dispatches.data(), dispatches.size(), chunk_packets,
                                   prev_epoch_stream0, prev_epoch_stream1, ring_packets);
}

// 4. SHA-256 HSACO manifest verification (fail closed).
struct ManifestCheck {
    bool ok = false;
    std::string why;
    std::string resolved_path;
    std::string sha256_hex;
    std::string manifest_path;
    uint64_t bytes = 0;

    // The startup print format required by the audit: "(resolved_path, sha256)".
    std::string pair() const { return "(" + resolved_path + ", " + sha256_hex + ")"; }
};

inline std::filesystem::path resolve_hsaco_path(const std::string& hsaco_path) {
    std::error_code ec;
    std::filesystem::path p = std::filesystem::weakly_canonical(std::filesystem::path(hsaco_path), ec);
    if (ec) p = std::filesystem::absolute(std::filesystem::path(hsaco_path), ec);
    return p;
}

inline std::string hsaco_manifest_path(const std::string& hsaco_path, const std::string& override_path = {}) {
    if (!override_path.empty()) return override_path;
    if (const char* env = std::getenv("VEGAJET_HSACO_MANIFEST"); env && *env) return env;
    const auto p = resolve_hsaco_path(hsaco_path);
    return (p.parent_path() / "SHA256SUMS").string();
}

// Verify an already-read code-object byte range against the manifest. Used by load_hsaco_staged
// (every launch, initial load and hot reload) so the bytes hashed are exactly the bytes validated.
inline ManifestCheck verify_hsaco_manifest_bytes(const std::string& hsaco_path, const uint8_t* data, size_t size,
                                                const std::string& manifest_override = {}) {
    ManifestCheck out;
    const auto resolved = resolve_hsaco_path(hsaco_path);
    out.resolved_path = resolved.string();
    out.manifest_path = hsaco_manifest_path(hsaco_path, manifest_override);
    out.bytes = size;
    if (!data) {
        out.why = "no code-object bytes supplied for " + out.resolved_path;
        return out;
    }
    if (size > bundle::kMaxBundleFileBytes) {
        out.why = out.resolved_path + " is " + std::to_string(size) + " B, over the " +
                  std::to_string(bundle::kMaxBundleFileBytes) + " B code-object cap";
        return out;
    }
    bundle::Manifest manifest;
    std::string perr;
    if (!bundle::load_manifest(out.manifest_path, manifest, &perr)) {
        out.why = "SHA-256 manifest `" + out.manifest_path + "`: " + perr;
        return out;
    }
    const std::string name = resolved.filename().string();
    const bundle::ManifestEntry* entry = nullptr;
    for (const auto& e : manifest.entries)
        if (e.path == name) { entry = &e; break; }
    if (!entry) {
        out.why = "`" + name + "` is not listed in manifest " + out.manifest_path;
        return out;
    }
    const bundle::Digest digest = bundle::sha256(data, size);
    out.sha256_hex = bundle::to_hex(digest);
    if (size != entry->size) {
        out.why = "`" + name + "` size " + std::to_string(size) + " B != manifest " + std::to_string(entry->size) +
                  " B (stale or truncated code object)";
        return out;
    }
    if (out.sha256_hex != entry->digest_hex) {
        out.why = "`" + name + "` sha256 " + out.sha256_hex + " != manifest " + entry->digest_hex +
                  " (corrupt or stale code object)";
        return out;
    }
    out.ok = true;
    return out;
}

// Convenience file wrapper for callers/tests that have a path instead of bytes.
inline ManifestCheck verify_hsaco_manifest(const std::string& hsaco_path, const std::string& manifest_override = {}) {
    std::error_code ec;
    const auto p = resolve_hsaco_path(hsaco_path);
    const uint64_t fsize = std::filesystem::file_size(p, ec);
    if (ec) {
        ManifestCheck out;
        out.resolved_path = p.string();
        out.manifest_path = hsaco_manifest_path(hsaco_path, manifest_override);
        out.why = "cannot stat " + out.resolved_path + ": " + ec.message();
        return out;
    }
    if (fsize > bundle::kMaxBundleFileBytes) {
        ManifestCheck out;
        out.resolved_path = p.string();
        out.manifest_path = hsaco_manifest_path(hsaco_path, manifest_override);
        out.why = out.resolved_path + " is " + std::to_string(fsize) + " B, over the code-object cap";
        return out;
    }
    std::ifstream f(p, std::ios::binary);
    if (!f.is_open()) {
        ManifestCheck out;
        out.resolved_path = p.string();
        out.manifest_path = hsaco_manifest_path(hsaco_path, manifest_override);
        out.why = "cannot open " + out.resolved_path;
        return out;
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(fsize));
    if (fsize != 0) f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(fsize));
    if (!f && fsize != 0) {
        ManifestCheck out;
        out.resolved_path = p.string();
        out.manifest_path = hsaco_manifest_path(hsaco_path, manifest_override);
        out.why = "cannot read " + out.resolved_path;
        return out;
    }
    return verify_hsaco_manifest_bytes(hsaco_path, bytes.data(), bytes.size(), manifest_override);
}

}  // namespace vegajet::preflight_guards
