// SPDX-License-Identifier: AGPL-3.0-only
// CPU schedule regression, not a model or a numerical GPU oracle. Drive step_batch/prefill_chunk
// with a synthetic 40-layer plan of the reported 360 per-row + 162 batched size.
#include "core/dfly2_drafter.hpp"
#include "core/ds41_dump_hidden.hpp"
#include "core/kfd_aql.hpp"
#include "core/vm_dataflow.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "ops/kernels/vj_ds41_verify_gu_v4.hpp"
#include "ops/kernels/vj_ds41_verify_gu_v6.hpp"
#include "ops/kernels/vj_ds41_verify_gu_compact.hpp"
#include "core/vm_engine.hpp"
#include "ops/kernels/vj_ds41_dual_qkv_rms.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

namespace vegajet::vmengine {
#ifdef VJ_FAST_VERIFY_TP3
bool replay_bound(uint64_t ko, const void* args, size_t bytes, uint32_t M, uint32_t rank);
#endif
namespace {
using namespace kfd;
using namespace vmplan;
namespace pg = preflight_guards;
namespace v3 = vjverify::v3;
namespace v4 = vjverify::v4;
namespace v5 = vjverify::v5;
namespace v6 = vjverify::v6;
constexpr uint64_t kValues = 0x100000, kBatch = 0x400000, kQuant = 0x9000;
constexpr uint64_t kIo = 0x10000, kPairs = 0x20000, kK7Gu = 0xd00a, kK7Down = 0xd00b;
constexpr uint64_t kHcPost = 0xe001, kBf16 = 0xe002, kWoAVerify = 0xe003;
constexpr uint64_t kGuPrep = 0xd00c, kWoAPrep = 0xe004, kWoAV3 = 0xe005;
constexpr uint64_t kV3Scratch = 0x9000000;
constexpr uint64_t kStamp = 0xeeee, kStampVa = 0x7000000, kUndo = 0xeeee1;
constexpr uint32_t kLayers = 40, kSlots = 6, kPos = 3;
constexpr uint64_t rx(unsigned rank) { return 0x2000000ull + rank * 0x200000ull; }
constexpr uint64_t flags(unsigned rank) { return rx(rank) + 0x100000; }
// VA domains reserved by the bound fixture. A stale scalar values VA, a null
// pointer or an arbitrary nonzero address must not pass as a batched operand.
bool bound_va(uint64_t va) {
    if (va % 4) return false;
    if (va >= kBatch && va - kBatch < kSlots * 0x40000ull) return true;
    if (va >= 0x1800000 && va <= 0x1800000 + 2*kLayers*4096 && va % 4096 == 0) return true;
    for (unsigned peer = 0; peer < 3; ++peer)
        if (va == rx(peer) || va == flags(peer)) return true;
    switch (va) {
        case kIo + 12: case 0xb000: case 0xb020: case 0xc000: case 0xc100:
        case 0x800000: case 0x801000: case 0x802000: case 0x810000: case 0x820000:
        case 0x830000: case 0x880000: case 0x900000: case 0x1000000: return true;
        default: return false;
    }
}
int fails;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); ++fails; } } while (0)

template <typename T> T word(const void* ptr, size_t off) {
    T out;
    std::memcpy(&out, static_cast<const uint8_t*>(ptr) + off, sizeof out);
    return out;
}

struct Counts {
    size_t dispatches = 0, chunks = 0, system_acq = 0, system_rel = 0, agent_acq = 0, agent_rel = 0, none_acq = 0;
    size_t bar0 = 0, woa = 0, hc_pre = 0, router = 0, dense = 0, fused = 0, k7_down = 0, dual_rms = 0;
};

struct Capture final : MockBackend {
    Capture() : MockBackend(3, 1ull << 20, [](const std::vector<int32_t>&) { return 0; }) {}
    bool computes() const override { return true; }
    bool fast = false, padded_woa = false, extended = false, padded_router = false;
    bool bound = false, expect_prebaked = false, dual_rms = false;
    std::array<size_t, 3> prebaked_chunks{};
    std::array<std::vector<size_t>, 3> system_indices, bar0_indices;
    uint32_t width = 4;
    std::array<Counts, 3> counts{};
    std::array<uint32_t, 3> prev_epoch{};
    std::array<size_t, 3> waits{};
    std::array<std::vector<uint32_t>, 3> epochs, positions;
    bool capture_only = false;
    std::array<std::vector<std::vector<BatchDispatch>>, 3> packets;
    std::vector<uint64_t> stamps;
    uint64_t clock = 100000;

    bool upload(uint32_t rank, uint64_t va, const void* src, size_t bytes, std::string* why) override {
        if (capture_only && va == kStampVa) {
            CHECK(rank == 0 && bytes % sizeof(uint64_t) == 0);
            stamps.resize(bytes / sizeof(uint64_t));
            std::memcpy(stamps.data(), src, bytes);
            return true;
        }
        return MockBackend::upload(rank, va, src, bytes, why);
    }
    bool submit_batch_dispatches_verify(uint32_t rank, const std::vector<BatchDispatch>& ds, std::string* why) override {
        if (capture_only) {
            packets[rank].push_back(ds);
            clock += 250000;  // simulated inter-slice gap; must not appear in kernel deltas
            for (const auto& d : ds) {
                clock += 25;
                if (d.kernel_object != kStamp) continue;
                CHECK(rank == 0 && d.barrier && d.grid_x == 1 && d.wg_x == 1 && d.kernarg_bytes == 12);
                CHECK(word<uint64_t>(d.kernarg, 0) == kStampVa);
                const auto idx = word<uint32_t>(d.kernarg, 8);
                CHECK(idx < stamps.size());
                if (idx >= stamps.size()) return false;
                stamps[idx] = clock;
            }
            return true;
        }
        std::vector<TokenLaunch> launches;
        if (expect_prebaked) {
            // Mock the verify backend's device call, including the production header builder.
            std::vector<AqlPrebakedDispatch> specs;
            for (const auto& d : ds) {
                CHECK(d.kernarg_bytes <= sizeof d.kernarg);  // no wide-arg indirection
                AqlPrebakedDispatch sp{};
                sp.kernargs = d.kernarg; sp.kernarg_bytes = d.kernarg_bytes;
                sp.barrier = d.barrier; sp.system_collective = d.system_collective;
                specs.push_back(sp);
            }
            const auto headers = prebaked_dispatch_headers(specs.data(), specs.size(), /*strict_verify_fences=*/true);
            for (size_t i = 0; i < specs.size(); ++i) {
                const auto scope = ds[i].bar0_collective ? kFenceScopeSystem : kFenceScopeAgent;
                CHECK(headers[i] == make_aql_header(kPacketTypeKernelDispatch, true, scope, scope));
                if (ds[i].kernel_object == kK7Down) {
                    CHECK(specs[i].kernarg_bytes == 272 && ds[i].bar0_collective && ds[i].bar0_tiles > 0);
                    const auto ar = word<vjverify::ArTileDesc>(specs[i].kernargs, offsetof(vjverify::VerifyDownMArgs, ar));
                    CHECK(ar.rx == rx(rank) && ar.flag == flags(rank) && ar.me == rank && ar.n == 3);
                    CHECK(ar.epoch == ds[i].bar0_epoch && ar.out == ds[i].bar0_va && ar.rows == width * 5120u);
                    CHECK(word<uint64_t>(specs[i].kernargs, offsetof(vjverify::VerifyDownMArgs, comb)) == kBatch + 116736 * kSlots);
                    ++counts[rank].k7_down;
                }
            }
            ++prebaked_chunks[rank];
        }
        for (const auto& d : ds) {
            TokenLaunch l{};
            l.kernel_object = d.kernel_object;
            l.grid_x = d.grid_x; l.grid_y = d.grid_y; l.grid_z = d.grid_z; l.workgroup_x = d.wg_x;
            l.direct_kernarg = d.kernarg; l.direct_bytes = d.kernarg_bytes;
            l.chain_wait = d.barrier ? 0 : ~0ull;
            l.bar0_collective = d.bar0_collective; l.system_collective = d.system_collective;
            l.bar0_epoch = d.bar0_epoch; l.bar0_epoch_stream = d.bar0_epoch_stream;
            l.bar0_va = d.bar0_va; l.bar0_tiles = d.bar0_tiles; l.bar0_tropical = d.bar0_tropical;
            launches.push_back(l);
        }
        TokenSubmission sub{rank, &launches, nullptr, launches.size()};
        return inspect(&sub, 1, why);
    }
    bool submit_tokens(const TokenSubmission* subs, size_t n, size_t, std::string* why) override {
        CHECK(n == 3 && !fast && !expect_prebaked);
        return inspect(subs, n, why);
    }
    bool inspect(const TokenSubmission* subs, size_t n, std::string* why) {
        for (size_t j = 0; j < n; ++j) {
            const auto& s = subs[j];
            const size_t t = s.rank;
            CHECK(s.count == s.launches->size());
            CHECK(s.count <= pg::kAqlVerifyChunkCapPackets);
            auto& c = counts[t];
            ++c.chunks;
            c.dispatches += s.count;
            std::vector<pg::Bar0DispatchCheck> checks;
            std::vector<uint8_t> barriers, sys;
            for (const auto& l : *s.launches) {
                checks.push_back({l.kernel_object, l.bar0_va, l.bar0_tiles, l.bar0_epoch, l.bar0_epoch_stream,
                                  bool(l.bar0_collective), bool(l.system_collective), bool(l.bar0_tropical)});
                CHECK(pg::check_workitem_grid(l.grid_x, l.grid_y, l.grid_z, l.workgroup_x, 1, 1).ok);
                CHECK(l.direct_kernarg && l.direct_bytes);
                barriers.push_back(l.chain_wait != ~0ull);
                sys.push_back(l.system_collective);
                const size_t index = c.dispatches - s.count + sys.size() - 1u;
                if (l.bar0_collective) {
                    CHECK(l.bar0_va && l.bar0_tiles);
                    bar0_indices[t].push_back(index);
                }
                if (l.system_collective) {
                    system_indices[t].push_back(index);
                    const size_t epoch_off = l.kernel_object == kK7Down ? offsetof(vjverify::VerifyDownMArgs, ar) +
                        offsetof(vjverify::ArTileDesc, epoch) : bound ? 160 : 0;
                    CHECK(word<uint32_t>(l.direct_kernarg, epoch_off) == l.bar0_epoch);
                    epochs[t].push_back(l.bar0_epoch);
                    ++c.bar0;
                }
                const uint64_t ko = l.kernel_object;
                CHECK(ko);
                if (ko == kWoAVerify) {
                    CHECK(padded_router && l.direct_bytes == 48 && l.grid_z == 1);
                    CHECK(word<uint64_t>(l.direct_kernarg, 0) == kBatch + 64);
                    CHECK(word<uint64_t>(l.direct_kernarg, 16) == kBatch + 512 * kSlots);
                    CHECK(word<uint32_t>(l.direct_kernarg, 24) == width);
                    CHECK(word<uint32_t>(l.direct_kernarg, 36) == 64 && word<uint32_t>(l.direct_kernarg, 40) == 32);
                    ++c.woa;
                    continue;
                }
                if (ko == kHcPost || ko == kBf16) {
                    CHECK(padded_router && fast && l.workgroup_x == 256);
                    if (ko == kHcPost) {
                        CHECK(l.grid_y == width && word<uint32_t>(l.direct_kernarg, 40) == width);
                        CHECK(word<uint64_t>(l.direct_kernarg, 8) == word<uint64_t>(l.direct_kernarg, 32));
                    } else CHECK(l.grid_x == l.workgroup_x && word<uint32_t>(l.direct_kernarg, 16) == width * 32u);
                    continue;
                }
                if (dual_rms && ko >= 0x1000 && ko % 16 == 5) {
                    using A = vjds41trunk_b::DualQkvRmsArgs;
                    CHECK(l.direct_bytes == sizeof(A) && l.chain_wait != ~0ull);
                    if (l.direct_bytes != sizeof(A)) return false;
                    const auto a = word<A>(l.direct_kernarg, 0);
                    const uint32_t m = static_cast<uint32_t>(c.dual_rms++ % width);
                    const auto row = [&](uint32_t off, uint32_t bytes) { return kBatch + off * kSlots + m * bytes; };
                    CHECK(a.gemv.x == row(8704, 32) && a.gemv.xs == row(8960, 4));
                    CHECK(a.gemv.y_a == row(9216, 128) && a.gemv.y_b == row(10240, 128));
                    CHECK(a.qn == row(9472, 128) && a.kvn == row(10496, 128));
                    CHECK(a.qq == row(9728, 16) && a.qs == row(9984, 8));
                    CHECK(a.counters == 0xb100 && a.q_gamma == 0x800000 && a.kv_gamma == 0x801000);
                    CHECK(a.gemv.w_a == 0x820000 && a.gemv.w_b == 0x830000);
                    CHECK(l.workgroup_x == 256 && l.grid_x == 8u * 256 && l.grid_y == 1);
                    continue;  // not the old grid-Y RMS pair checked below
                }
                if (bound) {
                    const auto required = [&](std::initializer_list<size_t> offsets) {
                        for (auto off : offsets) {
                            CHECK(off + 8 <= l.direct_bytes);
                            if (off + 8 <= l.direct_bytes) CHECK(bound_va(word<uint64_t>(l.direct_kernarg, off)));
                        }
                    };
                    if (ko == kQuant) required({0, 8, 16});
                    else if (ko == 0xa009 || ko == 0xa00a) {
                        CHECK(ko == (fast ? 0xa009u : 0xa00au));
                        CHECK(l.workgroup_x == (fast ? 256u : 64u));
                        CHECK(l.grid_x == (fast ? 2u * 256u : 17u * 64u));
                        required({0, 8, 16, 24, 32});
#ifdef VJ_FAST_VERIFY_TP3
                        if (!c.dense) CHECK(replay_bound(ko, l.direct_kernarg, l.direct_bytes, width, t));
#endif
                        ++c.dense;
                        continue;
                    } else if (ko % 16 == 7) {
                        required({0, 8, 16, 24, 32, 48, 56, 64, 72, 88, 96, 112});
                        if (width == 6) required({40});
#ifdef VJ_FAST_VERIFY_TP3
                        if (!c.fused && fast) CHECK(replay_bound(ko, l.direct_kernarg, l.direct_bytes, width, t));
#endif
                        ++c.fused;
                    } else if (ko % 16 == 0 || ko % 16 == 3) required({0, 8, 16});
                    else if (ko % 16 == 5) required({0, 8, 16, 24, 32, 64, 72, 80});
                    else if (ko == 0xa006 || (ko % 16 == 6 && l.direct_bytes != 76))
                        required({0, 8, 16, 24, 48, 56, 64, 72, 80});
                    else if (ko % 16 == 6) required({0, 8, 16, 24, 32});
                    else if (l.bar0_collective) {
                        required({0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 88, 96});
                        CHECK(l.direct_bytes == 168 && l.bar0_va == flags(t));
                        CHECK(word<uint32_t>(l.direct_kernarg, 144) == t);
                        CHECK(word<uint32_t>(l.direct_kernarg, 148) == 3);
                        CHECK(word<uint64_t>(l.direct_kernarg, 8) == rx(t));
                        CHECK(word<uint64_t>(l.direct_kernarg, 40) == flags(t));
                        for (unsigned peer = 0; peer < 3; ++peer) {
                            CHECK(word<uint64_t>(l.direct_kernarg, 16 + peer*8) == rx(peer));
                            CHECK(word<uint64_t>(l.direct_kernarg, 48 + peer*8) == flags(peer));
                        }
                    } else {
                        CHECK(ko % 16 == 1 || ko % 16 == 2);
                        required({0, 8});
                    }
                }
                if (ko == kQuant) {
                    CHECK(word<uint32_t>(l.direct_kernarg, 24) == width);
                    continue;
                }
                if (ko % 16 == 1 || ko % 16 == 2) positions[t].push_back(word<uint32_t>(l.direct_kernarg, bound ? 24 : 0));
                if (ko % 16 == 3) { // W4 wo_a already uses blockIdx.z
                    const bool batched = fast && !padded_woa;
                    CHECK(l.grid_z == (batched ? width : 1u));
                    CHECK(word<uint32_t>(l.direct_kernarg, 24) == (batched ? width : 1u));
                    const size_t stride = padded_woa && t == 1 ? 72u : 64u;
                    CHECK(word<uint64_t>(l.direct_kernarg, 0) == kBatch + (batched ? 0u : (c.woa % width) * stride));
                    ++c.woa;
                }
                if (ko % 16 == 0) { // mHC pre uses blockIdx.y
                    CHECK(l.grid_y == (fast ? width : 1u));
                    CHECK(word<uint32_t>(l.direct_kernarg, 24) == (fast ? width : 1u));
                    ++c.hc_pre;
                }
                if (ko == 0xb00d || ko == 0xb00e) {
                    CHECK(l.grid_y == width && l.workgroup_x == 256 && l.direct_bytes == sizeof(vjmicro::Args));
                    CHECK(l.grid_x == (ko == 0xb00d ? vjmicro::kRmsWorkgroups * 256u : 256u));
                    if (ko == 0xb00d) CHECK(word<uint64_t>(l.direct_kernarg, sizeof(vjmicro::Row)) == kBatch + 10240 * kSlots);
                }
                if (extended && (ko % 16 == 5 || ko % 16 == 7)) {
                    CHECK(l.grid_y == (fast ? width : 1u));
                    if (fast) {
                        CHECK(ko == 0xa005 || ko == 0xa007);
                        if (ko == 0xa005) {
                            CHECK(l.workgroup_x == 256 && l.grid_x == 512 && l.direct_bytes == 128);
                            CHECK(word<uint64_t>(l.direct_kernarg, 0) == kBatch + 9216 * kSlots);
                            CHECK(word<uint64_t>(l.direct_kernarg, 64) == kBatch + 10240 * kSlots);
                        } else {
                            CHECK(word<uint64_t>(l.direct_kernarg, 112) == 0xb000);
                            CHECK(l.grid_x == 25u * l.workgroup_x);
                            CHECK(l.direct_bytes == 144 && word<uint32_t>(l.direct_kernarg, 120) == 1u);
                            CHECK(word<uint32_t>(l.direct_kernarg, 124) == (bound ? 5120u : 32u));
                        }
                    }
                }
                if (ko == 0xa006) {
                    CHECK(l.grid_y == width && fast && extended);
                    CHECK(word<uint64_t>(l.direct_kernarg, 72) == 0xb020);
                    CHECK(word<uint64_t>(l.direct_kernarg, 80) == 0xb000);
                    CHECK(word<uint64_t>(l.direct_kernarg, 16) == kBatch + 1024 * kSlots);
                    ++c.router;
                } else if (ko % 16 == 6) { // DPP / R3K6: one WG per token
                    if (l.direct_bytes == 112) {
                        // Legacy R3K6: the 160-row F32 projection packs eight rows per WG.
                        CHECK(!fast && l.grid_x == 20u * l.workgroup_x);
                    } else if (padded_router) {
                        CHECK(l.direct_bytes == 76 && word<uint32_t>(l.direct_kernarg, 40) == 1u);
                        CHECK(word<uint32_t>(l.direct_kernarg, 44) == 136u);
                        CHECK(word<uint64_t>(l.direct_kernarg, 0) == kBatch + 1024u * kSlots + (c.router % width) * 1536u);
                        CHECK(word<uint64_t>(l.direct_kernarg, 32) == 0xc000);
                    } else {
                        CHECK(l.grid_x / l.workgroup_x == (fast ? width : 1u));
                        CHECK(word<uint32_t>(l.direct_kernarg, extended ? 40 : 32) == (fast ? width : 1u));
                    }
                    ++c.router;
                }
            }
            const auto g = pg::check_bar0_batch_safety(checks, s.count + 2u, prev_epoch[t]);
            if (!g.ok) { if (why) *why = g.why; return false; }
            if (!epochs[t].empty()) prev_epoch[t] = epochs[t].back();
            std::vector<uint16_t> acq(s.count), rel(s.count);
            assign_aql_verify_fences(s.count, barriers.data(), sys.data(), acq.data(), rel.data());
            for (size_t i = 0; i < s.count; ++i) {
                if (sys[i] || i == 0 || sys[i - 1]) CHECK(barriers[i]);
                CHECK(acq[i] == (sys[i] ? kFenceScopeSystem : kFenceScopeAgent));
                CHECK(rel[i] == acq[i]);
                c.system_acq += acq[i] == kFenceScopeSystem;
                c.system_rel += rel[i] == kFenceScopeSystem;
                c.agent_acq += acq[i] == kFenceScopeAgent;
                c.agent_rel += rel[i] == kFenceScopeAgent;
                c.none_acq += acq[i] == kFenceScopeNone;
            }
        }
        return true;
    }
    bool wait(uint32_t rank, std::string*) override { ++waits[rank]; return true; }
    bool download(uint32_t, void* dst, uint64_t va, size_t bytes, std::string*) override {
        if (capture_only && va == kStampVa) {
            CHECK(bytes == stamps.size() * sizeof(uint64_t));
            if (bytes != stamps.size() * sizeof(uint64_t)) return false;
            std::memcpy(dst, stamps.data(), bytes);
            return true;
        }
        std::memset(dst, 0, bytes);
        if (va == kPairs) {
            CHECK(bytes == width * 8u);
            for (uint32_t m = 0; m < width; ++m)
                static_cast<uint32_t*>(dst)[2u * m] = m + 1u;
        } else CHECK(va == kIo);
        return true;
    }
};
}  // namespace

struct Ds41FastVerifyTest {
    static void collision(uint32_t M) {
        ::setenv("VJ_DS41_FAST_VERIFY", "0", 1);
        VmEngine e;
        struct Args { uint64_t in, out, sel, mask, win; uint32_t pos, pad; };
        struct Replay : MockBackend {
            Replay() : MockBackend(1, 1ull << 20, [](const auto&) { return -1; }) {}
            bool computes() const override { return true; }
            std::vector<uint8_t> batch, selection, masks;
            uint64_t win = 0, pairs = 0, hc = 0;
            uint32_t M = 0;
            bool intersection = false, bad_canary = false;
            std::array<uint32_t, 4> count{};
            bool upload(uint32_t, uint64_t dst, const void* src, size_t n, std::string*) override {
                if (dst != hc || n != 16u * M) return false;
                std::memcpy(reinterpret_cast<void*>(dst), src, n);
                return true;
            }
            bool download(uint32_t, void* dst, uint64_t va, size_t n, std::string*) override {
                if (va != kIo && va != pairs) return false;
                std::memset(dst, 0, n);
                return true;
            }
            bool wait(uint32_t, std::string*) override { return true; }
            bool submit_batch_dispatches_verify(uint32_t, const std::vector<BatchDispatch>& ds, std::string*) override {
                struct Live { uint64_t va, bytes; };
                std::vector<Live> live;
                const auto write = [&](uint64_t va, uint64_t n, uint8_t c) {
                    for (const auto& r : live)
                        intersection |= va < r.va + r.bytes && r.va < va + n;
                    live.push_back({va, n});
                    std::memset(reinterpret_cast<void*>(va), c, n);
                };
                const auto all_bytes = [](uint64_t p, size_t n, uint8_t c) {
                    const auto* v = reinterpret_cast<const uint8_t*>(p);
                    return std::all_of(v, v + n, [c](auto x) { return x == c; });
                };
                for (const auto& d : ds) {
                    const auto ko = d.kernel_object;
                    if (ko < 1u || ko > 4u) return false;
                    const uint32_t m = count[ko - 1]++ % M;
                    const auto a = word<Args>(d.kernarg, 0);
                    if (ko == 1) {
                        CHECK(a.pos == kPos + m && a.in == hc + m * 16);
                        CHECK(word<float>(reinterpret_cast<const void*>(a.in), 0) == float(m + 1));
                        write(a.out, 1024, uint8_t(0x10 + m));
                    } else if (ko == 2) {
                        // Actual packed scalar wo_a: starts 512 bytes inside B.
                        CHECK(d.kernarg_bytes == 48 && a.in == live.back().va + 512);
                        CHECK(all_bytes(a.in, 64, uint8_t(0x10 + m)));
                        write(word<uint64_t>(d.kernarg, 16), 64, uint8_t(0x20 + m));
                    } else if (ko == 3) {
                        CHECK(a.pos == kPos + m && a.win == win);
                        CHECK(all_bytes(a.in, 64, uint8_t(0x20 + m)));
                        // B and C die; earlier A/selection rows are still live across the layer cut.
                        live.resize(live.size() - 2);
                        write(a.out, 4096, uint8_t(0x30 + m));
                        write(a.sel, 2048, uint8_t(0x40 + m));
                        write(a.mask, 256, uint8_t(0x50 + m));
                    } else {
                        CHECK(a.pos == kPos + m && a.win == win);
                        bad_canary |= !all_bytes(a.in, 4096, uint8_t(0x30 + m));
                        CHECK(all_bytes(a.sel, 2048, uint8_t(0x40 + m)));
                        CHECK(all_bytes(a.mask, 256, uint8_t(0x50 + m)));
                    }
                }
                return true;
            }
        };
        auto be = std::make_shared<Replay>(); be->M = M; e.be_ = be;
        char file[] = "verify-collision-XXXXXX";
        e.emb_fd_ = ::mkstemp(file);
        if (e.emb_fd_ < 0) { CHECK(false); return; }
        ::unlink(file);
        const float emb[] = {1, 2, 3, 4, 5, 6};
        CHECK(::write(e.emb_fd_, emb, sizeof emb) == sizeof emb);
        e.emb_cols_ = 1; e.emb_rb_ = 4; e.emb_rows_ = 6; e.emb_type_ = 0; e.plan_hc_ = 4;
        Replica r; r.ranks = {0}; r.st.resize(1);
        auto& s = r.st[0];
        s.ds41_verify = s.hy4_verify = s.hy4_hybrid = s.batch_eligible = true;
        s.batch_M = kSlots; s.io = kIo; s.values = kValues; s.batch_toks_va = be->pairs = kPairs;
        const auto add = [&](int32_t layer, uint64_t ko, const char* tag, const char* io) {
            const uint32_t i = uint32_t(e.plan_.launches.size());
            auto& l = e.plan_.launches.emplace_back();
            l.layer = layer; l.kernel = Kernel::Ds41Aux; l.tag = tag;
            l.ops = {vm::RmsF32}; l.io = {io};
            s.op_launch.push_back(i); s.prog_host.emplace_back();
            auto& sd = s.standalone.emplace_back();
            sd.launch = i; sd.kernel_object = ko; sd.grid_x = sd.wg_x = 256;
        };
        add(0, 1, "producer", "$hc,B<$hc");
        add(0, 2, vmds41::kTagWoA, "$wo<B");
        add(0, 3, vmds41::kTagCsaSelect, "!A<$wo");
        add(1, 4, vmds41::kTagCsaAttn, "<!A");
        add(2, 4, vmds41::kTagCsaAttn, "<!A");
        auto flow = vmflow::analyze(e.plan_, {"$hc"});
        std::string why;
        CHECK(flow.errors.empty() && vmflow::allocate(flow, [](const std::string& base, int32_t) -> uint64_t {
            return base == "A" ? 4096 : base == "B" ? 1024 : base == "wo" ? 64 : 16;
        }, 256, &why));
        const auto& A = flow.values.at("!A"); const auto& B = flow.values.at("L0.B");
        CHECK(A.offset == B.offset && A.bytes == 4096 && B.bytes == 1024);
        // Negative control: row 1's narrow scalar-layout B write clobbers the still-live A[0].
        const auto old = [&](const vmflow::Value& v, uint32_t m) { return ds41rows::row(0, v.offset, kSlots, m, v.bytes); };
        CHECK(old(A, 0) < old(B, 1) && old(B, 1) < old(A, 0) + A.bytes);
        CHECK(old(B, 0) == old(A, 0));
        s.values_bytes = flow.arena_bytes;
        s.ds41_verify_layout = ds41rows::make_layout(flow, s.values, e.plan_.launches.size(), 256);
        be->batch.resize(s.ds41_verify_layout.bytes_per_token * kSlots);
        be->selection.resize(2048 * kSlots); be->masks.resize(256 * kSlots);
        s.batch_values = uintptr_t(be->batch.data());
        const auto va = [&](const char* n) { return s.values + flow.values.at(n).offset; };
        s.hc_va = va("$hc");
        be->hc = s.batch_values + s.ds41_verify_layout.find(ds41rows::kExternal, s.hc_va)->offset * kSlots;
        const uint64_t sel = 0x900000, mask = 0x910000; be->win = 0x920000;
        s.ds41_tok_state = {{sel, {0, 2048}}, {mask, {0, 256}}};
        s.ds41_tok_state_va = {{sel, uintptr_t(be->selection.data())}, {mask, uintptr_t(be->masks.data())}};
        s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>();
        const auto put = [&](const void* a, uint32_t bytes, bool patch_pos) {
            const size_t i = s.standalone_args->size();
            const auto* p = static_cast<const uint8_t*>(a);
            s.standalone_args->emplace_back(p, p + bytes);
            s.standalone[i].kernarg_bytes = bytes;
            if (patch_pos) s.pos_patches.push_back({i, offsetof(Args, pos)});
        };
        const Args a{s.hc_va, va("L0.B"), 0, 0, 0, 0, 0}; put(&a, sizeof a, true);
        vmds41::WoAIn wo{};
        wo.o = va("L0.B") + 512; wo.o_bytes = 1024 - 512; wo.wo_a = 0xa00000; wo.wo_a_bytes = 4096;
        wo.out = va("$wo"); wo.out_bytes = 64; wo.w4 = true;
        wo.groups = 1; wo.R = 16; wo.dg = 32; wo.o_stride = 512; wo.out_stride = 16;
        vmling::Dispatch dsp;
        if (!vmds41::pack_wo_a(wo, &dsp, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); CHECK(false); return; }
        put(dsp.args.data(), dsp.args.size(), false);
        const Args b{va("$wo"), va("!A"), sel, mask, be->win, 0, 0}; put(&b, sizeof b, true);
        const Args read{va("!A"), 0, sel, mask, be->win, 0, 0}; put(&read, sizeof read, true); put(&read, sizeof read, true);
        const int32_t toks[] = {0, 1, 2, 3, 4, 5}; int32_t preds[kSlots]{};
        if (!e.prefill_chunk(r, toks, kPos, M, &why, preds, true)) { std::fprintf(stderr, "%s\n", why.c_str()); CHECK(false); }
        CHECK((be->count == std::array<uint32_t, 4>{M, M, M, 2u * M}));
        CHECK(!be->intersection && !be->bad_canary);

        // Deliberately restore the M=1 alias for this pair and replay the same
        // schedule. The overlap assertion and the later readers must both notice.
        const uint64_t shared = s.ds41_verify_layout.find(2, va("!A"))->offset;
        for (auto& spans : s.ds41_verify_layout.launches)
            for (auto& span : spans)
                if (span.scalar == va("L0.B") && span.bytes == B.bytes) span.offset = shared;
        r.ds41_verify_templates.reset(); // this synthetic rebind bypasses setup_replica()
        be->count.fill(0);
        CHECK(e.prefill_chunk(r, toks, kPos, M, &why, preds, true));
        CHECK(be->intersection && be->bad_canary);
    }

    static Counts run(uint32_t M, bool fast, bool padded_woa = false, bool extended = false,
                      bool bound = false, unsigned bad_scratch = 0, bool padded_router = false, uint32_t route_count = 0,
                      bool dual_rms = false, bool replay = false, bool gu_fused = true, bool host_zero = false,
                      bool micro_fixture = false) {
        ::setenv("VJ_DS41_FAST_VERIFY", fast ? "1" : "0", 1);
        ::setenv("VJ_DS41_HC_PRE_FAST", padded_router ? "1" : "0", 1);
        ::setenv("VJ_DS41_RMS_PAIR_FAST", padded_router ? "1" : "0", 1);
        VmEngine e;
        auto be = std::make_shared<Capture>();
        be->fast = fast;
        be->bound = bound;
        be->extended = extended;
        be->dual_rms = dual_rms;
        be->padded_woa = padded_woa;
        be->padded_router = padded_router;
        be->expect_prebaked = route_count != 0;
        be->width = M;
        e.be_ = be;
        // Temporary embedding file lives in the CTest working directory, not a shared model/cache.
        char file[] = "fast-verify-XXXXXX";
        e.emb_fd_ = ::mkstemp(file);
        if (e.emb_fd_ < 0) { CHECK(false); return {}; }
        ::unlink(file);
        const float emb[8]{};
        if (::write(e.emb_fd_, emb, sizeof emb) != sizeof emb) { CHECK(false); return {}; }
        e.emb_cols_ = 1; e.emb_rb_ = 4; e.emb_rows_ = 8; e.emb_type_ = 0; // F32 disk type

        Replica r;
        r.ranks = {0, 1, 2};
        r.st.resize(3);
        auto& st = r.st[0];
        st.ds41_verify = st.hy4_verify = st.hy4_hybrid = st.batch_eligible = st.head_sharded = true;
        st.batch_M = kSlots;
        st.ds41_verify_reg_tile = bound;
        st.ds41_verify_k[M <= 4 ? "vj_verify_fast_dense_tile_m4" : "vj_verify_fast_dense_tile_m6"] = 0xa009;
        st.ds41_verify_k[M <= 4 ? "vj_verify_dense_tile_m4" : "vj_verify_dense_tile_m6"] = 0xa00a;
        st.ds41_verify_k["vj_ds41_verify_rms_pair"] = 0xa005;
        if (micro_fixture) {
            st.ds41_verify_k[vjmicro::kRmsSymbol] = 0xb00d;
            st.ds41_verify_k[vjmicro::kAuxSymbol] = 0xb00e;
        }
        st.ds41_verify_k["vj_ds41_verify_hc_pre"] = 0xa007;
        st.ds41_verify_k["vj_ds41_verify_router_r3k6"] = 0xa006;
        st.ds41_verify_arrivals = 0xb000;
        st.ds41_woa_w4_verify_ko = padded_router ? kWoAVerify : 0;
        const bool verify_v3 = vmds41::verify_gu_woa_v3_on(), verify_v4 = vmds41::verify_gu_v4_on();
        const bool verify_v5 = vmds41::verify_gu_v5_on();
        const bool verify_v6 = vmds41::verify_gu_v6_on();
        const bool compact = vmds41::verify_gu_compact_on();
        const bool staged_gu = compact || verify_v3 || verify_v4 || verify_v5 || verify_v6;
        if (verify_v3) {
            st.ds41_verify_k[v3::kWoAPrepSymbol] = kWoAPrep;
            st.ds41_verify_k[v3::kWoASymbol] = kWoAV3;
        }
        if (staged_gu) {
            st.ds41_verify_v3_scratch = kV3Scratch;
            st.ds41_verify_v3_scratch_bytes = sizeof(v3::GuScratch);
        }
        st.values = kValues; st.values_bytes = 0x40000; st.batch_values = kBatch;
        st.ds41_verify_layout.bytes_per_token = st.values_bytes;
        st.io = kIo; st.batch_toks_va = kPairs; st.batch_k.quant_batch = kQuant;
        st.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>();
        const auto add = [&](int32_t layer, Kernel kernel, const char* tag, vm::Opcode opcode) {
            Launch l;
            l.layer = layer; l.kernel = kernel; l.tag = tag; l.ops.push_back(opcode);
            const uint32_t li = static_cast<uint32_t>(e.plan_.launches.size());
            e.plan_.launches.push_back(std::move(l));
            st.ds41_verify_layout.launches.emplace_back();
            st.op_launch.push_back(li);
            vm::VjVmOpDesc op{};
            op.opcode = opcode; op.cols = 32; op.flags = vm::BarrierAfter;
            op.ptr0 = kValues + 16384; op.ptr1 = kValues + 16640; op.ptr2 = kValues + 16896;
            st.prog_host.push_back(op);
            if (opcode == vm::QuantizeF32)
                st.ds41_verify_layout.launches.back() = {{op.ptr0, 128, 16384}, {op.ptr1, 32, 16640}, {op.ptr2, 4, 16896}};
            return li;
        };
        for (uint32_t layer = 0; layer < kLayers; ++layer) {
            for (uint32_t j = 0; j < (micro_fixture ? 11u : bound ? 10u : 9u); ++j) {
                vmling::Dispatch d;
                const char* tag = "opaque";
                Kernel kernel = Kernel::Ds41Aux;
                std::string why;
                std::vector<std::pair<uint64_t, uint64_t>> spans;
                uint32_t patch = 0;
                if (micro_fixture && j >= 9) {
                    tag = vmds41::kTagQuantF32;
                    vmds41::QuantF32In a{};
                    a.x = kValues + 9216; a.q = kValues + 9728; a.sc = kValues + 9984;
                    a.cols = 32; a.x_bytes = 128; a.q_bytes = 32; a.sc_bytes = 8; a.sub4 = j == 9;
                    CHECK(vmds41::pack_quant_f32_aux(a, &d, &why));
                    spans = {{a.x, 160}, {a.q, 32}, {a.sc, 8}};
                } else if (bound && (j == 1 || j == 2)) {
                    tag = vmds41::kTagRingWrite;
                    vmds41::RingWriteIn a{};
                    a.src = kValues + 20480; a.dst = 0x1800000 + (layer*2u+j)*4096u;
                    a.D = 32; a.src_bytes = 64; a.ring_slots = 16; a.dst_bytes = 1024;
                    CHECK(vmds41::pack_ring_write(a, &d, &patch, &why));
                    spans = {{a.src, a.src_bytes}};
                } else if (bound && (j == 4 || j == 8)) {
                    tag = vmds41::kTagHcPostArFused;
                    vmds41::HcPostArFusedIn a{};
                    a.wire = 1; a.dim = 5120; a.tile_rows = 128;
                    a.partial = kValues + 163840; a.partial_bytes = 10240;
                    a.post = kValues + 12032; a.post_bytes = 16;
                    a.comb = kValues + 12288; a.comb_bytes = 64;
                    a.res = kValues + 32768; a.res_bytes = 81920;
                    a.rx = rx(0); a.flag = flags(0);
                    for (unsigned peer = 0; peer < 3; ++peer) {
                        a.peer_rx[peer] = rx(peer); a.peer_flag[peer] = flags(peer);
                    }
                    CHECK(vmds41::pack_hc_post_ar_fused(a, &d, &patch, &why));
                    spans = {{a.partial, a.partial_bytes}, {a.post, 16}, {a.comb, 64}, {a.res, a.res_bytes}};
                } else if (j == 0) {
                    tag = vmds41::kTagHcPre;
                    vmds41::HcPreIn a{};
                    a.x = kValues + 4096; a.x_bytes = 512; a.pre = kValues + 8192; a.y = kValues + 8448;
                    a.y_bytes = 128; a.dim = 32; a.hc = 4; a.n = 1;
                    CHECK(vmds41::pack_hc_pre(a, &d, &why));
                    spans = {{a.x, 512}, {a.pre, 16}, {a.y, 128}};
                } else if (j == 3) {
                    tag = vmds41::kTagWoA; kernel = Kernel::Ds41OLora;
                    vmds41::WoAIn a{};
                    a.o = kValues; a.o_bytes = 64; a.wo_a = 0x800000; a.wo_a_bytes = 4096;
                    a.out = kValues + 512; a.out_bytes = 64; a.w4 = true;
                    a.groups = 1; a.R = 16; a.dg = 32; a.o_stride = 32; a.out_stride = 16;
                    if (padded_router) { a.o += 64; a.o_stride = 64; a.out_bytes = 128; }
                    CHECK(vmds41::pack_wo_a(a, &d, &why));
                    spans = {{kValues, a.o_stride * 2u}, {a.out, a.out_bytes}};
                } else if (extended && j == 5) {
                    tag = vmds41::kTagRmsQuantPair;
                    vmds41::RmsQuantPairIn a{};
                    a.q.x = kValues + 9216; a.q.w = 0x800000; a.q.out = kValues + 9472;
                    a.q.q = kValues + 9728; a.q.sc = kValues + 9984;
                    a.q.cols = 32; a.q.x_bytes = a.q.out_bytes = 128; a.q.q_bytes = 16; a.q.sc_bytes = 8;
                    a.kv.x = kValues + 10240; a.kv.w = 0x801000; a.kv.out = kValues + 10496;
                    a.kv.cols = 32; a.kv.x_bytes = a.kv.out_bytes = 128; a.kv.mode = vmds41::kRmsF32Only;
                    spans = {{a.q.x, 128}, {a.q.out, 128}, {a.q.q, 16}, {a.q.sc, 8}, {a.kv.x, 128}, {a.kv.out, 128}};
                    if (dual_rms) {
                        tag = vmds41::kTagDualQkvRms;
                        kernel = Kernel::Ds41Rms;
                        vmds41::TrunkGemvDualIn g{};
                        g.w_a = 0x820000; g.ws_a = 0x821000; g.w_b = 0x830000; g.ws_b = 0x831000;
                        g.x = kValues + 8704; g.xs = kValues + 8960; g.x_bytes = 32; g.xs_bytes = 4;
                        g.y_a = a.q.x; g.y_b = a.kv.x; g.y_a_bytes = g.y_b_bytes = 128;
                        g.cols = g.rows_a = g.rows_b = 32; g.fmt = vmds41::kTrunkQ8;
                        CHECK(vmds41::pack_dual_qkv_rms(g, a, 0xb100, &d, &why));
                        spans.emplace_back(g.x, 32); spans.emplace_back(g.xs, 4);
                    } else {
                        CHECK(vmds41::pack_rms_quant_pair(a, &d, &why));
                        if (padded_router) CHECK(d.symbol == "vj_ds41_rms_quant_pair_fast" && d.wg_x == 512);
                    }
                } else if (extended && j == 7) {
                    tag = vmds41::kTagHcPreFused;
                    vmds41::HcPreFusedIn a{};
                    a.x = kValues + 11008; a.pre_in = kValues + 11520; a.pre = kValues + 11776;
                    a.post = kValues + 12032; a.comb = kValues + 12288; a.y = kValues + 12544;
                    a.x_bytes = 512; a.pre_in_bytes = a.pre_bytes = a.post_bytes = 16; a.comb_bytes = 64;
                    a.y_bytes = 128; a.dim = 32; a.flags = vmds41::kHcPreOutF32; a.status = kIo + 12;
                    a.hc_fn = 0x800000; a.hc_scale = 0x801000; a.hc_base = 0x802000;
                    if (bound) {
                        a.dim = 5120;
                        a.x = kValues + 32768; a.x_bytes = a.dim * 16u;
                        a.y = kValues + 131072; a.y_bytes = a.dim * 4u;
                        a.hc_fn = 0x1000000;
                        if (M == 6) a.norm_w = 0x880000;
                        a.flags |= vmds41::kHcPreOutQ8;
                        a.yq8 = kValues + 180224; a.yq8_bytes = a.dim;
                        a.yq8s = kValues + 188416; a.yq8s_bytes = a.dim / 8;
                    }
                    a.scratch = 0xc100; a.scratch_bytes = vmds41::kHcPreFastScratchBytes;
                    CHECK(vmds41::pack_hc_pre_fused(a, &d, &why));
                    if (padded_router) {
                        CHECK(d.symbol == "vj_ds41_hc_pre_fast" && d.kernarg_bytes == 152);
                        if (layer % 2u) d.grid_x = 64u * 256u;  // compatibility with the earlier launch geometry
                    }
                    spans = {{a.x, a.x_bytes}, {a.pre_in, 16}, {a.pre, 16}, {a.post, 16}, {a.comb, 64}, {a.y, a.y_bytes}};
                    if (bound) {
                        spans.emplace_back(a.yq8, a.yq8_bytes);
                        spans.emplace_back(a.yq8s, a.yq8s_bytes);
                    }
                } else if (j == 9) {
                    tag = vmds41::kTagTrunkGemv;
                    vmds41::TrunkGemvIn a{};
                    a.rows = 65; a.cols = 32; a.fmt = vmds41::kTrunkQ8; a.split_k = 1;
                    a.w = 0x820000; a.ws = 0x830000;
                    a.x = kValues + 13312; a.xs = kValues + 13568; a.y = kValues + 13824;
                    a.x_bytes = 32; a.xs_bytes = 4; a.y_bytes = 260;
                    CHECK(vmds41::pack_trunk_gemv(a, &d, &why));
                    spans = {{a.x, 32}, {a.xs, 4}, {a.y, 260}};
                } else if (j == 6) {
                    tag = vmds41::kTagRouter; kernel = Kernel::Ds41Router;
                    vmds41::RouterIn a{};
                    a.n_tokens = 1; a.n_experts = 384; a.top_k = 6; a.dpp = true;
                    a.logits = kValues + 1024; a.logits_bytes = 1536; a.bias = 0x900000;
                    a.ids = kValues + 2560; a.ids_bytes = 24; a.weights = kValues + 2816; a.weights_bytes = 24;
                    if (extended) {
                        a.dpp = false; a.n_experts = padded_router ? 136 : 160;
                        a.logits_bytes = padded_router ? 1536 : 640; a.k_eff = 0xc000;
                        st.ds41_keff_scratch[layer] = {a.k_eff, 256};
                    }
                    spans = {{a.logits, a.logits_bytes}, {a.ids, 24}, {a.weights, 24}};
                    if (extended && !padded_router && layer % 2u) {
                        tag = vmds41::kTagRouterLogitsR3K6;
                        vmds41::RouterLogitsIn g{};
                        g.x = kValues + 13056; g.w = 0x810000; g.y = a.logits; g.status = kIo + 12;
                        g.dim = 32; g.rows = a.n_experts; g.x_bytes = 128; g.w_bytes = 128 * g.rows;
                        g.y_bytes = a.logits_bytes;
                        CHECK(vmds41::pack_router_logits_r3k6(g, a, 0xc100, &d, &why));
                        spans.emplace_back(g.x, 128);
                    } else CHECK(vmds41::pack_router(a, &d, &why));
                } else {
                    d.grid_x = d.wg_x = 256; d.kernarg_bytes = 8; d.args.resize(8);
                }
                const uint32_t li = add(layer, kernel, tag, vm::RmsF32);
                for (const auto& [va, bytes] : spans)
                    st.ds41_verify_layout.launches.back().push_back({va, bytes, va - kValues});
                RankState::StandaloneDispatch sd{};
                sd.launch = li; sd.symbol = d.symbol; sd.object = d.object; sd.grid_x = d.grid_x; sd.grid_y = d.grid_y;
                sd.wg_x = d.wg_x; sd.kernarg_bytes = d.kernarg_bytes;
                sd.kernel_object = 0x1000 + layer * 16u + j;
                const size_t si = st.standalone.size();
                sd.bar0_epoch_off = 0xffffffffu;
                if (j == 1 || j == 2) st.pos_patches.push_back({si, patch});
                if (j == 4 || j == 8) {
                    sd.bar0_epoch_off = patch;
                    sd.bar0_ar_tiles = 40;
                    sd.bar0_va = bound ? flags(0) : kValues;
                    st.ar_epoch_mirror_host.push_back({si, patch});
                }
                st.standalone_args->push_back(std::move(d.args));
                st.standalone.push_back(std::move(sd));
            }
            if (padded_router) {
                const auto put = [&](const char* tag, uint64_t ko, vmling::Dispatch& d,
                                     std::initializer_list<ds41rows::Span> spans) {
                    const auto li = add(layer, Kernel::Ds41Aux, tag, vm::RmsF32);
                    st.ds41_verify_layout.launches[li] = spans;
                    auto& sd = st.standalone.emplace_back();
                    sd.launch = li; sd.kernel_object = ko; sd.symbol = d.symbol;
                    sd.grid_x = d.grid_x; sd.grid_y = d.grid_y; sd.wg_x = d.wg_x; sd.kernarg_bytes = d.kernarg_bytes;
                    sd.bar0_epoch_off = 0xffffffffu;
                    st.standalone_args->push_back(std::move(d.args));
                };
                std::string why;
                vmling::Dispatch d;
                const ds41rows::Span f{kValues + 16384, 128, 16384}, res{kValues + 20480, 512, 20480},
                    post{kValues + 21504, 16, 21504}, comb{kValues + 21760, 64, 21760}, bf{kValues + 22016, 64, 22016};
                vmds41::HcPostIn h{};
                h.f = f.scalar; h.f_bytes = f.bytes; h.post = post.scalar; h.comb = comb.scalar;
                h.res = h.y = res.scalar; h.res_bytes = h.y_bytes = res.bytes; h.hc = 4; h.dim = 32;
                CHECK(vmds41::pack_hc_post(h, &d, &why));
                put(vmds41::kTagHcPost, kHcPost, d, {f, res, post, comb});
                vmds41::Bf16In cv{};
                cv.x = f.scalar; cv.x_bytes = f.bytes; cv.y = bf.scalar; cv.y_bytes = bf.bytes; cv.n = 32;
                CHECK(vmds41::pack_bf16(cv, &d, &why));
                put(vmds41::kTagBf16, kBf16, d, {f, bf});
            }
            if (replay && layer == 0) {
                // Synthetic handoff-only site: do not overwrite a real kernel's argument ABI.
                const auto li = add(layer, Kernel::Ds41Aux, "test_handoff", vm::RmsF32);
                auto& sd = st.standalone.emplace_back();
                sd.launch = li; sd.kernel_object = 0xed02; sd.symbol = "test_handoff";
                sd.grid_x = sd.wg_x = 256; sd.kernarg_bytes = 8; sd.bar0_tropical = 1;
                st.handoff_patch.push_back({0, st.standalone.size() - 1, 0});
                st.standalone_args->emplace_back(8, 0);
            }
            for (unsigned j = 0; j < 4; ++j) add(layer, Kernel::Ffn, "batch", vm::QuantizeF32);
        }
        for (unsigned j = 0; j < 2; ++j) add(-1, Kernel::Ffn, "batch", vm::QuantizeF32);
        if (route_count) {
            // Add a real GU/down pair of scalar ABI images, expanded by step_batch.
            const auto put = [&](const char* tag, const auto& args, std::initializer_list<ds41rows::Span> spans) {
                const uint32_t li = add(kLayers, Kernel::Ds41Aux, tag, vm::RmsF32);
                st.ds41_verify_layout.launches[li] = spans;
                auto& sd = st.standalone.emplace_back();
                sd.launch = li; sd.grid_x = sd.wg_x = 256; sd.kernarg_bytes = sizeof args;
                sd.kernel_object = 1; // replaced by the M-token pair
                const auto* p = reinterpret_cast<const uint8_t*>(&args);
                st.standalone_args->emplace_back(p, p + sizeof args);
            };
            const auto span = [](uint64_t off, uint64_t bytes) { return ds41rows::Span{kValues + off, bytes, off}; };
            const auto x = span(0, gu_fused ? 20480 : 5120), xs = span(5120, 640), xsum = span(5760, 640),
                       idx = span(20480, 24), eaq = span(20736, 7*768), eas = span(26112, 672),
                       easum = span(26880, 672), wt = span(27648, 24), fo = span(27904, 20480),
                       post = span(135168, 16), comb = span(116736, 64), hc = span(139264, 81920);
            vjds41spec::K7GuFusedArgs gu{};
            gu.gate_img = gu.up_img = gu.sh_gate_img = gu.sh_up_img = 0x800000;
            gu.x = x.scalar; gu.idx = idx.scalar;
            gu.eaq = eaq.scalar; gu.eas = eas.scalar; gu.easum = easum.scalar;
            gu.dim = 5120; gu.inter = 768; gu.experts = 136;
            gu.q3_stride = 160 * 14; gu.w4_stride = 160 * 18; gu.swiglu_limit = 10.0f;
            gu.expert_stride = gu.inter * gu.q3_stride;
            if (gu_fused) put(vmds41::kTagK7Gu, gu, {x, idx, eaq, eas, easum});
            else {
                vjds41spec::K7GuArgs pq{gu.gate_img, gu.up_img, gu.expert_stride, gu.sh_gate_img, gu.sh_up_img,
                                       gu.x, xs.scalar, xsum.scalar, gu.idx, gu.eaq, gu.eas, gu.easum, gu.status,
                                       gu.dim, gu.inter, gu.q3_stride, gu.w4_stride, gu.experts, gu.swiglu_limit};
                put(vmds41::kTagK7Gu, pq, {x, xs, xsum, idx, eaq, eas, easum});
            }
            vjds41spec::K7DownArgs dn{};
            dn.down_img = dn.sh_down_img = 0x810000; dn.expert_stride = gu.expert_stride;
            dn.eaq = gu.eaq; dn.eas = gu.eas; dn.easum = gu.easum; dn.idx = gu.idx;
            dn.w = wt.scalar; dn.inter = gu.inter; dn.experts = gu.experts;
            dn.q3_stride = 24 * 14; dn.w4_stride = 24 * 18;
            dn.ar.out = dn.ar.partial = fo.scalar; dn.ar.n = 3;
            for (unsigned t = 0; t < 3; ++t) { dn.ar.peer_rx[t] = rx(t); dn.ar.peer_flag[t] = flags(t); }
            dn.hc = hc.scalar; dn.post = post.scalar; dn.comb = comb.scalar;
            put(vmds41::kTagK7Down, dn, {idx, eaq, eas, easum, wt, fo, hc, post, comb});
            if (compact) {
                st.ds41_verify_k[vjverify::compact::gu(M, false)] = kK7Gu;
                st.ds41_verify_k[vjverify::compact::prep(M)] = kGuPrep;
            } else if (verify_v6 || verify_v5) {
                const char* symbol = verify_v6 ? (M <= 4 ? v6::kGuM4Symbol : v6::kGuM6Symbol)
                                               : (M <= 4 ? v5::kGuM4Symbol : v5::kGuM6Symbol);
                st.ds41_verify_k[symbol] = kK7Gu;
                st.ds41_verify_k[M <= 4 ? v3::kGuPrepM4Symbol : v3::kGuPrepM6Symbol] = kGuPrep;
            } else if (verify_v4) {
                // No V3 GU symbols even when its WoA flag is on: V4 must win.
                st.ds41_verify_k[M <= 4 ? v4::kGuM4Symbol : v4::kGuM6Symbol] = kK7Gu;
                st.ds41_verify_k[M <= 4 ? v4::kGuPrepM4Symbol : v4::kGuPrepM6Symbol] = kGuPrep;
            } else if (verify_v3) {
                st.ds41_verify_k[M <= 4 ? v3::kGuM4Symbol : v3::kGuM6Symbol] = kK7Gu;
                st.ds41_verify_k[M <= 4 ? v3::kGuPrepM4Symbol : v3::kGuPrepM6Symbol] = kGuPrep;
            } else {
                st.ds41_verify_k[M <= 4 ? "vj_verify_gu_m4" : "vj_verify_gu_m6"] = kK7Gu;
            }
            st.ds41_verify_k[M <= 4 ? "vj_verify_down_m4" : "vj_verify_down_m6"] = kK7Down;
            for (uint32_t j = 1604; j < route_count; ++j) add(-1, Kernel::Ffn, "batch", vm::QuantizeF32);
        }
        r.st[1] = r.st[2] = st;
        if (route_count) for (uint32_t t = 0; t < 3; ++t) {
            auto& rank = r.st[t];
            rank.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>(*st.standalone_args);
            auto& args = rank.standalone_args->back();
            auto dn = word<vjds41spec::K7DownArgs>(args.data(), 0);
            dn.ar.me = t; dn.ar.rx = rx(t); dn.ar.flag = flags(t);
            std::memcpy(args.data(), &dn, sizeof dn);
        }
        if (bound) for (uint32_t t = 1; t < 3; ++t) {
            auto& rank = r.st[t];
            rank.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>(*st.standalone_args);
            for (const auto& mirror : rank.ar_epoch_mirror_host) {
                auto& args = (*rank.standalone_args)[mirror.first];
                const uint64_t local_rx = rx(t), local_flag = flags(t);
                std::memcpy(args.data() + 8, &local_rx, 8);
                std::memcpy(args.data() + 40, &local_flag, 8);
                std::memcpy(args.data() + 144, &t, 4);
                rank.standalone[mirror.first].bar0_va = local_flag;
            }
        }
        if (bad_scratch >= 5) {
            auto& faulty = r.st[2];
            auto& hc = faulty.standalone[7];
            auto& args = (*faulty.standalone_args)[7];
            CHECK(e.plan_.launches[hc.launch].tag == vmds41::kTagHcPreFused);
            if (bad_scratch == 5) faulty.ds41_verify_k.erase("vj_ds41_verify_hc_pre");
            else if (bad_scratch == 6) faulty.ds41_verify_arrivals = 0;
            else if (bad_scratch == 7) hc.grid_x = hc.wg_x;
            else if (bad_scratch >= 11) {
                // Force each pair of mapped spans to intersect while keeping scalar bindings distinct.
                constexpr size_t pairs[][2] = {{1,2}, {1,3}, {1,4}, {2,3}, {2,4}, {3,4}};
                const auto& p = pairs[bad_scratch - 11];
                auto& spans = faulty.ds41_verify_layout.launches[hc.launch];
                spans[p[0]].offset = spans[p[1]].offset;
            } else {
                // Alias pre/post exactly, or place pre_in inside the larger comb span.
                uint64_t pin = word<uint64_t>(args.data(), 48 + 8 * (bad_scratch - 8));
                if (bad_scratch == 10) pin += 32;
                std::memcpy(args.data() + 32, &pin, 8);
                faulty.ds41_verify_layout.launches[hc.launch][1] = {pin, 16, pin - kValues};
            }
        } else if (bad_scratch) {
            auto& faulty = r.st[2];
            auto& args = (*faulty.standalone_args)[6];
            const uint64_t bad[] = {0, 0, 0xc001, 0xd000, 0xc000};
            std::memcpy(args.data() + 32, &bad[bad_scratch], 8);
            if (bad_scratch == 4) faulty.ds41_keff_scratch[0].second = M * 4 - 1;
        }
        if (padded_woa) {
            for (const auto& sd : st.standalone)
                if (e.plan_.launches[sd.launch].tag == vmds41::kTagWoA)
                    r.st[1].ds41_verify_layout.launches[sd.launch][0].bytes = 72;
        }
        std::vector<int32_t> draft, accepted;
        for (uint32_t i = 1; i < M; ++i) draft.push_back(i);
        if (replay) {
            be->capture_only = true;
            e.plan_.n_layers = kLayers + 1;
            for (size_t t = 0; t < r.st.size(); ++t) {
                auto& s = r.st[t];
                auto& ring = s.standalone[1];
                const auto li = ring.launch;
                ring.csa_ultra_patch = 0;
                s.grid_patches.push_back({static_cast<uint32_t>(li), 1, ring.grid_x, 2u * ring.grid_x, 128,
                                          ring.kernel_object, 0xed01});
                s.ds41_undo.emplace(li, ds41rows::CircularWrite{0x8000000, 0x8100000, 130, 128});
                s.batch_k.memcpy_u32 = kUndo;
                s.standalone[s.handoff_patch.front().args].bar0_va = flags(t);
            }
            const auto collect = [&](uint32_t pos, bool cached, bool prune) {
                ::setenv("VJ_DS41_VERIFY_HOST_FAST", (cached && !host_zero) ? "1" : "0", 1);
                ::setenv("VJ_DS41_VERIFY_HOST_ZERO", (cached && host_zero) ? "1" : "0", 1);
                ::setenv("VJ_DS41_VERIFY_COPRUNE", prune ? "1" : "0", 1);
                ::setenv("VJ_DS41_COPRUNE_WMIN", "0.125", 1);
                ::setenv("VJ_DS41_COPRUNE_TAIL", "0", 1);
                be->packets = {};
                be->waits = {};
                for (auto& s : r.st) { s.epoch = pos * 17u; s.handoff_epoch = pos * 13u; }
                int32_t bonus = -1;
                std::string why;
                if (!e.step_batch(r, 0, draft, pos, &accepted, &bonus, &why)) {
                    std::fprintf(stderr, "replay step_batch: %s\n", why.c_str());
                    CHECK(false);
                }
                CHECK(r.last_verify_batched && accepted == draft && bonus == int32_t(M));
                for (size_t t = 0; t < be->packets.size(); ++t) CHECK(be->waits[t] == be->packets[t].size());
                return be->packets;
            };
            const auto same_packet = [](const BatchDispatch& a, const BatchDispatch& b) {
                return a.kernel_object == b.kernel_object && a.grid_x == b.grid_x && a.grid_y == b.grid_y &&
                    a.grid_z == b.grid_z && a.wg_x == b.wg_x && a.wg_y == b.wg_y && a.wg_z == b.wg_z &&
                    a.barrier == b.barrier && a.system_collective == b.system_collective &&
                    a.bar0_collective == b.bar0_collective && a.bar0_tropical == b.bar0_tropical &&
                    a.bar0_epoch_stream == b.bar0_epoch_stream && a.bar0_tiles == b.bar0_tiles &&
                    a.bar0_epoch == b.bar0_epoch && a.bar0_va == b.bar0_va && a.kernarg_bytes == b.kernarg_bytes &&
                    std::memcmp(a.kernarg, b.kernarg, sizeof a.kernarg) == 0;
            };
            // Exercise a hit with changed position/epochs/CoPrune both before and after the cuts;
            // 127 crosses the CSA cut (and M>=4 also reaches one or more undo saves).
            for (const auto& positions : {std::pair{52u, 58u}, std::pair{127u, 127u}, std::pair{132u, 138u}})
            for (bool prune : {true, false}) {
                (void)collect(positions.first, true, !prune);
                const auto a = collect(positions.second, false, prune);
                const auto b = collect(positions.second, true, prune);
                bool pruned = false;
                for (size_t t = 0; t < a.size(); ++t) {
                    CHECK(!a[t].empty() && a[t].size() == b[t].size());
                    uint64_t prev = 0;
                    uint32_t woa = 0, gu = 0;
                    for (size_t c = 0; c < std::min(a[t].size(), b[t].size()); ++c) {
                        CHECK(a[t][c].size() == b[t][c].size());
                        for (size_t k = 0; k < std::min(a[t][c].size(), b[t][c].size()); ++k) {
                            CHECK(same_packet(a[t][c][k], b[t][c][k]));
                            const auto& d = b[t][c][k];
                            if (d.kernel_object == (staged_gu ? kGuPrep : kK7Gu))
                                pruned |= word<uint32_t>(d.kernarg, offsetof(vjverify::VerifyGuMArgs, coprune_flags)) != 0;
                            if (staged_gu) {
                                if (d.kernel_object == kGuPrep || d.kernel_object == kK7Gu) {
                                    const auto threads = verify_v6 && d.kernel_object == kK7Gu ? v6::kThreads : v3::kThreads;
                                    CHECK(d.kernarg_bytes == sizeof(v3::GuArgs) && d.wg_x == threads && d.barrier);
                                    const auto args = word<v3::GuArgs>(d.kernarg, 0);
                                    CHECK(args.scratch == kV3Scratch && args.gu.M == M);
                                    const auto grid = d.kernel_object == kGuPrep ? v3::gu_prep_grid(M) :
                                                      compact ? vjverify::compact::kGrid : vjverify::verify_gu_grid(M);
                                    CHECK(d.grid_x == grid * d.wg_x && d.grid_y == 1);
                                    if (d.kernel_object == kK7Gu) {
                                        CHECK(prev == kGuPrep && !args.gu.coprune_flags && !args.gu.w);
                                        ++gu;
                                    } else {
                                        CHECK(args.gu.w && (args.gu.coprune_flags != 0) == prune);
                                        if (prune) {
                                            CHECK(args.gu.coprune_kmin && args.gu.coprune_wmin == 0.125f);
                                            if (verify_v5) {
                                                const auto cp = vjcoprune::config_from_env();
                                                CHECK(args.gu.coprune_kmin == 2 && args.gu.coprune_max_unique == cp.max_unique);
                                            }
                                        }
                                        CHECK(((args.gu.flags & vjverify::kVerifyGuInputFp32) != 0) == gu_fused);
                                        CHECK((args.gu.xs != 0 && args.gu.xsum != 0) == !gu_fused);
                                        CHECK(args.gu.swiglu_limit == 10.0f);
                                    }
                                } else if (d.kernel_object == kWoAPrep || d.kernel_object == kWoAV3) {
                                    CHECK(verify_v3 && d.kernarg_bytes == sizeof(v3::WoAArgs) && d.wg_x == 256 && d.barrier);
                                    const auto args = word<v3::WoAArgs>(d.kernarg, 0);
                                    CHECK(args.scratch == kV3Scratch && args.base.m == M);
                                    CHECK(args.base.o == kBatch + 64 && args.base.out == kBatch + 512 * kSlots);
                                    CHECK(d.grid_x == d.wg_x * (d.kernel_object == kWoAPrep ? 1u : 2u));
                                    if (d.kernel_object == kWoAV3) { CHECK(prev == kWoAPrep); ++woa; }
                                } else if (d.kernel_object == kK7Down) {
                                    const auto args = word<vjverify::VerifyDownMArgs>(d.kernarg, 0);
                                    CHECK(prev == kK7Gu && (args.coprune_flags != 0) == prune && args.ar.epoch == d.bar0_epoch);
                                } else if (verify_v3) CHECK(d.kernel_object != kWoAVerify);
                                prev = d.kernel_object;
                            }
                        }
                    }
                    if (staged_gu) CHECK(gu == 1 && woa == (verify_v3 ? kLayers : 0u));
                }
                CHECK(pruned == prune);
            }
            if (verify_v5 && verify_v4) {
                // Keep every other flag and the cut regime unchanged while
                // switching the GU variant on the same live template cache.
                constexpr uint64_t kAltGu = 0xed04, kAltPrep = 0xed03;
                const auto check_variant = [&](uint64_t prep, uint64_t gu) {
                    const auto packets = collect(138, true, true);
                    for (const auto& rank : packets) {
                        uint32_t seen = 0;
                        for (const auto& chunk : rank) for (size_t j = 0; j < chunk.size(); ++j) {
                            if (chunk[j].kernel_object != gu) continue;
                            CHECK(j && chunk[j - 1].kernel_object == prep);
                            ++seen;
                        }
                        CHECK(seen == 1);
                    }
                };
                for (auto& s : r.st) {
                    s.ds41_verify_k[M <= 4 ? v4::kGuM4Symbol : v4::kGuM6Symbol] = kAltGu;
                    s.ds41_verify_k[M <= 4 ? v4::kGuPrepM4Symbol : v4::kGuPrepM6Symbol] = kAltPrep;
                }
                if (verify_v6) {
                    constexpr uint64_t kV5Gu = 0xed05;
                    for (auto& s : r.st)
                        s.ds41_verify_k[M <= 4 ? v5::kGuM4Symbol : v5::kGuM6Symbol] = kV5Gu;
                    ::setenv("VJ_DS41_VERIFY_GU_V6", "0", 1);
                    check_variant(kGuPrep, kV5Gu);
                }
                ::setenv("VJ_DS41_VERIFY_GU_V5", "0", 1);
                check_variant(kAltPrep, kAltGu);
                ::setenv("VJ_DS41_VERIFY_GU_V5", "1", 1);
                if (verify_v6) ::setenv("VJ_DS41_VERIFY_GU_V6", "1", 1);
                check_variant(kGuPrep, kK7Gu);
            }
            if (M == 2u || M == 3u || M == 4u || M == 6u) {
                ::setenv("VJ_DS41_VERIFY_MRI", "1", 1);
                e.tag_mri_ko_ = kStamp; e.tag_mri_va_ = kStampVa; e.tag_mri_rank_ = 0;
                e.tag_mri_cap_ = 8192u;
                const auto tagged = collect(138, true, false);
                // This fixture fits a single stamped slice at M=2 only.
                CHECK(M == 2u ? tagged[0].size() == 1u : tagged[0].size() > 1u);
                CHECK(!be->stamps.empty() && std::all_of(be->stamps.begin(), be->stamps.end(), [](auto v) { return v > 0; }));
                CHECK(tagged[0].size() == tagged[1].size() && tagged[0].size() == tagged[2].size());
                for (size_t i = 0; i < tagged[0].size(); ++i) {
                    const auto& ds = tagged[0][i];
                    CHECK(ds.size() <= pg::kAqlVerifyChunkCapPackets && ds.size() == 2 * tagged[1][i].size() + 1);
                    for (size_t j = 0; j < ds.size(); j += 2) CHECK(ds[j].kernel_object == kStamp);
                }
                const auto next = collect(138, true, false);
                for (const auto& ds : next[0])
                    CHECK(std::none_of(ds.begin(), ds.end(), [](const auto& d) { return d.kernel_object == kStamp; }));
                ::unsetenv("VJ_DS41_VERIFY_MRI");
            }
            ::unsetenv("VJ_DS41_VERIFY_HOST_FAST");
            ::unsetenv("VJ_DS41_VERIFY_HOST_ZERO");
            ::unsetenv("VJ_DS41_VERIFY_COPRUNE");
            return {};
        }
        int32_t bonus = -1;
        std::string why;
        const bool ok = e.step_batch(r, 0, draft, kPos, &accepted, &bonus, &why);
        if (bad_scratch) {
            CHECK(!ok && why.find(bad_scratch >= 5 ? "fused HC pre" : "k_eff") != std::string::npos);
            for (const auto& c : be->counts) CHECK(!c.dispatches);
            return {};
        }
        if (!ok) {
            std::fprintf(stderr, "step_batch: %s\n", why.c_str());
            CHECK(false);
            return {};
        }
        CHECK(r.last_verify_batched && accepted == draft && bonus == int32_t(M));
        const auto c = be->counts[0];
        for (size_t t = 0; t < 3; ++t) {
            CHECK(be->counts[t].dispatches == c.dispatches && be->counts[t].chunks == c.chunks);
            CHECK(be->counts[t].dual_rms == (dual_rms ? kLayers * M : 0u));
            CHECK(be->counts[t].system_acq == c.system_acq && be->counts[t].system_rel == c.system_rel);
            CHECK(be->epochs[t] == be->epochs[0] && be->waits[t] == c.chunks);
            CHECK(be->system_indices[t] == be->system_indices[0]);
            CHECK(be->bar0_indices[t] == be->system_indices[t]);
            if (route_count) CHECK(be->counts[t].k7_down == 1 && be->prebaked_chunks[t] == c.chunks);
            if (bound) {
                CHECK(be->counts[t].dense == kLayers);
                CHECK(be->counts[t].fused == kLayers * (fast ? 1u : M));
            }
            CHECK(be->positions[t].size() == kLayers * 2u * M);
            for (size_t i = 0; i < be->positions[t].size(); ++i)
                CHECK(be->positions[t][i] == kPos + (i / 2u) % M);
        }
        CHECK(c.bar0 == 2u * kLayers * M + (route_count ? 1u : 0u));
        CHECK(c.woa == kLayers * (fast && !padded_woa ? 1u : M));
        CHECK(c.hc_pre == kLayers * (fast ? 1u : M));
        CHECK(c.router == kLayers * (fast && !padded_router ? 1u : M));
        std::printf("M=%u %s per rank: launches=%zu chunks=%zu BAR0=%zu SYSTEM(acq/rel)=%zu/%zu "
                    "AGENT(acq/rel)=%zu/%zu NONE(acq)=%zu\n", M,
                    padded_woa ? "verify (rank 1 padded WoA)" : extended ? "extended" : fast ? "verify" : "legacy", c.dispatches,
                    c.chunks, c.bar0, c.system_acq, c.system_rel, c.agent_acq, c.agent_rel, c.none_acq);
        return c;
    }
};
}  // namespace vegajet::vmengine

#if defined(VJ_VERIFY_MICRO_TEST)
int ds41_micro_schedule_test() {
    using namespace vegajet::vmengine;
    for (unsigned m = 2; m <= 6; ++m) {
        const auto count = [m](const char* enabled) {
            ::setenv("VJ_DS41_VERIFY_MICRO_BATCH", enabled, 1);
            return Ds41FastVerifyTest::run(m, true, false, true, false, 0, false, 0, false, false, true, false, true).dispatches;
        };
        const auto before = count("0"), after = count("1");
        std::printf("40-layer capture M=%u: %zu -> %zu\n", m, before, after);
        CHECK(before == after + 80u * (m - 1));
    }
    return fails;
}
#elif defined(VJ_VERIFY_HOST_FAST_TEST)
int ds41_verify_template_replay_test() {
    using namespace vegajet::vmengine;
    ::unsetenv("VEGAJET_BATCH_VERIFY_OFF");
    for (uint32_t M = 2; M <= 6; ++M)
        Ds41FastVerifyTest::run(M, true, false, true, true, 0, true, 1604, false, true);
    return fails;
}
#elif defined(VJ_VERIFY_HOST_ZERO_TEST)
int ds41_verify_host_zero_replay_test() {
    using namespace vegajet::vmengine;
    ::unsetenv("VEGAJET_BATCH_VERIFY_OFF");
    for (uint32_t M = 2; M <= 6; ++M)
        Ds41FastVerifyTest::run(M, true, false, true, true, 0, true, 1604, false, true, true, true);
    return fails;
}
#else
int main(int argc, char** argv) {
    using namespace vegajet::vmengine;
    using namespace vegajet::kfd;
    ::unsetenv("VEGAJET_BATCH_VERIFY_OFF");
    ::unsetenv("VJ_DS41_VERIFY_GU_V6");
    ::unsetenv("VJ_DS41_VERIFY_GU_V5");
    ::unsetenv("VJ_DS41_VERIFY_GU_V4");
    ::unsetenv("VJ_DS41_VERIFY_GU_WOA_V3");
    if (argc == 2) {
        if (!std::strcmp(argv[1], "--collision")) {
            for (uint32_t m = 2; m <= 6; ++m) Ds41FastVerifyTest::collision(m);
        } else if (!std::strcmp(argv[1], "--prebaked")) {
            for (uint32_t n : {1983u, 1984u}) {
                const auto c = Ds41FastVerifyTest::run(4, false, false, false, false, 0, false, n);
                CHECK(c.dispatches == n && c.chunks == (n == 1983u ? 1u : 2u));
                CHECK(c.system_acq == 321u && c.system_rel == 321u && c.agent_acq == n - 321u && c.agent_rel == c.agent_acq);
            }
        } else if (!std::strcmp(argv[1], "--gu-woa-v3")) {
            ::setenv("VJ_DS41_VERIFY_GU_WOA_V3", "1", 1);
            for (uint32_t m = 2; m <= 6; ++m)
                Ds41FastVerifyTest::run(m, true, false, true, true, 0, true, 1604, false, true);
        } else if (!std::strcmp(argv[1], "--gu-v4")) {
            ::setenv("VJ_DS41_VERIFY_GU_V4", "1", 1);
            for (const char* woa : {"0", "1"}) {
                ::setenv("VJ_DS41_VERIFY_GU_WOA_V3", woa, 1);
                for (uint32_t m = 2; m <= 6; ++m) for (bool fused : {true, false})
                    Ds41FastVerifyTest::run(m, true, false, true, true, 0, true, 1604, false, true, fused);
            }
        } else if (!std::strcmp(argv[1], "--gu-compact")) {
            ::setenv("VJ_DS41_VERIFY_GU_COMPACT", "1", 1);
            for (uint32_t m = 2; m <= 6; ++m) for (bool fused : {true, false})
                Ds41FastVerifyTest::run(m, true, false, true, true, 0, true, 1604, false, true, fused);
        } else if (!std::strcmp(argv[1], "--gu-v5") || !std::strcmp(argv[1], "--gu-v6")) {
            if (!std::strcmp(argv[1], "--gu-v6")) ::setenv("VJ_DS41_VERIFY_GU_V6", "1", 1);
            const bool test_v6 = vegajet::vmds41::verify_gu_v6_on();
            ::setenv("VJ_DS41_VERIFY_GU_V5", "1", 1);
            ::setenv("VJ_DS41_VERIFY_GU_V4", "1", 1); // V6 > V5 > V4.
            ::setenv("VJ_DS41_COPRUNE_KMIN", "2", 1);
            for (const char* cap : {"8", "10"}) {
                ::setenv("VJ_DS41_COPRUNE_MAX_UNIQUE", cap, 1);
                if (test_v6 && !std::strcmp(cap, "10")) {
                    ::unsetenv("VJ_DS41_VERIFY_GU_V5");
                    ::unsetenv("VJ_DS41_VERIFY_GU_V4");
                }
                for (uint32_t m = 2; m <= 6; ++m) for (bool fused : {true, false})
                    Ds41FastVerifyTest::run(m, true, false, true, true, 0, true, 1604, false, true, fused);
            }
        } else if (!std::strcmp(argv[1], "--padded-router")) {
            for (uint32_t m : {4u, 6u}) {
                const auto c = Ds41FastVerifyTest::run(m, true, false, true, true, 0, true);
                CHECK(c.chunks == 1 && c.dispatches == 482u + 160u*m + 40u*(m-1));
            }
            Ds41FastVerifyTest::run(4, true, false, true, true, 2, true);
            for (unsigned bad = 11; bad <= 16; ++bad)
                Ds41FastVerifyTest::run(4, true, false, true, true, bad, true);
        } else return EXIT_FAILURE;
        return fails ? EXIT_FAILURE : EXIT_SUCCESS;
    }
#ifdef VJ_FAST_VERIFY_TP3
    for (uint32_t m : {4u, 6u}) {
        const auto c = Ds41FastVerifyTest::run(m, true, false, true, true);
        CHECK(c.chunks == 1 && c.dispatches == 402u + 160u * m && c.dispatches < 2048);
        for (unsigned bad = 1; bad <= 10; ++bad) Ds41FastVerifyTest::run(m, true, false, true, true, bad);
    }
    Ds41FastVerifyTest::run(4, false, false, true, true);
#else
    const auto b = Ds41FastVerifyTest::run(4, false);
    const auto a = Ds41FastVerifyTest::run(4, true);
    const auto b6 = Ds41FastVerifyTest::run(6, false);
    const auto m6 = Ds41FastVerifyTest::run(6, true);
    const auto padded = Ds41FastVerifyTest::run(4, true, true);
    CHECK(b.dispatches == 1602 && b.chunks == 1);
    CHECK(b.system_acq == 320 && b.system_rel == 320 && b.agent_acq == 1282 && b.agent_rel == 1282);
    CHECK(padded.dispatches == 1362 && padded.chunks == 1 && padded.system_acq == 320);
    CHECK(a.dispatches == 1242 && a.chunks == 1 && a.dispatches + 2 <= 1536);
    CHECK(a.system_acq == 320 && a.system_rel == 320 && a.agent_acq == 922 && a.agent_rel == 922);
    CHECK(b6.dispatches == 2322 && b6.chunks == 2 && b6.system_acq == 480 && b6.system_rel == 480);
    CHECK(m6.dispatches == 1722 && m6.chunks == 1 && m6.system_acq == 480 && m6.agent_acq == 1242);
    for (uint32_t m = 2; m <= 6; ++m) {
        const auto ex = Ds41FastVerifyTest::run(m, true, false, true);
        CHECK(ex.chunks == 1 && ex.dispatches == 362u + 160u * m && ex.system_acq == 80u * m);
        const auto dual = Ds41FastVerifyTest::run(m, true, false, true, false, 0, false, 0, true);
        CHECK(dual.dual_rms == 40u * m);
    }
    AqlPrebakedDispatch first{}, replay{};
    first.kernargs = &a; replay.kernargs = &b;
    CHECK(first == replay); // fresh host storage alone must not force a packet rebuild
    ++replay.grid_z;
    CHECK(!(first == replay));
#endif
    return fails ? EXIT_FAILURE : EXIT_SUCCESS;
}
#endif  // VJ_VERIFY_HOST_FAST_TEST
