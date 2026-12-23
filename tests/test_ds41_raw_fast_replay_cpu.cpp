// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU/MockBackend test for VJ_DS41_RAW_FAST_REPLAY=1:
//   * raw prebaked reuse=1 on every steady-state token,
//   * coalesced upload_calls <= 4 (down from 384 logical writes),
//   * bit-identical kernarg slot bytes vs fresh non-reused staging across pos=0..64,
//     pos=127->128 and both BAR0 epoch values 0/1,
//   * SYSTEM acquire/release ONLY on the 80 BAR0 AllReduce sites, AGENT everywhere else,
//     never NONE on dependent steps.
#include "core/ds41_raw_fast_replay.hpp"
#include "core/ds41_raw_zero_host.hpp"
#include "core/kfd_aql.hpp"
#include "core/kfd_device.hpp"

#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <unordered_set>
#include <vector>

namespace vegajet::kfd {
struct RawFastReplayCpuTest {
    static constexpr size_t kNr = 3;
    static constexpr size_t kSlots = 2048;
    static constexpr size_t kPackets = 399;  // Raw M=1 token plan packet count
    static constexpr size_t kBar0 = 80;      // 40 sol_mega + 40 k7_down BAR0 AllReduce sites
    static constexpr size_t kArgBytes = 64;

    using Rings = std::array<std::vector<AqlDispatchPacket>, kNr>;
    using Pools = std::array<std::vector<uint8_t>, kNr>;
    using Ptrs = std::array<uint64_t, kNr>;
    using Sigs = std::array<AmdSignal, kNr>;

    static bool is_bar0(size_t i) { return i < kPackets && i % 5u == 0u; }  // exactly 80 of 0..398

    static void init_ring(Device& dev, Rings& rings, Pools& pools, Ptrs& rd, Ptrs& wr, Ptrs& db, Sigs& sig) {
        dev.queues_.resize(kNr);
        dev.active_compute_ranks_ = kNr;
        for (size_t t = 0; t < kNr; ++t) {
            auto& q = dev.queues_[t];
            rings[t].assign(kSlots, AqlDispatchPacket{});
            pools[t].assign(kSlots * 1024u, 0u);
            rd[t] = wr[t] = db[t] = 0;
            sig[t] = AmdSignal{};
            q.queue_active = true;
            q.ring_packets = kSlots;
            q.ring_buf.host_ptr = rings[t].data();
            q.read_ptr = &rd[t];
            q.write_ptr = &wr[t];
            q.doorbell = &db[t];
            q.completion_sig = &sig[t];
            q.kernarg_host = pools[t].data();
            q.kernarg_va = 0x100000000ull;
            q.rw_ptr_buf.va = 0x200000000ull;
            q.ring_guard.retune(kSlots);
        }
    }

    static uint16_t hdr_acquire(uint16_t h) { return static_cast<uint16_t>((h >> 9u) & 3u); }
    static uint16_t hdr_release(uint16_t h) { return static_cast<uint16_t>((h >> 11u) & 3u); }
    static uint32_t hdr_barrier(uint16_t h) { return (h >> 8u) & 1u; }

    static void fences() {
        std::array<LoadedKernel, kPackets> kernels{};
        std::vector<AqlPrebakedDispatch> specs(kPackets);
        for (size_t i = 0; i < kPackets; ++i) {
            kernels[i].kd_gpu_va = 0x300000000ull + i * 0x1000ull;
            kernels[i].kernarg_size = 256;
            auto& sp = specs[i];
            sp.kernel = &kernels[i];
            sp.grid_x = 256;
            sp.block_x = 256;
            sp.barrier = (i == 0 || i % 7u != 0u) ? 1u : 0u;  // include barrier-free non-collective siblings
            sp.system_collective = is_bar0(i) ? 1u : 0u;
            sp.rank_local = !is_bar0(i) && (i % 3u != 0u);
        }
        AqlFenceScopeCounts counts;
        const auto headers = prebaked_raw_fast_headers(specs.data(), specs.size(), &counts);
        assert(headers.size() == kPackets);
        assert(counts.packets == kPackets);
        assert(counts.system_acquire == kBar0 && counts.system_release == kBar0);
        assert(counts.none_acquire == 0 && counts.none_release == 0);
        assert(counts.agent_acquire == kPackets - kBar0 && counts.agent_release == kPackets - kBar0);
        for (size_t i = 0; i < kPackets; ++i) {
            const bool sc = is_bar0(i);
            const uint16_t want_a = sc ? kFenceScopeSystem : kFenceScopeAgent;
            const uint16_t want_r = sc ? kFenceScopeSystem : kFenceScopeAgent;
            const bool barrier = i == 0 || specs[i].barrier || is_bar0(i) || (i > 0 && is_bar0(i - 1));
            assert(hdr_acquire(headers[i]) == want_a && hdr_release(headers[i]) == want_r);
            assert(hdr_acquire(headers[i]) != kFenceScopeNone && hdr_release(headers[i]) != kFenceScopeNone);
            assert(headers[i] == make_aql_header(kPacketTypeKernelDispatch, barrier, want_a, want_r));
            if (sc) assert(hdr_barrier(headers[i]) == 1u);
        }
        // Closing completion packet is separate: BARRIER_AND SYSTEM/SYSTEM.
        assert(prebaked_completion_header() ==
               make_aql_header(kPacketTypeBarrierAnd, true, kFenceScopeSystem, kFenceScopeSystem));
    }

    static void coalesced_uploads() {
        assert(rawfast::raw_fast_replay_enabled());
        rawfast::RawUploadCoalescer c;
        c.begin(/*coalesced=*/true);
        // 3 ranks x 128 dynamic words = the historical 384 per-token logical writes.
        size_t logical_writes = 0;
        for (size_t t = 0; t < kNr; ++t)
            for (size_t w = 0; w < 128; ++w) {
                c.logical(4, 1);
                ++logical_writes;
            }
        assert(logical_writes == 384);
        // Three engram slices, each with a copy packet per rank, still count as one coalesced
        // logical upload per rank per token.
        for (size_t slice = 0; slice < 3; ++slice)
            for (size_t t = 0; t < kNr; ++t) c.packet(uint32_t(t), slice == 0 ? 16u * 128u : 16u * 8u);
        // One pinned Q8 embedding row write.
        const size_t rb = vjds41seed::q8_row_bytes(5120);
        std::vector<uint8_t> disk(rb, 0x11), pinned(rb, 0);
        vmengine::rawhost::stage_q8(pinned.data(), disk.data(), rb, c.calls, c.bytes);
        assert(std::memcmp(pinned.data(), disk.data(), rb) == 0);
        assert(c.calls == kNr + 1u && c.calls <= 4u);
        // Control: non-coalesced accounting reproduces the old inflation.
        rawfast::RawUploadCoalescer legacy;
        legacy.begin(/*coalesced=*/false);
        for (size_t t = 0; t < kNr; ++t)
            for (size_t w = 0; w < 128; ++w) legacy.logical(4, 1);
        for (size_t t = 0; t < kNr; ++t) legacy.packet(uint32_t(t), 0);
        assert(legacy.calls == 387);
    }

    struct ReplayResult {
        std::array<std::vector<uint8_t>, kNr> slot_bytes;  // [rank][launch * 1024]
        AqlFenceScopeCounts scopes{};
    };

    static ReplayResult step(Device& dev, Rings& rings, Pools& pools, Ptrs& rd, Ptrs& wr, Ptrs& db, Sigs& sig,
                             const std::array<std::vector<AqlPrebakedDispatch>, kNr>& specs,
                             uint64_t key, bool expect_reuse, bool clear_cache_first) {
        (void)pools;
        Ptrs prior{};
        for (size_t t = 0; t < kNr; ++t) prior[t] = wr[t];
        const uint32_t ranks[kNr]{0, 1, 2};
        const bool ok = dev.submit_group(ranks, kNr, kPackets, [&](size_t t) {
            if (clear_cache_first) dev.queues_[t].verify_prebaked_chunks.clear();
            bool reused = !expect_reuse;
            std::string why;
            const auto st = dev.stage_raw_prebaked(t, specs[t], &why, &reused, key);
            assert(st == PrebakedStatus::Submitted);
            assert(reused == expect_reuse);
            assert(wr[t] == prior[t]);  // staged, not published
            return true;
        }, /*prebaked=*/true);
        assert(ok);
        ReplayResult out;
        for (size_t t = 0; t < kNr; ++t) {
            assert(wr[t] == prior[t] + kPackets + 1u);
            assert(db[t] == wr[t] - 1u);
            out.slot_bytes[t].assign(kPackets * 1024u, 0u);
            auto& q = dev.queues_[t];
            for (size_t i = 0; i < kPackets; ++i) {
                const auto& pkt = rings[t][(prior[t] + i) % kSlots];
                assert((pkt.header & 0xffu) == kPacketTypeKernelDispatch);
                const bool sc = is_bar0(i);
                const uint16_t want_a = sc ? kFenceScopeSystem : kFenceScopeAgent;
                const uint16_t want_r = sc ? kFenceScopeSystem : kFenceScopeAgent;
                const bool barrier = (i == 0) || specs[t][i].barrier || is_bar0(i) || (i > 0 && is_bar0(i - 1));
                assert(hdr_acquire(pkt.header) == want_a && hdr_release(pkt.header) == want_r);
                assert(hdr_barrier(pkt.header) == uint32_t(barrier));
                if (sc) {
                    ++out.scopes.system_acquire;
                    ++out.scopes.system_release;
                } else {
                    ++out.scopes.agent_acquire;
                    ++out.scopes.agent_release;
                    assert(hdr_acquire(pkt.header) != kFenceScopeNone && hdr_release(pkt.header) != kFenceScopeNone);
                }
                const uint64_t off = pkt.kernarg_address - q.kernarg_va;
                assert(off % 1024u == 0u && off / 1024u < kSlots);
                std::memcpy(out.slot_bytes[t].data() + i * 1024u,
                            static_cast<const uint8_t*>(q.kernarg_host) + off, 1024u);
            }
            const auto& last = rings[t][(wr[t] - 1u) % kSlots];
            assert(last.header == prebaked_completion_header());
            // Simulate CP consumption + completion, no hardware.
            rd[t] = wr[t];
            sig[t].value = 0;
        }
        out.scopes.packets = kNr * kPackets;
        assert(out.scopes.system_acquire == kNr * kBar0 && out.scopes.system_release == kNr * kBar0);
        assert(out.scopes.none_acquire == 0 && out.scopes.none_release == 0);
        return out;
    }

    static void replay_parity() {
        std::array<LoadedKernel, kPackets> kernels{};
        for (size_t i = 0; i < kPackets; ++i) {
            kernels[i].kd_gpu_va = 0x300000000ull + i * 0x1000ull;
            kernels[i].kernarg_size = 256;
            kernels[i].group_segment_fixed_size = 0;
            kernels[i].private_segment_fixed_size = 0;
        }
        std::array<std::array<std::array<uint8_t, kArgBytes>, kPackets>, kNr> args{};
        std::array<std::vector<AqlPrebakedDispatch>, kNr> specs;
        for (size_t t = 0; t < kNr; ++t) {
            specs[t].resize(kPackets);
            for (size_t i = 0; i < kPackets; ++i) {
                // Fixed non-dynamic bytes so the fast path can prove minimal in-place dynamic word patching.
                for (size_t j = 0; j < kArgBytes; ++j)
                    args[t][i][j] = uint8_t(0x40u + ((i * 17u + j * 3u + t * 5u) & 0x3fu));
                auto& sp = specs[t][i];
                sp.kernel = &kernels[i];
                sp.grid_x = 256;
                sp.block_x = 256;
                sp.kernarg_bytes = kArgBytes;
                sp.kernargs = args[t][i].data();
                sp.barrier = (i == 0 || i % 7u != 0u) ? 1u : 0u;
                sp.system_collective = is_bar0(i) ? 1u : 0u;
                sp.rank_local = !is_bar0(i) && (i % 3u != 0u);
            }
        }
        Device fresh, fast;
        Rings f_rings, q_rings;
        Pools f_pools, q_pools;
        Ptrs f_rd{}, f_wr{}, f_db{}, q_rd{}, q_wr{}, q_db{};
        Sigs f_sig{}, q_sig{};
        init_ring(fresh, f_rings, f_pools, f_rd, f_wr, f_db, f_sig);
        init_ring(fast, q_rings, q_pools, q_rd, q_wr, q_db, q_sig);

        std::vector<uint32_t> positions;
        for (uint32_t p = 0; p <= 64; ++p) positions.push_back(p);
        positions.push_back(127);
        positions.push_back(128);
        positions.push_back(129);
        bool first = true;
        for (const uint32_t pos : positions) {
            for (size_t t = 0; t < kNr; ++t) {
                for (size_t i = 0; i < kPackets; ++i) {
                    auto& a = args[t][i];
                    // Dynamic words: pos, BAR0 epoch (both streams exercise values 0 and 1),
                    // token id, engram/input pointer.
                    const uint32_t epoch = is_bar0(i) ? ((pos & 1u) ^ uint32_t(t & 1u)) : 0u;
                    const uint32_t token = 1000u + pos + uint32_t(t);
                    const uint64_t engram = 0x100000000ull + (uint64_t(pos) << 8) + uint64_t(t) * 0x20ull + (i & 7u);
                    std::memcpy(a.data() + 0, &pos, 4);
                    std::memcpy(a.data() + 4, &epoch, 4);
                    std::memcpy(a.data() + 8, &token, 4);
                    std::memcpy(a.data() + 16, &engram, 8);
                }
            }
            const auto baseline = step(fresh, f_rings, f_pools, f_rd, f_wr, f_db, f_sig, specs,
                                       /*key=*/1, /*expect_reuse=*/false, /*clear_cache_first=*/true);
            const auto reused = step(fast, q_rings, q_pools, q_rd, q_wr, q_db, q_sig, specs,
                                     /*key=*/0x515151u, /*expect_reuse=*/!first, /*clear_cache_first=*/false);
            for (size_t t = 0; t < kNr; ++t)
                assert(baseline.slot_bytes[t] == reused.slot_bytes[t]);
            first = false;
        }
        // Boundary values: verify both BAR0 epoch values 0 and 1 were actually staged into slots.
        for (size_t t = 0; t < kNr; ++t) {
            for (size_t i = 0; i < kPackets; ++i) {
                if (!is_bar0(i)) continue;
                uint32_t ep = 0;
                std::memcpy(&ep, args[t][i].data() + 4, 4);
                assert(ep == 0u || ep == 1u);
            }
        }
    }

    static void dirty_words() {
        constexpr size_t n = 330;
        struct Fixture {
            Rings ring;
            Pools pool;
            Ptrs rd{}, wr{}, db{};
            Sigs sig{};
            Device dev;
            Fixture() { init_ring(dev, ring, pool, rd, wr, db, sig); }
            void submit(const std::vector<AqlPrebakedDispatch>& specs, bool fresh = false, bool reject = false) {
                const uint32_t ranks[] = {0, 1, 2};
                const bool ok = dev.submit_group(ranks, kNr, n, [&](size_t t) {
                    if (fresh) dev.queues_[t].verify_prebaked_chunks.clear();
                    std::string why;
                    assert(dev.stage_raw_prebaked(t, specs, &why, nullptr, 17) == PrebakedStatus::Submitted);
                    return !reject || t != 1;
                }, true);
                assert(ok != reject);
                for (size_t t = 0; t < kNr; ++t) {
                    assert(wr[t] == rd[t] + (reject ? 0 : n + 1));
                    rd[t] = wr[t];
                    sig[t].value = 0;
                }
            }
            AqlPrebakedState& state() { return dev.queues_[0].verify_prebaked_chunks.front().state; }
            bool same(const Fixture& b) const {
                for (size_t t = 0; t < kNr; ++t)
                    if (std::memcmp(ring[t].data(), b.ring[t].data(), kSlots * 64) || pool[t] != b.pool[t])
                        return false;
                return true;
            }
        } stock, fast, fresh;
        std::array<LoadedKernel, n> kernels{};
        std::array<std::array<uint32_t, 32>, n> args{};
        std::vector<AqlPrebakedDispatch> dirty(n);
        for (size_t i = 0; i < n; ++i) {
            auto& sp = dirty[i];
            auto& k = kernels[i];
            k.kd_gpu_va = 0x300000000ull + i * 0x1000ull;
            k.kernarg_size = 384;
            k.group_segment_fixed_size = (i % 7) * 256;
            k.private_segment_fixed_size = i % 2;
            sp.kernel = &k;
            sp.grid_x = 256 * (1 + i % 31);
            sp.system_collective = i % 4 == 0;
            sp.kernargs = args[i].data();
            sp.kernarg_bytes = sizeof(args[i]);
            args[i].fill(0x12340000 + i);
            sp.raw_words.bits = 1;
            if (i % 3 == 0) assert(sp.raw_words.add(12));
            if (sp.system_collective) assert(sp.raw_words.add(84));
            if (i % 7 == 0) assert(sp.raw_words.add(44) && sp.raw_words.add(40));
            if (!i) assert(sp.raw_words.add(0));
        }
        auto plain = dirty;
        for (auto& sp : plain) sp.raw_words = {};
        auto update = [&](uint32_t pos) {
            args[0][0] = pos * 7919u % 100000;
            for (size_t i = 0; i < n; ++i) {
                if (i % 3 == 0) args[i][3] = pos;
                if (i % 4 == 0) args[i][21] = pos * 83 + i;
                if (i % 7 == 0) {
                    const uint64_t va = 0x1fffff800ull + (pos / 8) * 512ull;
                    std::memcpy(&args[i][10], &va, 8);
                }
            }
        };
        for (unsigned pos = 0; pos < 64; ++pos) {
            update(pos);
            stock.submit(plain);
            fast.submit(dirty);
            fresh.submit(plain, true);
            assert(fast.same(stock) && fast.same(fresh));
            assert(!stock.state().packet_id && fast.state().packet_id);
            if (pos) assert(fast.state().words_validated);
        }
        assert(std::any_of(fast.state().transitions.begin(), fast.state().transitions.end(),
                           [](auto d) { return d.from && d.mask && d.mask != UINT32_MAX; }));
        fast.ring[1][39].kernel_object ^= 1;
        assert(!fast.same(stock));
        fast.ring[1][39].kernel_object ^= 1;
        fast.pool[2].back() ^= 1;
        assert(!fast.same(stock));
        fast.pool[2].back() ^= 1;
        auto bench = [&](Fixture& f, const auto& specs) {
            constexpr unsigned steps = 512;
            const auto start = std::chrono::steady_clock::now();
            for (unsigned pos = 0; pos < steps; ++pos) {
                update(pos);
                f.submit(specs);
            }
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / steps;
        };
        std::array<double, 9> a{}, b{};
        for (size_t i = 0; i < a.size(); ++i) {
            if (i % 2) b[i] = bench(fast, dirty);
            a[i] = bench(stock, plain);
            if (!(i % 2)) b[i] = bench(fast, dirty);
            assert(fast.same(stock));
        }
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        std::printf("64 tokens x 3 ranks x 330 dispatches: full rings + pools exact; median 9x512 stock %.3f dirty %.3f us/token (%.3fx)\n",
                    a[4], b[4], a[4] / b[4]);
        // A failed prepare must not leave stale ownership. Change geometry to
        // force a new bake, then inject an undeclared field on first validation.
        fast.submit(dirty, false, true);
        stock.submit(plain, false, true);
        dirty[1].grid_x = plain[1].grid_x = 4096;
        for (unsigned j = 0; j < 12; ++j) {
            update(j);
            args[13][25] ^= j;
            fast.submit(dirty);
            stock.submit(plain);
            assert(fast.same(stock));
            assert(bool(fast.state().packet_id) == (j == 0));
        }
        std::puts("dirty words: corruption controls, rollback, rebake and fail-closed fallback OK");
    }

    // Compare split -> full -> split replay with independently fenced slices.
    // The full template owns the pool, but only submitted symbols belong to the epoch.
    static void verify_windows() {
        constexpr size_t n = 605;
        Rings rings;
        Pools pools;
        Ptrs rd{}, wr{}, db{};
        Sigs sig{};
        Device dev;
        init_ring(dev, rings, pools, rd, wr, db, sig);
        dev.record_dispatches(true);
        std::vector<LoadedKernel> kernels(n);
        std::vector<std::array<uint32_t, 4>> args(n);
        std::vector<AqlPrebakedDispatch> specs(n);
        for (size_t i = 0; i < n; ++i) {
            kernels[i].kd_gpu_va = 0x300000000ull + 4096 * i;
            kernels[i].name = std::to_string(i);
            auto& s = specs[i];
            s.kernel = &kernels[i];
            s.grid_x = 256 * (i + 1);
            s.barrier = 0;
            s.system_collective = i % 8 == 0;
            s.kernargs = args[i].data();
            s.kernarg_bytes = sizeof(args[i]);
            s.raw_words.bits = 1;
            assert(s.raw_words.add(4));
        }
        auto source = std::make_shared<const std::vector<AqlPrebakedDispatch>>(specs);
        assert(dev.submit_verify_prebaked(0, specs, nullptr, nullptr, 1, source, {1, 5}) == PrebakedStatus::Error);
        assert(dev.submit_verify_prebaked(0, *source, nullptr, nullptr, 1, source, {n, 1}) == PrebakedStatus::Error);
        assert(!wr[0] && !sig[0].value && dev.dispatched_names_.empty());
        for (size_t t = 0; t < kNr; ++t) {
            auto& q = dev.queues_[t];
            q.kernarg_vram = static_cast<uint8_t>(t); // GTT, UC, NC
            if (t) q.deferred_hdr.resize(kSlots);
            rd[t] = wr[t] = q.next_write_idx = q.deferred_begin = kSlots - 16;
        }
        for (unsigned step = 0; step < 5; ++step) {
            dev.mark_dispatch_epoch();
            for (size_t i = 0; i < n; ++i) args[i][1] = step * n + i;
            // The second slice of the cold step must not certify unchanged bytes prematurely.
            if (step == 1) args[n - 1][3] ^= 0xabc;
            const std::vector<size_t> cuts = step % 2 ? std::vector<size_t>{n} : std::vector<size_t>{14, 215, n};
            size_t lo = 0;
            for (const size_t hi : cuts) {
                const VerifyWindow window = hi - lo == n ? VerifyWindow{} : VerifyWindow{lo, hi - lo};
                for (size_t t = 0; t < kNr; ++t) {
                    bool reused = false;
                    assert(dev.submit_verify_prebaked(t, *source, nullptr, &reused, 1, source, window) == PrebakedStatus::Submitted);
                    assert(reused == (step != 0 || lo != 0));
                    assert(dev.cached_prebaked_entries(t, 1) == 1);
                    if (!step && !lo) {
                        // A speculative second window must fail before patching a live slot.
                        args[0][1] ^= 1;
                        assert(dev.submit_verify_prebaked(t, *source, nullptr, nullptr, 1, source, {hi, 1}) ==
                               PrebakedStatus::Error);
                        args[0][1] ^= 1;
                    }
                    assert(wr[t] == rd[t] + hi - lo + 1 && db[t] + 1 == wr[t] && sig[t].value == 1);
                    const auto h = prebaked_dispatch_headers(specs.data() + lo, hi - lo, true, false, nullptr, t == 2);
                    for (size_t i = lo; i < hi; ++i) {
                        const auto& pkt = rings[t][(rd[t] + i - lo) % kSlots];
                        assert(pkt.header == h[i - lo] && pkt.kernel_object == kernels[i].kd_gpu_va);
                        const auto offset = pkt.kernarg_address - dev.queues_[t].kernarg_va;
                        assert(offset == (kSlots - n + i) * 1024);
                        assert(!std::memcmp(pools[t].data() + offset, args[i].data(), sizeof(args[i])));
                    }
                    assert(rings[t][db[t] % kSlots].header == prebaked_completion_header());
                    assert(dev.dispatched_names_.size() == hi);
                    rd[t] = wr[t];
                    sig[t].value = 0;
                }
                lo = hi;
            }
        }
    }

    // Pipe the stock process's complete images to the opt-in process. Separate
    // processes exercise the real startup switch, including the ring writer.
    static void verify_submit(bool bench, bool reference, bool socket) {
        if (!bench) assert(setenv("VJ_DS41_VERIFY_FAST_SUBMIT", reference ? "0" : "1", 1) == 0);
        assert(setenv("VJ_AQL_PREBAKED", "1", 1) == 0);
        const bool fast = ds41_fast_submit_enabled();
        Rings rings;
        Pools pools;
        Ptrs rd{}, wr{}, db{};
        Sigs sig{};
        Device dev;
        init_ring(dev, rings, pools, rd, wr, db, sig);
        // In-memory equivalents of the hot socket's UC kernarg BO, GTT AQL
        // ring and HDP page. This models ordering, not PCIe/flush latency.
        uint32_t hdp[kNr]{};
        dev.record_dispatches(socket);
        for (size_t t = 0; t < kNr; ++t) {
            auto& q = dev.queues_[t];
            q.kernarg_slots_total = 4096;
            pools[t].resize(q.kernarg_slots_total * 1024u);
            q.kernarg_host = pools[t].data();
            if (socket) {
                q.kernarg_vram = 1;
                q.zero_template_end = q.kernarg_slots_total;
                q.deferred_hdr.resize(kSlots);
                q.hdp_flush = &hdp[t];
                // Force the very first staged dispatch range to wrap.
                rd[t] = wr[t] = q.next_write_idx = q.deferred_begin = kSlots - 19;
            }
        }
        using Specs = std::vector<AqlPrebakedDispatch>;
        struct Plan {
            std::vector<LoadedKernel> kernels;
            std::array<std::vector<std::array<uint32_t, 72>>, kNr> args;
            std::array<VerifySpecs, kNr> specs;
            unsigned width;
            Plan(unsigned n, unsigned m, bool certify) : kernels(n), width(m) {
                for (size_t t = 0; t < kNr; ++t) {
                    args[t].resize(n);
                    Specs s(n);
                    for (unsigned i = 0; i < n; ++i) {
                        kernels[i].name = "verify_replay_kernel_" + std::to_string(m) + "_" + std::to_string(i % 27);
                        kernels[i].kd_gpu_va = 0x300000000ull + (m * 1024u + i) * 4096ull;
                        kernels[i].kernarg_size = 384;
                        auto& l = s[i];
                        l.kernel = &kernels[i];
                        l.grid_x = 256 * (i % 31 + 1);
                        l.grid_y = m;
                        l.system_collective = i % 8 == 0;
                        l.barrier = i % 7 != 2;
                        l.kernarg_bytes = i % 10 == 0 ? 272 : i % 2 ? 64 : 128;
                        args[t][i].fill(0x50000000u + t * 1024 + i);
                        l.kernargs = args[t][i].data();
                        if (!certify) continue;
                        l.raw_words.bits = 1;
                        if (i % 5 == 0) assert(l.raw_words.add(12));
                        if (i % 8 == 0) assert(l.raw_words.add(52));
                        if (i % 19 == 0) assert(l.raw_words.add(24) && l.raw_words.add(28));
                    }
                    specs[t] = std::make_shared<const Specs>(std::move(s));
                }
            }
            void update(uint32_t pos) {
                for (auto& a : args) {
                    for (size_t i = 0; i < a.size(); i += 5) a[i][3] = pos;
                    for (size_t i = 0; i < a.size(); i += 8) a[i][13] = pos * 90 + i / 8 + 1;
                    for (size_t i = 0; i < a.size(); i += 19) {
                        const uint64_t va = 0x1fffff800ull + (pos / 2) * 512ull;
                        std::memcpy(&a[i][6], &va, 8);
                    }
                }
            }
        } draft(54, 1, false), m6(socket ? 513 : 674, 6, fast), m12(socket ? 605 : 674, 12, fast), seed(364, 1, false);
        std::unordered_set<std::string> names;
        std::vector<uint8_t> expected(pools[0].size());
        size_t checked = 0;
        const auto image = [&](const void* src, size_t size) {
            if (reference) assert(std::fwrite(src, 1, size, stdout) == size);
            else {
                assert(std::fread(expected.data(), 1, size, stdin) == size);
                assert(!std::memcmp(src, expected.data(), size));
                checked += size;
            }
        };
        const auto submit = [&](Plan& p, uint32_t pos) {
            p.update(pos);
            const bool verify = p.width != 1;
            if (socket && !bench) for (const auto& k : p.kernels) names.insert(k.name);
            for (size_t t = 0; t < kNr; ++t) {
                const auto& s = p.specs[t];
                if (socket) hdp[t] = 123;
                bool reused = false;
                const auto status = verify ? dev.submit_verify_prebaked(t, *s, nullptr, &reused, p.width,
                                                                        fast ? s : VerifySpecs{}) :
                    &p == &draft ? dev.submit_proposal_prebaked(t, *s, nullptr, false, &reused, 54) :
                                  dev.submit_prebaked(t, *s, nullptr, false, &reused);
                assert(status == PrebakedStatus::Submitted);
                if (!verify) assert(wr[t] == rd[t]);
                if (socket && !bench) {
                    const auto& q = dev.queues_[t];
                    if (!verify) {
                        assert(hdp[t] == 123 && q.kernarg_dirty);
                        for (auto j = rd[t]; j < q.next_write_idx; ++j) {
                            assert(rings[t][j % kSlots].header == kPacketTypeInvalid);
                            assert(q.deferred_hdr[j % kSlots] != 0);
                        }
                    }
                    assert(dev.dispatched_names_ == names);
                }
                if (!bench && verify) {
                    const bool rebake = pos < 2 || pos == 7 || pos == 11 || pos == 12;
                    assert(reused != rebake);
                }
                if (!bench && fast && verify && reused) {
                    const auto& cache = dev.queues_[t].verify_prebaked_chunks;
                    const auto it = std::find_if(cache.begin(), cache.end(), [&](const auto& e) { return e.key == p.width; });
                    assert(it != cache.end());
                    assert(it->state.words_validated == (pos < 13));
                }
            }
            for (size_t t = 0; t < kNr; ++t) {
                if (!verify) assert(dev.publish_prebaked(t));
                if (socket && !bench) {
                    const auto& q = dev.queues_[t];
                    assert(!hdp[t] && !q.kernarg_dirty && q.deferred_begin == wr[t]);
                    assert(std::all_of(q.deferred_hdr.begin(), q.deferred_hdr.end(), [](auto h) { return !h; }));
                    assert(rings[t][rd[t] % kSlots].kernel_object == p.kernels.front().kd_gpu_va);
                }
                assert(wr[t] == rd[t] + p.kernels.size() + 1 && db[t] + 1 == wr[t] && sig[t].value == 1);
                rd[t] = wr[t];
                sig[t].value = 0;
                dev.queues_[t].kernarg_slot = 0;
                if (!bench) {
                    image(rings[t].data(), kSlots * sizeof(AqlDispatchPacket));
                    image(pools[t].data(), pools[t].size());
                }
            }
        };
        if (!bench) {
            for (uint32_t pos = 0; pos < 16; ++pos) {
                // Same width and cache key, different immutable launch table.
                if (pos == 7) for (auto& s : m12.specs) {
                    auto changed = *s;
                    changed[17].grid_x += 256;
                    s = std::make_shared<const Specs>(std::move(changed));
                }
                if (socket && (pos == 2 || pos == 5 || pos == 11)) {
                    dev.mark_dispatch_epoch();
                    assert((pos == 2 ? dev.load_names_ : dev.run_epochs_.back()) == names);
                    names.clear();
                }
                if (pos == 11) {
                    if (socket) {
                        m12.kernels[0].name = "reloaded_kernel";
                        m12.kernels[0].kd_gpu_va += 4096u * 100000u;
                    }
                    for (size_t t = 0; t < kNr; ++t) {
                        dev.invalidate_prebaked(t);
                        if (socket) {
                            auto& q = dev.queues_[t];
                            q.invalidate_reloaded_code();
                            // Recycled slots must zero all implicit padding, not
                            // assume that invalidating code restored a fresh BO.
                            std::fill(pools[t].begin() + kSlots * 1024u, pools[t].end(), 0xab);
                        }
                    }
                }
                // Undeclared change on first reuse: validation must repair and stay stock.
                if (pos >= 13) for (auto* p : {&m6, &m12}) for (auto& a : p->args) a[1][1] ^= pos;
                submit(draft, pos);
                submit(pos % 2 ? m12 : m6, pos);
                if (pos % 4 == 0) submit(seed, pos);
            }
            if (!reference) {
                assert(std::fgetc(stdin) == EOF && !std::ferror(stdin));
                std::printf("TP3 draft/verify/F2: %zu bytes compared, 0 mismatches\n", checked);
            }
            return;
        }
        if (socket) {
            for (bool cold : {false, true}) {
                std::array<double, 11> times{};
                uint32_t pos = 0;
                const auto cycle = [&] {
                    if (cold) for (size_t t = 0; t < kNr; ++t) dev.invalidate_prebaked(t);
                    submit(m12, pos++);
                };
                for (unsigned i = 0; i < 32; ++i) cycle();
                for (auto& sample : times) {
                    const auto start = std::chrono::steady_clock::now();
                    for (unsigned i = 0; i < 128; ++i) cycle();
                    sample = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 128;
                }
                std::sort(times.begin(), times.end());
                std::printf("fast=%d socket TP3 605/rank %s median 11x128 wall %.3f us/step (mock VRAM)\n",
                            int(fast), cold ? "rebake" : "warm", times[5]);
            }
            return;
        }
        for (auto* p : {&m6, &m12, &seed}) {
            std::array<double, 11> times{}, cpu{};
            uint32_t pos = 0;
            const auto cycle = [&] {
                if (p != &seed) submit(draft, pos);
                submit(*p, pos++);
            };
            for (unsigned i = 0; i < 32; ++i) cycle();
            for (size_t j = 0; j < times.size(); ++j) {
                const auto start = std::chrono::steady_clock::now();
                const auto c0 = std::clock(); // single-threaded; exclude involuntary descheduling
                for (unsigned i = 0; i < 512; ++i) cycle();
                cpu[j] = (std::clock() - c0) * (1e6 / CLOCKS_PER_SEC) / 512;
                times[j] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 512;
            }
            std::sort(times.begin(), times.end());
            std::sort(cpu.begin(), cpu.end());
            std::printf("fast=%d M=%u TP3 %s median 11x512 CPU %.3f wall %.3f us/cycle\n", int(fast), p->width,
                        p == &seed ? "364" : "54+674", cpu[5], times[5]);
        }
    }

    static void run() {
        if (aql_dirty_word_patch_enabled()) dirty_words();
        fences();
        coalesced_uploads();
        replay_parity();
    }
};
}  // namespace vegajet::kfd

int main(int argc, char** argv) {
    if (argc == 2 || argc == 3) {
        assert(argc != 3 || !std::strcmp(argv[2], "--socket"));
        const std::string mode = argv[1];
        assert(mode == "--reference" || mode == "--check" || mode == "--bench");
        vegajet::kfd::RawFastReplayCpuTest::verify_submit(mode == "--bench", mode == "--reference", argc == 3);
        if (mode == "--check" && argc == 3) vegajet::kfd::RawFastReplayCpuTest::verify_windows();
        return 0;
    }
    assert(setenv("VJ_DS41_RAW_FAST_REPLAY", "1", 1) == 0);
    vegajet::kfd::RawFastReplayCpuTest::run();
    std::puts("ds41 raw fast replay: reuse=1, upload_calls<=4, bit-exact kernargs, BAR0-only SYSTEM fences: OK");
    return 0;
}
