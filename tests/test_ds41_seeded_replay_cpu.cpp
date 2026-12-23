// SPDX-License-Identifier: AGPL-3.0-only
// No discovery or device open. Compare real pre-baked queue staging against
// independently assembled, full-shadow submissions on identical in-memory rings.
#include "core/ds41_raw_fast_replay.hpp"
#include "core/ds41_raw_zero_host.hpp"
#include "core/ds41_seeded_replay.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <unordered_map>

namespace vegajet::kfd {
struct SeededReplayCpuTest {
    static constexpr size_t nr = 3, n = 343, slots = 2048;
    struct Slice { size_t begin, end; uint64_t key; };
    struct State { uint32_t epoch = 0, handoff_epoch = 0; uint64_t ds41_en_host_bytes = 4096; };
    using Args = std::array<uint32_t, 16>;
    struct Rank {
        std::array<Args, n> body{};
        struct Grid { size_t launch; uint32_t cut; };
        std::array<Grid, 3> grid_patches{{{42, 128}, {205, 512}, {338, 513}}};
        std::vector<TokenLaunch> launches;
        rawfast::IndexedSeed seed;
        std::array<Args, 21> inserted{};
        std::unordered_map<const void*, std::vector<uint32_t>> words;
        std::array<LoadedKernel, 5> kernels{};
        void init(size_t t) {
            for (size_t i = 0; i < kernels.size(); ++i) {
                kernels[i].kd_gpu_va = 0x300000000ull + (10*t+i)*4096;
                kernels[i].kernarg_size = 320;
            }
            auto insert = [&](bool tap) {
                const size_t j = seed.args.size();
                inserted[j].fill(4000 + 100*t + j);
                auto& a = seed.args.emplace_back(sizeof(Args));
                std::memcpy(a.data(), inserted[j].data(), a.size());
                if (!tap && (j - 3) % 6 < 2)
                    seed.positions.push_back({j, 24, uint32_t((j - 3) % 6)});
                auto& l = seed.launches.emplace_back();
                l.kernel_object = tap ? 2 : 3;
                l.direct_kernarg = a.data();
                l.direct_bytes = a.size();
                l.grid_x = 256;
            };
            for (size_t i = 0; i < n; ++i) {
                if (i == 310 || i == 320 || i == 330) insert(true);
                auto& l = launches.emplace_back();
                body[i].fill(1000*t+i);
                l.direct_kernarg = reinterpret_cast<const uint8_t*>(body[i].data());
                l.direct_bytes = sizeof(Args);
                l.system_collective = i % 4 == 0 || i == n-1;
                l.grid_x = 256;
                seed.raw_indices.push_back(seed.launches.size());
                seed.launches.push_back(l);
            }
            for (int i = 0; i < 18; ++i) insert(false);
            seed.bind_words(words);
            assert(seed.launches.size() == 364 && words.size() == 21 && seed.positions.size() == 6);
        }
        void update(uint32_t pos, State& state) {
            for (size_t i = 0; i < n; ++i) {
                body[i][0] = pos;
                if (i == n-1) body[i][1] = ++state.handoff_epoch;
                else if (i % 4 == 0) body[i][1] = ++state.epoch;
            }
            for (const auto& g : grid_patches) {
                launches[g.launch].kernel_object = pos >= g.cut;
                launches[g.launch].grid_x = pos >= g.cut ? 4096 : 256;
            }
            for (size_t j = 3; j < 21; j += 6) {
                inserted[j][6] = pos;
                inserted[j+1][6] = pos+1;
            }
            seed.patch(*this, pos);
        }
        std::vector<AqlPrebakedDispatch> specs(bool indexed, bool dirty, bool verify, const Slice& slice) {
            std::vector<AqlPrebakedDispatch> result;
            size_t body_index = 0, extra = 0;
            for (size_t i = 0; i < slice.end; ++i) {
                const bool tap = indexed && (i == 310 || i == 321 || i == 332);
                const bool added = tap || i >= n + 3;
                const size_t j = added ? extra++ : body_index++;
                if (i < slice.begin) continue;
                auto& sp = result.emplace_back();
                sp.kernarg_bytes = sizeof(Args);
                if (dirty && !verify) {
                    const auto& l = indexed ? seed.launches[i] : launches[i];
                    sp.kernel = &kernels[l.kernel_object];
                    sp.kernargs = l.direct_kernarg;
                    sp.grid_x = l.grid_x;
                    sp.system_collective = l.system_collective;
                    sp.raw_words.bits = 1;
                    if (added) {
                        for (auto off : words.at(l.direct_kernarg)) assert(sp.raw_words.add(off));
                    } else {
                        assert(sp.raw_words.add(0));
                        if (l.system_collective) assert(sp.raw_words.add(4));
                    }
                } else if (added) {
                    sp.kernel = &kernels[tap ? 2 : 3];
                    sp.kernargs = inserted[j].data();
                    sp.grid_x = 256;
                } else {
                    const auto& l = launches.at(j);
                    sp.kernel = &kernels[verify ? 4 : l.kernel_object];
                    sp.grid_x = l.grid_x;
                    sp.grid_y = verify ? 12 : 1;
                    sp.system_collective = l.system_collective;
                    sp.kernargs = body[j].data();
                }
            }
            return result;
        }
    };
    struct Host {
        std::array<std::vector<AqlDispatchPacket>, nr> rings;
        std::array<std::vector<uint8_t>, nr> pools;
        std::array<uint64_t, nr> rd{}, wr{}, db{};
        std::array<AmdSignal, nr> sig{};
        Device dev;
        unsigned reused = 0;
        Host() {
            dev.active_compute_ranks_ = nr;
            dev.queues_.resize(nr);
            for (size_t t = 0; t < nr; ++t) {
                auto& q = dev.queues_[t];
                rings[t].resize(slots);
                pools[t].resize(1024 * slots * 3);
                q.kernarg_slots_total = slots * 3;
                q.queue_active = true;
                q.ring_packets = slots;
                q.ring_buf.host_ptr = rings[t].data();
                q.read_ptr = &rd[t]; q.write_ptr = &wr[t]; q.doorbell = &db[t];
                q.completion_sig = &sig[t];
                q.kernarg_host = pools[t].data();
                q.kernarg_va = 0x100000000ull;
                q.rw_ptr_buf.va = 0x200000000ull;
                q.ring_guard.retune(slots);
            }
        }
        void submit(std::array<Rank, nr>& ranks, bool indexed, bool dirty, bool verify,
                    const Slice& slice, unsigned band, bool reject) {
            const uint32_t ids[] = {0, 1, 2};
            const size_t count = slice.end - slice.begin;
            auto stage = [&](size_t t) {
                auto specs = ranks[t].specs(indexed, dirty, verify, slice);
                bool hit = false;
                std::string why;
                auto status = verify ? dev.submit_verify_prebaked(t, specs, &why, &hit, 12)
                                     : dev.stage_raw_prebaked(t, specs, &why, &hit, slice.key + band);
                assert(status == PrebakedStatus::Submitted);
                if (!verify && dirty) {
                    const auto& cache = dev.queues_[t].verify_prebaked_chunks;
                    auto it = std::find_if(cache.begin(), cache.end(), [&](const auto& e) {
                        return !e.kind && e.key == slice.key + band;
                    });
                    assert(it != cache.end() && it->state.packet_id);
                    if (hit && indexed) { assert(it->state.words_validated); ++reused; }
                }
                return !reject || t != 1;
            };
            if (verify) {
                for (size_t t = 0; t < nr; ++t) assert(stage(t));
            } else assert(dev.submit_group(ids, nr, count, stage, true) != reject);
            for (size_t t = 0; t < nr; ++t) {
                assert(wr[t] == rd[t] + (reject ? 0 : count+1));
                if (!reject) {
                    assert(db[t] == wr[t]-1);
                    assert(rings[t][db[t] % slots].header == prebaked_completion_header());
                }
                rd[t] = wr[t]; sig[t].value = 0;
            }
        }
        bool same(const Host& b) const {
            for (size_t t = 0; t < nr; ++t)
                if (std::memcmp(rings[t].data(), b.rings[t].data(), slots*64) || pools[t] != b.pools[t]) return false;
            return wr == b.wr && db == b.db;
        }
    };
    static void run() {
        assert(rawfast::seeded_raw_fast_replay_enabled() && aql_dirty_word_patch_enabled());
        std::array<Rank,nr> ranks;
        for (size_t t = 0; t < nr; ++t) ranks[t].init(t);
        std::array<State,nr> owner{}, raw{};
        std::vector<std::vector<uint64_t>> rows{{4096,4096,4096}, {8192,8192,8192}};
        assert(rawfast::whole_rows_safe(raw, rows, 4096));
        rows[1][2]--;
        assert(!rawfast::whole_rows_safe(raw, rows, 4096));
        rawfast::ReplayProgram<Slice> body, seeded;
        const std::vector<size_t> cuts{10, 315};
        assert(body.bind(cuts, n, nullptr, 1536, true));
        assert(seeded.bind(cuts, 364, &ranks[0].seed, 1536, true));
        assert(seeded.split[1].end == 316 && seeded.split.back().end == 364);
        assert(body.whole->key != seeded.whole->key && seeded.whole->key != seeded.split[0].key);
        Host stock, fast;
        auto send = [&](bool indexed, bool verify, const Slice& s, unsigned band, bool reject = false) {
            stock.submit(ranks, indexed, false, verify, s, band, reject);
            fast.submit(ranks, indexed, true, verify, s, band, reject);
            assert(fast.same(stock));
        };
        unsigned expected = 0;
        for (uint32_t pos : {127,128,129,511,512,513,514,0,1,128,512,513}) {
            const unsigned band = rawfast::grid_band(pos);
            assert(band == (pos < 128 ? 0u : pos < 512 ? 1u : pos < 513 ? 2u : 3u));
            if (pos == 514) {
                for (auto& rank : ranks) for (auto& k : rank.kernels) k.kd_gpu_va += 0x100000;
                for (auto* host : {&stock,&fast}) for (auto& q : host->dev.queues_) q.invalidate_reloaded_code();
            }
            for (unsigned mode : {0,1,2,1,0,1}) {
                const bool indexed = mode == 1, verify = mode == 2;
                const auto& program = indexed ? seeded : body;
                rawfast::sync_streams(owner, raw);
                for (size_t t = 0; t < nr; ++t) ranks[t].update(pos, verify ? owner[t] : raw[t]);
                rawfast::sync_streams(owner, raw);
                ++expected;
                for (size_t t = 0; t < nr; ++t) {
                    assert(owner[t].epoch == expected * 86 && owner[t].handoff_epoch == expected);
                    assert(raw[t].epoch == owner[t].epoch && raw[t].handoff_epoch == expected);
                }
                if (pos == 129 && indexed) send(true, false, *program.whole, band, true);
                if (pos == 511 && !verify) {
                    for (auto& s : program.split) send(indexed, false, s, band);
                } else send(indexed, verify, *program.whole, band);
                if (pos == 514 && indexed) {
                    const auto& p = fast.rings[0][(fast.wr[0] - 2) % slots];
                    assert(p.kernel_object == ranks[0].kernels[3].kd_gpu_va);
                }
            }
        }
        assert(fast.reused);
        fast.rings[1][38].grid_size_x ^= 1;
        assert(!fast.same(stock));
        fast.rings[1][38].grid_size_x ^= 1;
        fast.pools[2][slots*3*1024-1] ^= 1;
        assert(!fast.same(stock));
        // Rank 1 times out during drain; rank 2 still has to retire. A kernel
        // timeout reported in a peer's pinned result also forbids commit.
        const std::array<unsigned,nr> ids{0,1,2};
        unsigned waited = 0;
        std::string why;
        assert(!rawfast::drain_all(ids, [&](unsigned t, std::string* err) {
            waited |= 1u << t;
            if (t == 1) { *err = "peer timeout"; return false; }
            return true;
        }, &why));
        assert(waited == 7 && why == "peer timeout");
        std::array<vmengine::rawhost::ResultSlot,nr> pinned{};
        pinned[2].status = 2;
        assert(!rawfast::peers_ok(ids, pinned, &why) && why == "DS41 raw rank 2 kernel status 2");
        pinned[2].status = 0;
        assert(rawfast::peers_ok(ids, pinned, &why));
        raw[1].epoch += 10; raw[0].handoff_epoch += 2;
        rawfast::sync_streams(owner, raw);
        assert(owner[2].epoch == expected*86 + 10 && owner[2].handoff_epoch == expected+2);
        std::printf("PASS: TP3 343/364/verify M=12, %u seeded reuses, split/whole, 128/512/513, reset/reload, "
                    "rollback + peer timeout: 0 AQL ring or kernarg pool byte mismatches\n", fast.reused);
    }
};
} // namespace vegajet::kfd
int main() {
    unsetenv("VJ_DS41_SEEDED_RAW_FAST_REPLAY");
    assert(!vegajet::rawfast::seeded_raw_fast_replay_enabled());
    unsetenv("VJ_AQL_DIRTY_WORD_PATCH");
    setenv("VJ_DS41_SEEDED_RAW_FAST_REPLAY", "1", 1);
    vegajet::kfd::SeededReplayCpuTest::run();
}
