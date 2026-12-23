// SPDX-License-Identifier: AGPL-3.0-only
// Replay the production row loops against scalar verify packets, without HIP or a model pack.
#include "core/dfly2_drafter.hpp"
#include "core/ds41_dump_hidden.hpp"
#include "core/ds41_dispatch_hot.hpp"
#include "core/vm_ds41_dispatch.hpp"
#define VJ_ENGRAM_GATHER_CPU
#include "ops/kernels/vj_ds41_engram_batch_gather.hip"
#undef VJ_ENGRAM_GATHER_CPU
#include "tests/test_common.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unistd.h>

namespace vegajet::vmengine {
// Use the packet fixture's test hook to exercise the actual all-rank promotion,
// emission and template replay even when the optional 40-layer pack is absent.
struct Ds41VerifyPacketsTest {
    struct Capture final : MockBackend {
        Capture() : MockBackend(3, 1ull << 20, [](const auto&) { return 0; }) {}
        std::vector<BatchDispatch> packets[3];
        bool computes() const override { return true; }
        bool wait(uint32_t, std::string*) override { return true; }
        bool download(uint32_t, void* dst, uint64_t, size_t n, std::string*) override {
            std::memset(dst, 0, n);
            return true;
        }
        bool submit_batch_dispatches_verify(uint32_t rank, const std::vector<BatchDispatch>& ds, std::string*) override {
            packets[rank].insert(packets[rank].end(), ds.begin(), ds.end());
            return true;
        }
    };
    static void check(const vmplan::TokenPlan& plan, std::vector<RankState>& ranks, unsigned M) {
        VmEngine e;
        auto be = std::make_shared<Capture>();
        e.be_ = be;
        e.plan_ = plan;
        char file[] = "engram-verify-XXXXXX";
        e.emb_fd_ = mkstemp(file);
        VJ_CHECK(e.emb_fd_ >= 0);
        unlink(file);
        VJ_CHECK(ftruncate(e.emb_fd_, 4) == 0);
        e.emb_rows_ = e.emb_cols_ = 1; e.emb_rb_ = 4; e.emb_type_ = 0;
        Replica r;
        r.ranks = {0, 1, 2};
        r.st.swap(ranks);
        for (auto& s : r.st) {
            s.ds41_verify = s.hy4_verify = s.hy4_hybrid = s.batch_eligible = s.head_sharded = true;
            s.io = 0x10000; s.batch_toks_va = 0x20000;
            s.ds41_verify_layout.bytes_per_token = s.values_bytes;
            for (unsigned li = 0; li < 2; ++li) {
                s.op_launch.push_back(li);
                s.prog_host.emplace_back().opcode = vm::ArTile;
            }
        }
        setenv("VJ_DS41_VERIFY_HOST_FAST", "1", 1);
        const auto capture = [&](bool batched, unsigned pos) {
            for (auto& ds : be->packets) ds.clear();
            int32_t tokens[12]{}, preds[12]{};
            std::string why;
            if (!e.prefill_chunk(r, tokens, pos, M, &why, preds, true)) {
                std::fprintf(stderr, "%s\n", why.c_str());
                VJ_CHECK(false);
            }
            for (const auto& ds : be->packets) {
                VJ_CHECK(ds.size() == (batched ? 2 : 2*M));
                for (const auto& d : ds) {
                    VJ_CHECK(d.kernel_object == (batched ? 0x9000 : 0x8000));
                    uint32_t epoch;
                    std::memcpy(&epoch, d.kernarg + engram_gather::kBatchEpoch, 4);
                    VJ_CHECK(d.bar0_collective && d.bar0_epoch && epoch == d.bar0_epoch);
                }
            }
        };
        setenv("VJ_DS41_VERIFY_BATCH_ENGRAM_GATHER", "0", 1);
        capture(false, 3);
        setenv("VJ_DS41_VERIFY_BATCH_ENGRAM_GATHER", "1", 1);
        capture(true, 4);
        capture(true, 5);
        r.ds41_verify_templates.reset();
        r.st[2].ds41_verify_k.clear(); // missing one rank: all three must remain scalar
        capture(false, 6);
        r.st.swap(ranks);
    }
};
} // namespace vegajet::vmengine

namespace {
using namespace vegajet;
using namespace vmengine;
namespace eg = engram_gather;
using Words = std::vector<uint32_t>;
constexpr uint32_t cut[] = {0, 8544, 17056, 25600};
constexpr uint32_t poison = 0x7fa55a5a, guard = 64;
uint64_t va(Words& w) { return reinterpret_cast<uintptr_t>(w.data()); }

void run(unsigned M) {
    vmplan::TokenPlan plan;
    plan.launches.resize(2);
    for (unsigned li = 0; li < 2; ++li) {
        auto& l = plan.launches[li];
        l.tag = vmds41::kTagEngramGather; l.layer = li ? 14 : 1;
        l.kernel = vmplan::Kernel::Ds41Aux; l.ops = {vm::ArTile}; l.roles = {""};
    }
    std::vector<RankState> ranks(3);
    Words rx[3], values[3];
    const unsigned bank = 3*M*8544;
    const uint64_t need = 2ull*bank*4;
    VJ_CHECK(eg::rx_bytes(25600)*M == need && eg::stride(25600) == 8544);
    for (unsigned r = 0; r < 3; ++r) {
        rx[r].resize(guard + 2*bank + guard, poison);
        auto& s = ranks[r];
        s.rx = va(rx[r]); s.rx_bytes = guard*4; s.ds41_verify_engram_rx_bytes = need;
        s.flag = s.rx + rx[r].size()*4;
    }
    std::vector<BatchDispatch> packets[3];
    std::vector<Words> ref(2, Words(M*25600));
    std::mt19937 rng(906 + M);
    for (auto& row : ref) {
        for (auto& w : row) w = rng();
        row[0] = 0x80000000; row[8544] = 0x7fc01234; row.back() = 0xff800000;
    }
    using Patch = Ds41VerifyTemplateCache::Patch;
    std::vector<Patch> patches{{Patch::Bar0, 0, eg::kBatchEpoch, 0, true},
                               {Patch::Bar0, 1, eg::kBatchEpoch, 0, true}};
    for (unsigned r = 0; r < 3; ++r) {
        auto& s = ranks[r];
        const unsigned n = cut[r+1] - cut[r], pitch = M == 6 ? 8544 : n;
        values[r].resize(M*(pitch+25600), poison);
        s.batch_values = va(values[r]); s.batch_M = M;
        s.values = 0x100000000ull; s.values_bytes = (pitch + 25600)*4;
        s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>();
        s.ds41_verify_k[eg::kBatchSymbol] = 0x9000;
        std::vector<vmling::VerifyStep> scalar;
        for (unsigned li = 0; li < 2; ++li) {
            vmds41::EngramGatherIn in{};
            in.rank = r; in.tp = 3; in.full_rows = 25600; in.epoch = 1; in.status = 0x2000;
            in.local = s.values; in.local_bytes = pitch*4; in.out = in.local + in.local_bytes;
            in.out_bytes = 25600*4; in.rx_bytes = need;
            for (unsigned c = 0; c < 3; ++c) {
                in.peer_rx[c] = ranks[c].rx + ranks[c].rx_bytes;
                in.peer_flag[c] = ranks[c].flag;
            }
            vmling::Dispatch desc{};
            uint32_t off = 0;
            VJ_CHECK(vmds41::pack_engram_gather(in, &desc, &off, nullptr));
            RankState::StandaloneDispatch sd{};
            sd.launch = li; sd.symbol = desc.symbol; sd.kernel_object = 0x8000;
            sd.grid_x = desc.grid_x; sd.wg_x = desc.wg_x; sd.kernarg_bytes = desc.kernarg_bytes;
            sd.bar0_epoch_off = off; sd.bar0_ar_tiles = desc.grid_x / desc.wg_x; sd.bar0_va = in.out;
            s.standalone.push_back(sd); s.standalone_args->push_back(desc.args);
            s.ar_epoch_mirror_host.emplace_back(li, off);
            s.ds41_verify_layout.launches.push_back({{in.local, in.local_bytes, 0}, {in.out, in.out_bytes, in.local_bytes}});
            for (unsigned m = 0; m < M; ++m) {
                VJ_CHECK(ds41hot::ds41_single_token_step(plan, s, li, li, m, m, &scalar, nullptr, false));
                eg::Args a{};
                VJ_CHECK(scalar.back().system_collective && scalar.back().args.size() == sizeof a);
                std::memcpy(&a, scalar.back().args.data(), sizeof a);
                VJ_CHECK(a.ar.partial == s.batch_values + 4*m*pitch && a.ar.out == s.batch_values + 4*(M*pitch + m*25600));
            }
            BatchDispatch d{};
            VJ_CHECK(ds41hot::ds41_batch_engram_step(plan, ranks, r, li, li, M, d));
            VJ_CHECK(d.barrier && d.bar0_collective && d.system_collective && !d.bar0_epoch && d.bar0_tiles == 34 &&
                     d.grid_x == 34*256 && d.grid_y == 1 && d.wg_x == 256 && d.kernarg_bytes == sizeof(eg::BatchArgs));
            packets[r].push_back(d);
        }
        VJ_CHECK(scalar.size() == 2*M && packets[r].size() == 2);
        const auto saved = scalar.size() - packets[r].size();
        VJ_CHECK(saved == (M == 12 ? 22 : M == 6 ? 10 : M == 2 ? 2 : 0));
        const auto words = ds41hot::ds41_compile_words(patches, packets[r]);
        s.epoch = UINT32_MAX-1;
        ds41hot::ds41_replay_full(words, patches, packets[r], plan, s, M, 0, nullptr);
        VJ_CHECK(packets[r][0].bar0_epoch == UINT32_MAX && packets[r][1].bar0_epoch == 1);
        VJ_CHECK(bar0::epoch_reached(1, UINT32_MAX) && !bar0::epoch_reached(UINT32_MAX, 1));
        ds41hot::ds41_replay_full(words, patches, packets[r], plan, s, M, 0, nullptr);
        VJ_CHECK(bar0_batch_preflight(packets[r], 2, nullptr));
    }
    BatchDispatch bad{};
    --ranks[2].ds41_verify_engram_rx_bytes;
    VJ_CHECK(!ds41hot::ds41_batch_engram_step(plan, ranks, 0, 0, 0, M, bad));
    ++ranks[2].ds41_verify_engram_rx_bytes;
    ++ranks[1].rx_bytes;
    VJ_CHECK(!ds41hot::ds41_batch_engram_step(plan, ranks, 0, 0, 0, M, bad));
    --ranks[1].rx_bytes;

    for (unsigned li = 0; li < 2; ++li) {
        eg::BatchArgs a[3]{};
        for (unsigned r = 0; r < 3; ++r) {
            std::memcpy(&a[r], packets[r][li].kernarg, sizeof a[r]);
            VJ_CHECK(a[r].M == M && a[r].ar.epoch == li+2 && a[r].ar.out == packets[r][li].bar0_va);
            std::fill(values[r].begin(), values[r].end(), poison);
            for (unsigned m = 0; m < M; ++m)
                std::copy_n(&ref[li][m*25600 + cut[r]], cut[r+1]-cut[r], &values[r][m*a[r].local_pitch]);
        }
        // Reverse tile order. A publish covers all M rows; consume only after every source has pushed.
        for (unsigned tile = 34; tile--;) {
            for (auto& src : a) for (unsigned t = 0; t < 256; ++t) eg::push_rows(src, tile*256 + t);
            for (auto& dst : a) for (unsigned t = 0; t < 256; ++t) eg::pull_rows(dst, tile*256 + t);
        }
        for (unsigned r = 0; r < 3; ++r) {
            const auto* out = reinterpret_cast<const uint32_t*>(a[r].ar.out);
            VJ_CHECK(std::equal(ref[li].begin(), ref[li].end(), out));
            for (unsigned c = 0; c < 3; ++c) for (unsigned m = 0; m < M; ++m) {
                const auto* wire = &rx[r][guard + li*bank + (c*M + m)*8544];
                const unsigned n = cut[c+1]-cut[c];
                if (r != c) VJ_CHECK(std::equal(wire, wire+n, &ref[li][m*25600 + cut[c]]));
                for (unsigned i = r == c ? 0 : n; i < 8544; ++i) VJ_CHECK(wire[i] == (r == c ? poison : 0));
            }
            for (unsigned i = 0; i < guard; ++i) VJ_CHECK(rx[r][i] == poison && rx[r][guard + 2*bank+i] == poison);
        }
        // Corrupt the last real word of source 2 on rank 0; replay its lane.
        rx[0][guard + (li+1)*bank - 1] ^= 1;
        eg::pull_rows(a[0], 8543);
        VJ_CHECK(values[0].back() == (ref[li].back() ^ 1));
    }
    if (M > 1) Ds41VerifyPacketsTest::check(plan, ranks, M);
    std::printf("M=%u: exact TP3, %u -> 2 gathers, wrap and RX controls OK\n", M, 2*M);
}
} // namespace

int main() {
    unsetenv("VJ_DS41_VERIFY_BATCH_ENGRAM_GATHER");
    VJ_CHECK(!vegajet::vmengine::ds41hot::ds41_batch_engram_on());
    setenv("VJ_DS41_VERIFY_BATCH_ENGRAM_GATHER", "1", 1);
    VJ_CHECK(vegajet::vmengine::ds41hot::ds41_batch_engram_on());
    for (unsigned m : {1u, 2u, 6u, 12u}) run(m);
}
