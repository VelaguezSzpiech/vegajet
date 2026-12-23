// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_verify_compact.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_v5.hpp"
#include "tests/test_common.hpp"
#include <array>
#include <algorithm>
#include <random>

namespace {
using namespace vegajet;
using namespace vmengine;
namespace v5 = vjds41split::v5;
namespace ds = vjdsparkstraight;
static_assert(sizeof(vjds41split::ArArgs) == 128);

// Compare all three FP16 mailboxes, including the inactive bank and padding,
// with a separate seven-plane reduction followed by the unmodified V5 push.
void wire(unsigned M) {
    const unsigned n = M * v5::D;
    std::mt19937 rng(M);
    std::vector<float> p(7 * n), y(n);
    for (auto& f : p)
        f = float(int(rng() % 2049) - 1024) * 0.0007f;
    p[0] = 1.e15f;
    p[n] = -1.e15f;
    p[2 * n] = 3.125f;
    for (unsigned i = 0; i < n; ++i) {
        y[i] = p[i];
        for (unsigned j = 1; j < 7; ++j)
            y[i] += p[n * j + i];
    }
    using Bank = std::vector<uint32_t>;
    std::array<Bank, 3> ref, got;
    for (auto& b : ref)
        b.assign(3 * n, 0xdeadbeef);
    got = ref;
    vjds41split::ArArgs a{}, b{};
    a.M = b.M = M;
    a.write_out = b.write_out = 1;
    a.partial = uintptr_t(y.data());
    b.partial = uintptr_t(p.data());
    for (unsigned r = 0; r < 3; ++r) {
        a.peer_rx[r] = uintptr_t(ref[r].data());
        b.peer_rx[r] = uintptr_t(got[r].data());
    }
    for (unsigned epoch : {1u, 2u}) {
        a.epoch = b.epoch = epoch;
        for (unsigned rank = 0; rank < 3; ++rank) {
            a.me = b.me = rank;
            for (unsigned tile = 0; tile < vjds41batch::kTiles; ++tile)
                for (unsigned t = 0; t < M * v5::pushes; ++t) {
                    v5::push(a, tile, t);
                    v5::push<true>(b, tile, t);
                }
        }
        VJ_CHECK(ref == got);
    }
    p[2 * n] += 100;
    v5::push<true>(b, 0, 0);
    VJ_CHECK(ref != got);
}

// AR_OPT combine_v5_opt: same 7-plane left-to-right FP32 combine and FP16
// rounding, quad-mapped push.  All three TP=3 mailboxes (both banks + padding)
// must be byte-identical to the V5 combine_v5 baseline for M=2..6.
void wire_opt(unsigned M) {
    const unsigned n = M * v5::D;
    std::mt19937 rng(100u + M);
    std::vector<float> p(7 * n);
    for (auto& f : p)
        f = float(int(rng() % 2049) - 1024) * 0.0007f;
    p[0] = 1.e15f;
    p[n] = -1.e15f;
    p[2 * n] = 3.125f;
    using Bank = std::vector<uint32_t>;
    std::array<Bank, 3> ref, got;
    for (auto& b : ref) b.assign(3 * n, 0xdeadbeef);
    got = ref;
    vjds41split::ArArgs a{};
    a.M = M;
    a.write_out = 1;
    a.partial = uintptr_t(p.data());
    for (unsigned r = 0; r < 3; ++r) {
        a.peer_rx[r] = uintptr_t(ref[r].data());
    }
    vjds41split::ArArgs b = a;
    for (unsigned r = 0; r < 3; ++r) b.peer_rx[r] = uintptr_t(got[r].data());
    for (unsigned epoch : {1u, 2u, 3u}) {
        a.epoch = b.epoch = epoch;
        for (unsigned rank = 0; rank < 3; ++rank) {
            a.me = b.me = rank;
            for (unsigned tile = 0; tile < vjds41batch::kTiles; ++tile) {
                for (unsigned t = 0; t < M * v5::pushes; ++t) v5::push<true>(a, tile, t);
                for (unsigned task = 0; task < M * v5::quads; ++task) v5::push_opt<true>(b, tile, task);
            }
        }
        VJ_CHECK(ref == got);
    }
    p[2 * n] += 100.f;
    v5::push_opt<true>(b, 0, 0);
    VJ_CHECK(ref != got);
    VJ_CHECK(!strcmp(vjcompact::combine_opt, "vj_ds41_verify_combine_v5_opt"));
}

void seed(unsigned M) {
    RankState s{};
    vmplan::TokenPlan plan;
    plan.launches.resize(1);
    auto& l = plan.launches.front();
    l.tag = "mtp_main_kv";
    l.attrs["verify_seed"] = 1;
    s.values = 0x10000;
    s.values_bytes = 0x10000;
    s.batch_values = 0x80000;
    s.batch_M = 6;
    s.ds41_verify_layout.launches = {{{0x10000, 5120, 0}, {0x12000, 640, 5120}, {0x13000, 2048, 5760}}};
    s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>(1);
    auto& sd = s.standalone.emplace_back();
    sd.kernel_object = 1;
    sd.wg_x = 256;
    sd.grid_x = 64 * 256;
    sd.bar0_epoch_off = UINT32_MAX;
    sd.symbol = "vj_dspark_tile_w4a8_m3";
    sd.kernarg_bytes = sizeof(ds::DenseArgs);
    ds::DenseArgs a{};
    a.rows = 512;
    a.cols = 5120;
    a.m = 1;
    a.format = ds::W4A8;
    a.w = 0x200000;
    a.ws = 0x400000;
    a.row[0] = {0x10000, 0x12000, 0x13000};
    auto& bytes = s.standalone_args->front();
    bytes.resize(sizeof a);
    memcpy(bytes.data(), &a, sizeof a);
    BatchDispatch d{};
    bool pair = false;
    const auto pack = [&] { return ds41hot::compact_seed(plan, s, 0, 0, M, 127, d, pair); };
    VJ_CHECK(!pack()); // m3 is never a substitute for the full symbol
    s.ds41_verify_k["vj_dspark_tile_w4a8"] = 2;
    VJ_CHECK(pack() && !pair && d.kernel_object == 2 && d.grid_x == 64 * 256 && d.grid_y == 1);
    memcpy(&a, d.kernarg, sizeof a);
    VJ_CHECK(a.m == M && a.format == ds::W4A8 && a.rows == 512);
    for (unsigned m = 0; m < M; ++m) {
        VJ_CHECK(a.row[m].x == s.batch_values + 5120 * m);
        VJ_CHECK(a.row[m].xs == s.batch_values + 5120 * 6 + 640 * m);
        VJ_CHECK(a.row[m].y == s.batch_values + 5760 * 6 + 2048 * m);
    }
    l.attrs["draft_only"] = 1;
    VJ_CHECK(!pack());
    l.attrs.clear();
    s.ds41_verify_layout.launches[0][1].bytes--;
    VJ_CHECK(!pack());
    l.tag = "mtp_main_tap";
    sd.symbol = "vj_ds41_hc_pre";
    sd.grid_x = 5120;
    sd.kernarg_bytes = 32;
    vjcompact::Tap tap{0x10000, 0x400000, 0x30000 + 20480, 1, 5120, 0, 0};
    s.ds41_verify_layout.launches[0] = {{0x10000, 81920, 0}, {0x30000, 61440, 81920}};
    bytes.resize(32);
    memcpy(bytes.data(), &tap, 32);
    s.ds41_verify_k[vjcompact::tap] = 3;
    VJ_CHECK(pack() && d.grid_y == M && d.kernel_object == 3);
    memcpy(&tap, d.kernarg, sizeof tap);
    VJ_CHECK(tap.rows == M && tap.y_stride == 15360 && tap.y == s.batch_values + 6 * 81920 + 20480);
    s.ds41_verify_layout.launches[0][1].bytes = 30000;
    VJ_CHECK(!pack());
}

void ring(unsigned M) {
    namespace att = vjds41verifyattn;
    RankState s{};
    vmplan::TokenPlan plan;
    plan.launches.resize(3);
    plan.launches[0].tag = "mtp_seed_norm";
    plan.launches[1].tag = vmds41::kTagCsaRope;
    plan.launches[2].tag = vmds41::kTagRingFuse;
    s.values = 0x10000;
    s.values_bytes = 2048;
    s.batch_values = 0x20000;
    s.batch_M = 6;
    s.ds41_verify_layout.launches = {{}, {{0x10000, 2048, 0}}, {{0x10000, 2048, 0}}};
    s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>(2);
    for (unsigned j = 0; j < 2; ++j) {
        auto& sd = s.standalone.emplace_back();
        sd.launch = j + 1;
        sd.wg_x = sd.grid_x = 256;
        sd.kernel_object = 1;
        sd.kernarg_bytes = 36;
        sd.bar0_epoch_off = UINT32_MAX;
        sd.symbol = j ? "vj_ds41_ring_fuse" : "vj_ds41_rope_tail";
        const uint32_t rope[] = {0x10000, 0, 1, 512, 0, 0, 0x50000, 0, 1};
        const uint32_t ring[] = {0x10000, 0, 0x60000, 0, 1, 512, 0, 128, 1};
        auto& b = s.standalone_args->at(j);
        b.resize(36);
        memcpy(b.data(), j ? ring : rope, 36);
    }
    s.pos_patches = {{0, 16, 4, 0}, {1, 24, 0, 1}};
    s.ds41_undo[2] = {0x60000, 0x80000, 128, 528};
    s.ds41_verify_k[att::kRopeRingLongMSymbol] = 7;
    BatchDispatch d{};
    bool pair = false;
    const auto pack = [&] { return ds41hot::compact_seed(plan, s, 1, 0, M, 127, d, pair); };
    VJ_CHECK(pack() && pair && d.grid_z == M && d.kernel_object == 7);
    att::RopeRingLongMArgs a{};
    memcpy(&a, d.kernarg, sizeof a);
    VJ_CHECK(a.rope.ring.start_pos == 127 && a.rope.ring.rope.x[0] == s.batch_values && a.rope.x_stride[0] == 2048);
    VJ_CHECK(a.undo == 0x80000 && a.rope.ring.ring_dst == 0x60000);
    s.pos_patches[0].div = 1;
    VJ_CHECK(!pack());
    s.pos_patches[0].div = 0;
    s.ds41_undo[2].undo = 0;
    VJ_CHECK(!pack());
    // Committed prompt rows never need the long writer's undo buffer.
    s.batch_M = 12;
    s.ds41_verify_k[att::kRopeRingMSymbol] = 8;
    VJ_CHECK(ds41hot::compact_seed(plan, s, 1, 0, 12, 4095, d, pair, true));
    VJ_CHECK(pair && d.grid_z == 12 && d.kernel_object == 8 && d.kernarg_bytes == sizeof(a.rope));
    memcpy(&a.rope, d.kernarg, sizeof a.rope);
    VJ_CHECK(a.rope.ring.start_pos == 4095 && a.rope.ring.ring_dst == 0x60000);
}
} // namespace
int main() {
    for (unsigned m = 2; m <= 6; ++m) {
        wire(m);
        wire_opt(m);
        seed(m);
        ring(m);
    }
    std::puts("M2..6: V5 + AR_OPT combine wire parity, corruption control and compact seed guards passed");
}
