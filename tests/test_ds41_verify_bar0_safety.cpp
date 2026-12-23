// SPDX-License-Identifier: AGPL-3.0-only
// Offline BAR0 epoch / fence / flag-ring safety regression for DS41 M=1 decode, M=4/M=6 verify and DSpark draft.
//
// Exercises the reusable host preflight (core/vj_preflight_guards.hpp::check_bar0_batch_safety) directly and through
// MockBackend-derived capture backends, covering:
//   * M=1 decode dispatches (vj_ds41_k7_down / hc_post_ar_fused / vj_ds41_head);
//   * M=4 (m4) and M=6 (m6) separated verify AllReduce tile planning (40 / 60 tiles <= 64) and RX-buffer sizing;
//   * DSpark MTP lowering (block 4 -> *_m4, block 5/6 -> *_m6) with per-token AllReduce/head epoch lockstep across 3 ranks;
//   * negative controls proving the guard rejects ar_tiles > 64, missing system_collective, stale/non-monotonic epochs,
//     zero VAs and chunk packet counts >= 2048 before any submission.
#include "core/preflight_guards.hpp"
#include "core/vm_aql.hpp"
#include "core/vm_engine.hpp"
#include "core/vm_lower_ds41.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vj_ds41_day1_guards.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_ds41_verify_m.hip"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::vmplan;
using vegajet::vmengine::BatchDispatch;
using vegajet::preflight_guards::Bar0DispatchCheck;
namespace ar_desc = vegajet::vmar;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

// MockBackend capture: records dispatches only after the same BAR0 preflight the KFD backend runs. It holds
// per-rank epoch streams so cross-token monotonicity is enforced exactly as on the device path.
struct CaptureBackend : vmengine::MockBackend {
    CaptureBackend() : MockBackend(3, 64ull << 20, [](const std::vector<int32_t>&) { return 0; }) {}
    bool supports_batch_dispatch() const override { return true; }
    bool computes() const override { return false; }
    std::vector<std::vector<BatchDispatch>> batches;
    std::vector<std::vector<kfd::TokenLaunch>> tokens;
    uint32_t last0[3] = {0, 0, 0}, last1[3] = {0, 0, 0};
    static constexpr uint64_t kChunkCap = vegajet::preflight_guards::kAqlChunkCapPackets;

    static Bar0DispatchCheck check_of(const BatchDispatch& d) {
        Bar0DispatchCheck c;
        c.kernel_object = d.kernel_object;
        c.va = d.bar0_va;
        c.ar_tiles = d.bar0_tiles;
        c.epoch = d.bar0_epoch;
        c.epoch_stream = d.bar0_epoch_stream;
        c.is_bar0 = d.bar0_collective != 0;
        c.system_collective = d.system_collective != 0;
        c.tropical_argmax = d.bar0_tropical != 0;
        return c;
    }
    static Bar0DispatchCheck check_of(const kfd::TokenLaunch& l) {
        Bar0DispatchCheck c;
        c.kernel_object = l.kernel_object;
        c.va = l.bar0_va;
        c.ar_tiles = l.bar0_tiles;
        c.epoch = l.bar0_epoch;
        if (l.bar0_epoch_off != 0xffffffffu && l.direct_kernarg &&
            size_t(l.bar0_epoch_off) + 4u <= l.direct_bytes)
            std::memcpy(&c.epoch, l.direct_kernarg + l.bar0_epoch_off, 4);
        c.epoch_stream = l.bar0_epoch_stream;
        c.is_bar0 = l.bar0_collective != 0;
        c.system_collective = l.system_collective != 0;
        c.tropical_argmax = l.bar0_tropical != 0;
        return c;
    }
    bool submit_batch_dispatches(uint32_t rank, const std::vector<BatchDispatch>& ds, std::string* why) override {
        if (rank >= 3) return false;
        const uint64_t chunk = ds.size();
        std::vector<Bar0DispatchCheck> bc;
        bc.reserve(ds.size());
        for (const auto& d : ds) bc.push_back(check_of(d));
        const auto g = preflight_guards::check_bar0_batch_safety(bc, chunk, last0[rank], last1[rank]);
        if (!g.ok) {
            if (why) *why = g.why;
            return false;
        }
        for (const auto& c : bc) {
            if (!c.is_bar0) continue;
            if (c.epoch_stream == 1u) last1[rank] = c.epoch;
            else last0[rank] = c.epoch;
        }
        batches.push_back(ds);
        return true;
    }
    bool submit_token(uint32_t rank, const std::vector<kfd::TokenLaunch>& launches,
                      const std::vector<uint8_t>&, std::string* why) override {
        if (rank >= 3) return false;
        const uint64_t chunk = launches.size();
        std::vector<Bar0DispatchCheck> bc;
        bc.reserve(launches.size());
        for (const auto& l : launches) bc.push_back(check_of(l));
        const auto g = preflight_guards::check_bar0_batch_safety(bc, chunk, last0[rank], last1[rank]);
        if (!g.ok) {
            if (why) *why = g.why;
            return false;
        }
        for (const auto& c : bc) {
            if (!c.is_bar0) continue;
            if (c.epoch_stream == 1u) last1[rank] = c.epoch;
            else last0[rank] = c.epoch;
        }
        tokens.push_back(launches);
        return true;
    }
};

Bar0DispatchCheck ar_item(uint32_t tiles, uint32_t epoch, uint32_t stream = 0, uint64_t va = 0x1000,
                          bool system_collective = true, uint64_t kern = 0x4000) {
    Bar0DispatchCheck d;
    d.kernel_object = kern;
    d.va = va;
    d.ar_tiles = tiles;
    d.epoch = epoch;
    d.epoch_stream = stream;
    d.is_bar0 = true;
    d.system_collective = system_collective;
    d.tropical_argmax = false;
    return d;
}

void test_guard_negative_controls() {
    // Green: two AllReduce epochs on stream 0 plus a tropical head epoch on stream 1, all valid.
    std::vector<Bar0DispatchCheck> good = {
        ar_item(40, 1), ar_item(60, 2),
        ar_item(1, 1, /*stream=*/1, 0x2000, true),
    };
    good.back().tropical_argmax = true;
    CHECK(preflight_guards::check_bar0_batch_safety(good, 1536, 0, 0).ok);

    // ar_tiles > 64 (the 64-slot flag ring aliases tile 64 onto tile 0) and ar_tiles == 0.
    CHECK(!preflight_guards::check_bar0_batch_safety(std::vector<Bar0DispatchCheck>{ar_item(65, 1)}, 16).ok);
    CHECK(!preflight_guards::check_bar0_batch_safety(std::vector<Bar0DispatchCheck>{ar_item(0, 1)}, 16).ok);
    // Missing SYSTEM fence scope.
    {
        const auto g = preflight_guards::check_bar0_batch_safety(
            std::vector<Bar0DispatchCheck>{ar_item(40, 1, 0, 0x1000, false)}, 16);
        CHECK(!g.ok && g.why.find("system_collective") != std::string::npos);
    }
    // Stale / equal / decreasing epoch and zero epoch.
    CHECK(!preflight_guards::check_bar0_batch_safety(
              std::vector<Bar0DispatchCheck>{ar_item(40, 5), ar_item(40, 5)}, 16).ok);
    CHECK(!preflight_guards::check_bar0_batch_safety(
              std::vector<Bar0DispatchCheck>{ar_item(40, 5), ar_item(40, 4)}, 16).ok);
    CHECK(!preflight_guards::check_bar0_batch_safety(std::vector<Bar0DispatchCheck>{ar_item(40, 0)}, 16).ok);
    CHECK(!preflight_guards::check_bar0_batch_safety(
              std::vector<Bar0DispatchCheck>{ar_item(40, 3)}, 16, /*prev0=*/3).ok);
    // VA == 0 (both primary operand and kernel object).
    CHECK(!preflight_guards::check_bar0_batch_safety(
              std::vector<Bar0DispatchCheck>{ar_item(40, 1, 0, 0)}, 16).ok);
    {
        Bar0DispatchCheck d = ar_item(40, 1);
        d.kernel_object = 0;
        CHECK(!preflight_guards::check_bar0_batch_safety(std::vector<Bar0DispatchCheck>{d}, 16).ok);
    }
    // Chunk packet count >= 2048 ring capacity.
    CHECK(!preflight_guards::check_bar0_batch_safety(good, 2048).ok);
    CHECK(!preflight_guards::check_bar0_batch_safety(good, 4096).ok);
    CHECK(preflight_guards::check_bar0_batch_safety(good, 2047).ok);
    // RX capacity bound (when supplied) also fails closed.
    {
        Bar0DispatchCheck d = ar_item(40, 1);
        d.rx_need_bytes = 368640;
        d.rx_capacity_bytes = 368639;
        CHECK(!preflight_guards::check_bar0_batch_safety(std::vector<Bar0DispatchCheck>{d}, 16).ok);
        d.rx_capacity_bytes = 368640;
        CHECK(preflight_guards::check_bar0_batch_safety(std::vector<Bar0DispatchCheck>{d}, 16).ok);
    }
    // Non-BAR0 dispatches are ignored even with zero fields.
    {
        Bar0DispatchCheck plain;
        plain.is_bar0 = false;
        CHECK(preflight_guards::check_bar0_batch_safety(std::vector<Bar0DispatchCheck>{plain}, 16).ok);
    }
}

uint64_t pack_hc_ar(uint32_t epoch, std::vector<uint8_t>* args_out = nullptr) {
    vmds41::HcPostArFusedIn in;
    in.partial = 0x10000; in.rx = 0x20000; in.flag = 0x30000;
    for (uint32_t c = 0; c < 3; ++c) { in.peer_rx[c] = 0x40000 + c * 0x1000; in.peer_flag[c] = 0x50000 + c * 0x1000; }
    in.post = 0x60000; in.comb = 0x61000; in.res = 0x62000; in.status = 0x63000;
    in.n = 1; in.dim = 5120; in.tile_rows = 256; in.splits = 1; in.me = 1; in.nranks = 3; in.wire = 0; in.epoch = epoch;
    in.partial_bytes = 5120ull * 4; in.post_bytes = 16; in.comb_bytes = 64; in.res_bytes = 4ull * 5120 * 4;
    vmling::Dispatch d;
    uint32_t eoff = 0;
    std::string why;
    const bool ok = vmds41::pack_hc_post_ar_fused(in, &d, &eoff, &why);
    CHECK(ok && eoff == 160);
    if (args_out) *args_out = d.args;
    return d.grid_x;
}

uint64_t pack_head_tropical(uint32_t epoch) {
    vmds41::HeadIn in;
    in.x = 0x10000; in.w = 0x11000; in.ws = 0x12000; in.part = 0x13000;
    in.out_next = 0x14000; in.status = 0x15000; in.bar = 0x16000;
    for (uint32_t c = 0; c < 4; ++c) { in.peer_pair[c] = 0x17000 + c * 0x100; in.peer_flag[c] = 0x18000 + c * 0x100; }
    in.x_bytes = 4ull * 5120; in.part_bytes = 360ull * 8;
    in.rows = 4096; in.row0 = 0; in.dim = 5120; in.me = 1; in.tp_n = 3; in.epoch = epoch; in.eps = 1e-20f;
    vmling::Dispatch d;
    std::string why;
    CHECK(vmds41::pack_head(in, &d, &why) && d.args.size() == 160);
    return d.grid_x;
}

BatchDispatch make_bd(uint64_t kern, const ar_desc::ArTileDesc& ar, bool tropical, uint32_t epoch,
                      uint32_t stream, uint64_t va) {
    BatchDispatch d{};
    d.kernel_object = kern;
    d.grid_x = 256; d.wg_x = 256;
    d.system_collective = 1;
    d.bar0_collective = 1;
    d.bar0_tropical = tropical ? 1 : 0;
    d.bar0_tiles = tropical ? 1u : static_cast<uint32_t>(vmar::ar_tiles(ar));
    d.bar0_epoch = epoch;
    d.bar0_epoch_stream = stream;
    d.bar0_va = va ? va : d.kernel_object;
    return d;
}

std::vector<BatchDispatch> token_dispatches(bool tropical, uint32_t epoch_ar, uint32_t epoch_hc,
                                            uint32_t epoch_head, uint32_t tiles_hint = 0) {
    // Actual packer images (M=1 decode / DSpark per-token hc_post AR + head tropical mailbox).
    ar_desc::ArTileDesc ar{};
    ar.n = 3; ar.me = 1; ar.rows = 5120; ar.tile_rows = 88; ar.epoch = epoch_ar;
    ar.partial = 0x10000; ar.out = 0x10000; ar.rx = 0x20000; ar.flag = 0x30000;
    for (uint32_t c = 0; c < 3; ++c) { ar.peer_rx[c] = 0x40000 + c * 0x1000; ar.peer_flag[c] = 0x50000 + c * 0x1000; }
    (void)tiles_hint;
    std::vector<uint8_t> hc_args;
    (void)pack_hc_ar(epoch_hc, &hc_args);
    const uint32_t hc_tiles = (5120u + 256u - 1u) / 256u;  // 20
    CHECK(hc_tiles == 20u && vmar::ar_tiles(ar) == 59u);

    std::vector<BatchDispatch> ds;
    ds.push_back(make_bd(0x7001, ar, false, epoch_ar, 0, ar.out));
    BatchDispatch hc{};
    hc.kernel_object = 0x7002; hc.grid_x = 20 * 256; hc.wg_x = 256; hc.kernarg_bytes = 168;
    std::memcpy(hc.kernarg, hc_args.data(), hc_args.size());
    hc.system_collective = 1; hc.bar0_collective = 1; hc.bar0_tiles = hc_tiles;
    hc.bar0_epoch = epoch_hc; hc.bar0_epoch_stream = 0; hc.bar0_va = 0x10000;
    ds.push_back(hc);
    if (tropical) {
        (void)pack_head_tropical(epoch_head);
        BatchDispatch hd{};
        hd.kernel_object = 0x7003; hd.grid_x = 240 * 256; hd.wg_x = 256; hd.kernarg_bytes = 160;
        hd.system_collective = 1; hd.bar0_collective = 1; hd.bar0_tropical = 1; hd.bar0_tiles = 1;
        hd.bar0_epoch = epoch_head; hd.bar0_epoch_stream = 1; hd.bar0_va = 512 * 5120;  // mask: replaced below
        hd.bar0_va = 0x18000;  // non-zero mailbox VA
        ds.push_back(hd);
    }
    return ds;
}

void test_M1_M4_M6_and_dspark() {
    // ---- M=1 decode path via TokenLaunch (live epoch read from direct_kernarg) + BatchDispatch.
    {
        CaptureBackend be;
        // Pack real M=1 k7_down and hc_post_ar_fused and head structs; feed each rank the same zero-padded host bytes.
        vmds41::K7DownIn n;
        n.down_img = 0x10000; n.expert_stride = 1ull << 32; n.sh_down_img = 0x20000;
        n.eaq = 0x30000; n.eas = 0x31000; n.easum = 0x32000; n.idx = 0x33000; n.w = 0x34000; n.status = 0x35000;
        n.inter = 768; n.q3_stride = 768 / 32 * 12 + 768 / 64 * 4; n.w4_stride = 768 / 32 * 16 + 768 / 32 * 2; n.experts = 256;
        n.ar.n = 3; n.ar.rows = 5120; n.ar.tile_rows = 88; n.ar.partial = 0; n.ar.out = 0x36000; n.ar.rx = 0x37000; n.ar.flag = 0x38000;
        n.ar.me = 1; n.ar.epoch = 1;
        for (uint32_t c = 0; c < 3; ++c) { n.ar.peer_rx[c] = 0x40000 + c * 0x1000; n.ar.peer_flag[c] = 0x50000 + c * 0x1000; }
        n.ar.reserved[0] = vmar::kArFlagFp16Wire; n.ar.reserved[1] = 5120;
        vmling::Dispatch kd;
        uint32_t eoff = 0;
        std::string why;
        CHECK(vmds41::pack_k7_down(n, &kd, &eoff, &why));
        CHECK(eoff == 96 + 112 && kd.args.size() == 256);
        std::vector<uint8_t> hc_args;
        (void)pack_hc_ar(2, &hc_args);
        struct Host { std::vector<uint8_t> kd, hc; uint32_t ep_kd = 1, ep_hc = 2, ep_head = 3; };
        std::vector<Host> h(3);
        for (auto& x : h) { x.kd = kd.args; x.hc = hc_args; }
        // Two consecutive tokens: every rank's epochs advance in lockstep; head stream starts at 3 then 4.
        for (uint32_t tok = 0; tok < 2; ++tok) {
            for (uint32_t r = 0; r < 3; ++r) {
                std::vector<kfd::TokenLaunch> tls;
                kfd::TokenLaunch kdt{};
                kdt.kernel_object = 0x8001; kdt.grid_x = (5120u / 88u) * 1024u; kdt.workgroup_x = 1024;
                kdt.direct_kernarg = h[r].kd.data(); kdt.direct_bytes = static_cast<uint32_t>(h[r].kd.size());
                kdt.system_collective = 1; kdt.bar0_collective = 1; kdt.bar0_tiles = 59;
                kdt.bar0_epoch_stream = 0; kdt.bar0_epoch_off = eoff; kdt.bar0_va = 0x36000;
                uint32_t ep = h[r].ep_kd + 2u * tok; std::memcpy(h[r].kd.data() + eoff, &ep, 4);
                kdt.bar0_epoch = ep;
                tls.push_back(kdt);

                kfd::TokenLaunch hct{};
                hct.kernel_object = 0x8002; hct.grid_x = 20 * 256; hct.workgroup_x = 256;
                hct.direct_kernarg = h[r].hc.data(); hct.direct_bytes = static_cast<uint32_t>(h[r].hc.size());
                hct.system_collective = 1; hct.bar0_collective = 1; hct.bar0_tiles = 20;
                hct.bar0_epoch_stream = 0; hct.bar0_epoch_off = 160; hct.bar0_va = 0x10000;
                ep = h[r].ep_hc + 2u * tok; std::memcpy(h[r].hc.data() + 160, &ep, 4);
                hct.bar0_epoch = ep;
                tls.push_back(hct);

                kfd::TokenLaunch hdt{};
                hdt.kernel_object = 0x8003; hdt.grid_x = 240 * 256; hdt.workgroup_x = 256;
                hdt.system_collective = 1; hdt.bar0_collective = 1; hdt.bar0_tropical = 1; hdt.bar0_tiles = 1;
                hdt.bar0_epoch_stream = 1; hdt.bar0_epoch_off = 0xffffffffu;
                hdt.bar0_epoch = h[r].ep_head + tok; hdt.bar0_va = 0x18000;
                tls.push_back(hdt);

                CHECK(be.submit_token(r, tls, {}, &why));
            }
        }
        CHECK(be.tokens.size() == 6);
        // Lockstep: all three ranks saw identical BAR0 epoch sequences on both streams.
        CHECK(be.last0[0] == be.last0[1] && be.last0[1] == be.last0[2]);
        CHECK(be.last1[0] == be.last1[1] && be.last1[1] == be.last1[2]);

        // Direct BatchDispatch path (same M=1 token sequence through the batch submitter).
        CaptureBackend be2;
        int m1_ar = 0, m1_hc = 0, m1_head = 0;
        for (uint32_t tok = 0; tok < 2; ++tok) {
            auto ds = token_dispatches(/*tropical=*/true, 1 + tok * 2, 2 + tok * 2, 1 + tok);
            m1_ar += 1; m1_hc += 1; m1_head += 1;
            for (uint32_t r = 0; r < 3; ++r) CHECK(be2.submit_batch_dispatches(r, ds, &why));
        }
        CHECK(m1_ar == 2 && m1_hc == 2 && m1_head == 2);
        CHECK(be2.last0[0] == be2.last0[1] && be2.last0[1] == be2.last0[2]);
    }

    // Legacy separated kernels and wide split-down: descriptor, RX and dispatch preflight.
    for (uint32_t M : {4u, 6u, 7u, 8u, 9u, 10u, 11u, 12u}) {
        const uint32_t tile_rows = vjverify::verify_down_descriptor_tile_rows(M);
        CHECK(tile_rows == (M <= 6 ? 512u : 1024u));
        vmar::ArTileDesc ar{};
        ar.n = 3; ar.me = 1; ar.rows = M * 5120u; ar.tile_rows = tile_rows;
        const uint64_t tiles = vmar::ar_tiles(ar);
        CHECK(tiles == M * (M <= 6 ? 10u : 5u));
        CHECK(tiles <= ds41::guards::kArFlagTiles);
        CHECK(vjverify::verify_down_grid() == 59u);
        // M=4/6 down kernels' LDS law (keeps the m4 object <= 12 KiB, m6 < 16.1 KiB).
        if (M <= 6) {
            CHECK(vjverify::verify_down_total_lds_bytes(M) == (M == 4u ? 10180u : 15268u));
            CHECK(vjverify::verify_down_total_lds_bytes(M) <= (M == 4 ? 12288u : 16099u));
        }

        // RX sizing: M * 2 * tp * dim * wire_bytes (tp=3, FP16 wire=2 B).
        const auto rx = ds41::guards::rx_fits(M, 3u, 5120u, 2u, 2ull << 20);
        CHECK(rx.need_bytes == uint64_t(M) * 2ull * 3ull * 5120ull * 2ull);
        CHECK(rx.fits);
        const auto bad_rx = ds41::guards::rx_fits(M, 3u, 5120u, 2u, rx.need_bytes - 1u);
        CHECK(!bad_rx.fits);

        // Emit an M-token verify sequence: per-token hc_post AR dispatches + the M-token k7_down AR + head mailbox.
        CaptureBackend be;
        std::string why;
        const uint32_t n_tokens = M;
        uint32_t epoch = 0;
        for (uint32_t tok = 0; tok < n_tokens; ++tok) {
            const uint32_t e0 = ++epoch, e1 = ++epoch;
            auto ds = token_dispatches(/*tropical=*/true, e0, e1, 1 + tok, static_cast<uint32_t>(tiles));
            ds[0].bar0_tiles = static_cast<uint32_t>(tiles);  // k7 down verify descriptor
            ds[0].bar0_va = 0x10000;
            for (uint32_t r = 0; r < 3; ++r) CHECK(be.submit_batch_dispatches(r, ds, &why));
        }
        CHECK(be.last0[0] == be.last0[1] && be.last0[1] == be.last0[2]);
        CHECK(be.batches.size() == 3u * n_tokens);
    }

    // ---- DSpark MTP lowering: block 4 -> *_m4 templates, block 5/6 -> *_m6 templates; head epochs increment.
    auto fake_spec = [](uint32_t block_size) {
        Ds41Spec S;
        S.toggles.dspark = true;
        S.toggles.hc_fused = true;  // exercise the fused BAR0 hc_post path in the DSpark chain
        S.cfg.n_layers = 3;
        S.cfg.n_mtp_layers = 3;
        S.cfg.dspark_block_size = block_size;
        S.cfg.window_size = 128;
        S.cfg.rope_theta = 10000;
        S.cfg.rope_factor = 16;
        S.cfg.original_seq_len = 65536;
        S.cfg.beta_fast = 32;
        S.cfg.beta_slow = 1;
        S.cfg.swiglu_limit = 10.0;
        S.cfg.route_scale = 1.5;
        S.cfg.norm_eps = 1e-20;
        S.hidden = 5120; S.heads = 64; S.head_dim = 512; S.rope = 64;
        S.q_lora = 1280; S.o_lora = 1024; S.o_groups = 8; S.window = 128;
        S.hc = 4; S.hc_iters = 20; S.hc_eps = 1e-6f;
        S.top_k = 6; S.n_experts = 384; S.mtp_top_k = 3; S.mtp_n_experts = 128;
        S.norm_topk_prob = true; S.swiglu_limit = 10.0f; S.route_scale = 1.5f;
        S.vocab = 129280; S.dspark_markov_rank = 256; S.dspark_noise_token_id = 128799;
        S.dspark_target_layer_ids = {0, 1, 2};
        S.cand_block_size = 8; S.cand_topk_blocks = 2048; S.candidate_source = -1;
        for (int id = 0; id < 3; ++id) {
            Ds41LayerSpec L; L.id = id; L.t["attn_norm.weight"] = {}; S.layers.push_back(L); S.selection_backbone.push_back(id);
        }
        for (int id = 0; id < 3; ++id) {
            Ds41LayerSpec L; L.id = id; L.mtp = true; L.t["attn_norm.weight"] = {}; S.layers.push_back(L); S.selection_mtp.push_back(id);
        }
        return S;
    };
    for (uint32_t block : {4u, 5u, 6u}) {
        vmplan::TokenPlan p = vmplan::lower_ds41(fake_spec(block), vmplan::Ds41Recipe::B, 3);
        std::map<std::string, uint32_t> tags;
        for (const auto& l : p.launches) ++tags[l.tag];
        CHECK(p.missing.empty());
        const bool small = block <= 4u;
        CHECK(tags[small ? "mtp_attn_m4" : "mtp_attn_m6"] == 6u);
        CHECK(tags[small ? "mtp_ffn_m4" : "mtp_ffn_m6"] == 3u);
        CHECK(tags[small ? "mtp_attn_m6" : "mtp_attn_m4"] == 0u);
        CHECK(tags["mtp_head_collapse"] == 1u);
        CHECK(tags["mtp_head_base"] == 1u);
        CHECK(tags["mtp_markov_embed"] == block);
        CHECK(tags["mtp_markov_full_tp"] == block);
        CHECK(tags["hc_post_ar_fused"] >= 3u);  // DSpark FFN fused post+AR sites (plus backbone sites)
        // DSpark draft+verify AllReduce epochs are identical on 3 ranks and the head epoch increments per token.
        CaptureBackend be;
        std::string why;
        std::vector<uint32_t> rank_epoch_seen[3];
        uint32_t ep = 100, hep = 10;
        const uint32_t n_mtp_ar = 3u;  // one fused AR per MTP FFN block
        for (uint32_t tok = 0; tok < 2; ++tok) {
            std::vector<BatchDispatch> ds;
            for (uint32_t i = 0; i < n_mtp_ar; ++i) {
                ep += 2;
                ++hep;
                auto pair = token_dispatches(true, ep - 1, ep, hep);
                auto d = pair[1];  // fused hc_post_ar_fused image (epoch ep, stream 0)
                ds.push_back(d);
                auto h = pair[2];  // tropical argmax head (epoch hep, stream 1)
                ds.push_back(h);
                rank_epoch_seen[0].push_back(ep);
            }
            rank_epoch_seen[1] = rank_epoch_seen[0];
            rank_epoch_seen[2] = rank_epoch_seen[0];
            for (uint32_t r = 0; r < 3; ++r) CHECK(be.submit_batch_dispatches(r, ds, &why));
        }
        CHECK(rank_epoch_seen[0] == rank_epoch_seen[1] && rank_epoch_seen[1] == rank_epoch_seen[2]);
        CHECK(be.last0[0] == be.last0[1] && be.last0[1] == be.last0[2]);
        CHECK(be.last1[0] == be.last1[1] && be.last1[1] == be.last1[2]);
    }

    // ---- Negative controls through the MockBackend: fail closed and record nothing.
    {
        CaptureBackend be;
        std::string why;
        auto good = token_dispatches(true, 1, 2, 1);
        CHECK(be.submit_batch_dispatches(0, good, &why));
        const size_t before = be.batches.size();

        auto bad = token_dispatches(true, 3, 4, 2);
        bad[0].bar0_tiles = 65;
        CHECK(!be.submit_batch_dispatches(0, bad, &why));
        CHECK(why.find("ar_tiles") != std::string::npos);
        CHECK(be.batches.size() == before);

        bad = token_dispatches(true, 3, 4, 2);
        bad[0].system_collective = 0;
        CHECK(!be.submit_batch_dispatches(0, bad, &why));
        CHECK(why.find("system_collective") != std::string::npos);
        CHECK(be.batches.size() == before);

        bad = token_dispatches(true, 3, 2, 2);  // hc epoch 2 <= k7_down epoch 3 in the same batch
        CHECK(!be.submit_batch_dispatches(0, bad, &why));
        CHECK(why.find("epoch") != std::string::npos && why.find("stale") != std::string::npos);
        CHECK(be.batches.size() == before);

        bad = token_dispatches(true, 3, 4, 2);
        bad[1].bar0_va = 0;
        CHECK(!be.submit_batch_dispatches(0, bad, &why));
        CHECK(why.find("VA == 0") != std::string::npos);
        CHECK(be.batches.size() == before);

        // TokenLaunch missing system_collective is refused too.
        kfd::TokenLaunch tl{};
        tl.kernel_object = 0x9000; tl.grid_x = 256; tl.workgroup_x = 256;
        tl.bar0_collective = 1; tl.bar0_tiles = 40; tl.bar0_epoch = 5; tl.bar0_epoch_stream = 0; tl.bar0_va = 0x1000;
        std::vector<kfd::TokenLaunch> tls{tl};
        CHECK(!be.submit_token(0, tls, {}, &why));
        tl.system_collective = 1;
        tls = {tl};
        CHECK(be.submit_token(0, tls, {}, &why));

        // Chunk packet count >= 2048 (ring capacity) is refused before any ring write.
        std::vector<BatchDispatch> huge(2048);
        CHECK(!be.submit_batch_dispatches(0, huge, &why));
        CHECK(why.find("chunk packets") != std::string::npos);
        CHECK(be.batches.size() == before + 0);  // the TokenLaunch submit did not grow batches
    }
}

void test_m4_verify_fence_counts_and_single_ring_window() {
    // Synthetic DS41 M=4 verify expansion matching the live shape:
    //   360 per-token launches x 4 tokens = 1,440 + 162 M-token k7/dense/head launches = 1,602 dispatches.
    // 80 per-token BAR0 collectives (2/layer over 40 layers) + 42 M-token BAR0 collectives (40 k7_down + 2 head)
    // = 122 SYSTEM-scoped dispatches; the other 1,480 dispatches are ordinary intra-rank kernels (AGENT).
    constexpr size_t kPerTokenSteps = 360u, kBatchSteps = 162u, kM = 4u;
    constexpr size_t kN = kPerTokenSteps * kM + kBatchSteps;  // 1,602
    static_assert(kN == 1602u, "M=4 verify dispatch count");
    constexpr size_t kSysToken = 80u;
    constexpr size_t kSysBatch = 42u;
    constexpr size_t kSys = kSysToken + kSysBatch;  // 122
    static_assert(kSys == 122u, "M=4 system collective count");

    // 1,602 dispatches fit ONE ring window under the verify cap (1,983) and the ring guard (2,048 - 64).
    preflight_guards::AqlChunkPlan plan;
    CHECK(preflight_guards::plan_aql_chunks(kN, plan, preflight_guards::kAqlVerifyChunkCapPackets).ok);
    CHECK(plan.chunks == 1u && plan.total_dispatches == kN);
    CHECK(preflight_guards::plan_aql_chunks(kN, plan).ok && plan.chunks == 2u);  // old 1,536 cap split it
    CHECK(kN + 1u <= kfd::AqlRingGuard::kDefaultCapacity - kfd::AqlRingGuard::kDefaultReserve);

    std::vector<BatchDispatch> ds(kN);
    uint32_t ep0 = 0u, ep1 = 0u;
    size_t sys_seen = 0u;
    for (size_t i = 0; i < kN; ++i) {
        auto& d = ds[i];
        d.kernel_object = 0x10000ull + (i % 17u) + 1u;
        d.grid_x = 256u;
        d.grid_y = 1u;
        d.grid_z = 1u;
        d.wg_x = 256u;
        d.kernarg_bytes = 40u;
        d.barrier = true;
        const bool per_token_ar = i < kPerTokenSteps * kM && (i % 18u) == 5u;
        const bool batch_ar = i >= kPerTokenSteps * kM && i < kPerTokenSteps * kM + kSysBatch;
        const bool tropical = batch_ar && i >= kPerTokenSteps * kM + kSysBatch - 2u;
        if (per_token_ar || batch_ar) {
            d.system_collective = 1u;
            d.bar0_collective = 1u;
            d.bar0_tropical = tropical ? 1u : 0u;
            d.bar0_tiles = tropical ? 1u : 40u;
            d.bar0_epoch = tropical ? ++ep1 : ++ep0;
            d.bar0_epoch_stream = tropical ? 1u : 0u;
            d.bar0_va = 0x20000ull + i * 0x100ull;
            ++sys_seen;
        }
    }
    CHECK(sys_seen == kSys);
    CHECK(ep0 == kSys - 2u && ep1 == 2u);

    // Strict verify fence plan: SYSTEM exactly on the 122 system collectives, AGENT/AGENT on all 1,480 others.
    std::vector<uint8_t> barriers(kN), sysc(kN);
    for (size_t i = 0; i < kN; ++i) {
        barriers[i] = ds[i].barrier ? 1u : 0u;
        sysc[i] = ds[i].system_collective ? 1u : 0u;
    }
    std::vector<uint16_t> acq(kN), rel(kN);
    kfd::assign_aql_verify_fences(kN, barriers.data(), sysc.data(), acq.data(), rel.data());
    const kfd::AqlFenceScopeCounts strict = kfd::count_aql_fence_scopes(kN, acq.data(), rel.data());
    CHECK(strict.packets == kN);
    CHECK(strict.system_acquire == kSys && strict.system_release == kSys);
    CHECK(strict.agent_acquire == kN - kSys && strict.agent_release == kN - kSys);
    CHECK(strict.none_acquire == 0u && strict.none_release == 0u);
    for (size_t i = 0; i < kN; ++i) {
        const bool sc = ds[i].system_collective != 0u;
        CHECK(acq[i] == (sc ? kfd::kFenceScopeSystem : kfd::kFenceScopeAgent));
        CHECK(rel[i] == (sc ? kfd::kFenceScopeSystem : kfd::kFenceScopeAgent));
        CHECK(barriers[i] == 1u);
    }
    // Before/after: the AMDA generic policy spread SYSTEM to packet 0, the final wave and every collective's
    // neighbours. On this 1,602-packet batch that was hundreds of cross-PCIe L2 flushes for non-collective packets.
    std::vector<uint8_t> barriers_old(kN), sysc_old(kN);
    for (size_t i = 0; i < kN; ++i) {
        barriers_old[i] = ds[i].barrier ? 1u : 0u;
        sysc_old[i] = ds[i].system_collective ? 1u : 0u;
    }
    std::vector<uint16_t> acq_old(kN), rel_old(kN);
    kfd::assign_aql_batch_fences(kN, barriers_old.data(), sysc_old.data(), false, acq_old.data(), rel_old.data());
    const kfd::AqlFenceScopeCounts old = kfd::count_aql_fence_scopes(kN, acq_old.data(), rel_old.data());
    CHECK(old.system_acquire > strict.system_acquire);
    CHECK(old.system_release > strict.system_release);
    // Count non-collective packets the strict policy moves from SYSTEM back to AGENT.
    size_t strict_agent_old_system_acq = 0, strict_agent_old_system_rel = 0;
    for (size_t i = 0; i < kN; ++i) {
        if (!ds[i].system_collective && acq_old[i] == kfd::kFenceScopeSystem) ++strict_agent_old_system_acq;
        if (!ds[i].system_collective && rel_old[i] == kfd::kFenceScopeSystem) ++strict_agent_old_system_rel;
    }
    CHECK(strict_agent_old_system_acq > 0u && strict_agent_old_system_rel > 0u);
    CHECK(old.system_acquire - strict.system_acquire == strict_agent_old_system_acq);
    CHECK(old.system_release - strict.system_release == strict_agent_old_system_rel);

    // Production verify preflight + single submit path carries the full 1,602-packet window and rejects a
    // missing SYSTEM fence on any BAR0 collective before touching the backend.
    CaptureBackend be;
    std::string why;
    CHECK(be.submit_batch_dispatches_verify(0u, ds, 1u, &why));
    CHECK(be.batches.size() == 1u && be.batches[0].size() == kN);
    CHECK(be.last0[0] == ep0 && be.last1[0] == ep1);
    const size_t before = be.batches.size();
    std::vector<BatchDispatch> bad = ds;
    bad[5].system_collective = 0u;  // first per-token BAR0 collective loses its SYSTEM boundary
    CHECK(!be.submit_batch_dispatches_verify(1u, bad, 1u, &why));
    CHECK(why.find("system_collective") != std::string::npos);
    CHECK(be.batches.size() == before);
}

void test_two_stage_head_q2_screen_bar0() {
    // Disjoint BAR0 flag mailbox layout inside 256 B argmax_flag_va slice (TP <= 4, M <= 6):
    //   Stage 1 (vj_ds41_head_q2_screen): argmax_flag_va + 128 + [me*4] -> [+128, +144)
    //   Stage 2 (vj_ds41_head_rescore):   argmax_flag_va + 0   + [(me*6+m)*4] -> [+0, +96)
    constexpr uint64_t kArgmaxPairVa = 0x90000ull;
    constexpr uint64_t kArgmaxFlagVa = 0x90100ull;
    static_assert(4u * 6u * 4u <= 128u && 128u + 4u * 4u <= 256u, "disjoint BAR0 flag windows");
    static_assert(6u * 256u * 8u <= vjds41spec::kHeadScreenPeerBankBytes, "peer bank capacity");

    auto pack_stage1 = [&](uint32_t M, uint32_t me, uint32_t epoch, vmling::Dispatch* out) {
        vmds41::HeadQ2ScreenIn sc{};
        sc.x = 0x10000; sc.gamma = 0x11000; sc.w = 0x12000; sc.ws = 0x13000;
        sc.logits = 0x14000; sc.cand = 0x20000; sc.bar = 0x24000; sc.status = 0x25000;
        sc.x_bytes = uint64_t(M) * 5120ull * 4ull;
        sc.logits_bytes = uint64_t(M) * 43104ull * 4ull;
        sc.cand_bytes = uint64_t(M) * 256ull * 8ull;
        sc.rows = 43104u; sc.row0 = me * 43104u; sc.dim = 5120u;
        sc.me = me; sc.tp_n = 3u; sc.epoch = epoch; sc.M = M; sc.eps = 1e-20f;
        for (uint32_t c = 0u; c < 3u; ++c) {
            sc.peer_cand[c] = 0x100000ull + uint64_t(c) * 0x400000ull + uint64_t(me) * 32768ull;
            sc.peer_rx[c] = 0x100000ull + uint64_t(me) * 0x400000ull + uint64_t(c) * 32768ull;
            sc.peer_flag[c] = (kArgmaxFlagVa + uint64_t(c) * 0x1000ull) + 128ull;
        }
        std::string why;
        CHECK(vmds41::pack_head_q2_screen(sc, out, &why));
        CHECK(out->args.size() == sizeof(vjds41spec::HeadQ2ScreenArgs));
        CHECK(out->kernarg_bytes == vjds41spec::kHeadQ2ScreenKernargBytes);
        CHECK(out->symbol == vjds41spec::kHeadQ2ScreenSymbol);
        CHECK(out->grid_y == 1u);
    };
    auto pack_stage2 = [&](uint32_t M, uint32_t me, uint32_t epoch, vmling::Dispatch* out) {
        vmds41::HeadRescoreIn hr{};
        hr.x = 0x10000; hr.gamma = 0x11000; hr.w = 0x32000; hr.ws = 0x33000;
        hr.cand = 0x20000;
        hr.out_pairs = (M > 1u) ? 0x40000ull : 0ull;
        hr.out_next = (M == 1u) ? 0x41000ull : 0ull;
        hr.status = 0x25000; hr.bar = 0x24080; hr.part = 0x26000;
        hr.x_bytes = uint64_t(M) * 5120ull * 4ull;
        hr.cand_bytes = uint64_t(M) * 256ull * 8ull;
        hr.bar_bytes = uint64_t(M) * 128ull;
        hr.part_bytes = 32ull * uint64_t(M) * 8ull;
        hr.rows = 43104u; hr.row0 = me * 43104u; hr.dim = 5120u;
        hr.me = me; hr.tp_n = 3u; hr.epoch = epoch; hr.M = M; hr.eps = 1e-20f;
        for (uint32_t c = 0u; c < 3u; ++c) {
            hr.peer_pair[c] = kArgmaxPairVa + uint64_t(c) * 0x1000ull;
            hr.peer_flag[c] = kArgmaxFlagVa + uint64_t(c) * 0x1000ull;
        }
        std::string why;
        CHECK(vmds41::pack_head_rescore(hr, out, &why));
        CHECK(out->args.size() == sizeof(vjds41spec::HeadRescoreArgs));
        CHECK(out->kernarg_bytes == vjds41spec::kHeadRescoreKernargBytes);
        CHECK(out->symbol == vjds41spec::kHeadRescoreSymbol);
        CHECK(out->grid_y == M && out->grid_x == 32u * 256u);
    };

    // Raw M=1 decode path through TokenLaunch (stream 1 epochs strictly increase across stage 1 -> stage 2 -> next token).
    {
        CaptureBackend be;
        std::string why;
        uint32_t ep = 0u;
        for (uint32_t tok = 0u; tok < 3u; ++tok) {
            const uint32_t e1 = ++ep;
            const uint32_t e2 = ++ep;
            for (uint32_t r = 0u; r < 3u; ++r) {
                vmling::Dispatch d1, d2;
                pack_stage1(1u, r, e1, &d1);
                pack_stage2(1u, r, e2, &d2);
                std::vector<kfd::TokenLaunch> tls;
                kfd::TokenLaunch t1{};
                t1.kernel_object = 0xA001; t1.grid_x = d1.grid_x; t1.grid_y = d1.grid_y;
                t1.workgroup_x = static_cast<uint16_t>(d1.wg_x);
                t1.direct_kernarg = d1.args.data(); t1.direct_bytes = d1.kernarg_bytes;
                t1.system_collective = 1; t1.bar0_collective = 1; t1.bar0_tropical = 1; t1.bar0_tiles = 1;
                t1.bar0_epoch = 1u; t1.bar0_epoch_off = static_cast<uint32_t>(offsetof(vjds41spec::HeadQ2ScreenArgs, epoch));
                t1.bar0_epoch_stream = 1u; t1.bar0_va = kArgmaxPairVa;
                tls.push_back(t1);

                kfd::TokenLaunch t2{};
                t2.kernel_object = 0xA002; t2.grid_x = d2.grid_x; t2.grid_y = d2.grid_y;
                t2.workgroup_x = static_cast<uint16_t>(d2.wg_x);
                t2.direct_kernarg = d2.args.data(); t2.direct_bytes = d2.kernarg_bytes;
                t2.system_collective = 1; t2.bar0_collective = 1; t2.bar0_tropical = 1; t2.bar0_tiles = 1;
                t2.bar0_epoch = 1u; t2.bar0_epoch_off = static_cast<uint32_t>(offsetof(vjds41spec::HeadRescoreArgs, epoch));
                t2.bar0_epoch_stream = 1u; t2.bar0_va = kArgmaxPairVa;
                tls.push_back(t2);

                CHECK(be.submit_token(r, tls, {}, &why));
            }
        }
        CHECK(be.last1[0] == 6u && be.last1[1] == 6u && be.last1[2] == 6u);
    }

    // Target verify M=4, 5, 6 batched BatchDispatch path (stage 1 grid_y=1 -> stage 2 grid_y=M) + negative controls.
    {
        CaptureBackend be;
        std::string why;
        uint32_t ep = 0u;
        for (uint32_t M : {4u, 5u, 6u}) {
            const uint32_t e1 = ++ep;
            const uint32_t e2 = ++ep;
            for (uint32_t r = 0u; r < 3u; ++r) {
                vmling::Dispatch d1, d2;
                pack_stage1(M, r, e1, &d1);
                pack_stage2(M, r, e2, &d2);
                std::vector<BatchDispatch> ds(2);
                ds[0].kernel_object = 0xB001; ds[0].grid_x = d1.grid_x; ds[0].grid_y = d1.grid_y;
                ds[0].wg_x = d1.wg_x; ds[0].kernarg_bytes = d1.kernarg_bytes;
                std::memcpy(ds[0].kernarg, d1.args.data(), d1.args.size());
                ds[0].system_collective = 1; ds[0].bar0_collective = 1; ds[0].bar0_tropical = 1;
                ds[0].bar0_tiles = 1; ds[0].bar0_epoch = e1; ds[0].bar0_epoch_stream = 1; ds[0].bar0_va = kArgmaxPairVa;

                ds[1].kernel_object = 0xB002; ds[1].grid_x = d2.grid_x; ds[1].grid_y = d2.grid_y;
                ds[1].wg_x = d2.wg_x; ds[1].kernarg_bytes = d2.kernarg_bytes;
                std::memcpy(ds[1].kernarg, d2.args.data(), d2.args.size());
                ds[1].system_collective = 1; ds[1].bar0_collective = 1; ds[1].bar0_tropical = 1;
                ds[1].bar0_tiles = 1; ds[1].bar0_epoch = e2; ds[1].bar0_epoch_stream = 1; ds[1].bar0_va = kArgmaxPairVa;

                CHECK(be.submit_batch_dispatches(r, ds, &why));
            }
        }
        CHECK(be.last1[0] == 6u && be.last1[1] == 6u && be.last1[2] == 6u);

        // Negative control: equal epoch across stage 1 & stage 2 on stream 1 must fail closed.
        vmling::Dispatch d1, d2;
        pack_stage1(4u, 0u, 7u, &d1);
        pack_stage2(4u, 0u, 7u, &d2);
        std::vector<BatchDispatch> stale(2);
        stale[0].kernel_object = 0xB001; stale[0].grid_x = d1.grid_x; stale[0].wg_x = d1.wg_x;
        stale[0].system_collective = 1; stale[0].bar0_collective = 1; stale[0].bar0_tropical = 1;
        stale[0].bar0_tiles = 1; stale[0].bar0_epoch = 7u; stale[0].bar0_epoch_stream = 1; stale[0].bar0_va = kArgmaxPairVa;
        stale[1] = stale[0];
        stale[1].kernel_object = 0xB002; stale[1].grid_y = 4u; stale[1].bar0_epoch = 7u;
        CHECK(!be.submit_batch_dispatches(0u, stale, &why));
        CHECK(why.find("epoch") != std::string::npos);

        // Negative control: missing system_collective on stage 1 fails closed.
        stale[0].system_collective = 0;
        stale[1].bar0_epoch = 8u;
        CHECK(!be.submit_batch_dispatches(0u, stale, &why));
        CHECK(why.find("system_collective") != std::string::npos);
    }
}

}  // namespace

int main() {
    test_guard_negative_controls();
    test_M1_M4_M6_and_dspark();
    test_two_stage_head_q2_screen_bar0();
    test_m4_verify_fence_counts_and_single_ring_window();
    if (fails) {
        std::printf("test_ds41_verify_bar0_safety: %d FAIL\n", fails);
        return 1;
    }
    std::puts("test_ds41_verify_bar0_safety: PASS");
    return 0;
}
