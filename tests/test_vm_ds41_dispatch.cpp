// SPDX-License-Identifier: AGPL-3.0-only
// Kernarg images, variant selection and fail-closed shape checks of the DS41 standalone dispatches, plus the host side of
// the mHC math the device kernel shares (ops/kernels/vj_ds41_hc_math.hpp). No device, no backend.
#include "core/vm_ds41_dispatch.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"
#include "ops/kernels/vj_router_math.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace vegajet;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

template <typename T> static T at(const vmling::Dispatch& d, size_t off) { T v; std::memcpy(&v, d.args.data() + off, sizeof v); return v; }

static void test_router() {
    vmds41::RouterVariant v;
    std::string why;
    CHECK(vmds41::select_router_variant(160, 6, &v, &why) && v.r == 3 && v.k == 6 && v.object == "vj_router_r3k6.hsaco");
    CHECK(v.symbol == "vj_router_sqrtsf_topp_r3k6");
    CHECK(vmds41::select_router_variant(64, 3, &v, &why) && v.r == 1 && v.k == 3);
    CHECK(vmds41::select_router_variant(65, 6, &v, &why) && v.r == 2);
    CHECK(vmds41::select_router_variant(256, 6, &v, &why) && v.r == 4);
    CHECK(vmds41::select_router_variant(384, 3, &v, &why) && v.r == 6);
    CHECK(!vmds41::select_router_variant(385, 6, &v, &why));
    CHECK(!vmds41::select_router_variant(160, 8, &v, &why) && why.find("top_k") != std::string::npos);
    CHECK(!vmds41::select_router_variant(0, 6, &v, &why));

    vmds41::RouterIn in;
    in.logits = 0x1000; in.bias = 0x2000; in.ids = 0x3000; in.weights = 0x4000; in.k_eff = 0x5000;
    in.logits_bytes = 160 * 4; in.ids_bytes = 6 * 4; in.weights_bytes = 6 * 4;
    in.n_experts = 160; in.top_k = 6; in.route_scale = 1.5f;
    vmling::Dispatch d;
    CHECK(vmds41::pack_router(in, &d, &why));
    CHECK(d.kernarg_bytes == 76 && d.args.size() == 76);  // 5 pointers (40) + 4 x i32 + 3 x f32 + 2 x i32
    CHECK(at<uint64_t>(d, 0) == 0x1000 && at<uint64_t>(d, 8) == 0x2000 && at<uint64_t>(d, 16) == 0x3000 && at<uint64_t>(d, 24) == 0x4000);
    CHECK(at<int32_t>(d, 40) == 1 && at<int32_t>(d, 44) == 160 && at<int32_t>(d, 48) == 6 && at<int32_t>(d, 52) == 6);
    CHECK(at<uint64_t>(d, 32) == 0x5000 && at<float>(d, 56) == 1.0f && at<float>(d, 60) == 1.5f);
    in.top_p = 0.92f; in.min_k = 4; in.renorm_after_top_p = 1;
    CHECK(vmds41::pack_router(in, &d, &why));
    CHECK(at<float>(d, 64) == 0.92f && at<int32_t>(d, 68) == 4 && at<int32_t>(d, 72) == 1);
    in.top_p = 0.0f; in.min_k = 1; in.renorm_after_top_p = 0;
    CHECK(vmds41::pack_router(in, &d, &why));
    CHECK(d.symbol == "vj_router_sqrtsf_topp_r3k6" && d.wg_x == 192 && d.grid_x == 192 && d.grid_y == 1 && d.grid_z == 1);

    in.n_tokens = 13; in.max_experts = 4; in.slot_stride = 8; in.top_p = 0.9f;
    in.logits_bytes = 13 * 160 * 4; in.ids_bytes = in.weights_bytes = 13 * 8 * 4;
    CHECK(vmds41::pack_router(in, &d, &why));
    CHECK(d.wg_x == 192 && d.grid_x == 13 * 192 && vmds41::router_workgroups(d.symbol, 64) == 64);
    CHECK(d.kernarg_bytes == 76 && at<int32_t>(d, 40) == 13 && at<int32_t>(d, 48) == 4 && at<int32_t>(d, 52) == 8);
    CHECK(at<float>(d, 64) == 0.9f);

    in.n_experts = 128;
    CHECK(vmds41::pack_router(in, &d, &why));
    CHECK(d.wg_x == 256 && d.grid_x == 4 * 256 && vmds41::router_workgroups(d.symbol, 13) == 4);
    in.logits_bytes = 10;
    CHECK(!vmds41::pack_router(in, &d, &why));

    in.n_experts = 160;
    in.n_tokens = UINT32_MAX / 192 + 1;
    in.logits_bytes = uint64_t(in.n_tokens) * in.n_experts * 4;
    in.ids_bytes = in.weights_bytes = uint64_t(in.n_tokens) * in.slot_stride * 4;
    CHECK(!vmds41::pack_router(in, &d, &why) && why.find("grid_x") != std::string::npos);
}

static void test_router_dpp() {
    std::string why;
    CHECK(vmds41::router_dpp_supported(384, 6) && vmds41::router_dpp_supported(128, 3));
    CHECK(!vmds41::router_dpp_supported(256, 6) && !vmds41::router_dpp_supported(384, 3) && !vmds41::router_dpp_supported(128, 6));
    vmds41::RouterIn in;
    in.logits = 0x1000; in.bias = 0x2000; in.ids = 0x3000; in.weights = 0x4000;
    in.logits_bytes = 384 * 4; in.ids_bytes = 6 * 4; in.weights_bytes = 6 * 4;
    in.n_experts = 384; in.top_k = 6; in.route_scale = 2.5f; in.gate_temp = 0.5f; in.dpp = true;
    vmling::Dispatch d;
    CHECK(vmds41::pack_router(in, &d, &why));
    // (logits, bias, ids, weights) + n_tokens, slot_stride + gate_temp, route_scale: the 8-argument ABI of vj_ds41_router_top6_kernel
    CHECK(d.kernarg_bytes == 48 && d.args.size() == 48);
    CHECK(at<uint64_t>(d, 0) == 0x1000 && at<uint64_t>(d, 8) == 0x2000 && at<uint64_t>(d, 16) == 0x3000 && at<uint64_t>(d, 24) == 0x4000);
    CHECK(at<int32_t>(d, 32) == 1 && at<int32_t>(d, 36) == 6 && at<float>(d, 40) == 0.5f && at<float>(d, 44) == 2.5f);
    CHECK(d.symbol == "vj_ds41_router_top6_kernel" && d.object == "vj_ds41_router_dpp.hsaco" && d.wg_x == 64 && d.grid_x == 64);
    CHECK(vmds41::router_workgroups(d.symbol, 13) == 13);
    in.n_experts = 128; in.top_k = 3; in.logits_bytes = 128 * 4; in.ids_bytes = in.weights_bytes = 12;
    CHECK(vmds41::pack_router(in, &d, &why) && d.symbol == "vj_ds41_router_top3_kernel");
    in.n_experts = 256; in.top_k = 6;  // not a built shape: fails closed (the engine then keeps vj_router_r{R}k{K})
    CHECK(!vmds41::pack_router(in, &d, &why) && why.find("384") != std::string::npos);
    in.n_experts = 384; in.logits_bytes = 384 * 4; in.top_p = 0.9f;
    CHECK(!vmds41::pack_router(in, &d, &why));
    in.top_p = 0.0f; in.bias = 0;
    CHECK(!vmds41::pack_router(in, &d, &why));
}

static void test_k7() {
    std::string why;
    CHECK(vmds41::k7_shape_supported(4096, 768, 6, &why));
    CHECK(!vmds41::k7_shape_supported(4096, 768, 3, &why) && !vmds41::k7_shape_supported(5184, 768, 6, &why) &&
          !vmds41::k7_shape_supported(4096, 800, 6, &why) && !vmds41::k7_shape_supported(4000, 768, 6, &why));
    vmds41::K7QuantIn qn;
    qn.x = 0x10000; qn.xq = 0x50000; qn.xs = 0x51000; qn.xsum = 0x52000; qn.status = 0x55000;
    qn.x_bytes = 4096 * 4; qn.xq_bytes = 4096; qn.xs_bytes = 128 * 4; qn.xsum_bytes = 128 * 4; qn.dim = 4096;
    vmling::Dispatch qd;
    CHECK(vmds41::pack_k7_quant(qn, &qd, &why));
    CHECK(qd.kernarg_bytes == 48 && qd.args.size() == 48 && qd.symbol == "vj_ds41_k7_quant" && qd.object == "vj_ds41_k7_moe.hsaco");
    CHECK(qd.wg_x == 256 && qd.grid_x == 16u * 256u);                          // 128 blocks / 8 half-waves per work-group
    CHECK(at<uint64_t>(qd, 0) == 0x10000 && at<uint64_t>(qd, 8) == 0x50000 && at<uint32_t>(qd, 40) == 4096);
    vmds41::K7QuantIn qb = qn; qb.xsum_bytes = 127 * 4;
    CHECK(!vmds41::pack_k7_quant(qb, &qd, &why));
    qb = qn; qb.x_bytes = 4096 * 4 - 4;
    CHECK(!vmds41::pack_k7_quant(qb, &qd, &why));
    qb = qn; qb.dim = 5184;
    CHECK(!vmds41::pack_k7_quant(qb, &qd, &why));
    qb = qn; qb.status = 0;
    CHECK(!vmds41::pack_k7_quant(qb, &qd, &why));
    vmds41::RouterGemvIn rg;
    rg.x = 0x11000; rg.gamma = 0x12000; rg.w = 0x13000; rg.fr = 0x14000; rg.lg = 0x15000; rg.status = 0x16000;
    rg.x_bytes = 5120 * 4; rg.gamma_bytes = 5120 * 4; rg.fr_bytes = 5120 * 4;
    rg.rows = 136; rg.w_bytes = 136ull * 5120 * 2; rg.lg_bytes = 136 * 4; rg.dim = 5120; rg.w_bf16 = true;
    vmling::Dispatch rd;
    CHECK(vmds41::pack_router_gemv(rg, &rd, &why));
    CHECK(rd.kernarg_bytes == 64 && rd.args.size() == 64 && rd.symbol == "vj_ds41_router_gemv" &&
          rd.object == "vj_ds41_router_gemv.hsaco");
    CHECK(rd.wg_x == 256 && rd.grid_x == 240u * 256u);
    CHECK(at<uint64_t>(rd, 0) == 0x11000 && at<uint64_t>(rd, 8) == 0x12000 && at<uint64_t>(rd, 16) == 0x13000 &&
          at<uint64_t>(rd, 24) == 0x14000 && at<uint64_t>(rd, 32) == 0x15000 && at<uint64_t>(rd, 40) == 0x16000);
    CHECK(at<uint32_t>(rd, 48) == 5120 && at<uint32_t>(rd, 52) == 136 && at<uint32_t>(rd, 56) == 1);
    vmds41::RouterGemvIn rb = rg; rb.w_bf16 = false; rb.w_bytes = 136ull * 5120 * 4;
    CHECK(vmds41::pack_router_gemv(rb, &rd, &why) && at<uint32_t>(rd, 56) == 0);
    rb.w_bytes -= 4;
    CHECK(!vmds41::pack_router_gemv(rb, &rd, &why));
    rb = rg; rb.lg_bytes = 135 * 4;
    CHECK(!vmds41::pack_router_gemv(rb, &rd, &why));
    rb = rg; rb.dim = 5136;
    CHECK(!vmds41::pack_router_gemv(rb, &rd, &why));
    rb = rg; rb.w_bf16 = true; rb.rows = 0;
    CHECK(!vmds41::pack_router_gemv(rb, &rd, &why));
    rb = rg; rb.w = 0;
    CHECK(!vmds41::pack_router_gemv(rb, &rd, &why));
    // VJ_DS41_ZERO_VM_BLOCKS=1: raw pre-normalised router logits (48 B RouterLogitsArgs, 240 WGs of 256).
    vmds41::RouterLogitsIn rl;
    rl.x = 0x11000; rl.w = 0x13000; rl.y = 0x15000; rl.status = 0x16000;
    rl.x_bytes = 5120 * 4; rl.w_bytes = 136ull * 5120 * 2; rl.y_bytes = 136 * 4;
    rl.dim = 5120; rl.rows = 136; rl.w_bf16 = true; rl.fast = false;
    vmling::Dispatch rld;
    CHECK(vmds41::pack_router_logits(rl, &rld, &why));
    CHECK(rld.kernarg_bytes == 48 && rld.args.size() == 48 && rld.symbol == "vj_ds41_router_logits" &&
          rld.object == "vj_ds41_router_gemv.hsaco");
    CHECK(rld.wg_x == 256 && rld.grid_x == 240u * 256u);
    CHECK(at<uint64_t>(rld, 0) == 0x11000 && at<uint64_t>(rld, 8) == 0x13000 &&
          at<uint64_t>(rld, 16) == 0x15000 && at<uint64_t>(rld, 24) == 0x16000);
    CHECK(at<uint32_t>(rld, 32) == 5120 && at<uint32_t>(rld, 36) == 136 &&
          at<uint32_t>(rld, 40) == 1 && at<uint32_t>(rld, 44) == 0);
    vmds41::RouterLogitsIn rlb = rl; rlb.w_bf16 = false; rlb.w_bytes = 136ull * 5120 * 4; rlb.fast = true;
    CHECK(vmds41::pack_router_logits(rlb, &rld, &why) &&
          at<uint32_t>(rld, 40) == 0 && at<uint32_t>(rld, 44) == 1);
    rlb.w_bytes -= 4;
    CHECK(!vmds41::pack_router_logits(rlb, &rld, &why));
    rlb = rl; rlb.x_bytes = 5120 * 4 - 4;
    CHECK(!vmds41::pack_router_logits(rlb, &rld, &why));
    rlb = rl; rlb.y_bytes = 135 * 4;
    CHECK(!vmds41::pack_router_logits(rlb, &rld, &why));
    rlb = rl; rlb.status = 0;
    CHECK(!vmds41::pack_router_logits(rlb, &rld, &why));
    // Opt-in raw logits -> Sol R3/K6 fusion; no legacy router RMS or selection ABI.
    vmds41::RouterIn r3;
    r3.logits = rl.y; r3.logits_bytes = rl.y_bytes; r3.bias = 0x17000;
    r3.ids = 0x18000; r3.weights = 0x19000; r3.k_eff = 0x1a004;
    r3.ids_bytes = r3.weights_bytes = 24; r3.n_experts = rl.rows; r3.top_k = 6;
    r3.top_p = 0.82f; r3.min_k = 4; r3.max_experts = 5; r3.renorm_after_top_p = 1;
    CHECK(vmds41::pack_router_logits_r3k6(rl, r3, 0x1a000, &rld, &why));
    CHECK(rld.kernarg_bytes == 112 && rld.args.size() == 112 && rld.symbol == "vj_ds41_router_logits_r3k6" &&
          rld.object == "vj_ds41_router_logits_r3k6.hsaco" && rld.wg_x == 256 && rld.grid_x == 34u * 256u);
    CHECK(at<uint64_t>(rld, 16) == r3.logits && at<uint64_t>(rld, 48) == r3.bias &&
          at<uint64_t>(rld, 56) == r3.ids && at<uint64_t>(rld, 64) == r3.weights &&
          at<uint64_t>(rld, 72) == r3.k_eff && at<uint64_t>(rld, 80) == 0x1a000);
    CHECK(at<float>(rld, 96) == r3.top_p && at<int32_t>(rld, 100) == 5 && at<int32_t>(rld, 104) == 4 &&
          at<int32_t>(rld, 108) == 1);
    CHECK(!vmds41::pack_router_logits_r3k6(rl, r3, 0, &rld, &why));
    r3.n_tokens = 2;
    CHECK(!vmds41::pack_router_logits_r3k6(rl, r3, 0x1a000, &rld, &why));
    r3.n_tokens = 1; r3.n_experts = 128;
    CHECK(!vmds41::pack_router_logits_r3k6(rl, r3, 0x1a000, &rld, &why));
    r3.n_experts = rl.rows; r3.ids_bytes = 20;
    CHECK(!vmds41::pack_router_logits_r3k6(rl, r3, 0x1a000, &rld, &why));
    // VJ_DS41_ROUTER_FUSED=1: single-pass norm + GEMV + Top-K kernarg image (128 B), grid = rows WGs of 256.
    vmds41::RouterFusedIn rf;
    rf.x = 0x11000; rf.gamma = 0x12000; rf.w = 0x13000; rf.bias = 0x17000;
    rf.fr = 0x14000; rf.lg = 0x15000; rf.ids = 0x18000; rf.wt = 0x19000; rf.count = 0x1a000; rf.status = 0x16000;
    rf.x_bytes = 5120 * 4; rf.gamma_bytes = 5120 * 4; rf.w_bytes = 136ull * 5120 * 2;
    rf.bias_bytes = 136 * 4; rf.fr_bytes = 5120 * 4; rf.lg_bytes = 136 * 4;
    rf.ids_bytes = 6 * 4; rf.wt_bytes = 6 * 4;
    rf.dim = 5120; rf.rows = 136; rf.top_k = 6; rf.slot_stride = 6; rf.w_bf16 = true;
    rf.gate_temp = 1.0f; rf.route_scale = 1.5f;
    vmling::Dispatch rfd;
    CHECK(vmds41::pack_router_fused(rf, &rfd, &why));
    CHECK(rfd.kernarg_bytes == 128 && rfd.args.size() == 128 && rfd.symbol == "vj_ds41_router_fused" &&
          rfd.object == "vj_ds41_router_fused.hsaco");
    CHECK(rfd.wg_x == 256 && rfd.grid_x == 136u * 256u && rfd.grid_y == 1 && rfd.grid_z == 1);
    CHECK(at<uint64_t>(rfd, 0) == 0x11000 && at<uint64_t>(rfd, 8) == 0x12000 && at<uint64_t>(rfd, 16) == 0x13000 &&
          at<uint64_t>(rfd, 24) == 0x17000 && at<uint64_t>(rfd, 32) == 0x14000 && at<uint64_t>(rfd, 40) == 0x15000 &&
          at<uint64_t>(rfd, 48) == 0x18000 && at<uint64_t>(rfd, 56) == 0x19000 && at<uint64_t>(rfd, 64) == 0x1a000 &&
          at<uint64_t>(rfd, 72) == 0x16000);
    CHECK(at<uint32_t>(rfd, 80) == 5120 && at<uint32_t>(rfd, 84) == 136 && at<uint32_t>(rfd, 88) == 6 &&
          at<uint32_t>(rfd, 92) == 6 && at<uint32_t>(rfd, 96) == 1);
    CHECK(at<float>(rfd, 104) == 1.0f && at<float>(rfd, 108) == 1.5f && at<float>(rfd, 112) == 0.0f);
    vmds41::RouterFusedIn rft = rf;
    rft.top_p = 0.92f; rft.min_k = 4; rft.renorm_after_top_p = 1;
    CHECK(vmds41::pack_router_fused(rft, &rfd, &why));
    CHECK(at<float>(rfd, 112) == 0.92f && at<uint32_t>(rfd, 116) == 4u && at<uint32_t>(rfd, 120) == 1u);
    vmds41::RouterFusedIn rfb = rf; rfb.w_bf16 = false; rfb.w_bytes = 136ull * 5120 * 4;
    CHECK(vmds41::pack_router_fused(rfb, &rfd, &why) && at<uint32_t>(rfd, 96) == 0);
    rfb = rf; rfb.rows = 385;
    CHECK(!vmds41::pack_router_fused(rfb, &rfd, &why));
    rfb = rf; rfb.top_k = 7;
    CHECK(!vmds41::pack_router_fused(rfb, &rfd, &why));
    rfb = rf; rfb.dim = 5136;
    CHECK(!vmds41::pack_router_fused(rfb, &rfd, &why));
    rfb = rf; rfb.count = 0;
    CHECK(!vmds41::pack_router_fused(rfb, &rfd, &why));
    rfb = rf; rfb.ids_bytes = 5 * 4;
    CHECK(!vmds41::pack_router_fused(rfb, &rfd, &why));
    vmds41::K7GuIn g;
    g.gate_img = 0x10000; g.up_img = 0x20000; g.expert_stride = 1ull << 33; g.sh_gate_img = 0x30000; g.sh_up_img = 0x40000;
    g.xq = 0x50000; g.xs = 0x51000; g.xsum = 0x52000; g.idx = 0x53000; g.eaq = 0x60000; g.eas = 0x61000; g.easum = 0x62000;
    g.xq_bytes = 4096; g.xs_bytes = 128 * 4; g.xsum_bytes = 128 * 4;
    g.eaq_bytes = 7 * 768; g.eas_bytes = 7 * 24 * 4; g.easum_bytes = 7 * 24 * 4;
    g.dim = 4096; g.inter = 768; g.q3_stride = 4096 / 32 * 12 + 4096 / 64 * 4; g.w4_stride = 4096 / 32 * 16 + 4096 / 32 * 2; g.experts = 256;
    g.swiglu_limit = 10.0f;
    vmling::Dispatch d;
    CHECK(vmds41::pack_k7_gu(g, &d, &why));
    CHECK(d.kernarg_bytes == 128 && d.args.size() == 128 && d.symbol == "vj_ds41_k7_gu" && d.object == "vj_ds41_k7_moe.hsaco");
    CHECK(d.wg_x == 512 && d.grid_x == 7u * 24u * 512u);                      // 7 slots x inter/32 work-groups of 512
    CHECK(at<uint64_t>(d, 16) == (1ull << 33) && at<uint32_t>(d, 104) == 4096 && at<uint32_t>(d, 108) == 768);
    CHECK(at<float>(d, 124) == 10.0f);                                         // swiglu_limit is the last word of the 128 B block
    vmds41::K7GuIn bad = g; bad.q3_stride -= 4;
    CHECK(!vmds41::pack_k7_gu(bad, &d, &why));
    bad = g; bad.eaq_bytes = 6 * 768;
    CHECK(!vmds41::pack_k7_gu(bad, &d, &why));
    bad = g; bad.swiglu_limit = 0.0f;
    CHECK(!vmds41::pack_k7_gu(bad, &d, &why));

    // VJ_DS41_K7_FUSE_Q=1: fused gu reads fr fp32 [dim] directly, 112 B K7GuFusedArgs, 512-thread work-group.
    vmds41::K7GuFusedIn gf;
    gf.gate_img = 0x10000; gf.up_img = 0x20000; gf.expert_stride = 1ull << 33; gf.sh_gate_img = 0x30000; gf.sh_up_img = 0x40000;
    gf.x = 0x50000; gf.idx = 0x53000; gf.eaq = 0x60000; gf.eas = 0x61000; gf.easum = 0x62000; gf.status = 0x55000;
    gf.x_bytes = 4096 * 4; gf.eaq_bytes = 7 * 768; gf.eas_bytes = 7 * 24 * 4; gf.easum_bytes = 7 * 24 * 4;
    gf.dim = 4096; gf.inter = 768; gf.q3_stride = 4096 / 32 * 12 + 4096 / 64 * 4; gf.w4_stride = 4096 / 32 * 16 + 4096 / 32 * 2; gf.experts = 256;
    gf.swiglu_limit = 10.0f;
    CHECK(vmds41::pack_k7_gu_fused(gf, &d, &why));
    CHECK(d.kernarg_bytes == 112 && d.args.size() == 112 && d.symbol == "vj_ds41_k7_gu_fused" && d.object == "vj_ds41_k7_moe.hsaco");
    CHECK(d.wg_x == 512 && d.grid_x == 7u * 24u * 512u);
    CHECK(at<uint64_t>(d, 40) == 0x50000 && at<uint32_t>(d, 88) == 4096 && at<uint32_t>(d, 92) == 768);
    CHECK(at<float>(d, 108) == 10.0f);
    const auto gu_baseline = d;
    gf.ultra = true;
    CHECK(vmds41::pack_k7_gu_fused(gf, &d, &why));
    CHECK(d.symbol == "vj_ds41_k7_gu_fused_ultra" && d.object == "vj_ds41_k7_ultra.hsaco");
    CHECK(d.args == gu_baseline.args && d.grid_x == gu_baseline.grid_x && d.wg_x == gu_baseline.wg_x);
    gf.v3 = true;
    CHECK(vmds41::pack_k7_gu_fused(gf, &d, &why));
    CHECK(d.symbol == "vj_ds41_k7_gu_v3" && d.object == "vj_ds41_k7_v3.hsaco");
    CHECK(d.args == gu_baseline.args && d.grid_x == gu_baseline.grid_x && d.wg_x == gu_baseline.wg_x);
    gf.v3 = false; gf.v2 = true;
    CHECK(vmds41::pack_k7_gu_fused(gf, &d, &why));
    CHECK(d.symbol == "vj_ds41_k7_gu_v2" && d.object == "vj_ds41_k7_v2.hsaco" && d.args == gu_baseline.args);
    auto gq = gf;
    gq.q2 = true; gq.dim = 5120; gq.x_bytes = 4*5120;
    gq.q3_stride = 1600; gq.w4_stride = 2880; gq.expert_stride = 768*1600;
    CHECK(vmds41::pack_k7_gu_fused(gq, &d, &why));
    CHECK(d.symbol == "vj_ds41_k7_gu_q2" && d.object == "vj_ds41_k7_q2_moe.hsaco");
    CHECK(d.kernarg_bytes == 112 && d.grid_x == 168u*512 && d.wg_x == 512 && at<uint32_t>(d,96) == 1600);
    gq.q3_stride = 2240;
    CHECK(!vmds41::pack_k7_gu_fused(gq, &d, &why));
    gf.v2 = false;
    vmds41::K7GuFusedIn gfb = gf; gfb.x_bytes = 4096 * 4 - 4;
    CHECK(!vmds41::pack_k7_gu_fused(gfb, &d, &why));
    gfb = gf; gfb.x = 0;
    CHECK(!vmds41::pack_k7_gu_fused(gfb, &d, &why));
    gfb = gf; gfb.eaq_bytes = 6 * 768;
    CHECK(!vmds41::pack_k7_gu_fused(gfb, &d, &why));

    vmds41::K7DownIn n;
    n.down_img = 0x70000; n.expert_stride = 1ull << 32; n.sh_down_img = 0x80000;
    n.eaq = 0x60000; n.eas = 0x61000; n.easum = 0x62000; n.idx = 0x53000; n.w = 0x54000; n.status = 0x55000;
    n.inter = 768; n.q3_stride = 768 / 32 * 12 + 768 / 64 * 4; n.w4_stride = 768 / 32 * 16 + 768 / 32 * 2; n.experts = 256;
    n.ar.n = 3; n.ar.rows = 4096; n.ar.tile_rows = 88; n.ar.epoch = 7; n.ar.me = 1;
    uint32_t epoff = 0;
    CHECK(vmds41::pack_k7_down(n, &d, &epoff, &why));
    CHECK(d.kernarg_bytes == 256 && d.symbol == "vj_ds41_k7_down" && d.wg_x == 1024 && d.grid_x == 47u * 1024u);  // ceil(4096 / 88) = 47 tiles
    CHECK(epoff == 96 + 112 && at<uint32_t>(d, epoff) == 7);                    // ArTileDesc at 96; epoch is its 5th u32 word group (offset 112)
    CHECK(at<uint64_t>(d, 224) == 0 && at<uint64_t>(d, 232) == 0 && at<uint64_t>(d, 240) == 0);  // hc_post epilogue off
    const auto down_baseline = d;
    n.ultra = true;
    CHECK(vmds41::pack_k7_down(n, &d, &epoff, &why));
    CHECK(d.symbol == "vj_ds41_k7_down_ultra" && d.object == "vj_ds41_k7_ultra.hsaco");
    CHECK(d.args == down_baseline.args && d.grid_x == down_baseline.grid_x && d.wg_x == down_baseline.wg_x);
    CHECK(epoff == 208u && at<uint32_t>(d, epoff) == 7);
    vmds41::K7DownIn nh = n;
    nh.hc = 0x90000; nh.post = 0x91000; nh.comb = 0x92000;
    nh.hc_bytes = 4ull * 4096 * 4; nh.post_bytes = 16; nh.comb_bytes = 64;
    CHECK(vmds41::pack_k7_down(nh, &d, &epoff, &why));
    CHECK(d.kernarg_bytes == 256 && at<uint64_t>(d, 224) == 0x90000 && at<uint64_t>(d, 232) == 0x91000 && at<uint64_t>(d, 240) == 0x92000);
    nh.post = 0;
    CHECK(!vmds41::pack_k7_down(nh, &d, &epoff, &why));
    nh = n; nh.hc = 0x90000; nh.post = 0x91000; nh.comb = 0x92000; nh.hc_bytes = 4ull * 4096 * 4 - 4;
    CHECK(!vmds41::pack_k7_down(nh, &d, &epoff, &why));
    vmds41::K7DownIn bd = n; bd.ar.n = 2;
    CHECK(!vmds41::pack_k7_down(bd, &d, &epoff, &why));
    bd = n; bd.ar.tile_rows = 96;
    CHECK(!vmds41::pack_k7_down(bd, &d, &epoff, &why));
    bd = n; bd.status = 0;
    CHECK(!vmds41::pack_k7_down(bd, &d, &epoff, &why));

    n.v3 = true;
    n.ar.rows = 5120; n.ar.tile_rows = 80;
    n.ar.rx = 0xa0000; n.ar.flag = 0xb0000; n.ar.out = 0xc0000;
    n.ar.reserved[0] = vmar::kArFlagFp16Wire;
    for (uint32_t peer = 0; peer < 3; ++peer) {
        n.ar.peer_rx[peer] = n.ar.rx + 0x1000 * peer;
        n.ar.peer_flag[peer] = n.ar.flag + 0x1000 * peer;
    }
    n.hc = 0x90000; n.post = 0x91000; n.comb = 0x92000;
    n.hc_bytes = 4ull * 5120 * 4; n.post_bytes = 16; n.comb_bytes = 64;
    CHECK(vmds41::pack_k7_down(n, &d, &epoff, &why));
    CHECK(d.symbol == "vj_ds41_k7_down_v3" && d.object == "vj_ds41_k7_v3.hsaco");
    CHECK(d.kernarg_bytes == 256 && d.wg_x == 512 && d.grid_x == 64u * 512u);
    CHECK(epoff == 208u && at<uint32_t>(d, epoff) == 7);
    CHECK(at<uint64_t>(d, 224) == n.hc && at<uint64_t>(d, 232) == n.post && at<uint64_t>(d, 240) == n.comb);
    bd = n; bd.ar.tile_rows = 78;  // 66 tiles would alias the 64 flag slots.
    CHECK(!vmds41::pack_k7_down(bd, &d, &epoff, &why));
    bd = n; bd.ar.reserved[1] = 5121;  // odd RX pitch would split a pair.
    CHECK(!vmds41::pack_k7_down(bd, &d, &epoff, &why));
    bd = n; bd.ar.peer_flag[2] = 0;
    CHECK(!vmds41::pack_k7_down(bd, &d, &epoff, &why));
    n.v3 = false; n.v2 = true; n.ar.tile_rows = 86;
    CHECK(vmds41::pack_k7_down(n, &d, &epoff, &why));
    CHECK(d.symbol == "vj_ds41_k7_down_v2" && d.object == "vj_ds41_k7_v2.hsaco");
    CHECK(d.kernarg_bytes == 256 && d.wg_x == 512 && d.grid_x == 60u * 512u);
    CHECK(epoff == 208u && at<uint32_t>(d, epoff) == 7 && at<uint64_t>(d, 224) == n.hc);
    auto nq = n;
    nq.q2 = true; nq.q3_stride = 240; nq.expert_stride = 5120*240;
    CHECK(vmds41::pack_k7_down(nq, &d, &epoff, &why));
    CHECK(d.symbol == "vj_ds41_k7_down_q2" && d.object == "vj_ds41_k7_q2_moe.hsaco");
    CHECK(d.kernarg_bytes == 256 && d.grid_x == 60u*512 && d.wg_x == 512 && at<uint32_t>(d,76) == 240);
    CHECK(epoff == 208u && at<uint32_t>(d, epoff) == 7 && at<uint64_t>(d, 224) == n.hc);
    nq.expert_stride = 5120*336;
    CHECK(!vmds41::pack_k7_down(nq, &d, &epoff, &why));
    bd = n; bd.eaq += 4;
    CHECK(!vmds41::pack_k7_down(bd, &d, &epoff, &why));
}

static void test_hc() {
    vmling::Dispatch d;
    std::string why;
    vmds41::HcSplitIn s;
    s.mixes = 1; s.scale = 2; s.base = 3; s.pre = 4; s.post = 5; s.comb = 6; s.mixes_bytes = 24 * 4 * 3; s.n = 3;
    CHECK(vmds41::pack_hc_split(s, &d, &why) && d.kernarg_bytes == 60 && d.grid_x == 64 && d.wg_x == 64);
    CHECK(at<uint32_t>(d, 48) == 3 && at<uint32_t>(d, 52) == 20 && at<float>(d, 56) == 1e-6f);
    s.hc = 2;
    CHECK(!vmds41::pack_hc_split(s, &d, &why));
    vmds41::HcPostIn p;
    p.f = 1; p.res = 2; p.post = 3; p.comb = 4; p.y = 5; p.n = 1; p.dim = 4096;
    p.f_bytes = 4096 * 4; p.res_bytes = p.y_bytes = 4 * 4096 * 4;
    CHECK(vmds41::pack_hc_post(p, &d, &why) && d.kernarg_bytes == 48 && d.grid_x == 16 * 256 && d.grid_y == 1);
    vmds41::HcPreIn q;
    q.x = 1; q.pre = 2; q.y = 3; q.n = 2; q.dim = 4096; q.x_bytes = 2 * 4 * 4096 * 4; q.y_bytes = 2 * 4096 * 4;
    CHECK(vmds41::pack_hc_pre(q, &d, &why) && d.kernarg_bytes == 32 && d.grid_y == 2);
    vmds41::Bf16In b;
    b.x = 1; b.y = 2; b.n = 8192; b.x_bytes = 8192 * 4; b.y_bytes = 8192 * 2;
    CHECK(vmds41::pack_bf16(b, &d, &why) && d.kernarg_bytes == 20);

    // Fused mHC dispatches: exact kernarg images / grids and fail-closed shape checks.
    vmds41::HcPreFusedIn pf;
    pf.x = 1; pf.hc_fn = 2; pf.hc_scale = 3; pf.hc_base = 4; pf.pre_in = 5; pf.norm_w = 6;
    pf.pre = 7; pf.post = 8; pf.comb = 9; pf.yq8 = 10; pf.yq8s = 11; pf.status = 12;
    pf.n = 2; pf.dim = 4096; pf.iters = 20; pf.flags = vmds41::kHcPreOutQ8;
    pf.x_bytes = 2ull * 4 * 4096 * 4; pf.pre_in_bytes = 2ull * 4 * 4;
    pf.pre_bytes = pf.post_bytes = 2ull * 4 * 4; pf.comb_bytes = 2ull * 16 * 4;
    pf.yq8_bytes = 2ull * 4096; pf.yq8s_bytes = 2ull * (4096 / 32) * 4;
    CHECK(vmds41::pack_hc_pre_fused(pf, &d, &why) && d.kernarg_bytes == 144);
    CHECK(d.symbol == "vj_ds41_hc_pre_fused" && d.object == "vj_ds41_hc_pre_fused.hsaco");
    CHECK(d.wg_x == 256 && d.grid_x == 2 * 256 && d.grid_y == 1 && d.grid_z == 1);
    CHECK(at<uint32_t>(d, 120) == 2 && at<uint32_t>(d, 124) == 4096 && at<uint32_t>(d, 128) == 20 && at<uint32_t>(d, 132) == 4);
    CHECK(at<float>(d, 136) == 1e-6f && at<float>(d, 140) == 1e-20f);
    // Decode multi-WG geometry: 24 mix rows + 1 concurrent collapse lane; fallback paths stay one WG/token.
    vmds41::HcPreFusedIn p1 = pf;
    p1.n = 1; p1.x_bytes = 4ull * 4096 * 4; p1.pre_in_bytes = 4ull * 4;
    p1.pre_bytes = p1.post_bytes = 4ull * 4; p1.comb_bytes = 16ull * 4;
    p1.yq8_bytes = 4096; p1.yq8s_bytes = (4096 / 32) * 4;
    CHECK(vmds41::pack_hc_pre_fused(p1, &d, &why) && d.grid_x == 25u * 256u);
    {  // VJ_DS41_HC_PRE_FAST=1: 193-WG split-K fast decode twin, 152 B ABI (scratch required, fail closed without).
        const char* oldv = std::getenv("VJ_DS41_HC_PRE_FAST");
        const std::string olds = oldv ? oldv : "";
        ::setenv("VJ_DS41_HC_PRE_FAST", "1", 1);
        vmds41::HcPreFusedIn f = p1;
        f.y = 0x1111; f.ybf16 = 0x2222; f.yq1 = 0x3333;  // unflagged outputs must not be exported
        CHECK(!vmds41::pack_hc_pre_fused(f, &d, &why));  // no scratch -> refused
        f.scratch = 0x9000; f.scratch_bytes = vmds41::kHcPreFastScratchBytes;
        CHECK(vmds41::pack_hc_pre_fused(f, &d, &why));
        CHECK(d.kernarg_bytes == 152 && d.args.size() == 152 && d.symbol == "vj_ds41_hc_pre_fast" &&
              d.object == "vj_ds41_hc_pre_fast.hsaco");
        CHECK(d.wg_x == 256 && d.grid_x == vmds41::kHcPreFastBlocks * 256u && d.grid_y == 1);
        CHECK(at<uint64_t>(d, 72) == 0 && at<uint64_t>(d, 80) == 0 && at<uint64_t>(d, 88) == 10 &&
              at<uint64_t>(d, 96) == 11 && at<uint64_t>(d, 104) == 0);
        CHECK(at<uint64_t>(d, 120) == 0x9000 && at<uint32_t>(d, 128) == 1 && at<uint32_t>(d, 132) == 4096 &&
              at<uint32_t>(d, 136) == 20 && at<uint32_t>(d, 140) == vmds41::kHcPreOutQ8 &&
              at<float>(d, 144) == 1e-6f && at<float>(d, 148) == 1e-20f);
        f.status = 0;  // non-decode falls back to the legacy 144 B ABI
        CHECK(vmds41::pack_hc_pre_fused(f, &d, &why) && d.kernarg_bytes == 144 &&
              d.symbol == "vj_ds41_hc_pre_fused" && d.grid_x == 256u);
        if (oldv) ::setenv("VJ_DS41_HC_PRE_FAST", olds.c_str(), 1);
        else ::unsetenv("VJ_DS41_HC_PRE_FAST");
    }
    p1.status = 0; p1.y = 0x4444; p1.ybf16 = 0x5555; p1.yq1 = 0x6666;
    CHECK(vmds41::pack_hc_pre_fused(p1, &d, &why) && d.grid_x == 256u);
    CHECK(at<uint64_t>(d, 72) == 0 && at<uint64_t>(d, 80) == 0 && at<uint64_t>(d, 104) == 0);
    p1.status = 12; p1.flags |= vmds41::kHcPreSkipMixes;
    CHECK(vmds41::pack_hc_pre_fused(p1, &d, &why) && d.grid_x == 256u);
    pf.flags |= vmds41::kHcPreOutF32;  // y was not bound -> refused
    CHECK(!vmds41::pack_hc_pre_fused(pf, &d, &why));
    pf.flags = vmds41::kHcPreOutQ8; pf.dim = 5121;
    CHECK(!vmds41::pack_hc_pre_fused(pf, &d, &why));

    vmds41::HcPostArFusedIn pa;
    pa.partial = 1; pa.rx = 2; pa.flag = 3; pa.post = 4; pa.comb = 5; pa.res = 6; pa.status = 7;
    for (uint32_t c = 0; c < 3; ++c) { pa.peer_rx[c] = 0x10 + c; pa.peer_flag[c] = 0x20 + c; }
    pa.n = 1; pa.dim = 5120; pa.tile_rows = 256; pa.splits = 1; pa.me = 1; pa.nranks = 3; pa.wire = 0; pa.epoch = 7;
    pa.partial_bytes = 5120ull * 4; pa.post_bytes = 16; pa.comb_bytes = 64; pa.res_bytes = 4ull * 5120 * 4;
    uint32_t eoff = 0;
    CHECK(vmds41::pack_hc_post_ar_fused(pa, &d, &eoff, &why));
    CHECK(d.kernarg_bytes == 168 && eoff == 160 && at<uint32_t>(d, 160) == 7);
    CHECK(d.symbol == "vj_ds41_hc_post_ar_fused" && d.object == "vj_ds41_hc_post_ar_fused.hsaco");
    CHECK(d.wg_x == 256 && d.grid_x == 20 * 256 && d.grid_y == 1 && at<uint32_t>(d, 144) == 1 &&
          at<uint32_t>(d, 148) == 3 && at<uint64_t>(d, 16) == 0x10 && at<uint64_t>(d, 48) == 0x20 &&
          at<uint64_t>(d, 64) == 0x22);
    pa.epoch = 0;
    CHECK(!vmds41::pack_hc_post_ar_fused(pa, &d, &eoff, &why));
    pa.epoch = 1; pa.tile_rows = 64;  // 5120 / 64 = 80 tiles > 40
    CHECK(!vmds41::pack_hc_post_ar_fused(pa, &d, &eoff, &why));

    // Fused Attn->FFN boundary dispatch: 256 B HcBoundaryArgs, 25 WGs (20 tiles + 5 extra for mix/collapse), epoch offset 236.
    vmds41::HcBoundaryIn pb;
    pb.partial = 1; pb.rx = 2; pb.flag = 3; pb.ar_post = 4; pb.ar_comb = 5; pb.hc = 6;
    for (uint32_t c = 0; c < 3; ++c) { pb.peer_rx[c] = 0x30 + c; pb.peer_flag[c] = 0x40 + c; }
    pb.hc_fn = 7; pb.hc_scale = 8; pb.hc_base = 9; pb.pre_in = 10; pb.norm_w = 11;
    pb.pre_out = 12; pb.post_out = 13; pb.comb_out = 14; pb.y = 15; pb.scratch = 16; pb.status = 17;
    pb.dim = 5120; pb.tile_rows = 256; pb.me = 2; pb.nranks = 3; pb.wire = 0;
    pb.flags = vmds41::kHcPreOutF32; pb.epoch = 9; pb.iters = 20;
    pb.partial_bytes = 5120ull * 4; pb.ar_post_bytes = 16; pb.ar_comb_bytes = 64; pb.hc_bytes = 4ull * 5120 * 4;
    pb.pre_in_bytes = 16; pb.pre_out_bytes = 16; pb.post_out_bytes = 16; pb.comb_out_bytes = 64;
    pb.y_bytes = 5120ull * 4;
    CHECK(vmds41::pack_hc_boundary_fused(pb, &d, &eoff, &why));
    CHECK(d.kernarg_bytes == 256 && eoff == 236 && at<uint32_t>(d, 236) == 9);
    CHECK(d.symbol == "vj_ds41_hc_boundary_fused" && d.object == "vj_ds41_hc_boundary_fused.hsaco");
    CHECK(d.wg_x == 256 && d.grid_x == 25u * 256u && d.grid_y == 1 && d.grid_z == 1);
    CHECK(at<uint32_t>(d, 220) == 256 && at<uint32_t>(d, 224) == 2 && at<uint32_t>(d, 228) == 3 &&
          at<uint64_t>(d, 16) == 0x30 && at<uint64_t>(d, 48) == 0x40 && at<uint64_t>(d, 72) == 4 &&
          at<uint64_t>(d, 88) == 6 && at<uint64_t>(d, 120) == 10 && at<uint64_t>(d, 136) == 12 &&
          at<uint64_t>(d, 160) == 15 && at<uint64_t>(d, 200) == 16);
    vmds41::HcBoundaryIn qb = pb;
    qb.flags = vmds41::kHcPreOutQ8; qb.yq8 = 20; qb.yq8s = 21; qb.yq8_bytes = 5120; qb.yq8s_bytes = (5120 / 32) * 4;
    CHECK(vmds41::pack_hc_boundary_fused(qb, &d, &eoff, &why) && at<uint32_t>(d, 232) == vmds41::kHcPreOutQ8);
    qb.flags = vmds41::kHcPreOutF32 | vmds41::kHcPreOutBf16;  // bf16 not bound -> refused
    qb.ybf16_bytes = 5120ull * 2;
    CHECK(!vmds41::pack_hc_boundary_fused(qb, &d, &eoff, &why));
    qb = pb; qb.epoch = 0;
    CHECK(!vmds41::pack_hc_boundary_fused(qb, &d, &eoff, &why));
    qb = pb; qb.tile_rows = 64;  // 80 tiles > 40
    CHECK(!vmds41::pack_hc_boundary_fused(qb, &d, &eoff, &why));
    qb = pb; qb.scratch = 0;
    CHECK(!vmds41::pack_hc_boundary_fused(qb, &d, &eoff, &why));
    qb = pb; qb.wire = 1; qb.partial_bytes = 5120ull * 2;
    CHECK(vmds41::pack_hc_boundary_fused(qb, &d, &eoff, &why) &&
          (at<uint32_t>(d, 232) & vjds41spec::kHcBoundaryWireF16) != 0u);

    // Fused FFN->Attn boundary dispatch: two launch shapes behind one plan tag.
    //  * generic: HcBoundaryArgs path, Q8 image only, 25 WGs of 256, epoch offset 236.
    //  * k7: K7AttnBoundaryArgs 256 B, 59 tiles x 1024, epoch offset 224, static peer table.
    vmds41::HcAttnBoundaryIn ab = {};
    ab.partial = 1; ab.rx = 2; ab.flag = 3; ab.ar_post = 4; ab.ar_comb = 5; ab.hc = 6;
    for (uint32_t c = 0; c < 3; ++c) { ab.peer_rx[c] = 0x30 + c; ab.peer_flag[c] = 0x40 + c; }
    ab.hc_fn = 7; ab.hc_scale = 8; ab.hc_base = 9; ab.pre_in = 10; ab.norm_w = 11;
    ab.pre_out = 12; ab.post_out = 13; ab.comb_out = 14; ab.yq8 = 15; ab.yq8s = 16;
    ab.scratch = 17; ab.status = 18;
    ab.dim = 5120; ab.tile_rows = 256; ab.me = 2; ab.nranks = 3; ab.flags = vmds41::kHcPreOutQ8;
    ab.epoch = 9; ab.iters = 20;
    ab.partial_bytes = 5120ull * 4; ab.ar_post_bytes = 16; ab.ar_comb_bytes = 64; ab.hc_bytes = 4ull * 5120 * 4;
    ab.pre_in_bytes = 16; ab.pre_out_bytes = 16; ab.post_out_bytes = 16; ab.comb_out_bytes = 64;
    ab.yq8_bytes = 5120; ab.yq8s_bytes = (5120 / 32) * 4;
    CHECK(vmds41::pack_hc_attn_boundary_fused(ab, &d, &eoff, &why));
    CHECK(d.kernarg_bytes == 256 && eoff == 236 && at<uint32_t>(d, 236) == 9);
    CHECK(d.symbol == "vj_ds41_hc_boundary_fused" && d.object == "vj_ds41_hc_boundary_fused.hsaco");
    CHECK(d.wg_x == 256 && d.grid_x == 25u * 256u && d.grid_y == 1 && d.grid_z == 1);
    CHECK(at<uint32_t>(d, 232) == vmds41::kHcPreOutQ8);
    vmds41::HcAttnBoundaryIn ag = ab; ag.flags = vmds41::kHcPreOutF32; ag.yq8 = 0;
    CHECK(!vmds41::pack_hc_attn_boundary_fused(ag, &d, &eoff, &why));
    ag = ab; ag.epoch = 0;
    CHECK(!vmds41::pack_hc_attn_boundary_fused(ag, &d, &eoff, &why));
    ag = ab; ag.yq8_bytes = 5119;
    CHECK(!vmds41::pack_hc_attn_boundary_fused(ag, &d, &eoff, &why));
    vmds41::HcAttnBoundaryIn ak = ab;
    ak.k7 = true; ak.partial = 0x50; ak.dim = 5120; ak.tile_rows = 88;
    ak.down_img = 0x70000; ak.expert_stride = 1ull << 32; ak.sh_down_img = 0x80000;
    ak.eaq = 0x60000; ak.eas = 0x61000; ak.easum = 0x62000; ak.idx = 0x53000; ak.w = 0x54000;
    ak.eaq_bytes = 7 * 768; ak.eas_bytes = 7 * 24 * 4; ak.easum_bytes = 7 * 24 * 4;
    ak.inter = 768; ak.q3_stride = 768 / 32 * 12 + 768 / 64 * 4; ak.w4_stride = 768 / 32 * 16 + 768 / 32 * 2;
    ak.experts = 256; ak.peer_tbl = 0x90000; ak.status = 0x91000; ak.me = 1;
    CHECK(vmds41::pack_hc_attn_boundary_fused(ak, &d, &eoff, &why));
    CHECK(d.kernarg_bytes == 256 && eoff == 224 && at<uint32_t>(d, 224) == 9);
    CHECK(d.symbol == "vj_ds41_hc_attn_boundary_fused" && d.object == "vj_ds41_hc_attn_boundary_fused.hsaco");
    CHECK(d.wg_x == 1024 && d.grid_x == 59u * 1024u && d.grid_y == 1 && d.grid_z == 1);
    CHECK(at<uint64_t>(d, 72) == 0x50 && at<uint64_t>(d, 80) == 0x90000 && at<uint64_t>(d, 104) == ak.ar_comb &&
          at<uint32_t>(d, 200) == 768 && at<uint32_t>(d, 228) == 88 && at<uint32_t>(d, 232) == 5120 &&
          at<uint32_t>(d, 240) == vmds41::kHcPreOutQ8);
    vmds41::HcAttnBoundaryIn bk = ak; bk.peer_tbl = 0;
    CHECK(!vmds41::pack_hc_attn_boundary_fused(bk, &d, &eoff, &why));
    bk = ak; bk.tile_rows = 88; bk.dim = 1024;  // 12 tiles < 25 phase-2 WGs
    CHECK(!vmds41::pack_hc_attn_boundary_fused(bk, &d, &eoff, &why));
    bk = ak; bk.nranks = 2;
    CHECK(!vmds41::pack_hc_attn_boundary_fused(bk, &d, &eoff, &why));
    bk = ak; bk.hc_bytes = 4ull * 5120 * 4 - 4;
    CHECK(!vmds41::pack_hc_attn_boundary_fused(bk, &d, &eoff, &why));
    bk = ak; bk.partial_bytes -= sizeof(float);
    CHECK(!vmds41::pack_hc_attn_boundary_fused(bk, &d, &eoff, &why));
    bk = ak; bk.ar_comb = 0;
    CHECK(!vmds41::pack_hc_attn_boundary_fused(bk, &d, &eoff, &why));
    bk = ak; bk.inter = 4096 + 32;
    CHECK(!vmds41::pack_hc_attn_boundary_fused(bk, &d, &eoff, &why));
}

// double-precision transcription of kernel.py hc_split_sinkhorn_kernel
static void ref_hc(const double* m, const double* sc, const double* bs, double eps, int iters, double* pre, double* post, double* c) {
    for (int j = 0; j < 4; ++j) pre[j] = 1.0 / (1.0 + std::exp(-(m[j] * sc[0] + bs[j]))) + eps;
    for (int j = 0; j < 4; ++j) post[j] = 2.0 / (1.0 + std::exp(-(m[j + 4] * sc[1] + bs[j + 4])));
    for (int i = 0; i < 16; ++i) c[i] = m[8 + i] * sc[2] + bs[8 + i];
    for (int j = 0; j < 4; ++j) {
        double mx = c[j * 4], s = 0;
        for (int k = 1; k < 4; ++k) mx = std::fmax(mx, c[j * 4 + k]);
        for (int k = 0; k < 4; ++k) { c[j * 4 + k] = std::exp(c[j * 4 + k] - mx); s += c[j * 4 + k]; }
        for (int k = 0; k < 4; ++k) c[j * 4 + k] = c[j * 4 + k] / s + eps;
    }
    for (int k = 0; k < 4; ++k) { double s = 0; for (int j = 0; j < 4; ++j) s += c[j * 4 + k]; for (int j = 0; j < 4; ++j) c[j * 4 + k] /= (s + eps); }
    for (int it = 0; it < iters - 1; ++it) {
        for (int j = 0; j < 4; ++j) { double s = 0; for (int k = 0; k < 4; ++k) s += c[j * 4 + k]; for (int k = 0; k < 4; ++k) c[j * 4 + k] /= (s + eps); }
        for (int k = 0; k < 4; ++k) { double s = 0; for (int j = 0; j < 4; ++j) s += c[j * 4 + k]; for (int j = 0; j < 4; ++j) c[j * 4 + k] /= (s + eps); }
    }
}

static void test_hc_math() {
    unsigned st = 12345;
    const auto rnd = [&]() { st = st * 1664525u + 1013904223u; return (static_cast<int>(st >> 9) / 4194304.0f) - 1.0f; };
    float worst = 0, worst_ds = 0, worst_col = 0;
    for (int trial = 0; trial < 200; ++trial) {
        float m[24], base[24], sc[3] = {0.7f, 0.9f, 1.3f};
        double dm[24], db[24], ds[3] = {0.7f, 0.9f, 1.3f};
        for (int i = 0; i < 24; ++i) { m[i] = rnd() * 3; base[i] = rnd(); dm[i] = m[i]; db[i] = base[i]; }
        float pre[4], post[4], comb[16];
        double rpre[4], rpost[4], rc[16];
        vj_ds41::hc_split_sinkhorn(m, sc, base, pre, post, comb, 20, 1e-6f);
        ref_hc(dm, ds, db, 1e-6, 20, rpre, rpost, rc);
        for (int i = 0; i < 4; ++i) { worst = std::fmax(worst, std::fabs(pre[i] - rpre[i])); worst = std::fmax(worst, std::fabs(post[i] - rpost[i])); }
        for (int i = 0; i < 16; ++i) worst = std::fmax(worst, std::fabs(comb[i] - rc[i]));
        // the iteration ends on a column step: columns sum to 1 (to eps); rows only approach 1 (20 iterations)
        for (int k = 0; k < 4; ++k) { float s = 0; for (int j = 0; j < 4; ++j) s += comb[j * 4 + k]; worst_col = std::fmax(worst_col, std::fabs(s - 1.0f)); }
        for (int j = 0; j < 4; ++j) { float s = 0; for (int k = 0; k < 4; ++k) s += comb[j * 4 + k]; worst_ds = std::fmax(worst_ds, std::fabs(s - 1.0f)); }
    }
    std::printf("hc math: max |float - double ref| = %.3g, column-sum residual = %.3g, row-sum residual = %.3g\n", worst, worst_col, worst_ds);
    CHECK(worst < 2e-5f);
    CHECK(worst_col < 1e-5f);
    CHECK(worst_ds < 5e-2f);
}

// the device macro in vj_moe_dot8.hip (min / med3 form) against vj_router_math.h vj_swiglu_apply, limit 10
static void test_swiglu_clamp() {
    unsigned st = 99;
    const auto rnd = [&]() { st = st * 1664525u + 1013904223u; return (static_cast<int>(st >> 9) / 4194304.0f) - 1.0f; };
    float worst = 0;
    for (int i = 0; i < 100000; ++i) {
        const float g = rnd() * 30.0f, u = rnd() * 30.0f, L = 10.0f;
        const float gm = std::fmin(g, L), um = std::fmin(std::fmax(u, -L), L);
        const float mine = (gm / (1.0f + std::exp(-gm))) * um;
        const float ref = vj_swiglu_apply(g, u, L);
        worst = std::fmax(worst, std::fabs(mine - ref) / (1.0f + std::fabs(ref)));
    }
    std::printf("swiglu clamp: max rel diff vs vj_swiglu_apply = %.3g\n", worst);
    CHECK(worst < 1e-5f);
    float g = 25.0f, u = -25.0f;
    vj_swiglu_clamp(g, u, 10.0f);
    CHECK(g == 10.0f && u == -10.0f);
    g = -25.0f; u = 25.0f;
    vj_swiglu_clamp(g, u, 10.0f);
    CHECK(g == -25.0f && u == 10.0f);  // the gate has no lower bound
}

static void test_wo_a_ring_cand() {
    vmling::Dispatch d;
    std::string why;
    vmds41::WoAIn w;
    w.o = 1; w.wo_a = 2; w.out = 3; w.m = 1; w.groups = 8; w.R = 1024; w.dg = 4096 * 2 / 8 * 0 + 4096;  // heads * 512 / 8 = 4096 for 64 heads
    w.o_stride = 8 * 4096; w.o_bytes = w.o_stride * 2ull; w.wo_a_bytes = 8ull * 1024 * 4096 * 2; w.out_bytes = 8ull * 1024 * 4;
    CHECK(vmds41::pack_wo_a(w, &d, &why));
    CHECK(d.kernarg_bytes == 48 && d.symbol == "_ZN7vjdelta17olora_wo_a_kernelILi1EEEvPKtS2_Pvjjjjjj" && d.object == "vj_mla_olora_mt1.hsaco");
    CHECK(d.grid_x == 256 * 256 && d.grid_y == 8 && d.grid_z == 1);  // ceil(R / 4) workgroups x groups
    CHECK(at<uint32_t>(d, 24) == 1 && at<uint32_t>(d, 28) == 1024 && at<uint32_t>(d, 32) == 4096 && at<uint32_t>(d, 44) == 3u);
    w.m = 3;
    w.o_bytes = (2ull * w.o_stride + 8ull * 4096) * 2; w.out_bytes = 3ull * 8 * 1024 * 4;
    CHECK(vmds41::pack_wo_a(w, &d, &why) && d.object == "vj_mla_olora_mt4.hsaco");
    w.m = 9;  // MT=8 token columns with grid.z = ceil(9 / 8) = 2 (batched prefill path)
    w.o_bytes = (8ull * w.o_stride + 8ull * 4096) * 2; w.out_bytes = 9ull * 8 * 1024 * 4;
    CHECK(vmds41::pack_wo_a(w, &d, &why) && d.object == "vj_mla_olora_mt8.hsaco" && d.grid_z == 2);
    w.m = 0;
    CHECK(!vmds41::pack_wo_a(w, &d, &why));
    w.m = 1; w.wo_a_bytes = 8ull * 1024 * 4096;  // an 8-bit image must be refused, not silently misread
    CHECK(!vmds41::pack_wo_a(w, &d, &why) && why.find("bf16") != std::string::npos);
    // native FP8 image: E4M3 codes ++ UE8M0 32x32 grid, its own object / symbol, same 48 B kernarg block
    w.fp8 = true;
    CHECK(vmds41::woa_fp8_image_bytes(8, 1024, 4096) == 8ull * 1024 * 4096 + 256ull * 128);
    w.wo_a_bytes = vmds41::woa_fp8_image_bytes(8, 1024, 4096);
    CHECK(vmds41::pack_wo_a(w, &d, &why));
    CHECK(d.kernarg_bytes == 48 && d.symbol == "_ZN7vjdelta21olora_wo_a_fp8_kernelILi1EEEvPKtPKhPvjjjjjj" && d.object == "vj_mla_olora_fp8_mt1.hsaco");
    CHECK(d.grid_x == 64 * 256 && d.grid_y == 8 && d.grid_z == 1 && at<uint64_t>(d, 8) == 2);  // 16 rows/WG for MT=1
    w.m = 3; w.o_bytes = (2ull * w.o_stride + 8ull * 4096) * 2; w.out_bytes = 3ull * 8 * 1024 * 4;
    CHECK(vmds41::pack_wo_a(w, &d, &why) && d.object == "vj_mla_olora_fp8_mt4.hsaco");
    w.m = 1; w.wo_a_bytes -= 1;  // codes without the whole grid: refused
    CHECK(!vmds41::pack_wo_a(w, &d, &why) && why.find("FP8") != std::string::npos);
    // VJ_DS41_WOA_37V=1 (default 0): opt-in 37V persistent-row 240-WG MT=1 kernel, same 48 B kernarg block
    w.wo_a_bytes = vmds41::woa_fp8_image_bytes(8, 1024, 4096);
    const char* old37 = std::getenv("VJ_DS41_WOA_37V");
    const std::string old37s = old37 ? old37 : "";
    ::setenv("VJ_DS41_WOA_37V", "1", 1);
    CHECK(vmds41::pack_wo_a(w, &d, &why));
    CHECK(d.kernarg_bytes == 48 && d.symbol == "_ZN7vjdelta25olora_wo_a_fp8_37v_kernelEPKtPKhPvjjjjjj" &&
          d.object == "vj_mla_olora_fp8_mt1.hsaco");
    CHECK(d.grid_x == 30 * 256 && d.grid_y == 8 && d.grid_z == 1 && at<uint64_t>(d, 8) == 2);  // 30 x 8 = 240 WGs
    ::setenv("VJ_DS41_WOA_37V", "0", 1);
    CHECK(vmds41::pack_wo_a(w, &d, &why));
    CHECK(d.symbol == "_ZN7vjdelta21olora_wo_a_fp8_kernelILi1EEEvPKtPKhPvjjjjjj" && d.grid_x == 64 * 256);
    if (old37) ::setenv("VJ_DS41_WOA_37V", old37s.c_str(), 1);
    else ::unsetenv("VJ_DS41_WOA_37V");
    // VJ_DS41_WOA_W4=1 (default 0): native two-plane VJ_Q4_DOT8 image, non-template olora_wo_a_w4_kernel object.
    w.fp8 = false; w.w4 = true;
    CHECK(vmds41::woa_w4_image_bytes(8, 1024, 4096) == 8ull * 1024 * (4096 / 2) + 8ull * 1024 * (4096 / 32) * 2);
    w.wo_a_bytes = vmds41::woa_w4_image_bytes(8, 1024, 4096);
    CHECK(vmds41::pack_wo_a(w, &d, &why));
    CHECK(d.kernarg_bytes == 48 && d.symbol == "_ZN7vjdelta20olora_wo_a_w4_kernelEPKtPKhPvjjjjjj" &&
          d.object == "vj_mla_olora_w4.hsaco");
    CHECK(d.grid_x == (1024u / 16u) * 256u && d.grid_y == 8 && d.grid_z == 1);
    CHECK(at<uint64_t>(d, 8) == 2 && at<uint32_t>(d, 24) == 1 && at<uint32_t>(d, 28) == 1024 && at<uint32_t>(d, 32) == 4096);
    w.m = 3; w.o_bytes = (2ull * w.o_stride + 8ull * 4096) * 2; w.out_bytes = 3ull * 8 * 1024 * 4;
    CHECK(vmds41::pack_wo_a(w, &d, &why) && d.object == "vj_mla_olora_w4.hsaco" && d.grid_z == 3);
    w.m = 1; w.wo_a_bytes -= 1;
    CHECK(!vmds41::pack_wo_a(w, &d, &why) && why.find("W4") != std::string::npos);
    w.w4 = false; w.fp8 = false;

    // trunk GEMV design B: 64 B TrunkGemvBArgs, grid = min(ceil(rows / 8), 360) work-groups of 256
    {
        vmds41::TrunkGemvIn t;
        t.w = 0x1000; t.ws = 0x2000; t.x = 0x3000; t.xs = 0x4000; t.y = 0x5000;
        t.rows = 32768; t.cols = 1280; t.fmt = vmds41::kTrunkW4A4;
        t.x_bytes = 1280 / 2; t.xs_bytes = 40ull * 8; t.y_bytes = 32768ull * 4;
        CHECK(vmds41::pack_trunk_gemv(t, &d, &why));
        CHECK(d.kernarg_bytes == 64 && d.args.size() == 64 && d.symbol == "vj_ds41_trunk_gemv_b" && d.object == "vj_ds41_trunk_gemv_b.hsaco");
        CHECK(d.wg_x == 256 && d.grid_x == 360u * 256 && d.grid_y == 1 && d.grid_z == 1);
        CHECK(at<uint64_t>(d, 0) == 0x1000 && at<uint64_t>(d, 8) == 0x2000 && at<uint64_t>(d, 16) == 0x3000 &&
              at<uint64_t>(d, 24) == 0x4000 && at<uint64_t>(d, 32) == 0x5000);
        CHECK(at<uint32_t>(d, 40) == 32768 && at<uint32_t>(d, 44) == 1280 && at<uint32_t>(d, 48) == 0 && at<uint32_t>(d, 52) == 0);
        t.rows = 512; t.cols = 5120; t.fmt = vmds41::kTrunkQ8; t.x_bytes = 5120; t.xs_bytes = 160ull * 4; t.y_bytes = 512ull * 4;
        CHECK(vmds41::pack_trunk_gemv(t, &d, &why) && d.grid_x == 64u * 256 && at<uint32_t>(d, 48) == 1);
        t.xs_bytes = 160ull * 4 - 1;  // fewer than one scale per 32 columns
        CHECK(!vmds41::pack_trunk_gemv(t, &d, &why));
        t.xs_bytes = 160ull * 4; t.cols = 5121;
        CHECK(!vmds41::pack_trunk_gemv(t, &d, &why));
        t.cols = 5120; t.y_bytes = 512ull * 4 - 1;
        CHECK(!vmds41::pack_trunk_gemv(t, &d, &why));
        // VJ_DS41_FUSE_WO_Q=1: x is raw fp32 [cols], xs unused, flags carries kTrunkFuseQ.
        t.y_bytes = 512ull * 4; t.fuse_q = true; t.xs = 0; t.xs_bytes = 0;
        t.x_bytes = 5120ull * 4;
        CHECK(vmds41::pack_trunk_gemv(t, &d, &why) && at<uint32_t>(d, 52) == vmds41::kTrunkFuseQ && at<uint64_t>(d, 24) == 0);
        t.x_bytes = 5120ull * 4 - 4;
        CHECK(!vmds41::pack_trunk_gemv(t, &d, &why));
    }
    // fused wq_a + wkv dual-output Q8 trunk GEMV: 96 B TrunkGemvDualArgs, grid = (grid_a + grid_b) WGs of 256
    {
        vmds41::TrunkGemvDualIn t;
        t.w_a = 0x1100; t.ws_a = 0x2100; t.w_b = 0x3100; t.ws_b = 0x4100;
        t.x = 0x5100; t.xs = 0x6100; t.y_a = 0x7100; t.y_b = 0x8100;
        t.rows_a = 1280; t.rows_b = 512; t.cols = 5120; t.fmt = vmds41::kTrunkQ8;
        t.x_bytes = 5120; t.xs_bytes = 160ull * 4; t.y_a_bytes = 1280ull * 4; t.y_b_bytes = 512ull * 4;
        CHECK(vmds41::pack_trunk_gemv_dual(t, &d, &why));
        CHECK(d.kernarg_bytes == 96 && d.args.size() == 96 && d.symbol == "vj_ds41_trunk_gemv_dual" &&
              d.object == "vj_ds41_trunk_gemv_b.hsaco");
        CHECK(d.wg_x == 256 && d.grid_x == (160u + 64u) * 256u && d.grid_y == 1 && d.grid_z == 1);
        CHECK(at<uint64_t>(d, 0) == 0x1100 && at<uint64_t>(d, 8) == 0x2100 && at<uint64_t>(d, 16) == 0x3100 &&
              at<uint64_t>(d, 24) == 0x4100 && at<uint64_t>(d, 32) == 0x5100 && at<uint64_t>(d, 40) == 0x6100 &&
              at<uint64_t>(d, 48) == 0x7100 && at<uint64_t>(d, 56) == 0x8100);
        CHECK(at<uint32_t>(d, 64) == 1280 && at<uint32_t>(d, 68) == 512 && at<uint32_t>(d, 72) == 5120 &&
              at<uint32_t>(d, 76) == 160 && at<uint32_t>(d, 80) == 64 && at<uint32_t>(d, 84) == 0 && at<uint64_t>(d, 88) == 0);
        // VJ_DS41_QKV_W4 / VJ_DS41_TRUNK_ALL_W4: both projections may use the VJ_Q4_DOT8 W4A8 planes with the
        // same shared int8 activation image; flags carries kW4A8 so the dual kernel selects the W4A8 dot.
        t.fmt = vmds41::kTrunkW4A8;
        CHECK(vmds41::pack_trunk_gemv_dual(t, &d, &why));
        CHECK(d.kernarg_bytes == 96 && d.args.size() == 96 && at<uint32_t>(d, 84) == vmds41::kTrunkW4A8);
        t.fmt = vmds41::kTrunkW4A4;  // shared-activation dual kernel supports Q8 and W4A8 only
        CHECK(!vmds41::pack_trunk_gemv_dual(t, &d, &why));
        t.fmt = vmds41::kTrunkQ8; t.xs_bytes = 160ull * 4 - 1;
        CHECK(!vmds41::pack_trunk_gemv_dual(t, &d, &why));
        t.xs_bytes = 160ull * 4; t.y_b_bytes = 512ull * 4 - 1;
        CHECK(!vmds41::pack_trunk_gemv_dual(t, &d, &why));
        t.y_b_bytes = 512ull * 4; t.cols = 5121;
        CHECK(!vmds41::pack_trunk_gemv_dual(t, &d, &why));
    }
    // fast standalone DS41 straight LM head (VJ_DS41_FAST_HEAD=1): 160 B HeadArgs, grid = min(ceil(rows/8), 360)
    {
        vmds41::HeadIn h;
        h.x = 0x1000; h.gamma = 0x2000; h.w = 0x3000; h.ws = 0x4000; h.part = 0x5000;
        h.out_next = 0x6000; h.status = 0x6100; h.bar = 0x6200;
        for (uint32_t c = 0; c < 3u; ++c) { h.peer_pair[c] = 0x7000 + c * 0x100; h.peer_flag[c] = 0x8000 + c * 0x40; }
        h.x_bytes = 5120 * 4; h.part_bytes = 360 * 8;
        h.rows = 43104; h.row0 = 43104; h.dim = 5120; h.me = 1; h.tp_n = 3; h.epoch = 7; h.eps = 1e-20f;
        CHECK(vmds41::pack_head(h, &d, &why));
        CHECK(d.kernarg_bytes == sizeof(vjds41spec::HeadArgs) && d.args.size() == 160 && d.symbol == "vj_ds41_head" &&
              d.object == "vj_ds41_head.hsaco");
        CHECK(d.wg_x == 256 && d.grid_x == 360u * 256u && d.grid_y == 1 && d.grid_z == 1);
        CHECK(at<uint64_t>(d, 0) == 0x1000 && at<uint64_t>(d, 8) == 0x2000 && at<uint64_t>(d, 16) == 0x3000 &&
              at<uint64_t>(d, 24) == 0x4000 && at<uint64_t>(d, 32) == 0x5000 && at<uint64_t>(d, 40) == 0x6000 &&
              at<uint64_t>(d, 48) == 0x6100 && at<uint64_t>(d, 56) == 0x6200);
        CHECK(at<uint64_t>(d, 64) == 0x7000 && at<uint64_t>(d, 96) == 0x8000 && at<uint64_t>(d, 104) == 0x8040);
        CHECK(at<uint32_t>(d, 128) == 43104 && at<uint32_t>(d, 132) == 43104 && at<uint32_t>(d, 136) == 5120 &&
              at<uint32_t>(d, 140) == 1 && at<uint32_t>(d, 144) == 3 && at<uint32_t>(d, 148) == 7);
        CHECK(at<float>(d, 152) == 1e-20f);
        vmds41::HeadIn h1 = h; h1.rows = 37; h1.part_bytes = 5 * 8; h1.tp_n = 1; h1.me = 0;
        CHECK(vmds41::pack_head(h1, &d, &why) && d.grid_x == 5u * 256u);
        vmds41::HeadIn bad = h; bad.dim = 5121; CHECK(!vmds41::pack_head(bad, &d, &why));
        bad = h; bad.part_bytes = 359 * 8; CHECK(!vmds41::pack_head(bad, &d, &why));
        bad = h; bad.tp_n = 0; CHECK(!vmds41::pack_head(bad, &d, &why));
        bad = h; bad.peer_pair[2] = 0; CHECK(!vmds41::pack_head(bad, &d, &why));
        bad = h; bad.epoch = 0; CHECK(!vmds41::pack_head(bad, &d, &why));
        bad = h; bad.x_bytes = 5120 * 4 - 1; CHECK(!vmds41::pack_head(bad, &d, &why));
        // VJ_DS41_DSPARK_HEAD_Q2=1: same 160 B HeadArgs ABI, Q2 kernel object; dim must be a multiple of 64.
        CHECK(vmds41::pack_head_q2(h, &d, &why));
        CHECK(d.kernarg_bytes == sizeof(vjds41spec::HeadArgs) && d.args.size() == 160 &&
              d.symbol == "vj_ds41_head_q2" && d.object == "vj_ds41_head_q2.hsaco");
        CHECK(d.wg_x == 256 && d.grid_x == 360u * 256u && d.grid_y == 1 && d.grid_z == 1);
        vmds41::HeadIn hq2 = h; hq2.dim = 96;  // 32-aligned but not group-64 aligned: refused
        CHECK(!vmds41::pack_head_q2(hq2, &d, &why) && why.find("64") != std::string::npos);
        hq2 = h; hq2.part_bytes = 359 * 8; CHECK(!vmds41::pack_head_q2(hq2, &d, &why));
        hq2 = h; hq2.tp_n = 0; CHECK(!vmds41::pack_head_q2(hq2, &d, &why));
        hq2 = h; hq2.epoch = 0; CHECK(!vmds41::pack_head_q2(hq2, &d, &why));
        // VJ_DS41_HEAD_Q2_SCREEN=1 stage 1: 208 B HeadQ2ScreenArgs, sharded VJ_Q2_DOT8 screen over M positions.
        vmds41::HeadQ2ScreenIn sc;
        sc.x = 0x1000; sc.gamma = 0x2000; sc.w = 0x3000; sc.ws = 0x4000; sc.logits = 0x5000; sc.cand = 0x6000;
        sc.bar = 0x7000; sc.status = 0x7100;
        sc.x_bytes = 4ull * 4ull * 5120ull; sc.logits_bytes = 4ull * 6ull * 43104ull * 4ull;
        sc.cand_bytes = 6ull * 256ull * 8ull;
        sc.rows = 43104; sc.row0 = 43104; sc.dim = 5120; sc.me = 1; sc.tp_n = 3; sc.epoch = 9; sc.M = 4; sc.eps = 1e-20f;
        for (uint32_t c = 0; c < 3u; ++c) {
            sc.peer_cand[c] = 0x100000 + c * 0x400000; sc.peer_rx[c] = 0x200000 + c * 0x400000;
            sc.peer_flag[c] = 0x9000 + c * 0x100;
        }
        CHECK(vmds41::pack_head_q2_screen(sc, &d, &why));
        CHECK(d.kernarg_bytes == sizeof(vjds41spec::HeadQ2ScreenArgs) && d.args.size() == 208 &&
              d.symbol == "vj_ds41_head_q2_screen" && d.object == "vj_ds41_head_q2.hsaco");
        CHECK(d.wg_x == 256 && d.grid_x == 360u * 256u && d.grid_y == 1 && d.grid_z == 1);
        CHECK(at<uint64_t>(d, 0) == 0x1000 && at<uint64_t>(d, 32) == 0x5000 && at<uint64_t>(d, 40) == 0x6000 &&
              at<uint64_t>(d, 48) == 0x7000 && at<uint64_t>(d, 56) == 0x7100);
        CHECK(at<uint64_t>(d, 64) == 0x100000 && at<uint64_t>(d, 96) == 0x200000 && at<uint64_t>(d, 128) == 0x9000);
        CHECK(at<uint32_t>(d, 160) == 43104 && at<uint32_t>(d, 164) == 43104 && at<uint32_t>(d, 168) == 5120 &&
              at<uint32_t>(d, 172) == 1 && at<uint32_t>(d, 176) == 3 && at<uint32_t>(d, 180) == 9 &&
              at<uint32_t>(d, 184) == 4 && at<float>(d, 192) == 1e-20f);
        { auto bad = sc; bad.dim = 96; CHECK(!vmds41::pack_head_q2_screen(bad, &d, &why)); }
        { auto bad = sc; bad.rows = 255; CHECK(!vmds41::pack_head_q2_screen(bad, &d, &why)); }
        { auto bad = sc; bad.M = 7; CHECK(!vmds41::pack_head_q2_screen(bad, &d, &why)); }
        { auto bad = sc; bad.peer_cand[2] = 0; CHECK(!vmds41::pack_head_q2_screen(bad, &d, &why)); }
        { auto bad = sc; bad.cand_bytes = 1; CHECK(!vmds41::pack_head_q2_screen(bad, &d, &why)); }
        // VJ_DS41_HEAD_Q2_SCREEN=1 stage 2: 192 B HeadRescoreArgs, 32 WGs x M positions, exact W4 rescore.
        vmds41::HeadRescoreIn rs;
        rs.x = 0x1000; rs.gamma = 0x2000; rs.w = 0x3000; rs.ws = 0x4000; rs.cand = 0x6000;
        rs.out_pairs = 0x8000; rs.out_next = 0x8100; rs.status = 0x8200; rs.bar = 0x8300; rs.part = 0x8400;
        rs.x_bytes = 4ull * 6ull * 5120ull; rs.cand_bytes = 6ull * 256ull * 8ull;
        rs.bar_bytes = 6ull * 128ull; rs.part_bytes = 32ull * 6ull * 8ull;
        rs.rows = 43104; rs.row0 = 43104; rs.dim = 5120; rs.me = 1; rs.tp_n = 3; rs.epoch = 5; rs.M = 6; rs.eps = 1e-20f;
        for (uint32_t c = 0; c < 3u; ++c) { rs.peer_pair[c] = 0x9000 + c * 0x100; rs.peer_flag[c] = 0xa000 + c * 0x100; }
        CHECK(vmds41::pack_head_rescore(rs, &d, &why));
        CHECK(d.kernarg_bytes == sizeof(vjds41spec::HeadRescoreArgs) && d.args.size() == 192 &&
              d.symbol == "vj_ds41_head_rescore" && d.object == "vj_ds41_head_rescore.hsaco");
        CHECK(d.wg_x == 256 && d.grid_x == 32u * 256u && d.grid_y == 6u && d.grid_z == 1);
        CHECK(at<uint64_t>(d, 32) == 0x6000 && at<uint64_t>(d, 40) == 0x8000 && at<uint64_t>(d, 48) == 0x8100 &&
              at<uint64_t>(d, 64) == 0x8300 && at<uint64_t>(d, 72) == 0x8400);
        CHECK(at<uint32_t>(d, 144) == 43104 && at<uint32_t>(d, 164) == 5 && at<uint32_t>(d, 168) == 6 &&
              at<float>(d, 176) == 1e-20f);
        { auto bad = rs; bad.M = 7; CHECK(!vmds41::pack_head_rescore(bad, &d, &why)); }
        { auto bad = rs; bad.dim = 96; CHECK(!vmds41::pack_head_rescore(bad, &d, &why)); }
        { auto bad = rs; bad.part_bytes = 100; CHECK(!vmds41::pack_head_rescore(bad, &d, &why)); }
        { auto bad = rs; bad.bar_bytes = 128; CHECK(!vmds41::pack_head_rescore(bad, &d, &why)); }
        { auto bad = rs; bad.peer_flag[1] = 0; CHECK(!vmds41::pack_head_rescore(bad, &d, &why)); }
    }
    // tiny standalone RmsF32 + optional Sub4/Q8_1 quant (VJ_DS41_RMS_QUANT=1)
    {
        vmds41::RmsQuantIn r;
        r.x = 0x100000; r.w = 0x200000; r.out = 0x300000; r.q = 0x400000; r.sc = 0x500000;
        r.x_bytes = 5120 * 4; r.out_bytes = 5120 * 4; r.q_bytes = 5120 / 2; r.sc_bytes = (5120 / 32) * 8;
        r.cols = 5120; r.mode = vmds41::kRmsSub4; r.eps = 1e-20f;
        CHECK(vmds41::pack_rms_quant(r, &d, &why));
        CHECK(d.kernarg_bytes == 64 && d.args.size() == 64 && d.symbol == "vj_ds41_rms_quant" &&
              d.object == "vj_ds41_rms_quant.hsaco");
        CHECK(d.wg_x == 256 && d.grid_x == 256 && d.grid_y == 1 && d.grid_z == 1);
        CHECK(at<uint64_t>(d, 0) == 0x100000 && at<uint64_t>(d, 8) == 0x200000 && at<uint64_t>(d, 16) == 0x300000 &&
              at<uint64_t>(d, 24) == 0x400000 && at<uint64_t>(d, 32) == 0x500000);
        CHECK(at<uint32_t>(d, 40) == 5120 && at<uint32_t>(d, 44) == 0 && at<float>(d, 48) == 1e-20f);
        vmds41::RmsQuantIn q8 = r; q8.mode = vmds41::kRmsQ8; q8.q_bytes = 5120; q8.sc_bytes = (5120 / 32) * 4;
        CHECK(vmds41::pack_rms_quant(q8, &d, &why) && at<uint32_t>(d, 44) == 1);
        q8.out = 0; q8.out_bytes = 0;  // attn_norm Q8_1 only form
        CHECK(vmds41::pack_rms_quant(q8, &d, &why) && at<uint64_t>(d, 16) == 0);
        vmds41::RmsQuantIn f = r; f.mode = vmds41::kRmsF32Only; f.q = 0; f.sc = 0; f.q_bytes = f.sc_bytes = 0;
        CHECK(vmds41::pack_rms_quant(f, &d, &why) && at<uint32_t>(d, 44) == 2);
        vmds41::RmsQuantIn bad = r; bad.cols = 5136;  // not a multiple of 32
        CHECK(!vmds41::pack_rms_quant(bad, &d, &why));
        bad = r; bad.q_bytes = 100;
        CHECK(!vmds41::pack_rms_quant(bad, &d, &why));
        bad = q8; bad.sc = 0;
        CHECK(!vmds41::pack_rms_quant(bad, &d, &why));
        bad = f; bad.out = 0;
        CHECK(!vmds41::pack_rms_quant(bad, &d, &why));
        bad = r; bad.mode = 3;
        CHECK(!vmds41::pack_rms_quant(bad, &d, &why));

        // 2-WG fused pair: q (1280, mode 0/1) in block 0, kv (512, mode 2) in block 1; 128 B = two 64 B RmsQuantArgs.
        vmds41::RmsQuantPairIn pr;
        pr.q.x = 0x110000; pr.q.w = 0x120000; pr.q.out = 0x130000; pr.q.q = 0x140000; pr.q.sc = 0x150000;
        pr.q.x_bytes = 1280 * 4; pr.q.out_bytes = 1280 * 4; pr.q.q_bytes = 1280 / 2; pr.q.sc_bytes = (1280 / 32) * 8;
        pr.q.cols = 1280; pr.q.mode = vmds41::kRmsSub4; pr.q.eps = 1e-20f;
        pr.kv.x = 0x210000; pr.kv.w = 0x220000; pr.kv.out = 0x230000;
        pr.kv.x_bytes = 512 * 4; pr.kv.out_bytes = 512 * 4;
        pr.kv.cols = 512; pr.kv.mode = vmds41::kRmsF32Only; pr.kv.eps = 1e-20f;
        CHECK(vmds41::pack_rms_quant_pair(pr, &d, &why));
        CHECK(d.kernarg_bytes == 128 && d.args.size() == 128 && d.symbol == "vj_ds41_rms_quant_pair" &&
              d.object == "vj_ds41_rms_quant.hsaco");
        CHECK(d.wg_x == 256 && d.grid_x == 2u * 256u && d.grid_y == 1 && d.grid_z == 1);
        CHECK(at<uint64_t>(d, 0) == 0x110000 && at<uint64_t>(d, 8) == 0x120000 && at<uint64_t>(d, 16) == 0x130000 &&
              at<uint64_t>(d, 24) == 0x140000 && at<uint64_t>(d, 32) == 0x150000);
        CHECK(at<uint32_t>(d, 40) == 1280 && at<uint32_t>(d, 44) == 0 && at<float>(d, 48) == 1e-20f);
        CHECK(at<uint64_t>(d, 64) == 0x210000 && at<uint64_t>(d, 72) == 0x220000 && at<uint64_t>(d, 80) == 0x230000 &&
              at<uint64_t>(d, 88) == 0 && at<uint64_t>(d, 96) == 0);
        CHECK(at<uint32_t>(d, 104) == 512 && at<uint32_t>(d, 108) == 2 && at<float>(d, 112) == 1e-20f);
        vmds41::RmsQuantPairIn q8p = pr;
        q8p.q.mode = vmds41::kRmsQ8;
        q8p.q.q_bytes = 1280; q8p.q.sc_bytes = (1280 / 32) * 4;
        CHECK(vmds41::pack_rms_quant_pair(q8p, &d, &why) && at<uint32_t>(d, 44) == 1);
        {  // RMS opt-in is independent of HC geometry.
            const char* oldv = std::getenv("VJ_DS41_RMS_PAIR_FAST");
            const std::string olds = oldv ? oldv : "";
            ::setenv("VJ_DS41_HC_PRE_FAST", "1", 1);
            CHECK(vmds41::pack_rms_quant_pair(pr, &d, &why) && d.symbol == "vj_ds41_rms_quant_pair");
            ::unsetenv("VJ_DS41_HC_PRE_FAST");
            ::setenv("VJ_DS41_RMS_PAIR_FAST", "1", 1);
            CHECK(vmds41::pack_rms_quant_pair(pr, &d, &why));
            CHECK(d.kernarg_bytes == 128 && d.args.size() == 128 && d.symbol == "vj_ds41_rms_quant_pair_fast" &&
                  d.object == "vj_ds41_rms_quant_fast.hsaco");
            CHECK(d.wg_x == 512 && d.grid_x == 2u * 512u && d.grid_y == 1 && d.grid_z == 1);
            if (oldv) ::setenv("VJ_DS41_RMS_PAIR_FAST", olds.c_str(), 1);
            else ::unsetenv("VJ_DS41_RMS_PAIR_FAST");
        }
        vmds41::RmsQuantPairIn bp = pr; bp.q.mode = vmds41::kRmsF32Only;
        CHECK(!vmds41::pack_rms_quant_pair(bp, &d, &why));
        bp = pr; bp.kv.mode = vmds41::kRmsSub4;
        CHECK(!vmds41::pack_rms_quant_pair(bp, &d, &why));
        bp = pr; bp.kv.out = 0; bp.kv.out_bytes = 0;
        CHECK(!vmds41::pack_rms_quant_pair(bp, &d, &why));
        bp = pr; bp.q.cols = 5136;
        CHECK(!vmds41::pack_rms_quant_pair(bp, &d, &why));
    }

    vmds41::RingWriteIn r;
    uint32_t po = 0;
    r.src = 1; r.dst = 2; r.m = 1; r.D = 512; r.start_pos = 777; r.ring_slots = 128; r.src_bytes = 512 * 2;
    CHECK(vmds41::pack_ring_write(r, &d, &po, &why) && d.kernarg_bytes == 36 && po == 24 && at<uint32_t>(d, po) == 777);
    vmds41::RingFuseIn rf;
    rf.src = 1; rf.dst = 2; rf.m = 1; rf.D = 512; rf.start_pos = 777; rf.ring_slots = 128; rf.src_bytes = 512 * 4;
    rf.dst_bytes = 128ull * 528;
    CHECK(vmds41::pack_ring_fuse(rf, &d, &po, &why) && d.kernarg_bytes == 36 && po == 24 &&
          at<uint32_t>(d, po) == 777 && d.symbol == "vj_ds41_ring_fuse" && d.object == "vj_mla_kv_ring.hsaco" &&
          d.grid_x == 256u && d.wg_x == 256u && at<uint32_t>(d, 32) == vmds41::kFmtFp8E4m3);
    vmds41::RingFuseIn rfb = rf; rfb.src_bytes = 512 * 2;
    CHECK(!vmds41::pack_ring_fuse(rfb, &d, &po, &why));                       // requires the fp32 image
    rfb = rf; rfb.dst_bytes = 128ull * 528 - 1;
    CHECK(!vmds41::pack_ring_fuse(rfb, &d, &po, &why));                       // destination too small
    rfb = rf; rfb.fmt = vmds41::kFmtFp4E2m1;
    CHECK(!vmds41::pack_ring_fuse(rfb, &d, &po, &why));
    vmds41::IdxBuildIn ib;
    ib.out = 1; ib.cmp_idx = 2; ib.m = 1; ib.start_pos = 5; ib.W = 128; ib.cmp_w = 512; ib.cmp_base = 128;
    CHECK(vmds41::pack_idx_build(ib, &d, &po, &why) && d.kernarg_bytes == 36 && po == 20 && d.grid_x == 256 * 3);
    ib.m = 2;
    CHECK(!vmds41::pack_idx_build(ib, &d, &po, &why));
    vmds41::KvGatherIn g;
    g.win = 1; g.cmp = 2; g.idx = 3; g.out = 4; g.m = 1; g.topk = 640; g.D = 512; g.cmp_base = 128;
    CHECK(vmds41::pack_kv_gather(g, &d, &why) && d.kernarg_bytes == 56 && d.grid_x == 256 && d.grid_y == 160);

    vmds41::CandSelectIn c;
    c.logits = 1; c.lens = 0; c.len = 777; c.mask = 3; c.rows = 1; c.width = 100000; c.stride = 100000;
    uint32_t lo = 0;
    CHECK(vmds41::pack_cand_select(c, &d, &lo, &why) && d.kernarg_bytes == 44 && at<uint32_t>(d, 32) == 8 && at<uint32_t>(d, 36) == 2048 && lo == 40 && at<uint32_t>(d, lo) == 777);
    c.len = 0;
    CHECK(!vmds41::pack_cand_select(c, &d, &lo, &why));
    vmds41::CandApplyIn a;
    a.logits = 1; a.mask = 2; a.rows = 1; a.width = 1000; a.stride = 1000;
    CHECK(vmds41::pack_cand_apply(a, &d, &why) && d.kernarg_bytes == 24 && d.grid_x == 4 * 256);
}

int main() {
    // Establish the legacy baseline even in an opt-in parent environment.
    ::unsetenv("VJ_DS41_HC_PRE_FAST");
    ::unsetenv("VJ_DS41_RMS_PAIR_FAST");
    test_router();
    test_router_dpp();
    test_k7();
    test_hc();
    test_hc_math();
    test_swiglu_clamp();
    test_wo_a_ring_cand();
    std::printf(fails ? "test_vm_ds41_dispatch: %d FAILED\n" : "test_vm_ds41_dispatch: PASS\n", fails);
    return fails ? 1 : 0;
}
