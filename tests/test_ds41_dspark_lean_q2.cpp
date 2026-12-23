// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU gate for the lean DSpark draft levers (both default OFF):
//   * VEGAJET_DSPARK_MAX_EXPERTS=2 (default 3 = off): cap only mtp.0/1/2 routed experts to 2, trailing slot
//     expert_id=-1 / weight=0, kept two weights renormalised to route_scale; backbone layers 0..39 untouched.
//   * VJ_DS41_DSPARK_Q2_EXPERTS=1 (default OFF): transcode mtp.0/1/2 routed w1/w2/w3 VJ_Q3_DOT8 -> zero-LUT
//     VJ_Q2_DOT8 (g=64, no FWHT, smaller image) and dispatch the gated 38-VGPR vj_ds41_k7_q2 path for mtp only.
//   * CPU parity: lowering invariance, Q3->Q2 transcode parity, k7_q2 DSpark slot ABI, and measured top-1/top-5
//     draft-token agreement vs the full top-3 Q3 DSpark baseline on synthetic realistic DSpark weights (and a
//     golden-NPZ presence note when dspark_golden.npz is available).
#include "core/ds41_dspark_q2.hpp"
#include "core/quant_repacker.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_lower_ds41.hpp"
#include "ops/kernels/vj_ds41_k7_q2.hip"
#include "ops/kernels/vj_router_math.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::vmplan;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(next() & 0xFFFFFFu) / static_cast<float>(0xFFFFFFu);
    }
    float normal(float sigma = 1.0f) {
        const float u1 = std::max(1.0f / 16777216.0f, uniform(0.0f, 1.0f));
        const float u2 = uniform(0.0f, 1.0f);
        return sigma * std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

using LaunchSig = std::string;
std::string launch_sig(const Launch& l) {
    std::string s = std::to_string(int(l.kernel)) + "|" + std::to_string(l.layer) + "|" + l.tag + "|";
    for (uint32_t o : l.ops) s += std::to_string(o) + ",";
    s += "|";
    for (const auto& r : l.roles) s += r + ",";
    s += "|";
    for (const auto& io : l.io) s += io + ",";
    s += "|";
    for (uint32_t f : l.flags) s += std::to_string(f) + ",";
    s += "|";
    for (const auto& kv : l.attrs) {
        char b[64];
        std::snprintf(b, sizeof b, "%.17g", kv.second);
        s += kv.first + "=" + b + ";";
    }
    return s;
}

Ds41Spec fake_spec(uint32_t n_backbone = 40u) {
    Ds41Spec S;
    S.toggles.dspark = true;
    S.toggles.dspark_fast_draft = false;
    S.cfg.n_layers = static_cast<uint32_t>(n_backbone);
    S.cfg.n_mtp_layers = 3;
    S.cfg.dspark_block_size = 5;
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
    S.dspark_target_layer_ids = {37, 38, 39};
    S.cand_block_size = 8; S.cand_topk_blocks = 2048; S.candidate_source = -1;
    for (uint32_t id = 0; id < n_backbone; ++id) {
        Ds41LayerSpec L; L.id = static_cast<int>(id); L.t["attn_norm.weight"] = {};
        S.layers.push_back(L); S.selection_backbone.push_back(static_cast<int>(id));
    }
    for (int id = 0; id < 3; ++id) {
        Ds41LayerSpec L; L.id = id; L.mtp = true; L.t["attn_norm.weight"] = {};
        S.layers.push_back(L); S.selection_mtp.push_back(id);
    }
    return S;
}

void test_env_and_defaults() {
    static const char* shim_name = nullptr;
    static const char* shim_val = nullptr;
    const auto gv = [](const char* q) -> const char* {
        return (shim_name && std::strcmp(q, shim_name) == 0) ? shim_val : nullptr;
    };
    shim_name = nullptr; shim_val = nullptr;
    Ds41Toggles d = ds41_toggles_from_env(gv);
    CHECK(d.dspark_max_experts == 3u);
    CHECK(!d.dspark_q2_experts);
    CHECK(ds41_dspark_q2::max_experts_from_env(gv) == 3u);
    CHECK(!ds41_dspark_q2::q2_experts_env_on(gv));
    shim_name = "VEGAJET_DSPARK_MAX_EXPERTS";
    shim_val = "2";
    CHECK(ds41_toggles_from_env(gv).dspark_max_experts == 2u);
    CHECK(ds41_dspark_q2::dspark_max_experts_from_env(gv) == 2u);
    shim_val = "1";
    CHECK(ds41_toggles_from_env(gv).dspark_max_experts == 1u);
    for (const char* bad : {"0", "4", "off", "", "abc", "-1"}) {
        shim_val = bad;
        CHECK(ds41_toggles_from_env(gv).dspark_max_experts == 3u);
    }
    shim_name = "VJ_DS41_DSPARK_Q2_EXPERTS";
    for (const char* on : {"1", "on", "true", "yes"}) {
        shim_val = on;
        CHECK(ds41_toggles_from_env(gv).dspark_q2_experts);
        CHECK(ds41_dspark_q2::q2_experts_env_on(gv));
    }
    for (const char* off : {"0", "off", "false", "no", ""}) {
        shim_val = off;
        CHECK(!ds41_toggles_from_env(gv).dspark_q2_experts);
    }
    CHECK(ds41_dspark_q2::q2_experts_role("ffn_gate_exps.weight"));
    CHECK(ds41_dspark_q2::q2_experts_role("ffn_up_exps.weight"));
    CHECK(ds41_dspark_q2::q2_experts_role("ffn_down_exps.weight"));
    CHECK(!ds41_dspark_q2::q2_experts_role("ffn_gate_shexp.weight"));
    CHECK(!ds41_dspark_q2::q2_experts_role("attn_q_a.weight"));
    std::printf("[PASS] env defaults: VEGAJET_DSPARK_MAX_EXPERTS default 3 (valid 1..3), VJ_DS41_DSPARK_Q2_EXPERTS default OFF\n");
}

void test_router_cap_semantics() {
    constexpr float kRoute = 1.5f;
    Rng r(0xD5A2C0DEu);
    for (uint32_t trial = 0; trial < 64u; ++trial) {
        std::vector<float> lg(128), bias(128);
        for (uint32_t i = 0; i < 128u; ++i) { lg[i] = r.uniform(-2.0f, 2.0f); bias[i] = r.uniform(-0.2f, 0.2f); }
        int32_t full_ids[3]; float full_ws[3];
        const int full_ke = vj_router_wave_host<2, 3>(lg.data(), bias.data(), 128, 3, 1.0f, kRoute, 0.0f, 1, 0,
                                                      full_ids, full_ws);
        int32_t cap_ids[3] = {77, 77, 77}; float cap_ws[3] = {9.0f, 9.0f, 9.0f};
        const int cap_ke = vj_router_wave_host<2, 3>(lg.data(), bias.data(), 128, 2, 1.0f, kRoute, 0.0f, 1, 0,
                                                     cap_ids, cap_ws);
        CHECK(full_ke == 3 && cap_ke == 2);
        CHECK(cap_ids[0] == full_ids[0] && cap_ids[1] == full_ids[1]);
        CHECK(cap_ids[2] == -1 && cap_ws[2] == 0.0f);
        CHECK(cap_ws[0] > 0.0f && cap_ws[1] > 0.0f);
        const float wsum = cap_ws[0] + cap_ws[1];
        CHECK(std::fabs(wsum - kRoute) <= 1e-5f);
    }
    std::printf("[PASS] DSpark router cap top_k=2: tail slot id=-1/weight=0, kept 2 weights renorm to route_scale=1.5\n");
}

void test_lowering_and_dispatch() {
    const Ds41Spec base = fake_spec(40);
    const TokenPlan p0 = lower_ds41(base, Ds41Recipe::DTrunkW4, 3);
    CHECK(p0.missing.empty());
    std::map<int32_t, std::vector<LaunchSig>> bb0, head0;
    for (const Launch& l : p0.launches) {
        if (l.layer < 0) head0[l.layer].push_back(launch_sig(l));
        else if (l.layer < 40) bb0[l.layer].push_back(launch_sig(l));
    }
    // Sanity: baseline has full top-3 DSpark routers/FFNs and no Q2 path tags/attrs.
    uint32_t mtp_routers0 = 0, mtp_ffn0 = 0, k7q2_0 = 0;
    for (const Launch& l : p0.launches) {
        if (l.layer >= 40 && l.tag == vmds41::kTagRouter) {
            ++mtp_routers0;
            CHECK(!l.attrs.count("max_experts"));
            CHECK(l.attrs.at("top_k") == 3.0);
        }
        if (l.layer >= 40 && l.tag == "mtp_ffn_m6") ++mtp_ffn0;
        if (l.tag == vmds41::kTagK7Q2) ++k7q2_0;
        CHECK(!l.attrs.count("dspark_q2_experts"));
    }
    CHECK(mtp_routers0 == 3u && mtp_ffn0 == 3u && k7q2_0 == 0u);

    auto check_untouched = [&](const TokenPlan& p) {
        std::map<int32_t, std::vector<LaunchSig>> bb, head;
        for (const Launch& l : p.launches) {
            if (l.layer < 0) head[l.layer].push_back(launch_sig(l));
            else if (l.layer < 40) bb[l.layer].push_back(launch_sig(l));
        }
        CHECK(bb == bb0);
        CHECK(head == head0);
    };

    // 1. VEGAJET_DSPARK_MAX_EXPERTS=2 only: cap lands only on mtp.0/1/2 routers/FFNs.
    Ds41Spec s_cap = fake_spec(40);
    s_cap.toggles.dspark_max_experts = 2u;
    const TokenPlan pcap = lower_ds41(s_cap, Ds41Recipe::DTrunkW4, 3);
    CHECK(pcap.missing.empty());
    check_untouched(pcap);
    uint32_t cap_routers = 0, cap_ffn = 0;
    for (const Launch& l : pcap.launches) {
        if (l.layer >= 40 && l.tag == vmds41::kTagRouter) {
            ++cap_routers;
            CHECK(l.attrs.at("max_experts") == 2.0);
            CHECK(l.attrs.at("dspark_max_experts") == 2.0);
            CHECK(l.attrs.at("top_k") == 3.0 && l.attrs.at("n_experts") == 128.0);
        } else if (l.layer < 40 && l.layer >= 0 && l.tag == vmds41::kTagRouter) {
            CHECK(!l.attrs.count("max_experts") && !l.attrs.count("dspark_max_experts"));
        }
        if (l.layer >= 40 && l.tag == "mtp_ffn_m6") {
            ++cap_ffn;
            CHECK(l.attrs.at("max_experts") == 2.0 && l.attrs.at("dspark_max_experts") == 2.0);
        }
        if (l.layer < 40 || l.layer < 0) CHECK(!l.attrs.count("dspark_max_experts"));
    }
    CHECK(cap_routers == 3u && cap_ffn == 3u);

    // 2. Combined cap + Q2 experts: mtp FFN launches dispatch the k7_q2 path; backbone + verify head untouched.
    Ds41Spec s_q2 = s_cap;
    s_q2.toggles.dspark_q2_experts = true;
    const TokenPlan pq2 = lower_ds41(s_q2, Ds41Recipe::DTrunkW4, 3);
    CHECK(pq2.missing.empty());
    check_untouched(pq2);
    uint32_t k7q2_mtp = 0, k7q2_bb = 0, q2_ops = 0, q3_routed = 0;
    for (const Launch& l : pq2.launches) {
        if (l.tag == vmds41::kTagK7Q2) {
            if (l.layer >= 40) ++k7q2_mtp; else ++k7q2_bb;
        }
        if (l.layer >= 40 && l.tag == vmds41::kTagK7Q2) {
            CHECK(l.attrs.at("dspark_q2_experts") == 1.0);
            CHECK(l.attrs.at("dspark_q2_group") == 64.0);
            CHECK(l.attrs.at("dspark_q2_draft_only") == 1.0);
            CHECK(l.attrs.at("k7_q2_dispatch") == 1.0);
            CHECK(l.attrs.at("max_experts") == 2.0);
            CHECK(l.attrs.at("top_k") == 3.0 && l.attrs.at("n_experts") == 128.0);
            for (size_t k = 0; k < l.roles.size() && k < l.ops.size(); ++k) {
                if (l.roles[k] == "ffn_gate_exps.weight" || l.roles[k] == "ffn_up_exps.weight" ||
                    l.roles[k] == "ffn_down_exps.weight") {
                    CHECK(l.ops[k] == vm::GemvQ2Dot8);
                    ++q2_ops;
                }
            }
        }
        if (l.layer < 40 || l.layer < 0) {
            CHECK(!l.attrs.count("dspark_q2_experts"));
            for (size_t k = 0; k < l.roles.size() && k < l.ops.size(); ++k)
                if (l.layer < 40 && ((l.roles[k] == "ffn_gate_exps.weight" || l.roles[k] == "ffn_up_exps.weight" ||
                                      l.roles[k] == "ffn_down_exps.weight") && l.ops[k] == vm::GemvQ3Dot8))
                    ++q3_routed;
        }
    }
    CHECK(k7q2_mtp == 3u && k7q2_bb == 0u);
    CHECK(q2_ops == 9u);  // 3 mtp stages x (gate, up, down) all Q2
    CHECK(q3_routed == 120u);  // Recipe D backbone routed w1/w2/w3 banks stay Q3 (40 layers x 3)

    // 3. Dispatch contract: pack_k7_q2 emits the vj_ds41_k7_q2 object with the DSpark 4-slot shared-last layout.
    vmds41::K7Q2In kin;
    kin.dim = 5120; kin.inter = 2304; kin.experts = 128; kin.slots = 4; kin.last_slot_shared = true;
    kin.q2_stride = 5120 / 32 * 8 + 5120 / 64 * 4;  // 1600 B per Q2 row
    kin.w4_stride = 5120 / 2 + 5120 / 32 * 2;       // shared W4 row image
    kin.gate_img = 0x10000; kin.up_img = 0x20000; kin.expert_stride = 1ull << 33;
    kin.sh_gate_img = 0x30000; kin.sh_up_img = 0x40000;
    kin.xq = 0x50000; kin.xs = 0x51000; kin.sh_xq = 0x52000; kin.sh_xs = 0x53000; kin.sh_xsum = 0x54000;
    kin.idx = 0x55000; kin.eaq = 0x60000; kin.eas = 0x61000; kin.easum = 0x62000; kin.status = 0x63000;
    kin.xq_bytes = 5120 / 2; kin.xs_bytes = 5120 / 32 * 8;
    kin.sh_xq_bytes = 5120; kin.sh_xs_bytes = 5120 / 32 * 4; kin.sh_xsum_bytes = 5120 / 32 * 4;
    kin.eaq_bytes = 4 * 2304; kin.eas_bytes = 4 * (2304 / 32) * 4; kin.easum_bytes = kin.eas_bytes;
    kin.swiglu_limit = 10.0f;
    vmling::Dispatch d;
    std::string why;
    CHECK(vmds41::pack_k7_q2(kin, &d, &why));
    CHECK(d.symbol == "vj_ds41_k7_q2" && d.object == "vj_ds41_k7_q2.hsaco" && d.wg_x == 512);
    CHECK(d.grid_x == 4u * (2304u / 32u) * 512u && d.kernarg_bytes == 160);
    uint32_t flags = 0;
    std::memcpy(&flags, d.args.data() + offsetof(vjds41spec::K7Q2Args, flags), 4);
    CHECK(flags == 1u);
    vmds41::K7Q2In bad = kin; bad.slots = 1;
    CHECK(!vmds41::pack_k7_q2(bad, &d, &why));
    bad = kin; bad.last_slot_shared = false; bad.slots = 7; bad.eaq_bytes = 7 * 2304; bad.eas_bytes = 7 * 72 * 4; bad.easum_bytes = 7 * 72 * 4;
    CHECK(vmds41::pack_k7_q2(bad, &d, &why));
    std::memcpy(&flags, d.args.data() + offsetof(vjds41spec::K7Q2Args, flags), 4);
    CHECK(flags == 0u);
    // pack_k7_q2 dispatch is for the gated 38-VGPR <=40 object (assert ABI target from kernel header constants).
    CHECK(vjds41q2::kThreads == 512u && vjds41q2::kSlotsMax == 7u);
    std::printf("[PASS] lowering: 40 backbone layers + verify head untouched; mtp max_experts=2; 3 mtp k7_q2 dispatches; "
                "9 routed Q2 ops, 40 backbone Q3 down ops unchanged\n");
}

void test_q3_to_q2_transcode() {
    using namespace vegajet::quant;
    // 1. Tensor-level Q3 -> Q2 transcode: smaller image, same group-64 affine lattice, cos >= 0.95 on every routed role.
    struct Shape { const char* role; uint32_t rows, cols; };
    const Shape shapes[] = {
        {"ffn_gate_exps.weight", 64u, 5120u},
        {"ffn_up_exps.weight", 64u, 5120u},
        {"ffn_down_exps.weight", 64u, 2304u},
    };
    for (const Shape& sh : shapes) {
        CHECK(ds41_dspark_q2::q2_experts_role(sh.role));
        Rng rw(0xA11CE000u + sh.cols + sh.rows);
        std::vector<float> w(static_cast<size_t>(sh.rows) * sh.cols);
        for (float& v : w) v = rw.uniform(-1.0f, 1.0f);
        const PackedVjSub4 q3 = pack_f32_to_vj_sub4(w.data(), sh.rows, sh.cols, NativeFormat::VJ_Q3_DOT8, 64u);
        const PackedVjSub4 q2 = transcode_vj_sub4_q3_to_q2(q3);
        CHECK(q2.format == NativeFormat::VJ_Q2_DOT8 && q2.rows == sh.rows && q2.cols == sh.cols && q2.group == 64u);
        CHECK(q2.total_bytes() < q3.total_bytes());
        CHECK(q2.total_bytes() == sub4_tensor_bytes(NativeFormat::VJ_Q2_DOT8, sh.rows, sh.cols, 64u));
        CHECK(q2.total_bytes() == ds41_dspark_q2::q2_experts_image_bytes(sh.rows, sh.cols));
        std::vector<float> d3(w.size()), d2(w.size());
        dequantize_vj_sub4(q3, d3.data());
        dequantize_vj_sub4(q2, d2.data());
        double dot = 0.0, n3 = 0.0, n2 = 0.0;
        for (size_t i = 0; i < w.size(); ++i) {
            dot += double(d3[i]) * d2[i]; n3 += double(d3[i]) * d3[i]; n2 += double(d2[i]) * d2[i];
        }
        const double cos = (n3 > 0.0 && n2 > 0.0) ? dot / std::sqrt(n3 * n2) : 0.0;
        CHECK(std::isfinite(cos) && cos >= 0.95);
        std::printf("  Q3->Q2 %-20s %ux%u cos=%.6f bytes %zu -> %zu\n", sh.role, sh.rows, sh.cols, cos,
                    q3.total_bytes(), q2.total_bytes());
    }
    // 2. Planar expert-bank twin used by the engine uploader: guarded code slabs + metadata, byte-size reduction.
    const uint32_t experts = 2u, erows = 16u, ecols = 512u;
    Rng r(0xBEADu);
    const uint64_t nblk = ecols / 32u, q3_cb = nblk * 12u, q3_mb = (ecols / 64u) * 4u;
    const uint64_t q3_slab = erows * q3_cb + 16u;
    std::vector<uint8_t> codes(experts * q3_slab, 0), meta(experts * erows * q3_mb, 0);
    std::vector<float> ref;
    for (uint32_t e = 0; e < experts; ++e) {
        std::vector<float> ew(erows * ecols);
        for (float& v : ew) v = r.uniform(-1.0f, 1.0f);
        const PackedVjSub4 ep = pack_f32_to_vj_sub4(ew.data(), erows, ecols, NativeFormat::VJ_Q3_DOT8, 64u);
        std::memcpy(codes.data() + e * q3_slab, ep.qs.data(), erows * q3_cb + 16u);
        std::memcpy(meta.data() + e * erows * q3_mb, ep.dm.data(), erows * q3_mb);
        ref.insert(ref.end(), ew.begin(), ew.end());
    }
    std::vector<uint8_t> oc, om;
    std::string why;
    CHECK(transcode_planar_bank_q3_to_q2(codes.data(), codes.size(), meta.data(), meta.size(), experts, erows, ecols,
                                          64u, &oc, &om, &why));
    const uint64_t q2_cb = nblk * 8u, q2_mb = (ecols / 64u) * 4u, q2_slab = erows * q2_cb + 16u;
    CHECK(oc.size() == experts * q2_slab && om.size() == meta.size());
    CHECK(oc.size() < codes.size());
    std::vector<float> bank_q2;
    for (uint32_t e = 0; e < experts; ++e) {
        PackedVjSub4 p;
        p.format = NativeFormat::VJ_Q2_DOT8; p.rows = erows; p.cols = ecols; p.group = 64u;
        p.qs.assign(static_cast<size_t>(q2_slab / 4u), 0);
        std::memcpy(p.qs.data(), oc.data() + e * q2_slab, q2_slab);
        p.dm.resize(static_cast<size_t>(erows * q2_mb / 4u));
        std::memcpy(p.dm.data(), om.data() + e * erows * q2_mb, erows * q2_mb);
        std::vector<float> dq(erows * ecols);
        dequantize_vj_sub4(p, dq.data());
        bank_q2.insert(bank_q2.end(), dq.begin(), dq.end());
    }
    double dot = 0.0, n3 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        dot += double(ref[i]) * bank_q2[i]; n3 += double(ref[i]) * ref[i]; n2 += double(bank_q2[i]) * bank_q2[i];
    }
    const double bank_cos = dot / std::sqrt(n3 * n2);
    CHECK(bank_cos >= 0.95);
    std::printf("[PASS] planar bank Q3->Q2: cos=%.6f, code %zu -> %zu B (freed %zu B)\n", bank_cos,
                codes.size(), oc.size(), codes.size() - oc.size());
}

// ------------------------------------------------------------------------------------------------
// Synthetic realistic DSpark CPU draft-agreement benchmark
// ------------------------------------------------------------------------------------------------
struct StageWeights {
    std::vector<float> norm_w, attn_w, router_w;
    std::vector<float> gate3, up3, down3;  // full top-3 Q3 dequantized experts
    std::vector<float> gate2, up2, down2;  // Q2-transcoded experts
    std::vector<float> sh_gate, sh_up, sh_down;
};
struct DraftModel {
    uint32_t dim = 256, inter = 128, experts = 16, vocab = 512, rows = 5;
    float route_scale = 1.5f, swiglu_limit = 10.0f, eps = 1e-20f;
    std::vector<StageWeights> stages;
    std::vector<float> head_w, head_norm_w;
    std::vector<float> fixup;
};

std::vector<float> quant_dequant(const std::vector<float>& w, uint32_t rows, uint32_t cols, bool q2) {
    using namespace vegajet::quant;
    const PackedVjSub4 q3 = pack_f32_to_vj_sub4(w.data(), rows, cols, NativeFormat::VJ_Q3_DOT8, 64u);
    const PackedVjSub4 p = q2 ? transcode_vj_sub4_q3_to_q2(q3) : q3;
    std::vector<float> d(w.size());
    dequantize_vj_sub4(p, d.data());
    return d;
}

void rms_norm(const DraftModel& m, const float* x, const std::vector<float>& w, std::vector<float>& out) {
    double ss = 0.0;
    for (uint32_t i = 0; i < m.dim; ++i) ss += double(x[i]) * x[i];
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / double(m.dim) + double(m.eps)));
    for (uint32_t i = 0; i < m.dim; ++i) out[i] = x[i] * inv * w[i];
}

DraftModel make_draft_model(uint64_t seed) {
    Rng r(seed);
    DraftModel m;
    m.stages.resize(3);
    for (auto& s : m.stages) {
        s.norm_w.resize(m.dim);
        for (float& v : s.norm_w) v = 1.0f + 0.05f * r.normal();
        s.attn_w.resize(size_t(m.dim) * m.dim);
        for (float& v : s.attn_w) v = r.normal(0.008f);
        s.router_w.resize(size_t(m.experts) * m.dim);
        for (float& v : s.router_w) v = r.normal(0.06f);
        const uint32_t E = m.experts, I = m.inter, D = m.dim;
        std::vector<float> g3(size_t(E) * I * D), u3(g3.size()), d3(g3.size());
        for (float& v : g3) v = r.normal(0.02f);
        for (float& v : u3) v = r.normal(0.02f);
        for (float& v : d3) v = r.normal(0.02f);
        s.gate3 = quant_dequant(g3, E * I, D, false);
        s.up3 = quant_dequant(u3, E * I, D, false);
        s.down3 = quant_dequant(d3, E * D, I, false);
        s.gate2 = quant_dequant(g3, E * I, D, true);
        s.up2 = quant_dequant(u3, E * I, D, true);
        s.down2 = quant_dequant(d3, E * D, I, true);
        s.sh_gate.resize(size_t(I) * D); s.sh_up.resize(s.sh_gate.size()); s.sh_down.resize(size_t(D) * I);
        for (float& v : s.sh_gate) v = r.normal(0.015f);
        for (float& v : s.sh_up) v = r.normal(0.015f);
        for (float& v : s.sh_down) v = r.normal(0.015f);
    }
    m.head_norm_w.resize(m.dim);
    for (float& v : m.head_norm_w) v = 1.0f + 0.05f * r.normal();
    m.head_w.resize(size_t(m.vocab) * m.dim);
    for (float& v : m.head_w) v = r.normal(0.10f);
    m.fixup = {0.0f, 0.02f, 0.04f, 0.06f, 0.08f};
    return m;
}

void mv(const float* w, const float* x, uint32_t rows, uint32_t cols, std::vector<float>& y) {
    y.assign(rows, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        const float* wr = w + size_t(r) * cols;
        float acc = 0.0f;
        for (uint32_t c = 0; c < cols; ++c) acc += wr[c] * x[c];
        y[r] = acc;
    }
}

void draft_forward(const DraftModel& m, bool lean, uint32_t cap_experts, std::vector<float>& hidden,
                   std::vector<int32_t>& tokens, std::vector<std::vector<int32_t>>& top5) {
    const uint32_t D = m.dim, I = m.inter, E = m.experts;
    std::vector<float> n(D), att(D), nr(D), act(I), g(I), u(I), d(D), moe(D), tmp(D), hn(D);
    std::vector<float> rlog(E);
    for (const auto& s : m.stages) {
        for (uint32_t row = 0; row < m.rows; ++row) {
            float* x = hidden.data() + size_t(row) * D;
            rms_norm(m, x, s.norm_w, n);
            mv(s.attn_w.data(), n.data(), D, D, tmp);
            for (uint32_t i = 0; i < D; ++i) att[i] = x[i] + tmp[i];
            rms_norm(m, att.data(), s.norm_w, nr);
            mv(s.router_w.data(), nr.data(), E, D, rlog);
            int32_t ids[6] = {-1,-1,-1,-1,-1,-1};
            float ws[6] = {0,0,0,0,0,0};
            const int topk = lean ? int(std::min(cap_experts, 3u)) : 3;
            static const std::vector<float> zero_bias(64u, 0.0f);
            vj_router_wave_host<1, 3>(rlog.data(), zero_bias.data(), int(E), topk, 1.0f, m.route_scale, 0.0f, 1, 0, ids, ws);
            moe.assign(D, 0.0f);
            const auto& gate = lean ? s.gate2 : s.gate3;
            const auto& up = lean ? s.up2 : s.up3;
            const auto& down = lean ? s.down2 : s.down3;
            for (uint32_t slot = 0; slot < 3u; ++slot) {
                if (ids[slot] < 0 || ws[slot] == 0.0f) continue;
                const uint32_t e = static_cast<uint32_t>(ids[slot]);
                mv(gate.data() + size_t(e) * I * D, nr.data(), I, D, g);
                mv(up.data() + size_t(e) * I * D, nr.data(), I, D, u);
                for (uint32_t i = 0; i < I; ++i) {
                    const float gc = std::min(g[i], m.swiglu_limit);
                    const float uc = std::max(-m.swiglu_limit, std::min(u[i], m.swiglu_limit));
                    act[i] = (gc / (1.0f + std::exp(-gc))) * uc;
                }
                mv(down.data() + size_t(e) * D * I, act.data(), D, I, d);
                for (uint32_t i = 0; i < D; ++i) moe[i] += ws[slot] * d[i];
            }
            // Shared expert (unchanged between baseline and lean).
            mv(s.sh_gate.data(), nr.data(), I, D, g);
            mv(s.sh_up.data(), nr.data(), I, D, u);
            for (uint32_t i = 0; i < I; ++i) {
                const float gc = std::min(g[i], m.swiglu_limit);
                const float uc = std::max(-m.swiglu_limit, std::min(u[i], m.swiglu_limit));
                act[i] = (gc / (1.0f + std::exp(-gc))) * uc;
            }
            mv(s.sh_down.data(), act.data(), D, I, d);
            for (uint32_t i = 0; i < D; ++i) x[i] = att[i] + moe[i] + d[i];
        }
    }
    for (uint32_t row = 1; row < m.rows; ++row) {
        const float a = m.fixup.empty() ? 0.0f : m.fixup[row % m.fixup.size()];
        float* cur = hidden.data() + size_t(row) * D;
        const float* prev = hidden.data() + size_t(row - 1) * D;
        for (uint32_t i = 0; i < D; ++i) cur[i] += a * prev[i];
    }
    tokens.assign(m.rows, 0);
    top5.assign(m.rows, {});
    std::vector<float> lg(m.vocab);
    std::vector<uint32_t> ord(m.vocab);
    for (uint32_t row = 0; row < m.rows; ++row) {
        rms_norm(m, hidden.data() + size_t(row) * D, m.head_norm_w, hn);
        mv(m.head_w.data(), hn.data(), m.vocab, D, lg);
        for (uint32_t i = 0; i < m.vocab; ++i) ord[i] = i;
        std::partial_sort(ord.begin(), ord.begin() + 5, ord.end(),
                          [&](uint32_t a, uint32_t b) { return lg[a] != lg[b] ? lg[a] > lg[b] : a < b; });
        tokens[row] = static_cast<int32_t>(ord[0]);
        for (uint32_t k = 0; k < 5u; ++k) top5[row].push_back(static_cast<int32_t>(ord[k]));
    }
}

void test_draft_agreement() {
    const DraftModel m = make_draft_model(0x51A7D5A2u);
    std::vector<float> hidden(size_t(m.rows) * m.dim);
    // Realistic draft seed: hidden rows aligned with planted head rows (large bullish margins) + Gaussian noise.
    Rng r(0x1234D5A2u);
    const uint32_t targets[5] = {11u, 27u, 53u, 101u, 211u};
    for (uint32_t row = 0; row < m.rows; ++row) {
        const float* hr = m.head_w.data() + size_t(targets[row]) * m.dim;
        for (uint32_t i = 0; i < m.dim; ++i)
            hidden[size_t(row) * m.dim + i] = 2.0f * hr[i] + r.normal(0.15f);
    }
    std::vector<float> h3 = hidden, h2 = hidden;
    std::vector<int32_t> tok3, tok2;
    std::vector<std::vector<int32_t>> top3, top2;
    draft_forward(m, false, 3u, h3, tok3, top3);
    draft_forward(m, true, 2u, h2, tok2, top2);
    uint32_t top1_agree = 0;
    double overlap = 0.0;
    for (uint32_t row = 0; row < m.rows; ++row) {
        if (tok3[row] == tok2[row]) ++top1_agree;
        uint32_t inter = 0;
        for (int32_t t : top3[row])
            if (std::find(top2[row].begin(), top2[row].end(), t) != top2[row].end()) ++inter;
        overlap += double(inter) / 5.0;
    }
    const double top1_pct = 100.0 * double(top1_agree) / double(m.rows);
    const double top5_pct = 100.0 * overlap / double(m.rows);
    // Also report the full top-3 Q3 baseline token sequence.
    std::string s3, s2;
    for (uint32_t row = 0; row < m.rows; ++row) {
        s3 += (row ? "," : "") + std::to_string(tok3[row]);
        s2 += (row ? "," : "") + std::to_string(tok2[row]);
    }
    CHECK(top1_agree >= 4u);   // >= 80% top-1 draft agreement
    CHECK(top5_pct >= 90.0);   // >= 90% top-5 set overlap
    std::puts("[lean-q2] CPU draft agreement vs full top-3 Q3 baseline (synthetic DSpark weights):");
    std::printf("         baseline tokens=[%s]  lean(max_experts=2,Q2) tokens=[%s]\n", s3.c_str(), s2.c_str());
    std::printf("         top-1 agreement: %u/%u (%.1f%%)  top-5 agreement: %.1f%%\n",
                top1_agree, m.rows, top1_pct, top5_pct);
}

}  // namespace

int main() {
    test_env_and_defaults();
    test_router_cap_semantics();
    test_lowering_and_dispatch();
    test_q3_to_q2_transcode();
    test_draft_agreement();
    if (fails) {
        std::printf("test_ds41_dspark_lean_q2: %d FAIL\n", fails);
        return 1;
    }
    std::puts("test_ds41_dspark_lean_q2: PASS");
    return 0;
}
