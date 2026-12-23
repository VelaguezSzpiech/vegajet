// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity (no device, no gpuq) of VJ_DS41_QKV_W4=1 + Dual Split-K on the DS41 attention trunk projections:
//   * the verbatim block-scaled FP8 (E4M3 + UE8M0 32x32) wq_a (1280x5120) and wkv (512x5120) images are
//     dequantised exactly to FP32 and transcoded to the production two-plane VJ_Q4_DOT8 image
//     (quant::pack_f32_to_vj_q4_dot8, same path as core/ds41_woa_w4.hpp / WeightStreamer::fp8_block_w4);
//   * the trunk W4A8 dot (W4 weights x Q8 canonical activation) matches the exact FP8 x Q8 reference with
//     output cosine >= 0.995 on both full production projections;
//   * Dual Split-K (vj_ds41_trunk_gemv_sk) is bit-exact against the split_k = 1 reference for every legal split
//     factor, and the planner fills >= 240 work-groups for both narrow projections (2 x 160 = 320, 4 x 64 = 256);
//   * VJ_DS41_TRUNK_ALL_W4=1 umbrella scoping: layers.1.engram.wkv transcodes while
//     layers.14.engram.wkv stays FP8, plus a 162-call trunk_gemv_b audit proving every projection is replicated
//     across all 3 ranks (wq_b 40 x 23.59 MB = 943.72 MB/rank) and layer-1 engram frees 78.64 MB;
//   * a deliberate weight-corruption negative control makes the same cosine metric reject the result.
#include "core/ds41_woa_w4.hpp"
#include "core/quant_repacker.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_lower_ds41.hpp"

#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#include "ops/kernels/vj_ds41_trunk_gemv_b.hip"

#include "core/fp8_block_bf16.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace qt = vegajet::quant;
using vjds41trunk_b::TrunkGemvBArgs;
using vjds41trunk_b::TrunkGemvSplitArgs;
using vjds41trunk_b::kW4A8;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

struct Q8Act {
    std::vector<int8_t> q;
    std::vector<float> d;
};

static Q8Act quant_q8(const std::vector<float>& x, uint32_t cols) {
    Q8Act out;
    const uint32_t nb = cols / 32u;
    out.q.resize(cols);
    out.d.resize(nb);
    for (uint32_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(x[b * 32u + j]));
        const float d = amax * (1.0f / 127.0f);
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) {
            int32_t c = amax > 0.0f ? static_cast<int32_t>(std::nearbyint(x[b * 32u + j] * id)) : 0;
            c = std::max(-127, std::min(127, c));
            out.q[b * 32u + j] = static_cast<int8_t>(c);
        }
        out.d[b] = d;
    }
    return out;
}

struct ShapeResult {
    double cos = 0.0, rel = 1.0;
};

// Full-shape W4A8 parity + Dual Split-K bit-exactness.
static ShapeResult run_shape(const char* role, uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    const uint64_t sc_rows = (rows + 31u) / 32u, sc_cols = (cols + 31u) / 32u;
    std::vector<uint8_t> codes(static_cast<size_t>(rows) * cols);
    for (auto& c : codes) {
        uint8_t v = static_cast<uint8_t>(rng());
        if ((v & 0x7fu) == 0x7fu) v &= 0x7eu;  // E4M3FN NaN is never stored
        c = v;
    }
    std::vector<uint8_t> scales(static_cast<size_t>(sc_rows) * sc_cols);
    for (auto& s : scales) s = static_cast<uint8_t>(120u + (rng() % 8u));  // UE8M0 2^-7 .. 2^0
    std::vector<float> wf(static_cast<size_t>(rows) * cols);
    std::string why;
    CHECK(vegajet::fp8bf16::dequant_rows_f32(codes.data(), scales.data(), rows, cols, 32, 32, 0, rows, wf.data(), &why));
    if (!why.empty()) std::printf("  dequant_rows_f32: %s\n", why.c_str());

    // Same load-time transcode as WeightStreamer::fp8_block_w4 / core/ds41_woa_w4.hpp.
    const qt::PackedVjQ4Dot8 p4 = qt::pack_f32_to_vj_q4_dot8(wf.data(), rows, cols, false);
    const uint64_t qs_bytes = static_cast<uint64_t>(p4.qs.size()) * 4u;
    std::vector<uint8_t> w4(qs_bytes + static_cast<uint64_t>(p4.ds.size()) * 2u);
    std::memcpy(w4.data(), p4.qs.data(), qs_bytes);
    std::memcpy(w4.data() + qs_bytes, p4.ds.data(), static_cast<uint64_t>(p4.ds.size()) * 2u);
    CHECK(w4.size() == vegajet::woa_w4::image_bytes(1, rows, cols));

    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(cols);
    for (float& v : x) v = nd(rng);
    const Q8Act act = quant_q8(x, cols);

    const auto plan = vegajet::vmds41::plan_trunk_splitk(rows, cols);
    const uint32_t chunks = vegajet::vmds41::trunk_split_chunks(cols);
    CHECK(plan.engaged && plan.row_wgs * plan.split_k >= 240u && plan.chunks == chunks && chunks <= 8u);
    std::printf("%-5s %ux%u: row_wgs %u x split_k %u = %u WGs (chunks %u)\n", role, rows, cols, plan.row_wgs,
                plan.split_k, plan.total_wgs, chunks);

    std::vector<float> partials(static_cast<size_t>(rows) * chunks, 0.0f);
    std::vector<uint32_t> counters(plan.row_wgs, 0u);
    TrunkGemvSplitArgs a{};
    a.w = reinterpret_cast<uint64_t>(w4.data());
    a.ws = reinterpret_cast<uint64_t>(w4.data() + qs_bytes);
    a.x = reinterpret_cast<uint64_t>(act.q.data());
    a.xs = reinterpret_cast<uint64_t>(act.d.data());
    a.rows = rows; a.cols = cols; a.format = kW4A8; a.flags = 0u;
    a.partials = reinterpret_cast<uint64_t>(partials.data());
    a.counters = reinterpret_cast<uint64_t>(counters.data());
    a.chunks = chunks;

    // Non-split reference: split_k = 1 (same chunk order and butterfly).
    std::vector<float> y_ref(rows, 0.0f);
    a.y = reinterpret_cast<uint64_t>(y_ref.data());
    a.split_k = 1u;
    vjds41trunk_b::vj_ds41_trunk_gemv_sk_cpu(a);

    // Every legal split factor (2..min(8, chunks)) must be bit-exact against the split_k = 1 result.
    for (uint32_t sk = 2u; sk <= std::min<uint32_t>(8u, chunks); ++sk) {
        std::vector<float> y(rows, -123.0f);
        a.split_k = sk;
        a.y = reinterpret_cast<uint64_t>(y.data());
        vjds41trunk_b::vj_ds41_trunk_gemv_sk_cpu(a);
        const bool exact = std::memcmp(y.data(), y_ref.data(), rows * sizeof(float)) == 0;
        if (!exact) std::printf("  %s split_k=%u differs from split_k=1\n", role, sk);
        CHECK(exact);
    }

    // The original non-split kernel (kW4A8) agrees to floating-point tolerance with the chunk-reduced reference.
    {
        std::vector<float> y_old(rows, 0.0f);
        TrunkGemvBArgs o{};
        o.w = a.w; o.ws = a.ws; o.x = a.x; o.xs = a.xs; o.y = reinterpret_cast<uint64_t>(y_old.data());
        o.rows = rows; o.cols = cols; o.format = kW4A8; o.flags = 0u;
        vjds41trunk_b::vj_ds41_trunk_gemv_b_cpu(o, vjds41trunk_b::vj_ds41_trunk_gemv_b_grid(rows));
        double num = 0.0, den = 0.0;
        for (uint32_t r = 0; r < rows; ++r) {
            const double d = static_cast<double>(y_old[r]) - static_cast<double>(y_ref[r]);
            num += d * d; den += static_cast<double>(y_ref[r]) * static_cast<double>(y_ref[r]);
        }
        const double rel = den > 0.0 ? std::sqrt(num / den) : 1.0;
        std::printf("  non-split kernel vs chunk-reduced reference relL2 = %.3g\n", rel);
        CHECK(std::isfinite(rel) && rel <= 1e-6);
    }

    // The planned split output is y_ref (split_k = plan.split_k is bit-identical above).
    const std::vector<float>& y = y_ref;
    // Exact FP8 x Q8 double reference on the full rows x cols geometry.
    const uint32_t nb = cols / 32u;
    double dot = 0.0, na = 0.0, nbb = 0.0, err2 = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        const float* wr = wf.data() + static_cast<size_t>(r) * cols;
        double ref = 0.0;
        for (uint32_t b = 0; b < nb; ++b) {
            double blk = 0.0;
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t c = b * 32u + j;
                blk += static_cast<double>(wr[c]) * static_cast<double>(act.q[c]);
            }
            ref += blk * static_cast<double>(act.d[b]);
        }
        const double g = static_cast<double>(y[r]);
        dot += ref * g; na += ref * ref; nbb += g * g;
        const double d = g - ref; err2 += d * d;
    }
    const double cos = (na > 0.0 && nbb > 0.0) ? dot / std::sqrt(na * nbb) : 0.0;
    const double rel = na > 0.0 ? std::sqrt(err2 / na) : 1.0;
    std::printf("  output cosine vs exact FP8 x Q8 = %.6f, relL2 = %.4f (%u rows)\n", cos, rel, rows);
    CHECK(std::isfinite(cos) && std::isfinite(rel) && cos >= 0.995);

    // Planner/dispatch contract: the narrow projection engages the split kernel with scratch bound.
    vegajet::vmds41::TrunkGemvIn tin;
    tin.w = a.w; tin.ws = a.ws; tin.x = a.x; tin.xs = a.xs; tin.y = a.y;
    tin.x_bytes = cols; tin.xs_bytes = uint64_t(nb) * 4u; tin.y_bytes = uint64_t(rows) * 4u;
    tin.rows = rows; tin.cols = cols; tin.fmt = vegajet::vmds41::kTrunkW4A8;
    tin.partials = a.partials; tin.partials_bytes = partials.size() * sizeof(float);
    tin.counters = a.counters; tin.counters_bytes = counters.size() * sizeof(uint32_t);
    vegajet::vmling::Dispatch d;
    CHECK(vegajet::vmds41::pack_trunk_gemv(tin, &d, &why));
    CHECK(d.symbol == "vj_ds41_trunk_gemv_sk" && d.kernarg_bytes == 80u && d.args.size() == 80u);
    CHECK(d.grid_x == 256u * std::min<uint32_t>(plan.total_wgs, 360u));
    return ShapeResult{cos, rel};
}

// A 40-layer backbone with the two Engram layers (1 and 14) selected, matching the real Recipe D geometry of the
// 162 standalone trunk_gemv_b calls (4 projections x 40 layers + 2 engram_kv). Only the geometry is used by the audit.
static vegajet::vmplan::Ds41Spec trunk_all_fake_spec() {
    using namespace vegajet::vmplan;
    Ds41Spec S;
    S.cfg.n_layers = 40;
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
    S.vocab = 129280; S.cand_block_size = 8; S.cand_topk_blocks = 2048; S.candidate_source = -1;
    S.engram_cols = 24; S.engram_head_dim = 256;
    S.toggles.trunk_gemv = true;
    S.toggles.trunk_all_w4 = true;
    S.toggles.woa_w4 = true;
    S.toggles.qkv_w4 = true;
    S.toggles.dspark = false;
    for (int id = 0; id < 40; ++id) {
        Ds41LayerSpec L;
        L.id = id; L.mtp = false; L.ratio = 0; L.engram = (id == 1 || id == 14);
        auto set = [&](const char* role, uint64_t rows, uint64_t cols) {
            Ds41Tensor t; t.rows = rows; t.cols = cols; t.dtype = "F8_E4M3"; L.t[role] = t;
        };
        set("attn_q_a.weight", 1280, 5120);
        set("attn_kv.weight", 512, 5120);
        set("attn_q_b.weight", 32768, 1280);
        set("attn_o_b.weight", 5120, 8192);
        if (L.engram) set("engram_kv.weight", 25600, 6144);
        S.layers.push_back(L);
        S.selection_backbone.push_back(id);
    }
    return S;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    // Batch scaling check: wq_a 1280x5120 -> 160 row tiles, split 2 -> 320 WGs; wkv 512x5120 -> 64 row tiles, split 4 -> 256 WGs.
    const auto p_wqa = vegajet::vmds41::plan_trunk_splitk(1280, 5120);
    const auto p_wkv = vegajet::vmds41::plan_trunk_splitk(512, 5120);
    CHECK(p_wqa.engaged && p_wqa.split_k == 2u && p_wqa.total_wgs == 320u && p_wqa.chunks == 5u);
    CHECK(p_wkv.engaged && p_wkv.split_k == 4u && p_wkv.total_wgs == 256u && p_wkv.chunks == 5u);
    // A projection already at/above the 240-WG grid stays non-split.
    CHECK(!vegajet::vmds41::plan_trunk_splitk(2048, 5120).engaged);

    const ShapeResult a = run_shape("wq_a", 1280u, 5120u, 0x51A701u);
    const ShapeResult b = run_shape("wkv", 512u, 5120u, 0x51A702u);

    // VJ_DS41_TRUNK_ALL_W4=1 umbrella role scoping + 162-call trunk_gemv_b replication audit on the real Recipe D geometry.
    {
        using vegajet::woa_w4::trunk_w4_role;
        CHECK(trunk_w4_role("engram_kv.weight", 1, false, true));
        CHECK(!trunk_w4_role("engram_kv.weight", 14, false, true));  // layers.14 MUST stay FP8 (cosine 0.9883)
        CHECK(!trunk_w4_role("engram_kv.weight", 1, false, false));
        CHECK(!trunk_w4_role("mtp_main_proj.weight", 0, true, true));
        CHECK(!trunk_w4_role("mtp_main_proj.weight", 1, true, true));
        CHECK(!trunk_w4_role("mtp_main_proj.weight", 0, true, false));
        CHECK(trunk_w4_role("attn_q_a.weight", -1, false, false));
        CHECK(trunk_w4_role("attn_kv.weight", -1, false, false));

        const vegajet::vmplan::Ds41Spec S = trunk_all_fake_spec();
        const vegajet::vmplan::TokenPlan p = vegajet::vmplan::lower_ds41(S, vegajet::vmplan::Ds41Recipe::DTrunkW4, 3);
        const vegajet::vmplan::TrunkAudit au = vegajet::vmplan::audit_trunk_gemv_b(S, p, vegajet::vmplan::Ds41Recipe::DTrunkW4, 3);
        std::printf("%s\n", au.text.c_str());
        CHECK(au.tp == 3u && au.total_calls == 162u && au.calls.size() == 162u);
        CHECK(au.replicated_calls == 162u);  // every trunk_gemv_b projection is replicated on all 3 ranks
        CHECK(au.wq_b_bytes == 40ull * 23592960ull);  // 40 x 23.59 MB = 943,718,400 B/rank
        CHECK(au.total_freed == 40ull * 3276800ull + 40ull * 1310720ull + 78643200ull);  // QKV_W4 + layer-1 engram W4
        std::map<std::string, uint32_t> counts;
        int layer1_eng = 0, layer14_eng = 0;
        for (const auto& c : au.calls) {
            CHECK(c.replicated);
            counts[c.role + "|" + c.opcode]++;
            if (c.role == "attn_q_a.weight" || c.role == "attn_kv.weight") CHECK(c.opcode == "W4A8");
            if (c.role == "attn_q_b.weight" || c.role == "attn_o_b.weight") CHECK(c.opcode == "W4A4");
            if (c.role == "engram_kv.weight") {
                if (c.layer == 1) { ++layer1_eng; CHECK(c.opcode == "W4A8" && c.mtp == false); }
                if (c.layer == 14) { ++layer14_eng; CHECK(c.opcode == "Q8" && c.mtp == false); }
            }
        }
        CHECK(counts["attn_q_a.weight|W4A8"] == 40u && counts["attn_kv.weight|W4A8"] == 40u);
        CHECK(counts["attn_q_b.weight|W4A4"] == 40u && counts["attn_o_b.weight|W4A4"] == 40u);
        CHECK(counts["engram_kv.weight|W4A8"] == 1u && counts["engram_kv.weight|Q8"] == 1u);
        CHECK(layer1_eng == 1 && layer14_eng == 1);

        // VJ_DS41_FUSE_QKV=1 must keep the W4A8 wq_a + wkv pair fused into one vj_ds41_trunk_gemv_dual launch per
        // backbone layer (two GemvQ4A8 ops sharing the Q8 activation image), not two standalone trunk_gemv launches.
        // The standalone trunk audit therefore stays at 82 calls (wq_b 40 + wo_b 40 + engram 2) and the plan is
        // exactly 40 launches shorter than the unfused plan.
        vegajet::vmplan::Ds41Spec F = S;
        F.toggles.fuse_qkv = true;
        const vegajet::vmplan::TokenPlan pf = vegajet::vmplan::lower_ds41(F, vegajet::vmplan::Ds41Recipe::DTrunkW4, 3);
        const vegajet::vmplan::TrunkAudit auf = vegajet::vmplan::audit_trunk_gemv_b(F, pf, vegajet::vmplan::Ds41Recipe::DTrunkW4, 3);
        uint32_t dual = 0;
        for (const auto& l : pf.launches) {
            if (l.tag == "trunk_gemv_dual") {
                ++dual;
                CHECK(l.ops.size() == 2u && l.ops[0] == vegajet::vm::GemvQ4A8 && l.ops[1] == vegajet::vm::GemvQ4A8);
                CHECK(l.roles.size() == 2u && l.roles[0] == "attn_q_a.weight" && l.roles[1] == "attn_kv.weight");
                CHECK(l.io.size() == 2u && l.io[0] == "qr<arq,ars" && l.io[1] == "kv<arq,ars");
            } else if (l.tag == "trunk_gemv") {
                for (const auto& role : l.roles)
                    CHECK(role != "attn_q_a.weight" && role != "attn_kv.weight");
            }
        }
        CHECK(dual == 40u);
        CHECK(pf.launches.size() + 40u == p.launches.size());
        CHECK(auf.total_calls == 82u && auf.calls.size() == 82u && auf.replicated_calls == 82u);
    }

    // Deliberate-corruption negative control: flip every packed W4 word and prove the same cosine metric rejects it.
    {
        const uint32_t rows = 16u, cols = 5120u, nb = cols / 32u;
        std::mt19937 rng(0xC0FFEEu);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> wf(static_cast<size_t>(rows) * cols), x(cols);
        for (float& v : wf) v = nd(rng);
        for (float& v : x) v = nd(rng);
        const qt::PackedVjQ4Dot8 p4 = qt::pack_f32_to_vj_q4_dot8(wf.data(), rows, cols, false);
        const uint64_t qs_bytes = static_cast<uint64_t>(p4.qs.size()) * 4u;
        std::vector<uint8_t> clean(qs_bytes + static_cast<uint64_t>(p4.ds.size()) * 2u);
        std::memcpy(clean.data(), p4.qs.data(), qs_bytes);
        std::memcpy(clean.data() + qs_bytes, p4.ds.data(), static_cast<uint64_t>(p4.ds.size()) * 2u);
        const Q8Act act = quant_q8(x, cols);
        std::vector<float> part(static_cast<size_t>(rows) * ((nb + 31u) / 32u), 0.0f);
        std::vector<uint32_t> cnt((rows + 7u) / 8u, 0u);
        const auto metric = [&](const std::vector<uint8_t>& w4) {
            std::vector<float> y(rows, 0.0f);
            TrunkGemvSplitArgs a{};
            a.w = reinterpret_cast<uint64_t>(w4.data());
            a.ws = reinterpret_cast<uint64_t>(w4.data() + qs_bytes);
            a.x = reinterpret_cast<uint64_t>(act.q.data());
            a.xs = reinterpret_cast<uint64_t>(act.d.data());
            a.y = reinterpret_cast<uint64_t>(y.data());
            a.rows = rows; a.cols = cols; a.format = kW4A8; a.flags = 0u;
            a.partials = reinterpret_cast<uint64_t>(part.data());
            a.counters = reinterpret_cast<uint64_t>(cnt.data());
            a.chunks = (nb + 31u) / 32u; a.split_k = 2u;
            vjds41trunk_b::vj_ds41_trunk_gemv_sk_cpu(a);
            double dot = 0.0, na = 0.0, nbb = 0.0;
            for (uint32_t r = 0; r < rows; ++r) {
                double ref = 0.0;
                for (uint32_t c = 0; c < cols; ++c)
                    ref += static_cast<double>(wf[static_cast<size_t>(r) * cols + c]) *
                           static_cast<double>(x[c]);
                const double g = static_cast<double>(y[r]);
                dot += ref * g; na += ref * ref; nbb += g * g;
            }
            return (na > 0.0 && nbb > 0.0) ? dot / std::sqrt(na * nbb) : 0.0;
        };
        const double cos_clean = metric(clean);
        std::vector<uint8_t> bad = clean;
        for (uint64_t i = 0; i < qs_bytes; ++i)
            bad[static_cast<size_t>(i)] ^= 0x88u;  // flip every nibble's sign bit
        const double cos_bad = metric(bad);
        std::printf("negative control: clean cosine %.6f corrupted cosine %.6f\n", cos_clean, cos_bad);
        CHECK(cos_clean >= 0.990 && cos_bad < cos_clean - 0.10);
    }

    std::printf("worst cosine = %.6f (gate >= 0.995); wq_a relL2 %.4f, wkv relL2 %.4f\n",
                std::min(a.cos, b.cos), a.rel, b.rel);
    std::printf(fails ? "test_ds41_qkv_w4_parity FAIL (%d)\n" : "test_ds41_qkv_w4_parity PASS\n", fails);
    return fails ? 1 : 0;
}
