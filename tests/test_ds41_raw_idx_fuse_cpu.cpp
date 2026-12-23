// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU parity gate for VJ_DS41_RAW_IDX_FUSE=1.
//
//  * fused vj_ds41_raw_idx_score_select CPU replay is bit-exact against
//    vj_ds41_cpu_idx_score + vj_ds41_cpu_idx_select_fast (and the fused
//    fp4 iq quantiser against vj_ds41_cpu_fp4_row_fast) across
//    cv = 0, 1, 20, 128, 512, 1024 and flags 0..3 (mask build/use);
//  * cv <= 512 keeps score (and unneeded fp4 iq) untouched (zero global
//    score roundtrip) while emitting the exact identity selection;
//  * packer ABI and opt-in toggle parsing; 40-layer plan collapse.
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"
#define VJ_DS41_RAW_IDX_CPU_EMU 1
#include "ops/kernels/vj_ds41_raw_idx_score_select.hip"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_lower_ds41.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace vegajet;
namespace vp = vmplan;
int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

uint64_t va(const void* p) { return reinterpret_cast<uint64_t>(p); }

void run_case(uint32_t cv, uint32_t flags, bool fuse_fp4, uint32_t bs, uint32_t kblocks, uint32_t seed) {
    const uint32_t heads = 32, dim = 128;
    const uint32_t n_max = std::max<uint32_t>(cv, 512u);
    std::mt19937 rng(seed ^ (cv * 2654435761u) ^ (flags << 8) ^ (fuse_fp4 ? 17u : 3u));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> iq_raw(size_t(heads) * dim), iq_pre(size_t(heads) * dim);
    for (auto& v : iq_raw) v = nd(rng);
    for (auto& v : iq_pre) v = nd(rng);
    std::vector<float> ikey(size_t(n_max) * dim);
    for (auto& v : ikey) v = nd(rng);
    // Inject repeated / zero rows and a few negative-infinite mask holes to exercise ties.
    if (n_max >= 8u) {
        for (uint32_t d = 0; d < dim; ++d) {
            ikey[2u * dim + d] = ikey[0u * dim + d];
            ikey[5u * dim + d] = 0.0f;
            ikey[6u * dim + d] = 0.0f;
        }
    }
    std::vector<float> iw(heads);
    for (auto& v : iw) v = nd(rng);

    std::vector<float> iqf_ref(iq_pre);
    if (fuse_fp4) {
        std::fill(iqf_ref.begin(), iqf_ref.end(), -777.0f);
        vj_ds41_cpu_fp4_row_fast(iq_raw.data(), iqf_ref.data(), heads, dim, 0, 0);
    }
    std::vector<float> score_ref(n_max, -123.25f);
    vj_ds41_cpu_idx_score(iqf_ref.data(), ikey.data(), iw.data(), score_ref.data(), cv, heads, dim);
    std::vector<int32_t> sel_ref(512, -77);
    std::vector<uint8_t> mask_ref(n_max, 0xA5);
    if (flags & 2u)
        for (uint32_t i = 0; i < n_max; ++i) mask_ref[i] = (rng() % 100u < 55u) ? 1u : 0u;
    std::vector<uint8_t> mask_fused = mask_ref;
    vj_ds41_cpu_idx_select_fast(score_ref.data(), sel_ref.data(), mask_ref.data(), cv, flags, bs, kblocks);

    std::vector<float> iqf_fused(iq_pre.size(), 555.0f);
    if (fuse_fp4) std::fill(iqf_fused.begin(), iqf_fused.end(), 555.0f);
    else iqf_fused = iq_pre;
    std::vector<float> score_fused(n_max, 999.0f);
    std::vector<int32_t> sel_fused(512, -99);

    vjrawidx::Args a{};
    a.iq = va(fuse_fp4 ? iqf_fused.data() : iqf_fused.data());
    a.ikey = va(ikey.data());
    a.iw = va(iw.data());
    a.score = va(score_fused.data());
    a.sel = va(sel_fused.data());
    a.cand_mask = va(mask_fused.data());
    a.iq_raw = fuse_fp4 ? va(iq_raw.data()) : 0ull;
    a.n = cv; a.heads = heads; a.dim = dim;
    a.flags = flags | (fuse_fp4 ? vjrawidx::kSelFuseFp4 : 0u);
    a.block_size = bs; a.topk_blocks = kblocks;
    vj_ds41_raw_idx_score_select_cpu(a);

    CHECK(sel_fused == sel_ref);
    CHECK(mask_fused == mask_ref);
    if (fuse_fp4 && (cv > 512u || (flags & 1u))) CHECK(iqf_fused == iqf_ref);
    if (cv > 512u) {
        CHECK(score_fused == score_ref);
    } else {
        // Zero global score roundtrip on the in-LDS path.
        bool untouched = true;
        for (float v : score_fused) untouched = untouched && (v == 999.0f);
        CHECK(untouched);
        // No score and no mask-build consumer means even fp4 iq is dead.
        if (fuse_fp4 && !(flags & 1u)) {
            bool q_untouched = true;
            for (float v : iqf_fused) q_untouched = q_untouched && (v == 555.0f);
            CHECK(q_untouched);
        }
        // Direct pass-through when cv <= topk.
        for (uint32_t j = 0; j < 512u; ++j) CHECK(sel_fused[j] == (j < cv ? int32_t(j) : -1));
    }
}

void test_packer_and_toggles() {
    vmling::Dispatch d;
    uint32_t off = 0;
    std::string why;
    vmds41::RawIdxScoreSelectIn in{};
    in.iq = 1; in.ikey = 2; in.iw = 3; in.score = 4; in.sel = 5; in.cand_mask = 6;
    in.iq_raw = 7; in.iq_bytes = 32ull * 128 * 4; in.ikey_bytes = 512ull * 128 * 4;
    in.score_bytes = 512ull * 4; in.sel_bytes = 512ull * 4;
    in.n_max = 512; in.heads = 32; in.dim = 128; in.flags = 1; in.fuse_fp4 = true;
    CHECK(vmds41::pack_raw_idx_score_select(in, &d, &off, &why));
    CHECK(d.symbol == "vj_ds41_raw_idx_score_select" && d.object == "vj_ds41_raw_idx_score_select.hsaco");
    CHECK(d.args.size() == 80u && off == 56u && d.wg_x == 256u && d.grid_x == 256u);
    vjrawidx::Args packed{};
    std::memcpy(&packed, d.args.data(), sizeof packed);
    CHECK(packed.iq == 1 && packed.ikey == 2 && packed.iw == 3 && packed.score == 4 && packed.sel == 5 &&
          packed.cand_mask == 6 && packed.iq_raw == 7 && packed.n == 0 && packed.heads == 32 && packed.dim == 128 &&
          packed.flags == (1u | 4u) && packed.block_size == 8 && packed.topk_blocks == 2048);
    auto bad = in; bad.heads = 33; CHECK(!vmds41::pack_raw_idx_score_select(bad, &d, &off, &why));
    bad = in; bad.n_max = 0; CHECK(!vmds41::pack_raw_idx_score_select(bad, &d, &off, &why));
    bad = in; bad.ikey_bytes -= 4; CHECK(!vmds41::pack_raw_idx_score_select(bad, &d, &off, &why));
    bad = in; bad.flags = 2; bad.cand_mask = 0; CHECK(!vmds41::pack_raw_idx_score_select(bad, &d, &off, &why));
    bad = in; bad.fuse_fp4 = true; bad.iq_raw = 0; CHECK(!vmds41::pack_raw_idx_score_select(bad, &d, &off, &why));
    bad = in; bad.fuse_fp4 = true; bad.dim = 100; CHECK(!vmds41::pack_raw_idx_score_select(bad, &d, &off, &why));
    bad = in; bad.flags = 4; CHECK(!vmds41::pack_raw_idx_score_select(bad, &d, &off, &why));

    const auto old_fp = std::getenv("VJ_DS41_FAST_PREFILL");
    const auto old_ds = std::getenv("VJ_DS41_DSPARK");
    const auto old_vf = std::getenv("VEGAJET_DS41_VERIFY");
    const auto old_ri = std::getenv("VJ_DS41_RAW_IDX_FUSE");
    const std::string sfp = old_fp ? old_fp : "", sds = old_ds ? old_ds : "", svf = old_vf ? old_vf : "",
                      sri = old_ri ? old_ri : "";
    ::setenv("VJ_DS41_FAST_PREFILL", "0", 1);
    ::setenv("VJ_DS41_DSPARK", "0", 1);
    ::setenv("VEGAJET_DS41_VERIFY", "0", 1);
    ::unsetenv("VJ_DS41_RAW_IDX_FUSE");
    CHECK(!vp::ds41_toggles_from_env().raw_idx_fuse);
    for (const char* v : {"1", "on", "true", "yes"}) {
        ::setenv("VJ_DS41_RAW_IDX_FUSE", v, 1);
        CHECK(vp::ds41_toggles_from_env().raw_idx_fuse);
    }
    for (const char* v : {"0", "off", "false", "no", ""}) {
        ::setenv("VJ_DS41_RAW_IDX_FUSE", v, 1);
        CHECK(!vp::ds41_toggles_from_env().raw_idx_fuse);
    }
    if (old_fp) ::setenv("VJ_DS41_FAST_PREFILL", sfp.c_str(), 1); else ::unsetenv("VJ_DS41_FAST_PREFILL");
    if (old_ds) ::setenv("VJ_DS41_DSPARK", sds.c_str(), 1); else ::unsetenv("VJ_DS41_DSPARK");
    if (old_vf) ::setenv("VEGAJET_DS41_VERIFY", svf.c_str(), 1); else ::unsetenv("VEGAJET_DS41_VERIFY");
    if (old_ri) ::setenv("VJ_DS41_RAW_IDX_FUSE", sri.c_str(), 1); else ::unsetenv("VJ_DS41_RAW_IDX_FUSE");
}

vp::Ds41Spec plan_spec(bool fuse) {
    vp::Ds41Spec s;
    s.cfg.n_layers = 40; s.cfg.norm_eps = 1e-20f;
    s.hidden = 5120; s.heads = 64; s.head_dim = 512; s.rope = 64;
    s.q_lora = 1280; s.o_lora = 1024; s.o_groups = 8; s.window = 128;
    s.idx_heads = 32; s.idx_dim = 128; s.idx_topk = 512;
    s.hc = 4; s.hc_iters = 20; s.hc_eps = 1e-6f;
    s.top_k = 6; s.n_experts = 384; s.vocab = 129280;
    s.norm_topk_prob = true; s.swiglu_limit = 10.0f; s.route_scale = 1.5f;
    s.engram_cols = 24; s.engram_head_dim = 256;
    s.cand_block_size = 8; s.cand_topk_blocks = 2048; s.candidate_source = 2;
    s.cfg.kv_source_layers = {2, 10, 20, 30};
    s.cfg.index_source_layers = {2, 6, 10, 15, 20, 25, 30, 35};
    for (int id = 0; id < 40; ++id) {
        vp::Ds41LayerSpec l;
        l.id = id;
        l.ratio = id < 2 ? 0 : id < 20 ? 2 : 16;
        l.kv_source = ::ds41::guards::contains(s.cfg.kv_source_layers, id);
        l.index_source = ::ds41::guards::contains(s.cfg.index_source_layers, id);
        l.engram = id == 1 || id == 14;
        if (l.kv_source) {
            l.t["attn_comp_kv.weight"] = {};
            l.t["attn_comp_gate.weight"] = {};
            l.t["indexer.attn_k.weight"] = {};
        }
        if (l.engram) {
            auto& w = l.t["engram_kv.weight"];
            w.rows = 5ull * s.hidden; w.cols = uint64_t(s.engram_cols) * s.engram_head_dim;
            w.dtype = "F8_E4M3";
        }
        s.layers.push_back(l);
        s.selection_backbone.push_back(id);
    }
    auto& t = s.toggles;
    t.hc_fused = t.woa_tp3 = t.trunk_gemv = t.fuse_qkv = t.rms_quant = true;
    t.fuse_rope_ring = t.k7_moe = t.k7_fuse_q = t.k7_hc_post = t.router_fused = true;
    t.fast_head = true;
    t.zero_vm_blocks = true;
    t.raw_idx_fuse = fuse;
    return s;
}

void test_plan_collapse() {
    const auto p_off = vp::lower_ds41(plan_spec(false), vp::Ds41Recipe::DTrunkW4, 3);
    const auto p_on = vp::lower_ds41(plan_spec(true), vp::Ds41Recipe::DTrunkW4, 3);
    CHECK(p_off.complete() && p_on.complete());
    std::map<std::string, int> off_tags, on_tags;
    for (const auto& l : p_off.launches) ++off_tags[l.tag];
    for (const auto& l : p_on.launches) ++on_tags[l.tag];
    CHECK(off_tags[vmds41::kTagCsaFp4] == 16 && off_tags[vmds41::kTagCsaScore] == 8 &&
          off_tags[vmds41::kTagCsaSelect] == 8 && off_tags[vmds41::kTagCsaScoreSelect] == 0);
    CHECK(on_tags[vmds41::kTagCsaFp4] == 8 && on_tags[vmds41::kTagCsaScore] == 0 &&
          on_tags[vmds41::kTagCsaSelect] == 0 && on_tags[vmds41::kTagCsaScoreSelect] == 8);
    CHECK(p_off.launches.size() == p_on.launches.size() + 16u);
    for (const auto& l : p_on.launches) {
        if (l.tag != vmds41::kTagCsaScoreSelect) continue;
        CHECK(l.io.size() == 1u && l.io[0] == "<iq,iw");
        CHECK(l.attrs.at("heads") == 32.0 && l.attrs.at("dim") == 128.0 && l.attrs.at("fuse_fp4") == 1.0);
        CHECK(l.attrs.count("src_ratio") && l.attrs.count("kv_src"));
    }
}
}  // namespace

int main() {
    test_packer_and_toggles();
    test_plan_collapse();
    for (uint32_t cv : {0u, 1u, 20u, 128u, 512u, 1024u}) {
        for (uint32_t flags : {0u, 1u, 2u, 3u}) {
            run_case(cv, flags, false, 8u, 2048u, 0x100u + cv + flags);
            run_case(cv, flags, true, 8u, 2048u, 0x200u + cv + flags);
        }
    }
    for (uint32_t bs : {1u, 2u, 4u, 16u}) {
        run_case(137u, 1u, true, bs, 8u, 0x700u + bs);
        run_case(513u, 2u, true, bs, 8u, 0x800u + bs);
    }
    if (fails) { std::printf("test_ds41_raw_idx_fuse_cpu: %d FAILED\n", fails); return 1; }
    std::puts("test_ds41_raw_idx_fuse_cpu: PASS");
    return 0;
}
