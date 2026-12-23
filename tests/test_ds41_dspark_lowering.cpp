// SPDX-License-Identifier: AGPL-3.0-only
// Offline lowering test for the DS41 3-layer DSpark MTP chain (w29 Trap 5 + Opus Spec 3):
//   * VJ_DS41_DSPARK is opt-in (default 0 -> backbone-only / Raw M=1 untouched) and explicit 1 enables it.
//   * M <= 4 lowers to the <= 12 KiB LDS m4 template tags; M = 5..6 lowers to the separate m6 tags (never
//     lets kVerifyMaxM=6 push an M<=4 block onto the 16.1 KiB LDS cliff).
//   * DSparkAttention uses plain adjacent-pair RoPE theta 10000 with original_seq_len 0 (NO YaRN).
//   * BAR0 64-slot flag aliasing guard requires tile_rows >= 512 at M >= 4 for d_model 5120.
//   * The separated verify ABI exposes M<=4 (6912/9856 B) and M=6 (10368/14784 B) LDS tables.
#include "core/vm_lower_ds41.hpp"
#include "ops/kernels/vj_dspark_lookup.hpp"
#include "core/vj_ds41_day1_guards.hpp"
#include "core/vj_rope_complex_yarn.hpp"
#include "ops/kernels/vj_bar0_direct_push.hiph"
#include "ops/kernels/vj_ds41_verify_m.hip"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::vmplan;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static Ds41Spec fake_spec(uint32_t block_size) {
    Ds41Spec S;
    S.toggles.dspark = true;  // enabled explicitly for this lowering test; env default is checked below
    S.cfg.n_layers = 3;
    S.cfg.n_mtp_layers = 3;
    S.cfg.dspark_block_size = block_size;
    S.cfg.window_size = 128;
    S.cfg.rope_theta = 10000;
    S.cfg.rope_factor = 16;       // backbone YaRN block (must NOT leak into DSpark)
    S.cfg.original_seq_len = 65536;
    S.cfg.beta_fast = 32;
    S.cfg.beta_slow = 1;
    S.cfg.swiglu_limit = 10.0;
    S.cfg.route_scale = 1.5;
    S.cfg.norm_eps = 1e-20;
    S.hidden = 5120;
    S.heads = 64;
    S.head_dim = 512;
    S.rope = 64;
    S.q_lora = 1280;
    S.o_lora = 1024;
    S.o_groups = 8;
    S.window = 128;
    S.hc = 4;
    S.hc_iters = 20;
    S.hc_eps = 1e-6f;
    S.top_k = 6;
    S.n_experts = 384;
    S.mtp_top_k = 3;
    S.mtp_n_experts = 128;
    S.norm_topk_prob = true;
    S.swiglu_limit = 10.0f;
    S.route_scale = 1.5f;
    S.vocab = 129280;
    S.dspark_markov_rank = 256;
    S.dspark_noise_token_id = 128799;
    S.dspark_target_layer_ids = {0, 1, 2};
    S.cand_block_size = 8;
    S.cand_topk_blocks = 2048;
    S.candidate_source = -1;
    for (int id = 0; id < 3; ++id) {
        Ds41LayerSpec L;
        L.id = id;
        L.t["attn_norm.weight"] = {};
        S.layers.push_back(L);
        S.selection_backbone.push_back(id);
    }
    for (int id = 0; id < 3; ++id) {
        Ds41LayerSpec L;
        L.id = id;
        L.mtp = true;
        L.t["attn_norm.weight"] = {};
        S.layers.push_back(L);
        S.selection_mtp.push_back(id);
    }
    return S;
}

static void check_block(uint32_t block) {
    const Ds41Spec S = fake_spec(block);
    const bool small = block <= 4u;
    const uint32_t lds = 8192u + block * 512u * 2u;
    CHECK(lds == (small ? 12288u : (block == 5u ? 13312u : 14336u)));
    if (small) CHECK(lds <= 12288u);
    else CHECK(lds < 16128u);  // below the 16.1 KiB LDS cliff

    const TokenPlan p = lower_ds41(S, Ds41Recipe::B, 3);
    std::map<std::string, uint32_t> tags;
    for (const Launch& l : p.launches) ++tags[l.tag];
    CHECK(p.missing.empty());
    CHECK(tags["mtp_main_tap"] == 3);
    CHECK(tags["mtp_main_proj"] == 1);
    CHECK(tags["mtp_draft_embed"] == 1);
    CHECK(tags["mtp_prefill_seed"] == 3);
    CHECK(tags["mtp_main_kv"] == 3);
    CHECK(tags["mtp_inv_rope"] == 3);
    CHECK(tags["mtp_conflict_never"] == 0);
    CHECK(tags["mtp_head_collapse"] == 1 && tags["mtp_head_norm"] == 1 && tags["mtp_head_base"] == 1);
    CHECK(tags["mtp_confidence"] == 1);
    CHECK(tags["mtp_markov_embed"] == block);
    CHECK(tags["mtp_markov_full_tp"] == block);
    CHECK(tags[small ? "mtp_attn_m4" : "mtp_attn_m6"] == 6);
    CHECK(tags[small ? "mtp_ffn_m4" : "mtp_ffn_m6"] == 3);
    CHECK(tags[small ? "mtp_attn_m6" : "mtp_attn_m4"] == 0);
    CHECK(tags[small ? "mtp_ffn_m6" : "mtp_ffn_m4"] == 0);

    for (const Launch& l : p.launches) {
        if (l.tag == "mtp_draft_embed" || l.tag == "mtp_markov_embed") {
            CHECK(l.ops.size() == 1 && l.ops[0] == vm::DsparkLookup);
            CHECK(l.attrs.at("vocab") > 0);
            CHECK(l.roles[0] == (l.tag == "mtp_draft_embed" ? "/token_embd.weight" : "mtp_markov_embed.weight"));
        }
        if (l.tag == "mtp_main_proj") {
            CHECK(l.attrs.at("m_block") == block);
            CHECK(l.attrs.at("m_verify") == block + 1u);
            CHECK(l.attrs.at("m_small_max") == 4u && l.attrs.at("m_large_max") == 6u);
            CHECK(l.attrs.at("lds_bytes") == lds && l.attrs.at("lds_small_max") == 12288u);
            CHECK(l.attrs.at("mtp_path_m6") == (small ? 0.0 : 1.0));
            CHECK(l.attrs.at("targets") == 3u && l.attrs.at("forbid_eh_proj") == 1.0);
            CHECK(l.attrs.at("in_dim") == 15360u && l.attrs.at("dim") == 5120u);
        }
        if (l.tag == "mtp_ffn_m4" || l.tag == "mtp_ffn_m6") {
            CHECK(l.attrs.at("m_dispatch_m6") == (small ? 0.0 : 1.0));
            CHECK(l.attrs.at("n_experts") == 128u && l.attrs.at("top_k") == 3u);
            CHECK(l.attrs.at("swiglu_limit") == 10.0 && l.attrs.at("shared_expert") == 1.0);
        }
        const bool rope_launch = l.tag == "mtp_prefill_seed" || l.tag == "mtp_attn_m4" || l.tag == "mtp_attn_m6" ||
                                 l.tag == "mtp_main_kv" || l.tag == "mtp_inv_rope";
        if (rope_launch) {
            CHECK(l.attrs.count("rope_theta") && l.attrs.at("rope_theta") == 10000.0);
            CHECK(l.attrs.count("rope_factor") && l.attrs.at("rope_factor") == 0.0);
            CHECK(l.attrs.count("rope_yarn") && l.attrs.at("rope_yarn") == 0.0);
        }
        if (l.tag.rfind("mtp_", 0) == 0 && l.tag != "mtp_main_tap") {
            // Every DSpark-block launch carries the block LDS/path attrs (push() copies them onto each cur_mtp launch).
            CHECK(l.attrs.at("m_block") == block);
            CHECK(l.attrs.at("lds_bytes") == lds);
            CHECK(l.attrs.at("mtp_path_m6") == (small ? 0.0 : 1.0));
        }
    }
}

int main() {
    {
        const float table[] = {1, 2, 3, 4, 5, 6};
        uint32_t id = 2;
        float out[9] = {};
        vm::VjVmOpDesc op{};
        op.opcode = vm::DsparkLookup;
        op.rows = 4;
        op.cols = 2;
        op.ptr0 = reinterpret_cast<uint64_t>(table);
        op.ptr1 = reinterpret_cast<uint64_t>(&id);
        op.ptr2 = reinterpret_cast<uint64_t>(out);
        op.ptr3 = 2;  // two HC streams per slot
        op.ptr4 = 1;  // noise row
        op.aux0 = 3;
        for (unsigned lane = 0; lane < 3; ++lane) vm::dspark_lookup(op, lane, 3);
        const float expected[] = {5, 6, 5, 6, 3, 4, 3, 4, 0};
        CHECK(std::memcmp(out, expected, sizeof(out)) == 0);
        op.rows = op.ptr3 = 1;
        id = 0;
        vm::dspark_lookup(op, 0, 1);
        CHECK(out[0] == 1 && out[1] == 2 && out[2] == 5);
        id = op.aux0;  // corrupt ID must not index beyond the table
        vm::dspark_lookup(op, 0, 1);
        CHECK(out[0] == 0 && out[1] == 0 && out[2] == 5);
    }
    // 1. VJ_DS41_DSPARK opt-in: unset / 0 / false -> off; explicit 1 / on / true / yes -> on.
    static const char* env_val = nullptr;
    static const char* env_name = nullptr;
    const auto gv = [](const char* n) -> const char* { return env_name && std::strcmp(n, env_name) == 0 ? env_val : nullptr; };
    env_name = "VJ_DS41_DSPARK";
    env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).dspark);
    for (const char* off : {"0", "off", "false", "no"}) {
        env_val = off;
        CHECK(!ds41_toggles_from_env(gv).dspark);
    }
    for (const char* on : {"1", "on", "true", "yes"}) {
        env_val = on;
        CHECK(ds41_toggles_from_env(gv).dspark);
    }
    env_name = nullptr;
    env_val = nullptr;
    CHECK(ds41_toggles_from_env(gv).hc && ds41_toggles_from_env(gv).aux);  // backbone toggles stay default on

    // 2. Lowering with M=4 (m4 object), M=5 and M=6 (m6 object).
    for (uint32_t b : {4u, 5u, 6u}) check_block(b);

    // 3. DSpark RoPE is plain adjacent-pair theta 10000 with NO YaRN.
    const ds41::RopeParams plain = ds41::ds41_sliding_rope(64);
    const ds41::RopeParams comp = ds41::ds41_compressed_rope(64);
    CHECK(plain.base == 10000.0f && plain.original_seq_len == 0);
    CHECK(comp.base == 160000.0f && comp.original_seq_len == 65536 && comp.factor == 16.0f);
    const std::vector<float> fp = ds41::inv_freq(plain);
    const std::vector<float> fc = ds41::inv_freq(comp);
    CHECK(fp.size() == 32 && fc.size() == 32);
    double worst = 0.0;
    for (int i = 0; i < 32; ++i) {
        const double want = 1.0 / std::pow(10000.0, 2.0 * i / 64.0);
        worst = std::max(worst, std::fabs(double(fp[i]) - want));
    }
    CHECK(worst < 1e-6);
    CHECK(std::fabs(double(fp[0]) - 1.0) < 1e-7 && std::fabs(double(fc[0]) - 1.0) < 1e-7);
    CHECK(std::fabs(double(fp[1]) - double(fc[1])) > 1e-3);  // YaRN changes the pair frequencies; DSpark must not use fc
    // Adjacent-pair rotation (x0 + i x1) vs split-half negative control must differ.
    float adj[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float split[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    const float cs[2] = {0.0f, 0.0f}, sn[2] = {1.0f, 1.0f};
    ds41::rotate_adjacent(adj, cs, sn, 2, false);
    ds41::rotate_split_half_negative_control(split, cs, sn, 2, false);
    CHECK(std::fabs(adj[0]) < 1e-6f && std::fabs(adj[1] - 1.0f) < 1e-6f);
    CHECK(std::fabs(split[0]) < 1e-6f && std::fabs(split[2] - 1.0f) < 1e-6f);
    CHECK(std::memcmp(adj, split, sizeof adj) != 0);

    // 4. BAR0 64-slot flag aliasing guard at M>=4, d_model 5120: 256-row tiles alias, >=512 do not.
    using vegajet::bar0::tiles_alias_free;
    using vegajet::bar0::min_alias_free_tile_rows;
    vegajet::vmar::ArTileDesc d{};
    d.n = 3; d.epoch = 1;
    d.rows = 4u * 5120u; d.tile_rows = 256u;
    CHECK(!tiles_alias_free(d));  // 80 tiles > 64 -> tile 64 aliases tile 0
    d.tile_rows = 512u;
    CHECK(tiles_alias_free(d));   // 40 tiles
    d.rows = 6u * 5120u;
    CHECK(tiles_alias_free(d));   // 60 tiles
    d.rows = 7u * 5120u;
    CHECK(!tiles_alias_free(d));  // 70 tiles alias at 512
    d.tile_rows = min_alias_free_tile_rows(7u * 5120u);
    CHECK(d.tile_rows == 768u && tiles_alias_free(d));
    CHECK(min_alias_free_tile_rows(4u * 5120u) == 512u);
    CHECK(min_alias_free_tile_rows(6u * 5120u) == 512u);
    CHECK(vegajet::vmar::ar_tiles(d) == 47u);
    CHECK(::ds41::guards::ar_tiles_for(1u, 4u * 5120u, 256u) == 80u);
    CHECK(::ds41::guards::ar_tiles_for(1u, 4u * 5120u, 512u) == 40u);
    CHECK(::ds41::guards::ar_tiles_for(1u, 6u * 5120u, 512u) == 60u);

    // 5. Separated verify template instantiations: M<=4 LDS <= 12 KiB, M=6 LDS < 16.1 KiB.
    CHECK(vjverify::verify_gu_lds_bytes(4u) == 6912u && vjverify::verify_down_lds_bytes(4u) == 9856u);
    CHECK(vjverify::verify_gu_lds_bytes(4u) <= 12288u && vjverify::verify_down_total_lds_bytes(4u) == 10180u);
    CHECK(vjverify::verify_down_total_lds_bytes(4u) <= 12288u);
    CHECK(vjverify::verify_gu_lds_bytes(6u) == 10368u && vjverify::verify_down_lds_bytes(6u) == 14784u);
    CHECK(vjverify::verify_down_total_lds_bytes(6u) == 15268u && vjverify::verify_down_total_lds_bytes(6u) < 16128u);
    CHECK(vjverify::verify_down_descriptor_tile_rows(4u) >= 512u);
    CHECK(vjverify::verify_down_descriptor_tile_rows(6u) >= 512u);
    CHECK(vjverify::verify_down_grid() == 59u);

    if (fails) { std::printf("test_ds41_dspark_lowering: %d FAIL\n", fails); return 1; }
    std::puts("test_ds41_dspark_lowering: PASS");
    return 0;
}
