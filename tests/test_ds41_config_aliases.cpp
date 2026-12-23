// SPDX-License-Identifier: AGPL-3.0-only
// w29 s3.1 / s3.3 / s3.1-MTP: load_ds41_spec reads BOTH config spellings -- the HF text_config keys (hidden_size, num_hidden_layers,
// ...) and the keys the checkpoint's own inference/config.json ships (dim, n_layers, ...) -- and produces the identical spec.
// Also: the DSpark router is 128 routed / top-3 (not the backbone's 384), norm_topk_prob defaults to true when absent, and the
// seven VJ_DS41_* toggles parse. Hermetic: a two-tensor safetensors file + a config.json written to a temp directory.
#include "core/vm_ds41_dispatch.hpp"
#include "tests/ds41_plan_fixture.hpp"

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

using namespace vegajet;
using namespace vegajet::vmplan;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static void write_shard(const std::string& dir) {
    const std::string hdr =
        "{\"layers.0.attn_norm.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]},"
        "\"layers.1.attn_norm.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[16,32]},"
        "\"mtp.0.attn_norm.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[32,48]}}";
    std::ofstream f(dir + "/model-00001-of-00001.safetensors", std::ios::binary);
    uint64_t n = hdr.size();
    unsigned char le[8];
    for (int i = 0; i < 8; ++i) le[i] = static_cast<unsigned char>(n >> (8 * i));
    f.write(reinterpret_cast<const char*>(le), 8);
    f << hdr;
    const char zeros[48] = {};
    f.write(zeros, 48);
}
static void write_cfg(const std::string& dir, const std::string& body) { std::ofstream(dir + "/config.json") << body; }

static const char* kHf =
    "{\"text_config\":{\"vocab_size\":129280,\"hidden_size\":5120,\"moe_intermediate_size\":2304,\"num_hidden_layers\":2,"
    "\"num_attention_heads\":64,\"head_dim\":512,\"qk_rope_head_dim\":64,\"q_lora_rank\":1280,\"o_lora_rank\":1024,\"o_groups\":8,"
    "\"swiglu_limit\":10.0,\"rms_norm_eps\":1e-20,\"rope_theta\":10000,\"rope_scaling\":{\"factor\":16,\"beta_fast\":32,\"beta_slow\":1,"
    "\"original_max_position_embeddings\":65536},\"n_routed_experts\":384,\"num_experts_per_tok\":6,\"scoring_func\":\"sqrtsoftplus\","
    "\"norm_topk_prob\":true,\"routed_scaling_factor\":1.5,\"sliding_window\":128,\"compress_ratios\":[0,0,0],\"compress_rope_theta\":160000,"
    "\"kv_source_layer_ids\":[1],\"index_source_layer_ids\":[1],\"candidate_source_layer_id\":1,\"candidate_topk_blocks\":2048,"
    "\"candidate_block_size\":8,\"hc_mult\":4,\"hc_sinkhorn_iters\":20,\"hc_eps\":1e-06,\"engram_layer_ids\":[],\"engram_max_ngram_size\":4,"
    "\"engram_n_heads\":8,\"engram_head_dim\":256,\"num_nextn_predict_layers\":1,\"dspark_block_size\":5,\"dspark_n_routed_experts\":128,"
    "\"dspark_num_experts_per_tok\":3,\"index_n_heads\":32,\"index_head_dim\":128,\"index_topk\":512}}";
// the checkpoint's inference/config.json spelling: flat, no norm_topk_prob, YaRN spelled flat
static const char* kCk =
    "{\"vocab_size\":129280,\"dim\":5120,\"moe_inter_dim\":2304,\"n_layers\":2,\"n_mtp_layers\":1,\"dspark_block_size\":5,"
    "\"dspark_n_routed_experts\":128,\"dspark_n_activated_experts\":3,\"n_heads\":64,\"n_routed_experts\":384,\"n_activated_experts\":6,"
    "\"score_func\":\"sqrtsoftplus\",\"route_scale\":1.5,\"swiglu_limit\":10.0,\"q_lora_rank\":1280,\"head_dim\":512,\"rope_head_dim\":64,"
    "\"norm_eps\":1e-20,\"o_groups\":8,\"o_lora_rank\":1024,\"window_size\":128,\"kv_source_layers\":[1],\"index_source_layers\":[1],"
    "\"original_seq_len\":65536,\"rope_theta\":10000,\"rope_factor\":16,\"beta_fast\":32,\"beta_slow\":1,\"index_n_heads\":32,"
    "\"index_head_dim\":128,\"index_topk\":512,\"candidate_source_layer\":1,\"candidate_topk_blocks\":2048,\"candidate_block_size\":8,"
    "\"hc_mult\":4,\"hc_sinkhorn_iters\":20,\"hc_eps\":1e-06,\"engram_layer_ids\":[],\"engram_max_ngram_size\":4,\"engram_n_heads\":8,"
    "\"engram_head_dim\":256,\"compress_rope_theta\":160000,\"compress_ratios\":[0,0,0]}";

static bool load(const std::string& dir, const char* cfg, Ds41Spec* S, std::string* err) {
    write_cfg(dir, cfg);
    SafetensorsSet set;
    if (!set.open(dir)) { *err = set.error(); return false; }
    return load_ds41_spec(set, "all", "all", *S, err);
}

static void check_k7_v3_plan() {
    auto s = ds41_plan_test::fixture();
    const auto recipe = ds41_plan_test::recipe;
    s.toggles.k7_moe = true;
    s.toggles.k7_hc_post = true;
    const auto off = lower_ds41(s, recipe, 3);
    s.toggles.k7_v3 = true;
    const auto on = lower_ds41(s, recipe, 3);
    CHECK(off.complete() && on.complete());
    CHECK(ds41_plan_test::count(off, vmds41::kTagK7Quant) == 40);
    CHECK(ds41_plan_test::count(on, vmds41::kTagK7Quant) == 0);
    CHECK(ds41_plan_test::count(on, vmds41::kTagK7Gu) == 40);
    CHECK(ds41_plan_test::count(on, vmds41::kTagK7Down) == 40);
    for (const auto& l : off.launches) CHECK(!l.attrs.count("k7_v3"));
    for (size_t i = 0; i < on.launches.size(); ++i) {
        const auto& l = on.launches[i];
        if (l.tag == vmds41::kTagK7Gu) {
            CHECK(l.attrs.count("k7_v3") && l.attrs.count("fuse_q"));
            CHECK(i + 1u < on.launches.size() && on.launches[i + 1u].tag == vmds41::kTagK7Down);
        }
        if (l.tag == vmds41::kTagK7Down)
            CHECK(l.attrs.count("k7_v3") && l.attrs.count("k7_hc_post"));
    }
    s.toggles.hybrid_q2_layers = {0};
    const auto hybrid = lower_ds41(s, recipe, 3);
    CHECK(hybrid.complete() && ds41_plan_test::count(hybrid, vmds41::kTagK7Q2) == 1);
    for (const auto& l : hybrid.launches)
        if (l.layer == 0) CHECK(!l.attrs.count("k7_v3"));
    s.toggles.hybrid_q2_layers.clear();
    s.toggles.fuse_attn_boundary = true;
    const auto boundary = lower_ds41(s, recipe, 3);
    CHECK(boundary.complete() && ds41_plan_test::count(boundary, vmds41::kTagHcAttnBoundaryFused) == 39);
    for (const auto& l : boundary.launches)
        if (l.layer < 39) CHECK(!l.attrs.count("k7_v3"));
}

int main() {
    check_k7_v3_plan();
    char tmpl[] = "vj_ds41_cfg_XXXXXX";
    const char* d = mkdtemp(tmpl);
    if (!d) { std::puts("mkdtemp failed"); return 1; }
    const std::string dir = d;
    write_shard(dir);
    Ds41Spec a, b;
    std::string ea, eb;
    ::unsetenv("VJ_DS41_DSPARK");  // default 0: Raw M=1 / backbone-only plan
    // Hermetic per-toggle A/B checks even when the caller shell exports the umbrella or an individual W4 lever.
    ::unsetenv("VJ_DS41_TRUNK_ALL_W4");
    ::unsetenv("VJ_DS41_WOA_W4");
    ::unsetenv("VJ_DS41_QKV_W4");
    CHECK(load(dir, kHf, &a, &ea));
    CHECK(load(dir, kCk, &b, &eb));
    if (!ea.empty() || !eb.empty()) std::printf("errors: hf='%s' checkpoint='%s'\n", ea.c_str(), eb.c_str());
    for (const Ds41Spec* S : {&a, &b}) {
        CHECK(S->cfg.n_layers == 2 && S->cfg.n_mtp_layers == 1 && S->cfg.dim == 5120);
        CHECK(S->hidden == 5120 && S->heads == 64 && S->head_dim == 512 && S->rope == 64);
        CHECK(S->window == 128 && S->cfg.window_size == 128);
        CHECK(S->top_k == 6 && S->n_experts == 384);
        CHECK(S->mtp_top_k == 3 && S->mtp_n_experts == 128);          // the DSpark router: 128 routed / top-3
        CHECK(S->route_scale == 1.5f && S->cfg.route_scale == 1.5);
        CHECK(S->cfg.norm_eps == 1e-20);
        CHECK(S->cfg.score_func == "sqrtsoftplus");
        CHECK(S->norm_topk_prob);                                      // true: configured (HF) or the ModelArgs default (checkpoint)
        CHECK(S->cfg.kv_source_layers == std::vector<int>{1} && S->cfg.index_source_layers == std::vector<int>{1});
        CHECK(S->candidate_source == 1);
        CHECK(S->cfg.rope_factor == 16 && S->cfg.original_seq_len == 65536 && S->cfg.beta_fast == 32 && S->cfg.beta_slow == 1);
        CHECK(S->layers.size() == 2 && S->selection_mtp.empty());      // VJ_DS41_DSPARK unset -> default 0, no MTP block
    }
    // Backbone-only default plans from both spellings are identical and contain no mtp_* launches.
    for (const auto& entry : {std::pair{"sqrtsoftplus", "sigmoid"}, {"\"norm_topk_prob\":true", "\"norm_topk_prob\":false"},
                              {"\"routed_scaling_factor\":1.5", "\"routed_scaling_factor\":1.0"},
                              {"\"num_experts_per_tok\":6", "\"num_experts_per_tok\":5"}}) {
        std::string bad(kHf), err;
        bad.replace(bad.find(entry.first), std::strlen(entry.first), entry.second);
        Ds41Spec invalid;
        CHECK(!load(dir, bad.c_str(), &invalid, &err) && err.find("route_scale=1.5") != std::string::npos);
    }
    const TokenPlan pa0 = lower_ds41(a, Ds41Recipe::B, 3), pb0 = lower_ds41(b, Ds41Recipe::B, 3);
    CHECK(pa0.launches.size() == pb0.launches.size() && !pa0.launches.empty());
    for (const Launch& l : pb0.launches) CHECK(l.tag.rfind("mtp_", 0) != 0);
    // Explicit opt-in VJ_DS41_DSPARK=1 lowers all three blocks (backbone + mtp.0) for both spellings.
    ::setenv("VJ_DS41_DSPARK", "1", 1);
    Ds41Spec ad, bd;
    CHECK(load(dir, kHf, &ad, &ea));
    CHECK(load(dir, kCk, &bd, &eb));
    if (!ea.empty() || !eb.empty()) std::printf("errors: hf='%s' checkpoint='%s'\n", ea.c_str(), eb.c_str());
    for (const Ds41Spec* S : {&ad, &bd}) CHECK(S->layers.size() == 3 && S->selection_mtp.size() == 1);
    const TokenPlan pa = lower_ds41(ad, Ds41Recipe::B, 3), pb = lower_ds41(bd, Ds41Recipe::B, 3);
    CHECK(pa.launches.size() == pb.launches.size() && !pa.launches.empty());
    for (const Launch& l : pb.launches)
        if (l.tag == "router" && l.layer >= 2) CHECK(l.attrs.at("top_k") == 3 && l.attrs.at("n_experts") == 128);
    for (const Launch& l : pb.launches)
        if (l.tag == "router" && l.layer < 2) CHECK(l.attrs.at("top_k") == 6 && l.attrs.at("n_experts") == 384);
    // toggles: backbone kernels default on, VJ_DS41_DSPARK opt-in default off
    static const char* env_val = nullptr;
    static const char* env_name = nullptr;
    const auto gv = [](const char* n) -> const char* { return env_name && std::strcmp(n, env_name) == 0 ? env_val : nullptr; };
    env_name = nullptr; env_val = nullptr;
    const Ds41Toggles defaults = ds41_toggles_from_env(gv);
    CHECK(defaults.hc && defaults.aux && defaults.olora && defaults.kvring && defaults.router && defaults.cand && defaults.engram);
    CHECK(defaults.verify_dedup);  // VJ_DS41_VERIFY_DEDUP default ON after exact CPU parity
    env_name = "VJ_DS41_VERIFY_DEDUP"; env_val = "0";
    CHECK(!ds41_toggles_from_env(gv).verify_dedup);
    env_val = "1";
    CHECK(ds41_toggles_from_env(gv).verify_dedup);
    env_name = nullptr; env_val = nullptr;
    CHECK(!defaults.dspark);  // default 0 so Raw M=1 is untouched
    CHECK(!defaults.trunk_gemv);  // VJ_DS41_TRUNK_GEMV is opt-in: unset == the v1 bytecode GEMVs
    env_name = "VJ_DS41_TRUNK_GEMV"; env_val = "1";
    CHECK(ds41_toggles_from_env(gv).trunk_gemv);
    for (const char* off : {"0", "off", "false", "no", ""}) { env_val = off; CHECK(!ds41_toggles_from_env(gv).trunk_gemv); }
    CHECK(!ds41_toggles_from_env(gv).hc_fused);  // VJ_DS41_HC_FUSED is opt-in, default off for clean A/B
    env_name = "VJ_DS41_HC_FUSED"; env_val = "1";
    CHECK(ds41_toggles_from_env(gv).hc_fused);
    env_val = "0";
    CHECK(!ds41_toggles_from_env(gv).hc_fused);
    CHECK(!ds41_toggles_from_env(gv).rms_quant);  // VJ_DS41_RMS_QUANT is opt-in, default 0
    env_name = "VJ_DS41_RMS_QUANT"; env_val = "1";
    CHECK(ds41_toggles_from_env(gv).rms_quant);
    for (const char* off : {"0", "off", "false", "no", ""}) { env_val = off; CHECK(!ds41_toggles_from_env(gv).rms_quant); }
    CHECK(!ds41_toggles_from_env(gv).rope_fuse);  // VJ_DS41_ROPE_FUSE is opt-in, default off for clean A/B
    env_name = "VJ_DS41_ROPE_FUSE"; env_val = "1";
    CHECK(ds41_toggles_from_env(gv).rope_fuse);
    for (const char* off : {"0", "off", "false", "no", ""}) { env_val = off; CHECK(!ds41_toggles_from_env(gv).rope_fuse); }
    env_name = nullptr; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).fast_prefill);  // VJ_DS41_FAST_PREFILL defaults off (decode untouched)
    env_name = "VJ_DS41_FAST_PREFILL"; env_val = "1";
    CHECK(ds41_toggles_from_env(gv).fast_prefill && ds41_fast_prefill_on(gv));
    env_val = "0";
    CHECK(!ds41_toggles_from_env(gv).fast_prefill && !ds41_fast_prefill_on(gv));
    CHECK(!ds41_toggles_from_env(gv).ring_fuse);  // VJ_DS41_RING_FUSE is opt-in, default 0
    env_name = "VJ_DS41_RING_FUSE"; env_val = "1";
    CHECK(ds41_toggles_from_env(gv).ring_fuse);
    for (const char* off : {"0", "off", "false", "no", ""}) { env_val = off; CHECK(!ds41_toggles_from_env(gv).ring_fuse); }
    CHECK(!ds41_toggles_from_env(gv).fast_head);  // VJ_DS41_FAST_HEAD defaults off (bytecode head untouched)
    env_name = nullptr; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).fuse_qkv);  // VJ_DS41_FUSE_QKV is opt-in, default 0
    env_name = "VJ_DS41_FUSE_QKV"; env_val = "1";
    CHECK(ds41_toggles_from_env(gv).fuse_qkv);
    for (const char* off : {"0", "off", "false", "no", ""}) { env_val = off; CHECK(!ds41_toggles_from_env(gv).fuse_qkv); }
    env_name = nullptr; env_val = nullptr;
    env_name = "VJ_DS41_FAST_HEAD"; env_val = "1";
    CHECK(ds41_toggles_from_env(gv).fast_head);
    for (const char* off : {"0", "off", "false", "no", ""}) { env_val = off; CHECK(!ds41_toggles_from_env(gv).fast_head); }
    env_name = nullptr; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).head_q2_screen);  // VJ_DS41_HEAD_Q2_SCREEN defaults off
    env_name = "VJ_DS41_HEAD_Q2_SCREEN"; env_val = "1";
    CHECK(ds41_toggles_from_env(gv).head_q2_screen);
    for (const char* off : {"0", "off", "false", "no", ""}) { env_val = off; CHECK(!ds41_toggles_from_env(gv).head_q2_screen); }
    env_name = nullptr; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).fuse_rope_ring);  // VJ_DS41_FUSE_ROPE_RING is opt-in, default 0
    env_name = "VJ_DS41_FUSE_ROPE_RING"; env_val = "1";
    CHECK(ds41_toggles_from_env(gv).fuse_rope_ring);
    for (const char* off : {"0", "off", "false", "no", ""}) { env_val = off; CHECK(!ds41_toggles_from_env(gv).fuse_rope_ring); }
    env_name = nullptr; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).hc_pre_fast);  // VJ_DS41_HC_PRE_FAST is opt-in, default 0
    env_name = "VJ_DS41_HC_PRE_FAST"; env_val = "1";
    CHECK(ds41_toggles_from_env(gv).hc_pre_fast);
    for (const char* off : {"0", "off", "false", "no", ""}) { env_val = off; CHECK(!ds41_toggles_from_env(gv).hc_pre_fast); }
    env_name = nullptr; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).fast_misc);  // VJ_DS41_FAST_MISC is opt-in, default 0
    env_name = "VJ_DS41_FAST_MISC"; env_val = "1";
    CHECK(ds41_toggles_from_env(gv).fast_misc);
    for (const char* off : {"0", "off", "false", "no", ""}) { env_val = off; CHECK(!ds41_toggles_from_env(gv).fast_misc); }
    env_name = nullptr; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).zero_vm_blocks);  // VJ_DS41_ZERO_VM_BLOCKS is opt-in, default 0
    env_name = "VJ_DS41_ZERO_VM_BLOCKS"; env_val = "1";
    CHECK(ds41_toggles_from_env(gv).zero_vm_blocks);
    for (const char* off : {"0", "off", "false", "no", ""}) { env_val = off; CHECK(!ds41_toggles_from_env(gv).zero_vm_blocks); }
    env_name = nullptr; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).fuse_boundary);  // VJ_DS41_FUSE_BOUNDARY is opt-in, default 0
    env_name = "VJ_DS41_FUSE_BOUNDARY"; env_val = "1";
    CHECK(ds41_toggles_from_env(gv).fuse_boundary);
    for (const char* off : {"0", "off", "false", "no", ""}) { env_val = off; CHECK(!ds41_toggles_from_env(gv).fuse_boundary); }
    env_name = nullptr; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).fuse_attn_boundary);  // VJ_DS41_FUSE_ATTN_BOUNDARY is opt-in, default 0
    env_name = "VJ_DS41_FUSE_ATTN_BOUNDARY"; env_val = "1";
    CHECK(ds41_toggles_from_env(gv).fuse_attn_boundary);
    for (const char* off : {"0", "off", "false", "no", ""}) { env_val = off; CHECK(!ds41_toggles_from_env(gv).fuse_attn_boundary); }
    env_name = nullptr; env_val = nullptr;
    struct T { const char* name; bool Ds41Toggles::* m; };
    for (const T& t : {T{"VJ_DS41_HC", &Ds41Toggles::hc}, T{"VJ_DS41_AUX", &Ds41Toggles::aux}, T{"VJ_DS41_OLORA", &Ds41Toggles::olora},
                       T{"VJ_DS41_KVRING", &Ds41Toggles::kvring}, T{"VJ_DS41_ROUTER", &Ds41Toggles::router},
                       T{"VJ_DS41_CAND", &Ds41Toggles::cand}, T{"VJ_DS41_DSPARK", &Ds41Toggles::dspark}}) {
        env_name = t.name; env_val = "0";
        const Ds41Toggles off = ds41_toggles_from_env(gv);
        CHECK(!(off.*t.m));
        env_val = "1";
        CHECK(ds41_toggles_from_env(gv).*t.m);
    }
    // VJ_DS41_K7_MOE is opt-in: unset / 0 -> off, only an explicit 1 arms it
    env_name = "VJ_DS41_K7_MOE"; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).k7_moe);
    env_val = "0";
    CHECK(!ds41_toggles_from_env(gv).k7_moe);
    env_val = "1";
    CHECK(ds41_toggles_from_env(gv).k7_moe);
    env_name = "VJ_DS41_ROUTER_GEMV"; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).router_gemv);
    env_val = "0";
    CHECK(!ds41_toggles_from_env(gv).router_gemv);
    env_val = "1";
    CHECK(ds41_toggles_from_env(gv).router_gemv);
    env_name = "VJ_DS41_ROUTER_FUSED"; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).router_fused);
    env_val = "0";
    CHECK(!ds41_toggles_from_env(gv).router_fused);
    env_val = "1";
    CHECK(ds41_toggles_from_env(gv).router_fused);
    for (const char* off : {"off", "false", "no", ""}) { env_val = off; CHECK(!ds41_toggles_from_env(gv).router_fused); }
    env_name = "VJ_DS41_K7_HC_POST"; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).k7_hc_post);
    env_val = "0";
    CHECK(!ds41_toggles_from_env(gv).k7_hc_post);
    env_val = "1";
    CHECK(ds41_toggles_from_env(gv).k7_hc_post);
    env_name = "VJ_DS41_K7_FUSE_Q"; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).k7_fuse_q);
    env_val = "0";
    CHECK(!ds41_toggles_from_env(gv).k7_fuse_q);
    env_val = "1";
    CHECK(ds41_toggles_from_env(gv).k7_fuse_q);
    env_name = "VJ_DS41_K7_ULTRA"; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).k7_ultra);
    env_val = "0";
    CHECK(!ds41_toggles_from_env(gv).k7_ultra);
    env_val = "1";
    CHECK(ds41_toggles_from_env(gv).k7_ultra);
    env_val = "typo";
    CHECK(!ds41_toggles_from_env(gv).k7_ultra);
    env_name = "VJ_DS41_K7_V3"; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).k7_v3);
    env_val = "0";
    CHECK(!ds41_toggles_from_env(gv).k7_v3);
    env_val = "1";
    CHECK(ds41_toggles_from_env(gv).k7_v3);
    env_val = "on";
    CHECK(!ds41_toggles_from_env(gv).k7_v3);
    env_name = "VJ_DS41_FUSE_WO_Q"; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).fuse_wo_q);
    env_val = "0";
    CHECK(!ds41_toggles_from_env(gv).fuse_wo_q);
    env_val = "1";
    CHECK(ds41_toggles_from_env(gv).fuse_wo_q);
    env_name = "VJ_DS41_WOA_W4"; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).woa_w4);
    env_val = "0";
    CHECK(!ds41_toggles_from_env(gv).woa_w4);
    env_val = "1";
    CHECK(ds41_toggles_from_env(gv).woa_w4);
    env_name = "VJ_DS41_QKV_W4"; env_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).qkv_w4);
    env_val = "0";
    CHECK(!ds41_toggles_from_env(gv).qkv_w4);
    env_val = "1";
    CHECK(ds41_toggles_from_env(gv).qkv_w4);
    for (const char* off : {"0", "off", "false", "no", ""}) { env_val = off; CHECK(!ds41_toggles_from_env(gv).qkv_w4); }
    // VJ_DS41_TRUNK_ALL_W4=1 is the opt-in umbrella over WOA_W4 + QKV_W4 (+ layers.1.engram.wkv).
    env_name = "VJ_DS41_TRUNK_ALL_W4"; env_val = nullptr;
    {
        const Ds41Toggles t0 = ds41_toggles_from_env(gv);
        CHECK(!t0.trunk_all_w4 && !t0.woa_w4 && !t0.qkv_w4);
    }
    env_val = "0";
    {
        const Ds41Toggles t0 = ds41_toggles_from_env(gv);
        CHECK(!t0.trunk_all_w4 && !t0.woa_w4 && !t0.qkv_w4);
    }
    env_val = "1";
    {
        const Ds41Toggles t1 = ds41_toggles_from_env(gv);
        CHECK(t1.trunk_all_w4 && t1.woa_w4 && t1.qkv_w4);
    }
    for (const char* off : {"0", "off", "false", "no", ""}) {
        env_val = off;
        const Ds41Toggles t0 = ds41_toggles_from_env(gv);
        CHECK(!t0.trunk_all_w4 && !t0.woa_w4 && !t0.qkv_w4);
    }
    env_name = "VEGAJET_DS41_TOPP"; env_val = nullptr;
    CHECK(ds41_toggles_from_env(gv).topp == 0.0f);
    env_val = "0";
    CHECK(ds41_toggles_from_env(gv).topp == 0.0f);
    env_val = "0.92";
    CHECK(std::fabs(ds41_toggles_from_env(gv).topp - 0.92f) < 1e-6f);
    env_val = "1";
    CHECK(ds41_toggles_from_env(gv).topp == 0.0f);
    env_name = nullptr; env_val = nullptr;
    // VEGAJET_DS41_TOPP=0.92: opt-in dynamic nucleus top-p tail-expert skip reaches the plan's router attrs:
    // backbone top_k 6 keeps min_k 4 (at most 6), MTP top_k 3 keeps min_k 3; renorm_after_top_p = 1. Default off adds none.
    {
        ::setenv("VJ_DS41_DSPARK", "1", 1);
        ::setenv("VEGAJET_DS41_TOPP", "0.92", 1);
        Ds41Spec ts;
        CHECK(load(dir, kHf, &ts, &ea));
        CHECK(std::fabs(ts.toggles.topp - 0.92f) < 1e-6f);
        const TokenPlan tp = lower_ds41(ts, Ds41Recipe::B, 3);
        uint32_t nb = 0, nm = 0;
        for (const Launch& l : tp.launches) {
            if (l.tag != "router") continue;
            CHECK(std::fabs(l.attrs.at("top_p") - 0.92) < 1e-6);
            CHECK(l.attrs.at("renorm_after_top_p") == 1.0);
            if (l.layer >= 2) { CHECK(l.attrs.at("top_k") == 3 && l.attrs.at("min_k") == 3); ++nm; }
            else { CHECK(l.attrs.at("top_k") == 6 && l.attrs.at("min_k") == 4); ++nb; }
        }
        CHECK(nb == 2u && nm == 1u);
        ::unsetenv("VEGAJET_DS41_TOPP");
        Ds41Spec td;
        CHECK(load(dir, kHf, &td, &ea));
        CHECK(td.toggles.topp == 0.0f);
        const TokenPlan tpd = lower_ds41(td, Ds41Recipe::B, 3);
        for (const Launch& l : tpd.launches)
            if (l.tag == "router") CHECK(!l.attrs.count("top_p") && !l.attrs.count("min_k") && !l.attrs.count("renorm_after_top_p"));
        // Same top-p attrs reach the fused single-pass router (VJ_DS41_K7_MOE=1 + VJ_DS41_ROUTER_FUSED=1).
        ::setenv("VJ_DS41_K7_MOE", "1", 1);
        ::setenv("VJ_DS41_ROUTER_FUSED", "1", 1);
        ::setenv("VEGAJET_DS41_TOPP", "0.92", 1);
        Ds41Spec tf;
        CHECK(load(dir, kHf, &tf, &ea));
        const TokenPlan tpf = lower_ds41(tf, Ds41Recipe::DTrunkW4, 3);
        uint32_t nrf = 0;
        for (const Launch& l : tpf.launches) {
            if (l.tag != "router_fused") continue;
            ++nrf;
            CHECK(std::fabs(l.attrs.at("top_p") - 0.92) < 1e-6);
            CHECK(l.attrs.at("renorm_after_top_p") == 1.0);
            CHECK(l.attrs.at("top_k") == 6 && l.attrs.at("min_k") == 4);
        }
        CHECK(nrf == 2u);
        ::unsetenv("VEGAJET_DS41_TOPP");
        ::unsetenv("VJ_DS41_ROUTER_FUSED");
        ::unsetenv("VJ_DS41_K7_MOE");
    }
    // VJ_DS41_FUSE_QKV=1 (requires VJ_DS41_TRUNK_GEMV=1): the two backbone layers replace their wq_a + wkv pair with
    // one vj_ds41_trunk_gemv_dual launch each (-2 launches here): same shared activation, two Q8 ops, two outputs.
    {
        ::setenv("VJ_DS41_DSPARK", "0", 1);
        ::setenv("VJ_DS41_TRUNK_GEMV", "1", 1);
        ::setenv("VJ_DS41_FUSE_QKV", "0", 1);
        CHECK(load(dir, kHf, &a, &ea));
        const TokenPlan sep = lower_ds41(a, Ds41Recipe::BTrunkW4, 3);
        uint32_t sep_dual = 0, sep_trunk = 0;
        for (const Launch& l : sep.launches) {
            sep_dual += (l.tag == "trunk_gemv_dual");
            sep_trunk += (l.tag == "trunk_gemv");
        }
        CHECK(sep_dual == 0 && sep_trunk > 0);
        ::setenv("VJ_DS41_FUSE_QKV", "1", 1);
        CHECK(load(dir, kHf, &b, &eb));
        CHECK(b.toggles.trunk_gemv && b.toggles.fuse_qkv);
        const TokenPlan fus = lower_ds41(b, Ds41Recipe::BTrunkW4, 3);
        uint32_t fus_dual = 0, fus_trunk = 0;
        for (const Launch& l : fus.launches) {
            if (l.tag == "trunk_gemv_dual") {
                ++fus_dual;
                CHECK(l.ops.size() == 2 && l.roles.size() == 2 && l.io.size() == 2);
                CHECK(l.ops[0] == vm::GemvQ8Dp4a && l.ops[1] == vm::GemvQ8Dp4a);
                CHECK(l.roles[0] == "attn_q_a.weight" && l.roles[1] == "attn_kv.weight");
                CHECK(l.io[0] == "qr<arq,ars" && l.io[1] == "kv<arq,ars");
            }
            fus_trunk += (l.tag == "trunk_gemv");
        }
        CHECK(fus_dual == 2u);                       // one dual launch per selected backbone layer
        CHECK(fus_trunk + 4u == sep_trunk);          // the two separate wq_a / wkv launches per layer are gone
        CHECK(fus.launches.size() + 2u == sep.launches.size());
        ::setenv("VJ_DS41_FUSE_QKV", "0", 1);
        ::unsetenv("VJ_DS41_TRUNK_GEMV");
    }
    // VJ_DS41_FUSE_QKV=1 must remain fused when VJ_DS41_QKV_W4=1 / VJ_DS41_TRUNK_ALL_W4=1 transcode wq_a + wkv to
    // VJ_Q4_DOT8 W4A8: one vj_ds41_trunk_gemv_dual launch per layer with two GemvQ4A8 ops and the same launch count.
    {
        ::setenv("VJ_DS41_DSPARK", "0", 1);
        ::setenv("VJ_DS41_TRUNK_GEMV", "1", 1);
        ::setenv("VJ_DS41_FUSE_QKV", "1", 1);
        ::unsetenv("VJ_DS41_QKV_W4");
        ::unsetenv("VJ_DS41_TRUNK_ALL_W4");
        CHECK(load(dir, kHf, &a, &ea));
        const TokenPlan q8 = lower_ds41(a, Ds41Recipe::DTrunkW4, 3);
        uint32_t q8_dual = 0;
        for (const Launch& l : q8.launches)
            if (l.tag == "trunk_gemv_dual") {
                ++q8_dual;
                CHECK(l.ops.size() == 2 && l.ops[0] == vm::GemvQ8Dp4a && l.ops[1] == vm::GemvQ8Dp4a);
            }
        CHECK(q8_dual == 2u);
        const auto check_w4_dual = [&](Ds41Spec& S, std::string& err) {
            CHECK(load(dir, kHf, &S, &err));
            const TokenPlan p = lower_ds41(S, Ds41Recipe::DTrunkW4, 3);
            uint32_t dual = 0, q8_qkv = 0, standalone_qkv = 0;
            for (const Launch& l : p.launches) {
                if (l.tag == "trunk_gemv_dual") {
                    ++dual;
                    CHECK(l.ops.size() == 2 && l.roles.size() == 2 && l.io.size() == 2);
                    CHECK(l.ops[0] == vm::GemvQ4A8 && l.ops[1] == vm::GemvQ4A8);
                    CHECK(l.roles[0] == "attn_q_a.weight" && l.roles[1] == "attn_kv.weight");
                    CHECK(l.io[0] == "qr<arq,ars" && l.io[1] == "kv<arq,ars");
                } else {
                    for (size_t k = 0; k < l.roles.size(); ++k)
                        if (l.roles[k] == "attn_q_a.weight" || l.roles[k] == "attn_kv.weight") {
                            ++standalone_qkv;
                            if (l.ops[k] == vm::GemvQ8Dp4a) ++q8_qkv;
                        }
                }
            }
            CHECK(dual == 2u && standalone_qkv == 0u && q8_qkv == 0u);
            CHECK(p.launches.size() == q8.launches.size());  // W4A8 keeps the fused launch count (no +2/layer)
        };
        ::setenv("VJ_DS41_QKV_W4", "1", 1);
        check_w4_dual(b, eb);
        ::unsetenv("VJ_DS41_QKV_W4");
        ::setenv("VJ_DS41_TRUNK_ALL_W4", "1", 1);
        check_w4_dual(b, eb);
        ::unsetenv("VJ_DS41_TRUNK_ALL_W4");
        ::setenv("VJ_DS41_FUSE_QKV", "0", 1);
        ::unsetenv("VJ_DS41_TRUNK_GEMV");
    }
    // VJ_DS41_QKV_W4=1 (default 0): the two attention FP8 trunk projections become GemvQ4A8 (W4A8) instead of
    // GemvQ8Dp4a; default off keeps the Q8 ops unchanged.
    {
        ::setenv("VJ_DS41_DSPARK", "1", 1);
        ::setenv("VJ_DS41_TRUNK_GEMV", "1", 1);
        ::unsetenv("VJ_DS41_QKV_W4");
        CHECK(load(dir, kHf, &a, &ea));
        const TokenPlan off = lower_ds41(a, Ds41Recipe::DTrunkW4, 3);
        uint32_t off_q4a8 = 0, off_q8 = 0;
        for (const auto& l : off.launches)
            for (size_t k = 0; k < l.roles.size(); ++k)
                if (l.roles[k] == "attn_q_a.weight" || l.roles[k] == "attn_kv.weight") {
                    off_q4a8 += (l.ops[k] == vm::GemvQ4A8);
                    off_q8 += (l.ops[k] == vm::GemvQ8Dp4a);
                }
        CHECK(off_q4a8 == 0u && off_q8 > 0u);
        ::setenv("VJ_DS41_QKV_W4", "1", 1);
        CHECK(load(dir, kHf, &b, &eb));
        CHECK(b.toggles.qkv_w4);
        const TokenPlan on = lower_ds41(b, Ds41Recipe::DTrunkW4, 3);
        uint32_t on_q4a8 = 0, on_q8 = 0;
        for (const auto& l : on.launches)
            for (size_t k = 0; k < l.roles.size(); ++k)
                if (l.roles[k] == "attn_q_a.weight" || l.roles[k] == "attn_kv.weight") {
                    on_q4a8 += (l.ops[k] == vm::GemvQ4A8);
                    on_q8 += (l.ops[k] == vm::GemvQ8Dp4a);
                }
        CHECK(on_q4a8 > 0u && on_q8 == 0u);
        ::unsetenv("VJ_DS41_QKV_W4");
        ::setenv("VJ_DS41_FUSE_QKV", "0", 1);
        ::unsetenv("VJ_DS41_TRUNK_GEMV");
    }
    // VJ_DS41_TRUNK_ALL_W4=1 (umbrella): activates WOA_W4 + QKV_W4 and layers.1.engram.wkv.
    // DSpark main_proj must retain its normal Q8 upload and dispatch.
    {
        ::setenv("VJ_DS41_DSPARK", "1", 1);
        ::setenv("VJ_DS41_TRUNK_GEMV", "1", 1);
        ::unsetenv("VJ_DS41_WOA_W4");
        ::unsetenv("VJ_DS41_QKV_W4");
        ::setenv("VJ_DS41_TRUNK_ALL_W4", "1", 1);
        CHECK(load(dir, kHf, &a, &ea));
        CHECK(a.toggles.trunk_all_w4 && a.toggles.woa_w4 && a.toggles.qkv_w4);
        a.layers[1].engram = true;  // layer 1 carries the verified engram.wkv (layer 14 is checked by the parity test)
        const TokenPlan on = lower_ds41(a, Ds41Recipe::DTrunkW4, 3);
        uint32_t wqa = 0, wkv = 0, eng = 0, mp = 0;
        for (const auto& l : on.launches)
            for (size_t k = 0; k < l.roles.size() && k < l.ops.size(); ++k) {
                if (l.roles[k] == "attn_q_a.weight" && l.ops[k] == vm::GemvQ4A8) ++wqa;
                if (l.roles[k] == "attn_kv.weight" && l.ops[k] == vm::GemvQ4A8) ++wkv;
                if (l.roles[k] == "engram_kv.weight" && l.ops[k] == vm::GemvQ4A8) ++eng;
                if (l.roles[k] == "mtp_main_proj.weight") {
                    CHECK(l.ops[k] == vm::GemvQ8Dp4a);
                    ++mp;
                }
            }
        CHECK(wqa >= 2u && wkv >= 2u && eng == 1u && mp == 1u);
        ::unsetenv("VJ_DS41_TRUNK_ALL_W4");
        ::setenv("VJ_DS41_FUSE_QKV", "0", 1);
        ::unsetenv("VJ_DS41_TRUNK_GEMV");
    }
    // VJ_DS41_DSPARK_HEAD_Q2=1 and VJ_DS41_DSPARK_W4_MTP=1 (both default 0): attrs land only on mtp.* launches
    // (the target head launch stays untouched); the mtp.0/1/2 qkv trunk and mtp.0.main_proj switch to GemvQ4A8.
    {
        ::setenv("VJ_DS41_DSPARK", "1", 1);
        ::unsetenv("VJ_DS41_QKV_W4");
        ::unsetenv("VJ_DS41_TRUNK_GEMV");
        ::unsetenv("VJ_DS41_DSPARK_HEAD_Q2");
        ::unsetenv("VJ_DS41_DSPARK_W4_MTP");
        CHECK(load(dir, kHf, &a, &ea));
        CHECK(!a.toggles.dspark_head_q2 && !a.toggles.dspark_w4_mtp);
        const TokenPlan off = lower_ds41(a, Ds41Recipe::DTrunkW4, 3);
        for (const auto& l : off.launches)
            CHECK(!l.attrs.count("dspark_head_q2") && !l.attrs.count("head_q2") && !l.attrs.count("dspark_w4_mtp"));
        ::setenv("VJ_DS41_DSPARK_HEAD_Q2", "1", 1);
        ::setenv("VJ_DS41_DSPARK_W4_MTP", "1", 1);
        CHECK(load(dir, kHf, &b, &eb));
        CHECK(b.toggles.dspark_head_q2 && b.toggles.dspark_w4_mtp);
        const TokenPlan on = lower_ds41(b, Ds41Recipe::DTrunkW4, 3);
        uint32_t n_mtp_marked = 0, n_mtp_head_q2 = 0, n_mtp_q4 = 0, n_bb_q8 = 0;
        bool main_proj_q4 = false;
        for (const auto& l : on.launches) {
            const bool mtp_head = l.tag.rfind("mtp_head", 0) == 0 || l.tag.rfind("mtp_markov", 0) == 0;
            if (l.layer >= 2) {
                CHECK(l.attrs.count("dspark_w4_mtp") && l.attrs.at("dspark_w4_mtp") == 1.0);
                ++n_mtp_marked;
            } else {
                CHECK(!l.attrs.count("dspark_w4_mtp"));
            }
            if (mtp_head) {
                CHECK(l.attrs.count("dspark_head_q2") && l.attrs.at("dspark_head_q2") == 1.0);
                CHECK(l.attrs.count("dspark_head_q2_group") && l.attrs.at("dspark_head_q2_group") == 64.0);
                CHECK(l.attrs.count("head_q2") && l.attrs.at("head_q2") == 1.0 &&
                      l.attrs.at("head_q2_draft_only") == 1.0 && l.attrs.at("head_q2_vocab") == 129280.0);
                ++n_mtp_head_q2;
            } else {
                CHECK(!l.attrs.count("head_q2") && !l.attrs.count("dspark_head_q2"));
            }
            if (l.tag == "mtp_main_proj") {
                CHECK(l.attrs.count("w4_mtp_main_proj") && l.attrs.at("w4_mtp_main_proj") == 1.0);
                CHECK(!l.ops.empty() && l.ops[0] == vm::GemvQ4A8);
                main_proj_q4 = true;
            }
            for (size_t k = 0; k < l.roles.size(); ++k) {
                if (l.roles[k] != "attn_q_a.weight" && l.roles[k] != "attn_kv.weight") continue;
                if (l.layer >= 2) {
                    CHECK(l.ops[k] == vm::GemvQ4A8);
                    ++n_mtp_q4;
                } else {
                    CHECK(l.ops[k] == vm::GemvQ8Dp4a);
                    ++n_bb_q8;
                }
            }
        }
        CHECK(n_mtp_marked > 0u && n_mtp_head_q2 >= 7u && main_proj_q4 && n_mtp_q4 >= 2u && n_bb_q8 == 4u);
        // The target verify head launch (/output.weight, layer -1) never carries the draft Q2 marker.
        for (const auto& l : on.launches)
            if (l.layer < 0) CHECK(!l.attrs.count("head_q2") && !l.attrs.count("dspark_head_q2"));
        ::unsetenv("VJ_DS41_DSPARK_HEAD_Q2");
        ::unsetenv("VJ_DS41_DSPARK_W4_MTP");
    }
    // VJ_DS41_HEAD_Q2_SCREEN=1 (default off): the target LM head lowers to a stage-1 screen launch
    // (head_q2_screen, top-256 attrs) followed by the stage-2 exact rescore head launch.
    {
        ::unsetenv("VJ_DS41_DSPARK");
        ::setenv("VJ_DS41_HEAD_Q2_SCREEN", "1", 1);
        Ds41Spec sc;
        std::string se;
        CHECK(load(dir, kHf, &sc, &se));
        CHECK(sc.toggles.head_q2_screen);
        const TokenPlan ps = lower_ds41(sc, Ds41Recipe::DTrunkW4, 3);
        uint32_t n_screen = 0, n_rescore = 0;
        for (const auto& l : ps.launches) {
            if (l.tag == "head_q2_screen") {
                CHECK(l.layer < 0 && l.attrs.count("head_q2_screen") && l.attrs.at("head_q2_screen") == 1.0 &&
                      l.attrs.at("head_q2_screen_topk") == 256.0 && l.attrs.at("head_q2_screen_group") == 64.0);
                ++n_screen;
            }
            if (l.layer < 0 && l.tag == "head") {
                CHECK(l.attrs.count("head_q2_screen") && l.attrs.at("head_q2_screen_topk") == 256.0);
                ++n_rescore;
            }
        }
        CHECK(n_screen == 1u && n_rescore == 1u);
        ::unsetenv("VJ_DS41_HEAD_Q2_SCREEN");
    }
    ::unsetenv("VJ_DS41_DSPARK");
    ::unlink((dir + "/config.json").c_str());
    ::unlink((dir + "/model-00001-of-00001.safetensors").c_str());
    ::rmdir(dir.c_str());
    if (fails) { std::printf("test_ds41_config_aliases: %d FAIL\n", fails); return 1; }
    std::puts("test_ds41_config_aliases: PASS");
    return 0;
}
