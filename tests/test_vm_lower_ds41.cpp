// SPDX-License-Identifier: AGPL-3.0-only
// DS41 lowering against the real 1214 tensor headers. Needs a checkpoint directory (config.json + safetensors headers;
// sparse zero payloads are enough): argv[1] or $VJ_DS41_FIXTURE. Exit 77 (skipped) when there is none.
#include "core/vm_lower_ds41.hpp"
#include "core/vm_ds41_dispatch.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

using namespace vegajet;
using namespace vegajet::vmplan;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : std::getenv("VJ_DS41_FIXTURE");
    if (!dir || !std::ifstream(std::string(dir) + "/config.json")) { std::puts("test_vm_lower_ds41: no fixture, skipped"); return 77; }
    ::setenv("VJ_DS41_DSPARK", "1", 1);  // this test covers all 43 blocks (40 backbone + 3 DSpark MTP); the default is off
    SafetensorsSet set;
    CHECK(set.open(dir));

    // ---- full checkpoint: every tensor classified, every scale resolved, all 43 blocks lower
    Ds41Spec all;
    std::string err;
    CHECK(load_ds41_spec(set, "all", "all", all, &err));
    CHECK(all.unknown.empty());
    CHECK(all.n_classified == all.n_tensors);
    CHECK(all.n_scales == all.n_scales_resolved && all.n_scales > 0);
    CHECK(all.layers.size() == 43);
    for (Ds41Recipe rec : {Ds41Recipe::Verbatim, Ds41Recipe::B, Ds41Recipe::BTrunkW4}) {
        const TokenPlan p = lower_ds41(all, rec, 3);
        const Ds41Report r = analyze_ds41(all, p, rec, 3, 160);
        CHECK(r.lowered_all());
        CHECK(r.generic_fallbacks == 0 && r.bad_descriptors == 0);
        CHECK(r.layers.size() == 40 && r.mtp.size() == 3);
        CHECK(r.guards_config == "ok");
        // w24: every named gap is closed by a standalone kernel; nothing is left in TokenPlan::missing
        CHECK(p.missing.empty());
        CHECK(p.complete());
        std::map<std::string, int> tags;
        for (const auto& l : p.launches) {
            if (vegajet::vmplan::is_standalone(l.kernel)) ++tags[l.tag];
            for (size_t i = 0; i < l.ops.size(); ++i) CHECK(vegajet::vmplan::kernel_runs(l.kernel, l.ops[i]));
        }
        CHECK(tags["router"] == 43);                  // sqrtsoftplus + noaux_tc + norm_topk_prob, every layer
        const bool hc_fused = ds41_toggles_from_env().hc_fused;
        if (hc_fused) {
            // VJ_DS41_HC_FUSED=1: 86 fused pre launches, 43 fused post+AR (FFN at TP3), 43 standalone attn post + 1 head hc_pre
            CHECK(tags["hc_pre_fused"] == 86 && tags["hc_post_ar_fused"] == 43);
            CHECK(tags["hc_pre"] == 1 && tags["hc_post"] == 43 && tags["hc_split"] == 0);
        } else {
            CHECK(tags["hc_split"] == 86 && tags["hc_pre"] == 87 && tags["hc_post"] == 86);  // attention + FFN mHC, 43 layers; +1 hc_pre = the head collapse (w29 4a)
        }
        CHECK(tags["wo_a"] == 43);                    // grouped block-diagonal wo_a
        const Ds41Toggles env_t = ds41_toggles_from_env();
        const bool fuse_rope_ring = env_t.fuse_rope_ring;
        const bool ring_fused = env_t.ring_fuse || fuse_rope_ring;
        if (fuse_rope_ring) {                         // VJ_DS41_FUSE_ROPE_RING=1: 40 backbone rope+ring launches, MTP ring_fuse
            CHECK(tags["csa_rope_ring_fused"] == 40 && tags["csa_rope_fused"] == 0);
            CHECK(tags["ring_fuse"] == 3 && tags["ring_write"] == 0);
            CHECK(tags["f32_to_bf16"] == 3);          // only the 3 DSpark wo_a bf16 input casts remain
        } else if (ring_fused) {                      // VJ_DS41_RING_FUSE=1: one fused fp32 -> ring launch per layer
            CHECK(tags["ring_fuse"] == 43 && tags["ring_write"] == 0);
            CHECK(tags["f32_to_bf16"] == 3);          // only the 3 DSpark wo_a bf16 input casts remain
        } else {
            CHECK(tags["ring_write"] == 43 && tags["ring_fuse"] == 0);  // sliding-window KV ring
            CHECK(tags["f32_to_bf16"] == 46);         // 3 DSpark wo_a inputs + 43 ring rows
        }
        // CSA2 lowering (Opus MLA_VK_SEAM_SPEC s3) replaced the legacy cand_select/cand_apply pair with csa_select /
        // csa_rope / csa_fp4 / csa_pool / csa_attn; the ratio-0 + ratio-r + DSpark layers all route through them.
        CHECK(tags["csa_attn"] == 40 && tags["csa_select"] == 8 && tags["csa_fp4"] == 16);
        CHECK(tags["cand_select"] == 0 && tags["cand_apply"] == 0);
        for (const auto& l : p.launches) {
            if (l.tag == "router") CHECK(l.attrs.at("route_scale") == 1.5 && l.attrs.at("norm_topk_prob") == 1.0);
            if (l.tag == "hc_split") CHECK(l.attrs.at("hc_iters") == 20 && l.attrs.at("hc") == 4);
            if (l.tag == "hc_pre_fused") CHECK(l.attrs.at("hc_iters") == 20 && l.attrs.at("hc") == 4 &&
                                               l.attrs.at("dim") == 5120 && l.attrs.at("norm_eps") == 1e-20);
            if (l.tag == "hc_post_ar_fused") CHECK(l.attrs.at("hc") == 4 && l.attrs.at("dim") == 5120 &&
                                                   l.attrs.at("tile_rows") == 256);
            if (l.tag == "wo_a") CHECK(l.attrs.at("groups") == 8 && l.attrs.at("R") == 1024);
            if (l.tag == "ring_write" || l.tag == "ring_fuse" || l.tag == "csa_rope_ring_fused")
                CHECK(l.attrs.at("window") == 128 && l.attrs.at("D") == 512);
            if (l.tag == "csa_rope_ring_fused") CHECK(l.attrs.count("ring_task") && l.attrs.at("ntasks") >= 2);
            if (l.tag == "csa_select") CHECK(l.attrs.at("block_size") == 8 && l.attrs.at("topk_blocks") == 2048);
        }
        // routed bytes: top-6 of Recipe-B banks per layer, identical on every layer
        if (rec != Ds41Recipe::Verbatim) {
            for (const auto& l : r.layers) CHECK(l.b_routed == r.layers[0].b_routed);
            CHECK(r.layers[0].b_routed > 70'000'000 && r.layers[0].b_routed < 80'000'000);
        }
        // only the two Engram layers read Engram bytes
        for (const auto& l : r.layers) CHECK((l.b_engram > 0) == (l.layer == 1 || l.layer == 14));
        // classes: 7 distinct shapes over the 43 blocks
        std::map<std::string, int> cls;
        for (const auto& l : r.layers) ++cls[l.cls];
        for (const auto& l : r.mtp) ++cls[l.cls];
        CHECK(cls.size() == 7);
    }
    // VJ_DS41_FAST_PREFILL=1: pure metadata annotations on the eligible Q8 / MLA / grouped-Q3 launches;
    // default (unset) leaves every launch attr map untouched and plan.fast_prefill false.
    {
        Ds41Spec off;
        CHECK(load_ds41_spec(set, "all", "all", off, &err));
        const TokenPlan poff = lower_ds41(off, Ds41Recipe::DTrunkW4, 3);
        CHECK(!poff.fast_prefill);
        bool any_attr = false;
        for (const auto& l : poff.launches) any_attr |= l.attrs.count("fast_prefill_q8") || l.attrs.count("fast_prefill_mla") ||
                                                      l.attrs.count("fast_prefill_moe_q3");
        CHECK(!any_attr);
        ::setenv("VJ_DS41_FAST_PREFILL", "1", 1);
        Ds41Spec on;
        CHECK(load_ds41_spec(set, "all", "all", on, &err));
        CHECK(on.toggles.fast_prefill);
        const TokenPlan pon = lower_ds41(on, Ds41Recipe::DTrunkW4, 3);
        CHECK(pon.fast_prefill && pon.missing.empty() && pon.complete());
        uint32_t n_q8 = 0, n_mla = 0, n_moe = 0, csa = 0, ffn_moe = 0;
        for (const auto& l : pon.launches) {
            n_q8 += l.attrs.count("fast_prefill_q8");
            n_mla += l.attrs.count("fast_prefill_mla");
            n_moe += l.attrs.count("fast_prefill_moe_q3");
            if (l.tag == "csa_attn") ++csa;
            bool has_moe_op = false;
            for (vm::Opcode o : l.ops)
                if (o == vm::GemvQ3Dot8 || o == vm::GemvQ2Dot8 || o == vm::GemvQ4Dot8) has_moe_op = true;
            if (l.kernel == Kernel::Ffn && has_moe_op) ++ffn_moe;
            if (l.tag == "csa_attn" && l.attrs.count("fast_prefill_mla"))
                CHECK(l.attrs.at("prefill_heads") == 64 && l.attrs.at("prefill_window") == 128);
            if (l.attrs.count("fast_prefill_moe_q3"))
                CHECK(l.attrs.at("moe_dim") == 5120 && l.attrs.at("moe_top_k") == 6 &&
                      l.attrs.at("moe_swiglu_limit") == 10.0);
        }
        CHECK(n_q8 > 0 && n_mla == csa && n_moe == ffn_moe && n_mla > 0 && n_moe > 0);
        ::unsetenv("VJ_DS41_FAST_PREFILL");
    }
    // VJ_DS41_K7_MOE=1 + VJ_DS41_ROUTER_FUSED=1: each k7 backbone layer replaces router_gemv + router with the
    // single fused router launch (fr/lg/ids/wt), default off keeps the unfused pair.
    {
        ::setenv("VJ_DS41_K7_MOE", "1", 1);
        ::setenv("VJ_DS41_ROUTER_GEMV", "1", 1);
        ::setenv("VJ_DS41_ROUTER_FUSED", "0", 1);
        Ds41Spec sep_sp;
        CHECK(load_ds41_spec(set, "0-3", "none", sep_sp, &err));
        const TokenPlan sep = lower_ds41(sep_sp, Ds41Recipe::DTrunkW4, 3);
        uint32_t sep_rf = 0, sep_rg = 0, sep_rt = 0;
        for (const auto& l : sep.launches) {
            if (l.tag == "router_fused") ++sep_rf;
            if (l.tag == "router_gemv") ++sep_rg;
            if (l.tag == "router") ++sep_rt;
        }
        CHECK(sep_rf == 0 && sep_rg == 4 && sep_rt == 4);
        ::setenv("VJ_DS41_ROUTER_FUSED", "1", 1);
        Ds41Spec fus_sp;
        CHECK(load_ds41_spec(set, "0-3", "none", fus_sp, &err));
        CHECK(fus_sp.toggles.router_fused);
        const TokenPlan fus = lower_ds41(fus_sp, Ds41Recipe::DTrunkW4, 3);
        uint32_t fus_rf = 0, fus_rg = 0, fus_rt = 0;
        for (const auto& l : fus.launches) {
            if (l.tag == "router_fused") {
                ++fus_rf;
                CHECK(l.kernel == Kernel::Ds41K7 && l.ops.size() == 3u &&
                      l.ops[0] == vm::GemvF32 && l.ops[1] == vm::GridBarrier && l.ops[2] == vm::MoeRouterTopK);
                CHECK(l.roles[0] == "ffn_gate_inp.weight" && l.roles[2] == "exp_probs_b.bias");
                CHECK(l.io[0] == "fr,lg<fc" && l.io[2] == "ids,wt<lg");
                CHECK(l.attrs.at("route_scale") == 1.5 && l.attrs.at("dim") == 5120 && l.attrs.at("top_k") == 6);
            }
            if (l.tag == "router_gemv") ++fus_rg;
            if (l.tag == "router") ++fus_rt;
        }
        CHECK(fus_rf == 4 && fus_rg == 0 && fus_rt == 0);
        CHECK(fus.missing.empty() && fus.complete());
        CHECK(fus.launches.size() + 4u == sep.launches.size());
        // the plan-derived report must see the fused router's ffn_gate_inp / ffn_norm / bias roles (no bad descriptor)
        const Ds41Report fus_rep = analyze_ds41(fus_sp, fus, Ds41Recipe::DTrunkW4, 3, 160);
        CHECK(fus_rep.lowered_all());
        CHECK(fus_rep.bad_descriptors == 0 && fus_rep.generic_fallbacks == 0);
        ::unsetenv("VJ_DS41_ROUTER_FUSED");
        ::unsetenv("VJ_DS41_ROUTER_GEMV");
        ::unsetenv("VJ_DS41_K7_MOE");
    }
    // W4 trunk reads fewer bytes than the verbatim trunk
    {
        const Ds41Report a = analyze_ds41(all, lower_ds41(all, Ds41Recipe::B, 3), Ds41Recipe::B, 3, 160);
        const Ds41Report b = analyze_ds41(all, lower_ds41(all, Ds41Recipe::BTrunkW4, 3), Ds41Recipe::BTrunkW4, 3, 160);
        CHECK(b.rank0 < a.rank0);
    }
    // VJ_DS41_FUSE_ROPE_RING=1 combines the backbone CSA layer's rope_tail_multi + ring_fuse into ONE launch
    // (-40 launches/tok on the 40L backbone), default off. Compare launch count against ROPE_FUSE+RING_FUSE.
    {
        ::unsetenv("VJ_DS41_FUSE_ROPE_RING");
        ::setenv("VJ_DS41_ROPE_FUSE", "1", 1);
        ::setenv("VJ_DS41_RING_FUSE", "1", 1);
        Ds41Spec off;
        CHECK(load_ds41_spec(set, "all", "all", off, &err));
        const TokenPlan p_sep = lower_ds41(off, Ds41Recipe::DTrunkW4, 3);
        uint32_t sep_rr = 0, sep_rf = 0;
        for (const auto& l : p_sep.launches) {
            if (l.tag == "csa_rope_fused") ++sep_rf;
            if (l.tag == "ring_fuse") ++sep_rr;
        }
        CHECK(sep_rf == 40 && sep_rr == 43);
        ::unsetenv("VJ_DS41_ROPE_FUSE");
        ::unsetenv("VJ_DS41_RING_FUSE");
        ::setenv("VJ_DS41_FUSE_ROPE_RING", "1", 1);
        Ds41Spec on;
        CHECK(load_ds41_spec(set, "all", "all", on, &err));
        CHECK(on.toggles.fuse_rope_ring && !on.toggles.rope_fuse && !on.toggles.ring_fuse);
        const TokenPlan p_fus = lower_ds41(on, Ds41Recipe::DTrunkW4, 3);
        uint32_t fus_rr = 0, fus_rf = 0, fus_rfused = 0;
        for (const auto& l : p_fus.launches) {
            if (l.tag == "csa_rope_fused") ++fus_rf;
            if (l.tag == "ring_fuse") ++fus_rr;
            if (l.tag == "csa_rope_ring_fused") ++fus_rfused;
        }
        CHECK(fus_rfused == 40 && fus_rf == 0 && fus_rr == 3);
        CHECK(p_fus.launches.size() == p_sep.launches.size() - 40u);
        CHECK(p_fus.missing.empty() && p_fus.complete());
        ::unsetenv("VJ_DS41_FUSE_ROPE_RING");
        ::unsetenv("VJ_DS41_ROPE_FUSE");
        ::unsetenv("VJ_DS41_RING_FUSE");
    }
    // VJ_DS41_FUSE_BOUNDARY=1: fuses the Attn wo_b BAR0 AR + Attn hc_post with the following FFN hc_pre_fused into
    // one vj_ds41_hc_boundary_fused launch (single A/B lever; implies hc_fused on the layers it combines).
    {
        ::setenv("VJ_DS41_WOA_TP3", "1", 1);
        ::setenv("VJ_DS41_HC_FUSED", "1", 1);
        ::unsetenv("VJ_DS41_FUSE_BOUNDARY");
        Ds41Spec off;
        CHECK(load_ds41_spec(set, "all", "all", off, &err));
        const TokenPlan p_sep = lower_ds41(off, Ds41Recipe::DTrunkW4, 3);
        std::map<std::string, uint32_t> sep_tags;
        for (const auto& l : p_sep.launches) ++sep_tags[l.tag];
        CHECK(sep_tags["hc_boundary_fused"] == 0 && sep_tags["hc_pre_fused"] > 0 && sep_tags["hc_post_ar_fused"] > 0);
        ::unsetenv("VJ_DS41_HC_FUSED");  // boundary alone implies the hc_fused pipeline
        ::setenv("VJ_DS41_FUSE_BOUNDARY", "1", 1);
        Ds41Spec on_spec;
        CHECK(load_ds41_spec(set, "all", "all", on_spec, &err));
        CHECK(on_spec.toggles.fuse_boundary);
        const TokenPlan p_fus = lower_ds41(on_spec, Ds41Recipe::DTrunkW4, 3);
        std::map<std::string, uint32_t> fus_tags;
        for (const auto& l : p_fus.launches) ++fus_tags[l.tag];
        CHECK(fus_tags["hc_boundary_fused"] == 40u);
        CHECK(sep_tags["hc_pre_fused"] - fus_tags["hc_pre_fused"] == 40u);
        CHECK(sep_tags["hc_post_ar_fused"] - fus_tags["hc_post_ar_fused"] == 40u);
        CHECK(p_fus.launches.size() + 40u == p_sep.launches.size());
        CHECK(p_fus.missing.empty() && p_fus.complete());
        for (const auto& l : p_fus.launches)
            if (l.tag == "hc_boundary_fused")
                CHECK(l.attrs.at("hc") == 4 && l.attrs.at("dim") == 5120 && l.attrs.at("tile_rows") == 256 &&
                      l.attrs.at("hc_iters") == 20 && l.attrs.at("norm_eps") == 1e-20);
        ::unsetenv("VJ_DS41_FUSE_BOUNDARY");
        ::unsetenv("VJ_DS41_WOA_TP3");
        ::setenv("VJ_DS41_HC_FUSED", "0", 1);
        ::unsetenv("VJ_DS41_HC_FUSED");
    }
    // VJ_DS41_FUSE_ATTN_BOUNDARY=1: mirror the boundary fusion onto the FFN->Attn edge. Each layer i's k7_down
    // (BAR0 AllReduce) + FFN hc_post + layer i+1's Attn hc_pre/RMSNorm/Q8 collapse into one hc_attn_boundary_fused
    // launch owned by layer i+1; the last backbone layer keeps its standalone k7_down.
    {
        ::setenv("VJ_DS41_K7_MOE", "1", 1);
        ::setenv("VJ_DS41_K7_FUSE_Q", "1", 1);
        ::setenv("VJ_DS41_K7_HC_POST", "1", 1);
        ::setenv("VJ_DS41_HC_FUSED", "1", 1);
        ::unsetenv("VJ_DS41_FUSE_BOUNDARY");
        ::unsetenv("VJ_DS41_FUSE_ATTN_BOUNDARY");
        Ds41Spec off;
        CHECK(load_ds41_spec(set, "0-3", "none", off, &err));
        off.toggles.engram = false;  // First isolate the synthetic no-Engram boundary count.
        const TokenPlan p_sep = lower_ds41(off, Ds41Recipe::DTrunkW4, 3);
        std::map<std::string, uint32_t> sep_tags;
        for (const auto& l : p_sep.launches) ++sep_tags[l.tag];
        CHECK(sep_tags["hc_attn_boundary_fused"] == 0u && sep_tags["k7_down"] == 4u && sep_tags["hc_pre_fused"] == 8u);
        ::setenv("VJ_DS41_FUSE_ATTN_BOUNDARY", "1", 1);
        Ds41Spec on;
        CHECK(load_ds41_spec(set, "0-3", "none", on, &err));
        on.toggles.engram = false;
        CHECK(on.toggles.fuse_attn_boundary);
        const TokenPlan p_fus = lower_ds41(on, Ds41Recipe::DTrunkW4, 3);
        std::map<std::string, uint32_t> fus_tags;
        for (const auto& l : p_fus.launches) ++fus_tags[l.tag];
        CHECK(fus_tags["hc_attn_boundary_fused"] == 3u);
        CHECK(sep_tags["k7_down"] - fus_tags["k7_down"] == 3u);
        CHECK(sep_tags["hc_pre_fused"] - fus_tags["hc_pre_fused"] == 3u);
        CHECK(p_fus.launches.size() + 3u == p_sep.launches.size());
        CHECK(p_fus.missing.empty() && p_fus.complete());
        // k7 down banks are bound from the boundary launch's k7_layer (owned by the next layer): the report must
        // attribute them to the closing FFN layer or every fused layer looks like it misses its down bank.
        const Ds41Report p_fus_rep = analyze_ds41(on, p_fus, Ds41Recipe::DTrunkW4, 3, 160);
        CHECK(p_fus_rep.lowered_all());
        CHECK(p_fus_rep.generic_fallbacks == 0 && p_fus_rep.bad_descriptors == 0);
        // Combined with VJ_DS41_ROUTER_FUSED=1: the boundary's token-global $fr / $ids / $wt names must reach the
        // fused router outputs as well (no dataflow orphaned-write errors, report still lowered).
        ::setenv("VJ_DS41_ROUTER_FUSED", "1", 1);
        Ds41Spec on_rf;
        CHECK(load_ds41_spec(set, "0-3", "none", on_rf, &err));
        on_rf.toggles.engram = false;
        const TokenPlan p_fus_rf = lower_ds41(on_rf, Ds41Recipe::DTrunkW4, 3);
        CHECK(p_fus_rf.missing.empty() && p_fus_rf.complete());
        const Ds41Report p_fus_rf_rep = analyze_ds41(on_rf, p_fus_rf, Ds41Recipe::DTrunkW4, 3, 160);
        CHECK(p_fus_rf_rep.lowered_all());
        CHECK(p_fus_rf_rep.generic_fallbacks == 0 && p_fus_rf_rep.bad_descriptors == 0);
        ::unsetenv("VJ_DS41_ROUTER_FUSED");
        int boundary_layers = 0;
        for (const auto& l : p_fus.launches)
            if (l.tag == "hc_attn_boundary_fused") {
                ++boundary_layers;
                CHECK(l.layer >= 1 && l.layer <= 3 && l.attrs.at("k7") == 1.0 &&
                      l.attrs.at("tile_rows") == 88.0 && l.attrs.at("dim") == 5120 &&
                      l.attrs.at("hc_iters") == 20 && l.attrs.at("norm_eps") == 1e-20);
                CHECK(l.ops.size() == 13u && l.ops.front() == vm::ArTile && l.ops.back() == vm::RmsF32);
            }
        CHECK(boundary_layers == 3);
        // An Engram residual update must precede the target layer's attention pre-mix.
        Ds41Spec en = on;
        en.toggles.engram = true;
        en.engram_cols = 32;
        en.engram_head_dim = 256;
        en.layers[1].engram = true;
        const TokenPlan p_en = lower_ds41(en, Ds41Recipe::DTrunkW4, 3);
        size_t engram_at = p_en.launches.size(), pre_at = p_en.launches.size();
        for (size_t i = 0; i < p_en.launches.size(); ++i) {
            const auto& l = p_en.launches[i];
            if (l.layer != en.layers[1].id) continue;
            CHECK(l.tag != "hc_attn_boundary_fused");
            if (l.tag == "engram") engram_at = i;
            if (l.tag == "hc_pre_fused" && pre_at == p_en.launches.size()) pre_at = i;
        }
        CHECK(p_en.complete() && engram_at < pre_at && pre_at < p_en.launches.size());
        // Non-k7 (bytecode MoE) path uses the existing HcBoundaryArgs kernel with Q8 output behind the same plan tag.
        ::unsetenv("VJ_DS41_K7_MOE");
        ::unsetenv("VJ_DS41_K7_FUSE_Q");
        ::unsetenv("VJ_DS41_K7_HC_POST");
        ::unsetenv("VJ_DS41_FUSE_ATTN_BOUNDARY");
        ::setenv("VJ_DS41_HC_FUSED", "1", 1);
        Ds41Spec goff;
        CHECK(load_ds41_spec(set, "0-3", "none", goff, &err));
        goff.toggles.engram = false;
        const TokenPlan g_sep = lower_ds41(goff, Ds41Recipe::DTrunkW4, 3);
        std::map<std::string, uint32_t> g_sep_tags;
        for (const auto& l : g_sep.launches) ++g_sep_tags[l.tag];
        CHECK(g_sep_tags["hc_attn_boundary_fused"] == 0u && g_sep_tags["hc_post_ar_fused"] >= 4u);
        ::setenv("VJ_DS41_FUSE_ATTN_BOUNDARY", "1", 1);
        Ds41Spec gon;
        CHECK(load_ds41_spec(set, "0-3", "none", gon, &err));
        gon.toggles.engram = false;
        const TokenPlan g_fus = lower_ds41(gon, Ds41Recipe::DTrunkW4, 3);
        std::map<std::string, uint32_t> g_fus_tags;
        for (const auto& l : g_fus.launches) ++g_fus_tags[l.tag];
        CHECK(g_fus_tags["hc_attn_boundary_fused"] == 3u);
        CHECK(g_sep_tags["hc_post_ar_fused"] - g_fus_tags["hc_post_ar_fused"] == 3u);
        CHECK(g_sep_tags["hc_pre_fused"] - g_fus_tags["hc_pre_fused"] == 3u);
        CHECK(g_fus.launches.size() + 3u == g_sep.launches.size());
        CHECK(g_fus.missing.empty() && g_fus.complete());
        const Ds41Report g_fus_rep = analyze_ds41(gon, g_fus, Ds41Recipe::DTrunkW4, 3, 160);
        CHECK(g_fus_rep.lowered_all());
        CHECK(g_fus_rep.generic_fallbacks == 0 && g_fus_rep.bad_descriptors == 0);
        for (const auto& l : g_fus.launches)
            if (l.tag == "hc_attn_boundary_fused")
                CHECK(l.attrs.at("k7") == 0.0 && l.attrs.at("tile_rows") == 256.0 && l.attrs.at("dim") == 5120);
        ::unsetenv("VJ_DS41_FUSE_ATTN_BOUNDARY");
        ::setenv("VJ_DS41_HC_FUSED", "0", 1);
        ::unsetenv("VJ_DS41_HC_FUSED");
    }
    // VJ_DS41_ZERO_VM_BLOCKS=1: with the winning lossless stack no bytecode vj_vm_*_block launch remains; the last
    // tiny ops (FFN router GemvF32, MLA wo_b QuantizeF32, Index compressor/indexer GEMVs + quant/RMS, Engram quant,
    // LM head) are standalone <=40 VGPR dispatches.
    {
        struct Saved { const char* k; std::string v; bool set; };
        const char* keys[] = {
            "VJ_DS41_ZERO_VM_BLOCKS", "VJ_DS41_K7_MOE", "VJ_DS41_K7_FUSE_Q", "VJ_DS41_FUSE_WO_Q",
            "VJ_DS41_FUSE_BOUNDARY", "VJ_DS41_FAST_MISC", "VJ_DS41_SHARD_ATTN_TP3", "VJ_DS41_TRUNK_ALL_W4",
            "VJ_DS41_HC_FUSED", "VJ_DS41_RMS_QUANT", "VJ_DS41_RING_FUSE", "VJ_DS41_ROPE_FUSE",
            "VJ_DS41_FUSE_QKV", "VJ_DS41_FUSE_ROPE_RING", "VJ_DS41_TRUNK_GEMV", "VJ_DS41_WOA_TP3",
            "VJ_DS41_FAST_HEAD", "VJ_DS41_ROUTER_GEMV", "VJ_DS41_ROUTER_FUSED", "VJ_DS41_DSPARK",
            "VJ_DS41_Q2_MOE_LAYERS", "VJ_DS41_Q2_DOWN", "VJ_DS41_HYBRID_Q2_LAYERS", "VJ_DS41_FUSE_ATTN_PRE", "VJ_DS41_ROUTER_136_ULTRA", "VEGAJET_DS41_VERIFY", "VJ_DS41_VERIFY_COPRUNE"};
        std::vector<Saved> saved;
        for (const char* k : keys) { const char* v = std::getenv(k); saved.push_back({k, v ? v : "", v != nullptr}); }
        struct Restore { std::vector<Saved> s; ~Restore() { for (const auto& x : s) { if (x.set) ::setenv(x.k, x.v.c_str(), 1); else ::unsetenv(x.k); } } } restore{saved};
        ::setenv("VJ_DS41_ZERO_VM_BLOCKS", "1", 1);
        ::setenv("VJ_DS41_K7_MOE", "1", 1);
        ::setenv("VJ_DS41_K7_FUSE_Q", "1", 1);
        ::setenv("VJ_DS41_FUSE_WO_Q", "1", 1);
        ::setenv("VJ_DS41_FUSE_BOUNDARY", "1", 1);
        ::setenv("VJ_DS41_FAST_MISC", "1", 1);
        ::setenv("VJ_DS41_SHARD_ATTN_TP3", "1", 1);
        ::setenv("VJ_DS41_TRUNK_ALL_W4", "1", 1);
        ::setenv("VJ_DS41_HC_FUSED", "1", 1);
        ::setenv("VJ_DS41_RMS_QUANT", "1", 1);
        ::setenv("VJ_DS41_RING_FUSE", "1", 1);
        ::setenv("VJ_DS41_ROPE_FUSE", "1", 1);
        ::setenv("VJ_DS41_FUSE_QKV", "1", 1);
        ::setenv("VJ_DS41_FUSE_ROPE_RING", "1", 1);
        ::setenv("VJ_DS41_TRUNK_GEMV", "1", 1);
        ::setenv("VJ_DS41_WOA_TP3", "0", 1);
        ::setenv("VJ_DS41_FAST_HEAD", "0", 1);   // zero_vm_blocks alone must make the head standalone too
        ::setenv("VJ_DS41_ROUTER_GEMV", "0", 1);
        ::setenv("VJ_DS41_ROUTER_FUSED", "0", 1);
        ::setenv("VJ_DS41_DSPARK", "0", 1);
        Ds41Spec zsp;
        CHECK(load_ds41_spec(set, "all", "all", zsp, &err));
        CHECK(zsp.toggles.zero_vm_blocks);
        const TokenPlan zp = lower_ds41(zsp, Ds41Recipe::DTrunkW4, 3);
        CHECK(zp.missing.empty() && zp.complete());
        const Ds41Report zrep = analyze_ds41(zsp, zp, Ds41Recipe::DTrunkW4, 3, 160);
        CHECK(zrep.lowered_all());
        CHECK(zrep.generic_fallbacks == 0 && zrep.bad_descriptors == 0);
        uint32_t n_vm_block = 0, n_router_logits = 0, n_head = 0;
        for (const Launch& l : zp.launches) {
            if (!is_standalone(l.kernel)) ++n_vm_block;
            if (l.tag == vmds41::kTagRouterLogits) ++n_router_logits;
            if (l.kernel == Kernel::Ds41Head && l.tag == vmds41::kTagHead) ++n_head;
        }
        CHECK(n_vm_block == 0u);
        CHECK(n_router_logits == 40u);
        CHECK(n_head == 1u);
        // New Q2 mode retains the batched GU tag and paired down, even
        // without an explicit raw fuse-Q opt-in. Nonselected banks stay Q3.
        for (bool down : {false,true}) {
            ::setenv("VJ_DS41_Q2_MOE_LAYERS", "0,2-3,39", 1);
            ::setenv("VJ_DS41_Q2_DOWN", down ? "1" : "0", 1);
            ::setenv("VJ_DS41_K7_FUSE_Q", "0", 1);
            Ds41Spec q;
            CHECK(load_ds41_spec(set, "all", "none", q, &err));
            const auto qp = lower_ds41(q, Ds41Recipe::DTrunkW4, 3);
            CHECK(qp.complete());
            unsigned selected = 0;
            for (size_t j = 0; j < qp.launches.size(); ++j) {
                const auto& g = qp.launches[j];
                CHECK(g.tag != vmds41::kTagK7Q2);
                if (g.tag != vmds41::kTagK7Gu) continue;
                const bool on = g.layer == 0 || g.layer == 2 || g.layer == 3 || g.layer == 39;
                CHECK(bool(g.attrs.count("q2_moe")) == on);
                if (!on) continue;
                ++selected;
                CHECK(g.attrs.count("fuse_q") && g.attrs.count("k7_v2"));
                const auto& d = qp.launches.at(j+1);
                CHECK(d.layer == g.layer && d.tag == vmds41::kTagK7Down);
                CHECK(bool(d.attrs.count("q2_down")) == down);
            }
            CHECK(selected == 4);
        }
        ::unsetenv("VJ_DS41_Q2_MOE_LAYERS");
        ::unsetenv("VJ_DS41_Q2_DOWN");
        // VJ_DS41_HYBRID_Q2_LAYERS (explicit and auto<N> presets) must stay dataflow-clean with
        // VJ_DS41_ZERO_VM_BLOCKS=1 + VJ_DS41_FUSE_ATTN_PRE=1 and with verify/coprune env set.
        ::setenv("VJ_DS41_HYBRID_Q2_LAYERS", "auto22", 1);
        ::setenv("VJ_DS41_FUSE_ATTN_PRE", "1", 1);
        ::setenv("VEGAJET_DS41_VERIFY", "4", 1);
        ::setenv("VJ_DS41_VERIFY_COPRUNE", "1", 1);
        ::setenv("VJ_DS41_K7_FUSE_Q", "0", 1);
        Ds41Spec hsp;
        CHECK(load_ds41_spec(set, "all", "none", hsp, &err));
        const TokenPlan hp = lower_ds41(hsp, Ds41Recipe::DTrunkW4, 3);
        CHECK(hp.missing.empty() && hp.complete());
        const Ds41Report hrep = analyze_ds41(hsp, hp, Ds41Recipe::DTrunkW4, 3, 160);
        CHECK(hrep.lowered_all());
        CHECK(hrep.generic_fallbacks == 0 && hrep.bad_descriptors == 0);
        uint32_t hq2 = 0, hq2f = 0;
        for (const Launch& l : hp.launches) {
            if (l.tag == vmds41::kTagK7Q2) ++hq2;
            if (l.tag == vmds41::kTagQuantF32 && l.ops.size() == 1 && l.ops[0] == vm::QuantizeF32 &&
                l.flags.size() == 1 && (l.flags[0] & vm::Sub4Activation)) ++hq2f;
        }
        CHECK(hq2 == 22u && hq2f == 22u);
        // Explicit 13-layer list with the inline-fused Q producer (K7_FUSE_Q=1) path.
        ::setenv("VJ_DS41_HYBRID_Q2_LAYERS", "1,3,6,10,11,13,15,19,20,31,37,38,39", 1);
        ::setenv("VJ_DS41_K7_FUSE_Q", "1", 1);
        ::setenv("VEGAJET_DS41_VERIFY", "6", 1);
        Ds41Spec hsp2;
        CHECK(load_ds41_spec(set, "all", "none", hsp2, &err));
        const TokenPlan hp2 = lower_ds41(hsp2, Ds41Recipe::DTrunkW4, 3);
        CHECK(hp2.missing.empty() && hp2.complete());
        const Ds41Report hrep2 = analyze_ds41(hsp2, hp2, Ds41Recipe::DTrunkW4, 3, 160);
        CHECK(hrep2.lowered_all());
        CHECK(hrep2.generic_fallbacks == 0 && hrep2.bad_descriptors == 0);
        uint32_t hq2b = 0;
        for (const Launch& l : hp2.launches) {
            if (l.tag == vmds41::kTagK7Q2) {
                ++hq2b;
                CHECK(l.attrs.count("fuse_q") && l.attrs.at("fuse_q") == 1.0);
            }
        }
        CHECK(hq2b == 13u);
    }
    // ---- slices keep real layer ids and classes
    Ds41Spec rs;
    CHECK(load_ds41_spec(set, "0,2-9", "none", rs, &err));
    const Ds41Report rr = analyze_ds41(rs, lower_ds41(rs, Ds41Recipe::BTrunkW4, 3), Ds41Recipe::BTrunkW4, 3, 160);
    CHECK(rr.layers.size() == 9 && rr.mtp.empty() && rr.lowered_all());
    CHECK(rr.layers[0].cls == "window-only" && rr.layers[1].layer == 2 && rr.layers[1].cls == "ratio-2 kv-source");
    CHECK(!load_ds41_spec(set, "0-40", "none", rs, &err));   // layer 40 is not a backbone layer
    CHECK(!load_ds41_spec(set, "3-2", "none", rs, &err));
    if (fails) return 1;
    std::puts("test_vm_lower_ds41: OK");
    return 0;
}
