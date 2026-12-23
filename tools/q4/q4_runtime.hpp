// SPDX-License-Identifier: AGPL-3.0-only
// Unified Qwen4-35B-A3B HSA runtime: supports ranks=1 (1 card / DP=3 worker) and ranks=3 (TP=3 BAR0 AR),
// arbitrary batch M=1..32 (multi-chat decode, MTP verify, prefill chunk <= 32), mandatory HeatGuard,
// native lossless UD-Q4_K_XL AND parameterized synthetic Q8/Q4 weights, and per-kernel profiling.
#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "ops/kernels/m5n/vj_m5n_glue_abi.hpp"
#include "ops/kernels/q4/q4_abi.hpp"
#include "tools/m5n/m5n_heat.hpp"
#include "tools/m5n/m5n_hsa.hpp"
#include "tools/q4/q4_gguf_load.hpp"
#include "tools/q4/q4_draft_inputs.hpp"

namespace vegajet::q4 {

struct KernelSet {
    vjhsa::Kernel hc_down_tile1, hc_down_tile8, down_full8, hc_down_ahead8, hc_down_tile4, gemv_m1_q8, gemv_m1_q8_4w, gemv_m4_q8_4w, gemv_m1_q4, gemv_m4_q8, gemv_m8_q8, gemv_m16_q8, out8_pair, out16_pair, out_tail, gemv_m4_q4;
    vjhsa::Kernel out1_full, out1_tile, set1_tile, set1_eight, set8_pair, set16_pair, set_tail, gemv_set_m1_q8, gemv_set_m1_q4, gemv_set_m4_q8, gemv_set_m8_q8, gemv_set_m16_q8, gemv_set_m4_q4;
    vjhsa::Kernel head_two, head_three, head_five, head_six;
    vjhsa::Kernel down_three, down_five, down_six;
    vjhsa::Kernel hc_check[5];
    vjhsa::Kernel hc_lanes_batch, hc_full8, hc_down_quad4, draft_norm, norm_q8, hc_down_epi, hc_stripe1, hc_up_streams, hc_up_mix_q8, hc_up_mix_q4, hc_up_mix_m4_q8, hc_up_mix_m4_q4, hc_up_mix_m8_q8, hc_up_mix_m8_q4, hc_combine;
    vjhsa::Kernel ple_gate, ple_conv, mtp_add_streams, lm_head_q8, lm_head_q4, lm_head_m4_q8, lm_head_m4_q4, lm_head_m8_q8, lm_head_m8_q4, argmax_final, allreduce;
    vjhsa::Kernel rollback_conv, row_gather, ar_hc_combine, ar_hc_receive, ar_row, ar_compact, ar_trace, send_out;
    vjhsa::Kernel send_down_q5k, send_down_q6k, send_pack_q5k, send_pack_q6k;
    vjhsa::Kernel site_out, site_out_ar, site_moe_q5k, site_moe_ar_q5k, site_moe_q6k, site_moe_ar_q6k;
    vjhsa::Kernel lin_conv_check8, lin_conv_check, lin_conv, lin_l2, lin_gdn_m1, lin_gdn, verify_quad, lin_gdn_verify, lin_norm, lin_conv_gdn_m1;
    vjhsa::Kernel full_prep, full_prep_fused, idx_pool, qsa_score, qsa_blocks, qsa_prefill, qsa_select, sparse_scores, sparse_values, full_attn, dense_scores, dense_values, attn_scores, scores_six, attn_values, values_pairs, values_check, values_first;
    vjhsa::Kernel router_pair, router_logits, router_logits_pair8, router_logits_m8, router_topk, router_fused_m1, router_wave, router_fused_m4;
    vjhsa::Kernel moe_up_q4_q8, moe_up_q4_q4, moe_up_q8_q8;
    vjhsa::Kernel moe_down_q4_q8, moe_down_q4_q4, moe_down_q8_q8;
    // Lossless K-quant & BF16 kernels (UD-Q4_K_XL)
    vjhsa::Kernel gemv_bf16, gemv_bf16_m4, gemv_q5k, gemv_q5k_m4, draft_mix, hc_up_mix_q5k, lm_head_q6k, lm_head_m4_q6k, lm_head_m8_q6k;
    vjhsa::Kernel moe_up_q4k_q8, moe_up_q5k_q8, moe_up_q5k_q5k;
    vjhsa::Kernel up_wide_q4k, up_wide_q5k;
    vjhsa::Kernel pack_up_q4k, pack_up_q5k, pack_down_q5k, pack_down_q6k;
    vjhsa::Kernel moe_up_hiocc_q4k_q8, moe_up_hiocc_q5k_q8, moe_up_hiocc_q5k_q5k;
    vjhsa::Kernel moe_down_q5k_q8, moe_down_q6k_q8, moe_down_q5k_q5k;
    vjhsa::Kernel draft_slots, slots_q5k, slots_q6k, slots16_q5k, slots16_q6k;
    vjhsa::Kernel moe_down_f32_q5k_q8, moe_down_f32_q6k_q8, moe_down_f32_q5k_q5k;
    // Grouped-by-expert MoE kernels (M >= 2 multi-chat & prefill!)
    vjhsa::Kernel router_dual, router_plan, router_packed8, moe_plan, moe_reduce;
    vjhsa::Kernel moe_up_grp_q4_q8, moe_up_grp_q4_q4, moe_up_grp_q4k_q8, moe_up_grp_q5k_q8, moe_up_grp_q5k_q5k;
    vjhsa::Kernel up16_q4k, up16_q5k;
    vjhsa::Kernel check_up_q4k, check_up_q5k, prefill_up_q4k, prefill_up_q5k;
    vjhsa::Kernel moe_up_grp_f32_q4_q8, moe_up_grp_f32_q4k_q8, moe_up_grp_f32_q5k_q8, moe_up_grp_f32_q5k_q5k;
    vjhsa::Kernel moe_dn_grp_q4_q8, moe_dn_grp_q4_q4, moe_dn_grp_q5k_q8, moe_dn_grp_q6k_q8, moe_dn_grp_q5k_q5k;
    vjhsa::Kernel check_dn_q5k, check_dn_q6k, dn_plan_q5k, dn_plan_q6k;
    vjhsa::Kernel moe_dn_grp_f32_q4_q8, moe_dn_grp_f32_q5k_q8, moe_dn_grp_f32_q6k_q8, moe_dn_grp_f32_q5k_q5k;

    void load_all(vjhsa::Queue& q, const std::string& dir) {
        std::map<std::string, hsa_executable_t> cache;
        auto L = [&](const char* f, const char* sym) { return q.load(dir + "/" + f + ".co", sym, cache); };
        gemv_m1_q8 = L("vj_q4_gemv", "vj_q4_gemv_m1_q8");
        hc_down_tile1 = L("vj_q4_gemv", std::getenv("VJ_Q4_DOWN_STRIPE") ? "vj_q4_hc_down_stripe" : "vj_q4_hc_down_tile1");
        down_full8 = L("vj_q4_gemv", "vj_q4_down_full8");
        hc_down_ahead8 = L("vj_q4_gemv", "vj_q4_hc_down_ahead8");
        hc_down_tile8 = L("vj_q4_gemv", std::getenv("VJ_Q4_DOWN_QUAD8") ? "vj_q4_hc_down_quad8" : "vj_q4_hc_down_tile8");
        hc_down_tile4 = L("vj_q4_gemv", "vj_q4_hc_down_tile4");
        down_three = L("vj_q4_gemv", "vj_q4_down_three");
        down_five = L("vj_q4_gemv", "vj_q4_down_five");
        down_six = L("vj_q4_gemv", "vj_q4_down_six");
        hc_down_quad4 = L("vj_q4_gemv", "vj_q4_hc_down_quad4");
        gemv_m1_q8_4w = L("vj_q4_gemv", "vj_q4_gemv_m1_q8_4w");
        gemv_m1_q4 = L("vj_q4_gemv", "vj_q4_gemv_m1_q4");
        gemv_m4_q8 = L("vj_q4_gemv", "vj_q4_gemv_m4_q8");
        gemv_m4_q8_4w = L("vj_q4_gemv", "vj_q4_gemv_m4_q8_4w");
        gemv_m8_q8 = L("vj_q4_gemv", "vj_q4_gemv_m8_q8");
        out8_pair = L("vj_q4_gemv", "vj_q4_out8_pair");
        out_tail = L("vj_q4_gemv", "vj_q4_out_tail");
        out16_pair = L("vj_q4_gemv", "vj_q4_out16_pair");
        gemv_m16_q8 = L("vj_q4_gemv", "vj_q4_gemv_m16_q8");
        gemv_m4_q4 = L("vj_q4_gemv", "vj_q4_gemv_m4_q4");
        out1_full = L("vj_q4_gemv", "vj_q4_out1_six");
        out1_tile = L("vj_q4_gemv", "vj_q4_out1_tile");
        set1_tile = L("vj_q4_gemv", "vj_q4_set1_tile");
        set1_eight = L("vj_q4_gemv", "vj_q4_set1_eight");
        gemv_set_m1_q8 = L("vj_q4_gemv", "vj_q4_gemv_set_m1_q8");
        gemv_set_m1_q4 = L("vj_q4_gemv", "vj_q4_gemv_set_m1_q4");
        gemv_set_m4_q8 = L("vj_q4_gemv", "vj_q4_gemv_set_m4_q8");
        set8_pair = L("vj_q4_gemv", "vj_q4_set8_pair");
        gemv_set_m8_q8 = L("vj_q4_gemv", "vj_q4_gemv_set_m8_q8");
        set_tail = L("vj_q4_gemv", "vj_q4_set_tail");
        set16_pair = L("vj_q4_gemv", "vj_q4_set16_pair");
        gemv_set_m16_q8 = L("vj_q4_gemv", "vj_q4_gemv_set_m16_q8");
        gemv_set_m4_q4 = L("vj_q4_gemv", "vj_q4_gemv_set_m4_q4");

        norm_q8 = L("vj_q4_hc_ple", "vj_q4_norm_q8");
        draft_norm = L("vj_q4_hc_ple", "vj_q4_draft_norm");
        hc_down_epi = L("vj_q4_hc_ple", "vj_q4_hc_down_epi");
        hc_stripe1 = L("vj_q4_hc_ple", "vj_q4_hc_stripe1");
        hc_up_streams = L("vj_q4_hc_ple", std::getenv("VJ_Q4_OLD_HC1") ? "vj_q4_hc_up_streams" :
                            std::getenv("VJ_Q4_OLD_GATE1") ? "vj_q4_hc_raw_first" : "vj_q4_hc_gate_first");
        hc_up_mix_q8 = L("vj_q4_hc_ple", "vj_q4_hc_up_mix_q8");
        hc_up_mix_q4 = L("vj_q4_hc_ple", "vj_q4_hc_up_mix_q4");
        hc_up_mix_m4_q8 = L("vj_q4_hc_ple", std::getenv("VJ_Q4_OLD_HC4") ? "vj_q4_hc_up_mix_m4_q8" :
                            std::getenv("VJ_Q4_OLD_GATE4") ? "vj_q4_hc_raw_first_m4" :
                            std::getenv("VJ_Q4_HC_PAIR4") ? "vj_q4_hc_pair4" : "vj_q4_hc_gate_first_m4");
        hc_up_mix_m4_q4 = L("vj_q4_hc_ple", "vj_q4_hc_up_mix_m4_q4");
        hc_check[0] = L("vj_q4_hc_ple", "vj_q4_hc_check2");
        hc_check[1] = L("vj_q4_hc_ple", "vj_q4_hc_check3");
        hc_check[2] = L("vj_q4_hc_ple", "vj_q4_hc_check4");
        hc_check[3] = L("vj_q4_hc_ple", "vj_q4_hc_check5");
        hc_check[4] = L("vj_q4_hc_ple", "vj_q4_hc_check6");
        hc_lanes_batch = L("vj_q4_hc_ple", "vj_q4_hc_lanes_batch");
        hc_full8 = L("vj_q4_hc_ple", std::getenv("VJ_Q4_OLD_HC_LANES8") ? "vj_q4_hc_full8" : "vj_q4_hc_lanes8");
        hc_up_mix_m8_q8 = L("vj_q4_hc_ple", std::getenv("VJ_Q4_OLD_HC8") ? "vj_q4_hc_up_mix_m8_q8" :
                            std::getenv("VJ_Q4_OLD_QUARTET8") ? "vj_q4_hc_raw_first_m8" : "vj_q4_hc_quartet8");
        hc_up_mix_m8_q4 = L("vj_q4_hc_ple", "vj_q4_hc_up_mix_m8_q4");
        hc_combine = L("vj_q4_hc_ple", "vj_q4_hc_combine");
        ple_gate = L("vj_q4_hc_ple", "vj_q4_ple_gate");
        ple_conv = L("vj_q4_hc_ple", "vj_q4_ple_conv");
        mtp_add_streams = L("vj_q4_hc_ple", "vj_q4_mtp_add_streams");
        lm_head_q8 = L("vj_q4_hc_ple", "vj_q4_lm_head_q8");
        lm_head_q4 = L("vj_q4_hc_ple", "vj_q4_lm_head_q4");
        lm_head_m4_q8 = L("vj_q4_hc_ple", "vj_q4_lm_head_m4_q8");
        lm_head_m4_q4 = L("vj_q4_hc_ple", "vj_q4_lm_head_m4_q4");
        lm_head_m8_q8 = L("vj_q4_hc_ple", "vj_q4_lm_head_m8_q8");
        lm_head_m8_q4 = L("vj_q4_hc_ple", "vj_q4_lm_head_m8_q4");
        argmax_final = L("vj_q4_hc_ple", "vj_q4_argmax_final");
        allreduce = L("vj_q4_hc_ple", "vj_q4_allreduce");
        rollback_conv = L("vj_q4_hc_ple", "vj_q4_rollback_conv");
        ar_row = L("vj_q4_hc_ple", "vj_q4_ar_row");
        ar_compact = L("vj_q4_hc_ple", "vj_q4_ar_compact");
        ar_trace = L("vj_q4_hc_ple", "vj_q4_ar_trace");
        ar_hc_receive = L("vj_q4_hc_ple", "vj_q4_ar_hc_receive");
        send_out = L("vj_q4_gemv", "vj_q4_send_out");
        send_down_q5k = L("vj_q4_kquant", "vj_q4_send_down_q5k");
        send_down_q6k = L("vj_q4_kquant", "vj_q4_send_down_q6k");
        send_pack_q5k = L("vj_q4_kquant", "vj_q4_send_pack_q5k");
        send_pack_q6k = L("vj_q4_kquant", "vj_q4_send_pack_q6k");
        row_gather = L("vj_q4_hc_ple", "vj_q4_row_gather");
        ar_hc_combine = L("vj_q4_hc_ple", std::getenv("VJ_Q4_OLD_EXCHANGE") ? "vj_q4_ar_hc_combine" : "vj_q4_ar_hc_ahead");

        site_out = L("vj_q4_tp3_fused", "vj_q4_out_hc_down_m1_q8");
        site_out_ar = L("vj_q4_tp3_fused", "vj_q4_out_ar_hc_down_m1_q8");
        site_moe_q5k = L("vj_q4_tp3_fused", "vj_q4_moe_dn_hc_down_m1_q5k_q8");
        site_moe_ar_q5k = L("vj_q4_tp3_fused", "vj_q4_moe_dn_ar_hc_down_m1_q5k_q8");
        site_moe_q6k = L("vj_q4_tp3_fused", "vj_q4_moe_dn_hc_down_m1_q6k_q8");
        site_moe_ar_q6k = L("vj_q4_tp3_fused", "vj_q4_moe_dn_ar_hc_down_m1_q6k_q8");

        lin_conv = L("vj_q4_lin_attn", "vj_q4_lin_conv");
        lin_l2 = L("vj_q4_lin_attn", "vj_q4_lin_l2");
        lin_gdn_m1 = L("vj_q4_lin_attn", "vj_q4_lin_gdn_m1");
        lin_gdn = L("vj_q4_lin_attn", std::getenv("VJ_Q4_OLD_GDN_BATCH") ? "vj_q4_lin_gdn" :
                    std::getenv("VJ_Q4_OLD_GDN_LANES") ? "vj_q4_gdn_gates" : "vj_q4_gdn_lanes");
        verify_quad = L("vj_q4_lin_attn", "vj_q4_verify_quad");
        lin_gdn_verify = L("vj_q4_lin_attn", std::getenv("VJ_Q4_VERIFY_GATES") ? "vj_q4_verify_gates" :
                           std::getenv("VJ_Q4_OLD_VERIFY_LANES") ? "vj_q4_lin_gdn_verify" : "vj_q4_verify_lanes");
        lin_norm = L("vj_q4_lin_attn", "vj_q4_lin_norm");
        lin_conv_check8 = L("vj_q4_lin_attn", "vj_q4_lin_conv_check8");
        lin_conv_check = L("vj_q4_lin_attn", "vj_q4_lin_conv_check");
        lin_conv_gdn_m1 = L("vj_q4_lin_attn", std::getenv("VJ_Q4_GDN_EARLY") ? "vj_q4_gdn_early" :
                            std::getenv("VJ_Q4_OLD_GDN_GATE") ? "vj_q4_lin_conv_gdn_m1" : "vj_q4_gdn_stage_gate");

        full_prep = L("vj_q4_full_attn", "vj_q4_full_prep");
        full_prep_fused = L("vj_q4_full_attn", "vj_q4_full_prep_fused");
        idx_pool = L("vj_q4_full_attn", "vj_q4_idx_pool");
        qsa_score = L("vj_q4_full_attn", "vj_q4_qsa_score");
        qsa_blocks = L("vj_q4_full_attn", "vj_q4_qsa_blocks");
        qsa_prefill = L("vj_q4_full_attn", "vj_q4_qsa_prefill");
        qsa_select = L("vj_q4_full_attn", "vj_q4_qsa_select");
        sparse_scores = L("vj_q4_full_attn", "vj_q4_sparse_scores");
        sparse_values = L("vj_q4_full_attn", "vj_q4_sparse_values");
        full_attn = L("vj_q4_full_attn", "vj_q4_full_attn");
        dense_scores = L("vj_q4_full_attn", "vj_q4_dense_scores");
        dense_values = L("vj_q4_full_attn", "vj_q4_dense_values");
        attn_scores = L("vj_q4_full_attn", "vj_q4_attn_scores");
        scores_six = L("vj_q4_full_attn", "vj_q4_scores_six");
        values_check = L("vj_q4_full_attn", "vj_q4_values_check");
        values_pairs = L("vj_q4_full_attn", "vj_q4_values_pairs");
        attn_values = L("vj_q4_full_attn", std::getenv("VJ_Q4_VALUES_SIX") ? "vj_q4_values_six" : "vj_q4_attn_values");
        values_first = L("vj_q4_full_attn", "vj_q4_values_first");

        router_logits = L("vj_q4_moe", "vj_q4_router_logits");
        router_logits_pair8 = L("vj_q4_moe", std::getenv("VJ_Q4_OLD_ROUTER_FOLD") ? "vj_q4_router_logits_pair8" : "vj_q4_router_logits_fold");
        router_logits_m8 = L("vj_q4_moe", "vj_q4_router_logits_m8");
        router_topk = L("vj_q4_moe", "vj_q4_router_topk");
        router_pair = L("vj_q4_moe", "vj_q4_router_pair");
        router_fused_m1 = L("vj_q4_moe", "vj_q4_router_fused_m1");
        router_wave = L("vj_q4_moe", "vj_q4_router_wave");
        router_packed8 = L("vj_q4_moe", std::getenv("VJ_Q4_ROUTER_ROWS8") ? "vj_q4_router_rows8" : "vj_q4_router_packed8");
        router_dual = L("vj_q4_moe", "vj_q4_router_dual");
        router_plan = L("vj_q4_moe", std::getenv("VJ_Q4_OLD_PACKED_PLAN") ? "vj_q4_router_plan" : "vj_q4_router_packed");
        router_fused_m4 = L("vj_q4_moe", std::getenv("VJ_Q4_ROUTER_CHECK") ? "vj_q4_router_check" : "vj_q4_router_fused_m4");
        moe_up_q4_q8 = L("vj_q4_moe", "vj_q4_moe_up_q4_q8");
        moe_up_q4_q4 = L("vj_q4_moe", "vj_q4_moe_up_q4_q4");
        moe_up_q8_q8 = L("vj_q4_moe", "vj_q4_moe_up_q8_q8");
        moe_down_q4_q8 = L("vj_q4_moe", "vj_q4_moe_down_q4_q8");
        moe_down_q4_q4 = L("vj_q4_moe", "vj_q4_moe_down_q4_q4");
        moe_down_q8_q8 = L("vj_q4_moe", "vj_q4_moe_down_q8_q8");

        gemv_bf16 = L("vj_q4_kquant", "vj_q4_gemv_bf16");
        gemv_bf16_m4 = L("vj_q4_kquant", "vj_q4_gemv_bf16_m4");
        gemv_q5k = L("vj_q4_kquant", "vj_q4_gemv_q5k");
        gemv_q5k_m4 = L("vj_q4_kquant", "vj_q4_gemv_q5k_m4");
        draft_mix = L("vj_q4_kquant", "vj_q4_draft_mix");
        hc_up_mix_q5k = L("vj_q4_kquant", "vj_q4_hc_up_mix_q5k");
        lm_head_q6k = L("vj_q4_kquant", std::getenv("VJ_Q4_OLD_HEAD_LDS") ? "vj_q4_lm_head_q6k" : "vj_q4_head_retain");
        head_two = L("vj_q4_kquant", "vj_q4_head_two");
        head_three = L("vj_q4_kquant", "vj_q4_head_three");
        head_five = L("vj_q4_kquant", "vj_q4_head_five");
        head_six = L("vj_q4_kquant", "vj_q4_head_six");
        lm_head_m4_q6k = L("vj_q4_kquant", "vj_q4_lm_head_m4_q6k");
        lm_head_m8_q6k = L("vj_q4_kquant", std::getenv("VJ_Q4_OLD_HEAD_SIGNED8") ? "vj_q4_lm_head_m8_q6k" : "vj_q4_head_signed8");
        moe_up_q4k_q8 = L("vj_q4_kquant", "vj_q4_moe_up_q4k_q8");
        moe_up_q5k_q8 = L("vj_q4_kquant", "vj_q4_moe_up_q5k_q8");
        moe_up_q5k_q5k = L("vj_q4_kquant", "vj_q4_moe_up_q5k_q5k");
        const bool shared_last = !std::getenv("VJ_Q4_UP_ORDER");
        const bool ahead = std::getenv("VJ_Q4_PACK_AHEAD") != nullptr;
        pack_up_q4k = L("vj_q4_kquant", ahead ? "vj_q4_pack_ahead_q4k" : "vj_q4_pack_up_q4k");
        pack_up_q5k = L("vj_q4_kquant", ahead ? "vj_q4_pack_ahead_q5k" : "vj_q4_pack_up_q5k");
        pack_down_q5k = L("vj_q4_kquant", "vj_q4_pack_down_q5k");
        pack_down_q6k = L("vj_q4_kquant", "vj_q4_pack_down_q6k");
        up_wide_q4k = L("vj_q4_kquant", shared_last ? "vj_q4_up_wide_q4k" : "vj_q4_up_first_q4k");
        up_wide_q5k = L("vj_q4_kquant", shared_last ? "vj_q4_up_wide_q5k" : "vj_q4_up_first_q5k");
        moe_up_hiocc_q4k_q8 = L("vj_q4_kquant", "vj_q4_moe_up_hiocc_q4k_q8");
        moe_up_hiocc_q5k_q8 = L("vj_q4_kquant", "vj_q4_moe_up_hiocc_q5k_q8");
        moe_up_hiocc_q5k_q5k = L("vj_q4_kquant", "vj_q4_moe_up_hiocc_q5k_q5k");
        moe_down_q5k_q8 = L("vj_q4_kquant", "vj_q4_moe_down_q5k_q8");
        moe_down_q6k_q8 = L("vj_q4_kquant", "vj_q4_moe_down_q6k_q8");
        moe_down_q5k_q5k = L("vj_q4_kquant", "vj_q4_moe_down_q5k_q5k");
        const bool masked_slots = std::getenv("VJ_Q4_OLD_MASKED_SLOTS");
        draft_slots = L("vj_q4_kquant", "vj_q4_draft_slots");
        slots16_q5k = L("vj_q4_kquant", masked_slots ? "vj_q4_slots16_q5k" : "vj_q4_slots_full_q5k");
        slots16_q6k = L("vj_q4_kquant", masked_slots ? "vj_q4_slots16_q6k" : "vj_q4_slots_full_q6k");
        slots_q5k = L("vj_q4_kquant", "vj_q4_slots_q5k_q8");
        slots_q6k = L("vj_q4_kquant", "vj_q4_slots_q6k_q8");
        moe_down_f32_q5k_q8 = L("vj_q4_kquant", "vj_q4_moe_down_f32_q5k_q8");
        moe_down_f32_q6k_q8 = L("vj_q4_kquant", "vj_q4_moe_down_f32_q6k_q8");
        moe_down_f32_q5k_q5k = L("vj_q4_kquant", "vj_q4_moe_down_f32_q5k_q5k");

        moe_plan = L("vj_q4_moe_grp", "vj_q4_moe_plan");
        moe_reduce = L("vj_q4_moe_grp", "vj_q4_moe_reduce");
        moe_up_grp_q4_q8 = L("vj_q4_moe_grp", "vj_q4_moe_up_grp_q4_q8");
        moe_up_grp_q4_q4 = L("vj_q4_moe_grp", "vj_q4_moe_up_grp_q4_q4");
        moe_up_grp_q4k_q8 = L("vj_q4_moe_grp", "vj_q4_moe_up_grp_q4k_q8");
        moe_up_grp_q5k_q8 = L("vj_q4_moe_grp", "vj_q4_moe_up_grp_q5k_q8");
        moe_up_grp_q5k_q5k = L("vj_q4_moe_grp", "vj_q4_moe_up_grp_q5k_q5k");
        up16_q4k = L("vj_q4_moe_grp", "vj_q4_up16_q4k");
        up16_q5k = L("vj_q4_moe_grp", "vj_q4_up16_q5k");
        prefill_up_q4k = L("vj_q4_moe_grp", "vj_q4_prefill_up_q4k");
        prefill_up_q5k = L("vj_q4_moe_grp", "vj_q4_prefill_up_q5k");
        check_up_q4k = L("vj_q4_moe_grp", "vj_q4_check_up_q4k");
        check_up_q5k = L("vj_q4_moe_grp", "vj_q4_check_up_q5k");
        moe_up_grp_f32_q4_q8 = L("vj_q4_moe_grp", "vj_q4_moe_up_grp_f32_q4_q8");
        moe_up_grp_f32_q4k_q8 = L("vj_q4_moe_grp", "vj_q4_moe_up_grp_f32_q4k_q8");
        moe_up_grp_f32_q5k_q8 = L("vj_q4_moe_grp", "vj_q4_moe_up_grp_f32_q5k_q8");
        moe_up_grp_f32_q5k_q5k = L("vj_q4_moe_grp", "vj_q4_moe_up_grp_f32_q5k_q5k");
        moe_dn_grp_q4_q8 = L("vj_q4_moe_grp", "vj_q4_moe_dn_grp_q4_q8");
        moe_dn_grp_q4_q4 = L("vj_q4_moe_grp", "vj_q4_moe_dn_grp_q4_q4");
        moe_dn_grp_q5k_q8 = L("vj_q4_moe_grp", "vj_q4_moe_dn_grp_q5k_q8");
        moe_dn_grp_q6k_q8 = L("vj_q4_moe_grp", "vj_q4_moe_dn_grp_q6k_q8");
        moe_dn_grp_q5k_q5k = L("vj_q4_moe_grp", "vj_q4_moe_dn_grp_q5k_q5k");
        dn_plan_q5k = L("vj_q4_moe_grp", "vj_q4_dn_plan_q5k");
        dn_plan_q6k = L("vj_q4_moe_grp", "vj_q4_dn_plan_q6k");
        check_dn_q5k = L("vj_q4_moe_grp", "vj_q4_check_dn_q5k");
        check_dn_q6k = L("vj_q4_moe_grp", "vj_q4_check_dn_q6k");
        moe_dn_grp_f32_q4_q8 = L("vj_q4_moe_grp", "vj_q4_moe_dn_grp_f32_q4_q8");
        moe_dn_grp_f32_q5k_q8 = L("vj_q4_moe_grp", "vj_q4_moe_dn_grp_f32_q5k_q8");
        moe_dn_grp_f32_q6k_q8 = L("vj_q4_moe_grp", "vj_q4_moe_dn_grp_f32_q6k_q8");
        moe_dn_grp_f32_q5k_q5k = L("vj_q4_moe_grp", "vj_q4_moe_dn_grp_f32_q5k_q5k");
    }
};

struct RankState {
    vjhsa::Queue q;
    KernelSet k;
    RankWeights w;

    // Scratch buffers (sized for M <= kMaxBatch = 32)
    uint64_t res_hc = 0;         // [32, 8192] f32
    uint64_t xn = 0;             // [32, 8192] f32
    uint64_t xq = 0, xd = 0, xs = 0; // [32, 8192] q8 + scales + sums
    uint64_t hc_raw = 0;         // [32, 260] f32
    uint64_t lo_xq = 0, lo_xd = 0, lo_xs = 0; // [32, 256]
    uint64_t inject = 0;         // [32, 4] f32
    uint64_t mixed = 0;          // [32, 2048] f32
    uint64_t mix_xq = 0, mix_xd = 0, mix_xs = 0; // [32, 2048]
    uint64_t blk_out = 0;        // [32, 2048] f32
    // Linear attn scratch
    uint64_t qkv = 0;            // [32, 8192] f32
    uint64_t z = 0;              // [32, 4096] f32
    uint64_t alpha = 0, beta = 0;// [32, 32] f32
    uint64_t attn_xq = 0, attn_xd = 0, attn_xs = 0; // [32, 4096]
    // Full attn scratch
    uint64_t dense_scores = 0, attn_partial = 0, attn_done = 0;
    uint64_t full_qg = 0;        // [32, 8192] f32
    uint64_t full_k = 0, full_v = 0; // [32, 512] f32
    uint64_t idx_qk = 0;         // [32, 640] f32
    uint64_t top_blocks = 0;     // [32, 512] u32
    // MoE scratch
    uint64_t rlog = 0;           // [32, 256] f32
    uint64_t router_done = 0;    // [1] u32 atomic counter for fused M=1 router+topk
    uint64_t site_bar = 0;       // [2] u32 counters of the merged launch, never reset
    uint32_t bar60 = 0, bar4 = 0;  // their values before the next launch
    uint64_t top_idx = 0, top_w = 0, sh_gate = 0; // [32, 8], [32, 8], [32]
    uint64_t moe_hq = 0, moe_hd = 0, moe_hs = 0;  // [32, 9, 512]
    uint64_t moe_tasks = 0, moe_ntasks = 0, moe_slot_out = 0; // Grouped MoE scratch
    // PLE scratch
    uint64_t ple_emb = 0;        // [32, 2048] f32
    uint64_t tok_emb = 0;        // [32, 2048] f32, token embedding of the step
    uint64_t zero_h = 0;         // [32, 8192] zeros: the start of a step is tok_emb + 0 on every stream
    uint64_t ple_key = 0, ple_val = 0; // [32, 8192], [32, 2048]
    // MTP scratch
    uint64_t mtp_e = 0, mtp_h = 0, mtp_eproj = 0, mtp_hproj = 0;
    uint32_t* d_rows = nullptr;  // [32] RowGatherKA::rows
    uint64_t mtp_h_saved = 0;    // [4, 8192] f32 saved trunk hiddens for MTP refresh + draft
    // LM Head + Argmax scratch
    uint64_t part_v1 = 0, part_i1 = 0, part_v2 = 0;
    uint64_t out_id = 0, out_v1 = 0, out_margin = 0;
    // Batch metadata on device (uncached for fast CPU write)
    uint32_t* d_seq_ids = nullptr;
    uint32_t* d_positions = nullptr;
    uint32_t* d_seq_starts = nullptr;
    uint32_t* d_pend_n = nullptr; // [max_seqs] accepted drafts to replay and their bank, see LinAttnStepKA::pend_n
    // BAR0 AR buffers (uncached VRAM, visible to all 3 ranks!)
    float* ar_inbox = nullptr;
    uint32_t* ar_flags = nullptr;
    uint32_t* ar_status = nullptr;
    bool trace_ar = false;
    // A faster peer can start tag n+1 while this card is still reading tag n.
    // Keep distinct full-size banks even for a 32-row prefill chunk.
    static constexpr size_t cell_stride = 2u * kMaxBatch * 1024u;
    static constexpr size_t cell_bytes = vegajet::m5n::kArRanks * cell_stride * sizeof(uint64_t);
    uint64_t* ar_cells = nullptr; // [peer, tag parity, row, cell]

    // Persistent KV / SSM / Conv / PLE caches for max_seqs chats!
    struct LinCache {
        uint64_t conv = 0, ssm = 0;
        uint64_t conv_snap = 0, pend_k = 0, pend_v = 0, pend_gb = 0;
    };
    struct FullCache { uint64_t k = 0, v = 0, idx_raw = 0, idx_pool = 0; };
    std::vector<LinCache> lin_cache;
    std::vector<FullCache> full_cache;
    FullCache mtp_cache;
    uint64_t ple_conv_cache = 0;
    uint64_t ple_conv_snap = 0;

    void alloc_scratch_and_caches(const RefConfig& cfg, uint32_t max_seqs, uint32_t max_seq, bool use_ar) {
        auto A = [&](size_t bytes) -> uint64_t { return reinterpret_cast<uint64_t>(q.alloc(bytes)); };
        res_hc = A(kMaxBatch * kHcDim * 4u);
        xn = A(kMaxBatch * kHcDim * 4u);
        xq = A(kMaxBatch * kHcDim);
        xd = A(kMaxBatch * (kHcDim / 32u) * 4u);
        xs = A(kMaxBatch * (kHcDim / 32u) * 4u);
        hc_raw = A(kMaxBatch * 260u * 4u);
        lo_xq = A(kMaxBatch * kHcLr);
        lo_xd = A(kMaxBatch * 8u * 4u);
        lo_xs = A(kMaxBatch * 8u * 4u);
        inject = A(kMaxBatch * kHc * 4u);
        mixed = A(kMaxBatch * kD * 4u);
        mix_xq = A(kMaxBatch * kD);
        mix_xd = A(kMaxBatch * 64u * 4u);
        mix_xs = A(kMaxBatch * 64u * 4u);
        blk_out = A(kMaxBatch * kD * 4u);

        qkv = A(kMaxBatch * kLinConvDim * 4u);
        z = A(kMaxBatch * kLinValDim * 4u);
        alpha = A(kMaxBatch * kLinVHeads * 4u);
        beta = A(kMaxBatch * kLinVHeads * 4u);
        attn_xq = A(kMaxBatch * kLinValDim);
        attn_xd = A(kMaxBatch * (kLinValDim / 32u) * 4u);
        attn_xs = A(kMaxBatch * (kLinValDim / 32u) * 4u);

        full_qg = A(kMaxBatch * kFullQHeads * 512u * 4u);
        dense_scores = A(kMaxBatch * kFullQHeads * kDenseScoreStride * sizeof(float));
        attn_partial = A(size_t(kMaxBatch) * kFullQHeads * kAttnParts * 256u * sizeof(float));
        attn_done = A(kMaxBatch * kFullQHeads * 4u);
        full_k = A(kMaxBatch * 512u * 4u);
        full_v = A(kMaxBatch * 512u * 4u);
        idx_qk = A(kMaxBatch * 640u * 4u);
        top_blocks = A(kMaxBatch * kIdxMaxBlocks * 4u);

        rlog = A(kMaxBatch * cfg.n_experts * 4u);
        router_done = A(64u);
        site_bar = A(64u);
        trace_ar = std::getenv("VJ_Q4_AR_TRACE") != nullptr;
        ar_status = static_cast<uint32_t*>(q.alloc_uncached(64u + (trace_ar ? 4u*kArTraceTags*kArTraceStride : 0u)));
        hsa_amd_memory_fill(reinterpret_cast<void*>(router_done), 0, 16u);
        hsa_amd_memory_fill(reinterpret_cast<void*>(attn_done), 0, kMaxBatch * kFullQHeads);
        top_idx = A(kMaxBatch * kTopK * 4u);
        top_w = A(kMaxBatch * kTopK * 4u);
        sh_gate = A(kMaxBatch * 4u);
        moe_hq = A(kMaxBatch * 9u * w.shard.ff * 4u);
        moe_hd = A(kMaxBatch * 9u * (w.shard.ff / 32u) * 4u);
        moe_hs = A(kMaxBatch * 9u * (w.shard.ff / 32u) * 4u);
        moe_tasks = A(280u * sizeof(MoeTask));
        moe_ntasks = A(64u);
        moe_slot_out = A(kMaxBatch * 9u * kD * 4u);

        ple_emb = reinterpret_cast<uint64_t>(q.alloc_uncached(kMaxBatch * kD * 4u));  // the CPU writes both inputs directly
        tok_emb = reinterpret_cast<uint64_t>(q.alloc_uncached(kMaxBatch * kD * 4u));
        zero_h = A(kMaxBatch * kHcDim * 4u);
        ple_key = A(kMaxBatch * kHcDim * 4u);
        ple_val = A(kMaxBatch * kD * 4u);

        mtp_e = reinterpret_cast<uint64_t>(q.alloc_uncached(kMaxBatch * kD * 4u));  // the CPU writes it directly
        mtp_h = A(kMaxBatch * kHcDim * 4u);
        mtp_eproj = A(kMaxBatch * kD * 4u);
        mtp_hproj = A(kMaxBatch * kHcDim * 4u);
        mtp_h_saved = A(4u * kHcDim * 4u);
        d_rows = static_cast<uint32_t*>(q.alloc_uncached(kMaxBatch * 4u));

        part_v1 = A(kMaxBatch * 64u * 4u);
        part_i1 = A(kMaxBatch * 64u * 4u);
        part_v2 = A(kMaxBatch * 64u * 4u);
        out_id = reinterpret_cast<uint64_t>(q.sys->host_alloc(kMaxBatch * 4u));
        out_v1 = reinterpret_cast<uint64_t>(q.sys->host_alloc(kMaxBatch * 4u));
        out_margin = reinterpret_cast<uint64_t>(q.sys->host_alloc(kMaxBatch * 4u));

        d_seq_ids = static_cast<uint32_t*>(q.alloc_uncached(kMaxBatch * 4u));
        d_positions = static_cast<uint32_t*>(q.alloc_uncached(kMaxBatch * 4u));
        d_seq_starts = static_cast<uint32_t*>(q.alloc_uncached((kMaxBatch + 1u) * 4u));
        d_pend_n = static_cast<uint32_t*>(q.alloc_uncached(std::max<uint32_t>(max_seqs, 1u) * 4u));
        std::memset(d_pend_n, 0, std::max<uint32_t>(max_seqs, 1u) * 4u);

        if (use_ar) {
            ar_inbox = static_cast<float*>(q.alloc_uncached(2u * vegajet::m5n::kArRanks * vegajet::m5n::kArCap * 4u));
            ar_flags = static_cast<uint32_t*>(q.alloc_uncached(vegajet::m5n::kArRanks * vegajet::m5n::kArChunks * 16u * 4u));
            ar_cells = static_cast<uint64_t*>(q.alloc_uncached(cell_bytes));
            std::memset(ar_cells, 0, cell_bytes);
        }

        // Persistent caches
        const uint32_t cdim_loc = (2u * w.shard.lin_qk + w.shard.lin_v) * kLinHeadDim;
        const uint32_t kdim_loc = w.shard.lin_qk * kLinHeadDim;
        const uint32_t vdim_loc = w.shard.lin_v * kLinHeadDim;
        for (uint32_t il = 0; il < cfg.n_layers; ++il) {
            if (!cfg.is_full(il)) {
                LinCache lc;
                lc.conv = A(size_t(max_seqs) * 4u * cdim_loc * 4u); // 4-slot race-free ring!
                lc.ssm = A(size_t(max_seqs) * w.shard.lin_v * kLinHeadDim * kLinHeadDim * 4u);
                lc.conv_snap = A(size_t(max_seqs) * (3u + kQ4MaxCheck) * cdim_loc * 4u);
                lc.pend_k = A(size_t(max_seqs) * 2u * kQ4MaxCheck * kdim_loc * 4u);
                lc.pend_v = A(size_t(max_seqs) * 2u * kQ4MaxCheck * vdim_loc * 4u);
                lc.pend_gb = A(size_t(max_seqs) * 2u * kQ4MaxCheck * 2u * w.shard.lin_v * 4u);
                lin_cache.push_back(lc);
            } else {
                FullCache fc;
                fc.k = A(size_t(max_seqs) * max_seq * 512u * 2u);
                fc.v = A(size_t(max_seqs) * max_seq * 512u * 2u);
                fc.idx_raw = A(size_t(max_seqs) * max_seq * 128u * 2u);
                fc.idx_pool = A(size_t(max_seqs) * (max_seq / 4u) * 128u * 2u);
                full_cache.push_back(fc);
            }
        }
        if (cfg.has_ple) {
            ple_conv_cache = A(size_t(max_seqs) * kPleConvHist * kHcDim * 4u);
            ple_conv_snap = A(size_t(max_seqs) * (kPleConvHist + kQ4MaxCheck) * kHcDim * 4u);
        }
        if (cfg.has_mtp) {
            mtp_cache.k = A(size_t(max_seqs) * max_seq * 512u * 2u);
            mtp_cache.v = A(size_t(max_seqs) * max_seq * 512u * 2u);
            mtp_cache.idx_raw = A(size_t(max_seqs) * max_seq * 128u * 2u);
            mtp_cache.idx_pool = A(size_t(max_seqs) * (max_seq / 4u) * 128u * 2u);
        }
    }
};

struct BatchToken {
    uint32_t seq_id = 0;
    uint32_t pos = 0;
    int32_t token = 0;
};

struct BatchOut {
    std::vector<uint32_t> tokens;
    std::vector<float> val1;
    std::vector<float> margin;
    double step_ms = 0.0;
};

class Q4Instance {
public:
    vjhsa::System* sys = nullptr;
    vegajet::m5n::HeatGuard* heat = nullptr;
    RefConfig cfg;
    HostTables host;
    std::vector<RankState> rs;
    uint32_t ranks = 1;
    uint32_t max_seqs = 1;
    uint32_t max_seq = 4096;
    uint32_t ar_seq = 1;
    uint32_t ar_tag = 1;
    bool merge_sites = false;  // --merge: one launch per site; measured slower than separate launches on 2026-12-22
    std::vector<std::vector<int32_t>> seq_tok_hist; // per chat token history for PLE

    void init_synth(vjhsa::System& s, vegajet::m5n::HeatGuard& hg, const std::string& kdir,
                    const RefConfig& c, const std::vector<uint32_t>& devs, uint32_t n_seqs, uint32_t max_ctx,
                    uint64_t seed = 42ull, const RefModel* from_ref = nullptr) {
        sys = &s; heat = &hg; cfg = c;
        ranks = uint32_t(devs.size());
        max_seqs = n_seqs; max_seq = max_ctx;
        if (max_seq > kQsaMaxBlocks * kIdxPool) vjhsa::die("--max-seq: the sparse attention supports at most 32768 tokens");
        seq_tok_hist.assign(max_seqs, {});
        rs.resize(ranks);
        for (uint32_t r = 0; r < ranks; ++r) {
            rs[r].q.create(s, devs[r]);
            rs[r].k.load_all(rs[r].q, kdir);
            load_synth_rank(rs[r].q, cfg, r, ranks, seed, rs[r].w, r == 0 ? &host : nullptr, from_ref);
            rs[r].alloc_scratch_and_caches(cfg, max_seqs, max_seq, ranks > 1);
        }
    }

    void init_gguf(vjhsa::System& s, vegajet::m5n::HeatGuard& hg, const std::string& kdir,
                   const std::string& gguf_path, const std::string& ple_gguf_path,
                   const std::vector<uint32_t>& devs, uint32_t n_seqs, uint32_t max_ctx) {
        sys = &s; heat = &hg;
        ranks = uint32_t(devs.size());
        max_seqs = n_seqs; max_seq = max_ctx;
        if (max_seq > kQsaMaxBlocks * kIdxPool) vjhsa::die("--max-seq: the sparse attention supports at most 32768 tokens");
        seq_tok_hist.assign(max_seqs, {});
        rs.resize(ranks);
        for (uint32_t r = 0; r < ranks; ++r) {
            rs[r].q.create(s, devs[r]);
            rs[r].k.load_all(rs[r].q, kdir);
            load_gguf_rank(rs[r].q, gguf_path, ple_gguf_path, r, ranks, cfg, rs[r].w, r == 0 ? &host : nullptr);
            rs[r].alloc_scratch_and_caches(cfg, max_seqs, max_seq, ranks > 1);
        }
    }

    void reset_seq(uint32_t sid) {
        if (sid < seq_tok_hist.size()) seq_tok_hist[sid].clear();
        for (uint32_t r = 0; r < ranks; ++r) {
            if (sid < max_seqs) rs[r].d_pend_n[sid] = 0u;
            const uint32_t cdim_loc = (2u * rs[r].w.shard.lin_qk + rs[r].w.shard.lin_v) * kLinHeadDim;
            for (auto& lc : rs[r].lin_cache) {
                hsa_amd_memory_fill(reinterpret_cast<uint8_t*>(lc.conv) + size_t(sid) * 4u * cdim_loc * 4u, 0, 4u * cdim_loc);
                hsa_amd_memory_fill(reinterpret_cast<uint8_t*>(lc.ssm) + size_t(sid) * rs[r].w.shard.lin_v * 16384u * 4u, 0, rs[r].w.shard.lin_v * 16384u);
            }
            if (cfg.has_ple) {
                hsa_amd_memory_fill(reinterpret_cast<uint8_t*>(rs[r].ple_conv_cache) + size_t(sid) * kPleConvHist * kHcDim * 4u, 0, kPleConvHist * kHcDim);
            }
        }
    }

    // Roll back sequence `sid` after a verify_mode=true step of length `verify_len`, keeping `keep` (1..verify_len) rows.
    // GDN rollback is ZERO-COPY (just sets d_pend_n[sid] so accepted drafts replay in-register on next step!).
    // Conv1d & PLE history roll back from conv_snap only when keep < verify_len.
    struct Rollback { uint32_t sid, keep, len, pos0; };
    void rollback_seq(uint32_t sid, uint32_t keep, uint32_t verify_len, uint32_t pos0 = 0u) { rollback_seqs({{sid, keep, verify_len, pos0}}); }
    void rollback_seqs(const std::vector<Rollback>& chats) {
        std::vector<Rollback> cut;
        for (const Rollback& c : chats) {
            if (c.keep == 0 || c.keep > c.len || c.len > kQ4MaxCheck || c.sid >= max_seqs) vjhsa::die("rollback_seq: invalid keep");
            if (c.sid < seq_tok_hist.size()) {
                auto& h = seq_tok_hist[c.sid];
                if (h.size() >= c.len - c.keep) h.resize(h.size() - (c.len - c.keep));
            }
            for (uint32_t r = 0; r < ranks; ++r) rs[r].d_pend_n[c.sid] = pend_after(rs[r].d_pend_n[c.sid], c.keep);
            if (c.keep < c.len) cut.push_back(c);
        }
        if (cut.empty()) return;
        drop_prepared();  // its launches go first; if every draft held, the recorded next step stays valid
        for (uint32_t r = 0; r < ranks; ++r) {
            auto& R = rs[r];
            const uint32_t cdim_loc = (2u * R.w.shard.lin_qk + R.w.shard.lin_v) * kLinHeadDim;
            bool first = true;
            for (const Rollback& c : cut) {
                for (size_t i = 0; i < R.lin_cache.size(); ++i) {
                    ConvRollbackKA cka{R.lin_cache[i].conv, R.lin_cache[i].conv_snap, c.sid, c.keep, 3u, cdim_loc, c.pos0 + c.keep, 0u};
                    R.q.dispatch(R.k.rollback_conv, cka, first, (cdim_loc + 255u) / 256u, 1, 1, 256);
                    first = false;
                }
                if (cfg.has_ple) {
                    ConvRollbackKA pka{R.ple_conv_cache, R.ple_conv_snap, c.sid, c.keep, kPleConvHist, kHcDim, 0xFFFFFFFFu, 0u};
                    R.q.dispatch(R.k.rollback_conv, pka, first, kHcDim / 256u, 1, 1, 256);
                    first = false;
                }
            }
            R.q.submit();
        }
        for (uint32_t r = 0; r < ranks; ++r) rs[r].q.wait();
    }

    void maybe_reset_ar_cells() {
        if (ranks <= 1u || ar_tag < 64000u) return;
        drop_prepared();
        for (uint32_t r = 0; r < ranks; ++r)
            std::memset(rs[r].ar_cells, 0, RankState::cell_bytes);
        ar_tag = 1u;
    }

    void check_ar_status() const {
        for (uint32_t r = 0; r < ranks; ++r) {
            if (*rs[r].ar_status != 0u) vjhsa::die("a wait on the card or for another card timed out on rank " + std::to_string(r));
        }
    }

    // Diagnosis (--path-test): one-row steps take the kernels made for several rows, one group per bit.
    enum : uint32_t { kMultiGemv = 1u, kMultiSet = 2u, kMultiUp = 4u, kMultiLin = 8u, kMultiPrep = 16u, kMultiRouter = 32u, kMultiMoe = 64u, kMultiHead = 128u };
    uint32_t multi = 0;
    bool nudge = false;  // every input value one representable step larger: what rounding alone does to the scores
    bool one_row(uint32_t M, uint32_t bit) const { return M == 1u && !(multi & bit); }

    // Dispatch one GEMV (supports Q8, Q4, Q5K, BF16, M=1..32 with TM=1/4/8/16!).
    // Up to these row counts the kernels for four rows run in tiles: router, single products, sibling products.
    // VJ_Q4_TILE4="r,g,s" for measurements.
    struct Tile4 { uint32_t router = 8, gemv = 8, set = 4; };  // 16 rows were slower in tiles
    static const Tile4& tile4() {
        static const Tile4 t = [] {
            Tile4 v;
            if (const char* e = std::getenv("VJ_Q4_TILE4"); e && std::sscanf(e, "%u,%u,%u", &v.router, &v.gemv, &v.set) != 3) vjhsa::die("VJ_Q4_TILE4: three row counts expected");
            return v;
        }();
        return t;
    }

    void dispatch_gemv(RankState& R, const DevMat& W, uint64_t x_f32, uint64_t xq, uint64_t xd, uint64_t xs,
                       uint64_t y, uint32_t M, uint32_t x_stride, uint32_t y_stride, bool barrier, uint32_t flags = 0) {
        static const bool triples = !std::getenv("VJ_Q4_OLD_DOWN_TRIPLES");
        static const bool ahead8 = std::getenv("VJ_Q4_DOWN_AHEAD8") != nullptr;  // 0.5 % slower in a check of 8
        static const bool pair8 = !std::getenv("VJ_Q4_OLD_OUT_PAIR8");
        const bool use_m16 = (W.fmt == kWFmtQ8 && M >= 9u && M > tile4().gemv);
        const bool use_m4_q8 = (W.fmt == kWFmtQ8 && !one_row(M, kMultiGemv) && !use_m16 && M <= tile4().gemv && !(W.cols >= 4096u && W.rows <= 512u));
        const bool direct = W.fmt == kWFmtQ8 && one_row(M, kMultiGemv) && W.cols >= 1024u && W.cols <= 2048u;
        const uint32_t rg = use_m16 ? 4u : (use_m4_q8 || direct ? 1u : ((W.rows >= 1024u) ? 2u : 1u));
        const uint32_t gx = (W.rows + (rg * 4u) - 1u) / (rg * 4u);
        if (W.fmt == kWFmtBF16) {
            GemvKKA ka{W.wq, 0, 0, x_f32, 0, 0, y, W.rows, W.cols, M, x_stride, y_stride, flags, rg, 0};
            if (one_row(M, kMultiGemv)) R.q.dispatch(R.k.gemv_bf16, ka, barrier, gx, 1, 1, 256);
            else R.q.dispatch(R.k.gemv_bf16_m4, ka, barrier, (gx + 1u) / 2u, (M + 3u) / 4u, 1, 512);
        } else if (W.fmt == kWFmtQ5K) {
            GemvKKA ka{W.wq, W.wh, W.wd, xq, xd, xs, y, W.rows, W.cols, M, x_stride, y_stride, flags, rg, 0};
            if (one_row(M, kMultiGemv)) R.q.dispatch(R.k.gemv_q5k, ka, barrier, gx, 1, 1, 256);
            else R.q.dispatch(R.k.gemv_q5k_m4, ka, barrier, gx, (M + 3u) / 4u, 1, 256);
        } else {
            GemvKA ka{W.wq, W.wd, xq, xd, xs, y, W.rows, W.cols, M, x_stride, y_stride, W.fmt, flags, rg};
            if (one_row(M, kMultiGemv)) {
                if (W.fmt == kWFmtQ8 && W.cols >= 4096u && W.rows <= 512u) {
                    static const bool tile = !std::getenv("VJ_Q4_OLD_DOWN1");
                    if (tile && W.cols == 8192u) R.q.dispatch(R.k.hc_down_tile1, ka, barrier, (W.rows+1u)/2u, 1, 1, 512);
                    else R.q.dispatch(R.k.gemv_m1_q8_4w, ka, barrier, W.rows, 1, 1, 256);
                } else {
                    static const bool tile = std::getenv("VJ_Q4_OUT1_TILE");  // off: with ten waves 280 -> 1836 us per token, with six no faster than gemv_m1
                    static const bool full = std::getenv("VJ_Q4_OUT1_SIX");
                    const auto& q8 = tile && direct ? R.k.out1_tile : full && direct ? R.k.out1_full : R.k.gemv_m1_q8;
                    R.q.dispatch(W.fmt == kWFmtQ4 ? R.k.gemv_m1_q4 : q8, ka, barrier, gx, 1, 1, 256);
                }
            } else if (triples && W.fmt == kWFmtQ8 && W.cols == 8192u && W.rows <= 512u &&
                       ka.x_stride == 8192u && (M == 3 || M == 5 || M == 6)) {
                const auto& down = M == 3 ? R.k.down_three : M == 5 ? R.k.down_five : R.k.down_six;
                R.q.dispatch(down, ka, barrier, (W.rows+3u)/4u, 1, 1, 1024);
            } else if (W.fmt == kWFmtQ8 && W.cols == 8192u && W.rows <= 512u && M >= 5u && M <= 8u && ahead8) {
                R.q.dispatch(R.k.hc_down_ahead8, ka, barrier, (W.rows+3u)/4u, 1, 1, 1024);
            } else if (W.fmt == kWFmtQ8 && W.cols == 8192u && W.rows <= 512u && M >= 8u) {
                static const bool full = std::getenv("VJ_Q4_DOWN_FULL8") && !std::getenv("VJ_Q4_DOWN_QUAD8");
                R.q.dispatch(M == 8u && full ? R.k.down_full8 : R.k.hc_down_tile8,
                             ka, barrier, (W.rows+3u)/4u, (M+7u)/8u, 1, 1024);
            } else if (W.fmt == kWFmtQ8 && W.cols >= 4096u && W.rows <= 512u) {
                static const bool quad = !std::getenv("VJ_Q4_OLD_DOWN34");
                const bool tile = W.cols == 8192u && (M <= 2u || (quad && M <= 4u));
                const auto& tiled = M <= 2u ? R.k.hc_down_tile4 : R.k.hc_down_quad4;
                R.q.dispatch(tile ? tiled : R.k.gemv_m4_q8_4w, ka, barrier, tile ? (W.rows + 3u) / 4u : W.rows,
                             (M + 3u) / 4u, 1, tile ? 1024 : 256);
            } else if (use_m16) {
                static const bool pair = !std::getenv("VJ_Q4_OLD_OUT16");
                const bool paired = pair && W.cols > 1024u && W.cols <= 2048u;
                static const bool tail = !std::getenv("VJ_Q4_OLD_OUT_TAIL");
                const auto& out = tail && M > 16 && M <= 24 ? R.k.out_tail : R.k.out16_pair;
                R.q.dispatch(paired ? out : R.k.gemv_m16_q8, ka, barrier, gx, (M + 15u) / 16u, 1, 1024);
            } else if (pair8 && W.fmt == kWFmtQ8 && W.cols > 1024u && W.cols <= 2048u && M >= 5u && M <= 8u) {
                R.q.dispatch(R.k.out8_pair, ka, barrier, (W.rows+7u)/8u, 1, 1, 512);
            } else if (W.fmt == kWFmtQ8 && M > tile4().gemv) {
                R.q.dispatch(R.k.gemv_m8_q8, ka, barrier, gx, (M + 7u) / 8u, 1, 256);
            } else {
                R.q.dispatch(W.fmt == kWFmtQ4 ? R.k.gemv_m4_q4 : R.k.gemv_m4_q8, ka, barrier, gx, (M + 3u) / 4u, 1, 256);
            }
        }
    }

    // Dispatch merged sibling Q8/Q4 GEMVs in ONE launch (TM=1/4/8/16 for Q8, TM=1/4 for Q4).
    void dispatch_gemv_set(RankState& R, const std::vector<std::pair<const DevMat*, uint64_t>>& list,
                           uint64_t x_f32, uint64_t xq, uint64_t xd, uint64_t xs, uint32_t M, uint32_t cols, bool barrier) {
        bool same_q84 = !list.empty() && (list[0].first->fmt == kWFmtQ8 || list[0].first->fmt == kWFmtQ4);
        for (auto& [m, _] : list) if (m->fmt != list[0].first->fmt) same_q84 = false;
        if (!same_q84 || list.size() > kMaxSegs) {
            for (size_t i = 0; i < list.size(); ++i)
                dispatch_gemv(R, *list[i].first, x_f32, xq, xd, xs, list[i].second, M, cols, list[i].first->rows, barrier && i == 0);
            return;
        }
        const bool is_q4 = (list[0].first->fmt == kWFmtQ4);
        const bool use_m16 = (!is_q4 && M >= 9u && M > tile4().set);
        static const bool pair8 = !std::getenv("VJ_Q4_OLD_SET_PAIR8");
        const bool use_pair8 = pair8 && !is_q4 && cols == 2048u && M >= 5u && M <= 8u;
        const bool one_per_wave = !is_q4 && M <= tile4().set && (cols == 2048u || !one_row(M, kMultiSet));
        GemvSetKA ka{};
        ka.xq = xq; ka.xd = xd; ka.xs = xs; ka.cols = cols; ka.M = M; ka.x_stride = cols; ka.n_segs = uint32_t(list.size());
        uint32_t total_wg = 0;
        for (size_t i = 0; i < list.size(); ++i) {
            const DevMat& W = *list[i].first;
            const uint32_t rg = use_m16 ? 4u : use_pair8 ? 2u : (one_per_wave ? 1u : ((W.rows >= 1024u) ? 2u : 1u));
            const uint32_t wg = (W.rows + (rg * 4u) - 1u) / (rg * 4u);
            total_wg += wg;
            ka.seg[i] = {W.wq, W.wd, list[i].second, W.rows, W.rows, W.fmt, 0, total_wg, rg};
        }
        if (one_row(M, kMultiSet)) {
            static const bool tile = std::getenv("VJ_Q4_SET1_TILE");  // off: with ten waves 381 -> 470 us per token, with six no faster than set_m1
            static const bool eight = std::getenv("VJ_Q4_SET_GROUPS");  // off: raw 211 -> 201 tok/s, ten waves per SIMD
            if (eight && !tile && one_per_wave && cols == 2048u) {
                R.q.dispatch(R.k.set1_eight, ka, barrier, (total_wg + 1u) / 2u, 1, 1, 512);
                return;
            }
            const auto& q8 = tile && one_per_wave && cols == 2048u ? R.k.set1_tile : R.k.gemv_set_m1_q8;
            R.q.dispatch(is_q4 ? R.k.gemv_set_m1_q4 : q8, ka, barrier, total_wg, 1, 1, 256);
        } else if (use_m16) {
            static const bool pair = !std::getenv("VJ_Q4_OLD_SET16");
            static const bool tail = !std::getenv("VJ_Q4_OLD_SET_TAIL");
            const auto& paired = tail && M > 16 && M <= 24 ? R.k.set_tail : R.k.set16_pair;
            const auto& kernel = pair && cols == 2048u ? paired : R.k.gemv_set_m16_q8;
            R.q.dispatch(kernel, ka, barrier, total_wg, (M + 15u) / 16u, 1, 1024);
        } else if (use_pair8) {
            R.q.dispatch(R.k.set8_pair, ka, barrier, total_wg, 1, 1, 512);
        } else if (!is_q4 && M > tile4().set) {
            R.q.dispatch(R.k.gemv_set_m8_q8, ka, barrier, total_wg, (M + 7u) / 8u, 1, 256);
        } else {
            R.q.dispatch(is_q4 ? R.k.gemv_set_m4_q4 : R.k.gemv_set_m4_q8, ka, barrier, total_wg, (M + 3u) / 4u, 1, 256);
        }
    }

    void dispatch_hc_mix(RankState& R, const DevHc& H, uint32_t M, bool need_norm, bool have_mix = false) {
        if (have_mix) return;
        if (need_norm) {
            NormQ8KA nka{R.res_hc, H.norm, R.xn, R.xq, R.xd, R.xs, M, kHcDim, kD, kHc, cfg.rms_eps, 0};
            R.q.dispatch(R.k.norm_q8, nka, true, kHc, M, 1, 256);
        }
        dispatch_gemv(R, H.down_inject, R.xn, R.xq, R.xd, R.xs, R.hc_raw, M, kHcDim, H.down_inject.rows, true);
        // Fused hc_down_epi + hc_up_mix (eliminates all 81 hc_down_epi launches & streams w_up ONCE per 8 chats!)
        if (H.up.fmt == kWFmtQ5K) {
            HcUpMixKKA uka{H.up.wq, H.up.wh, H.up.wd, R.hc_raw, H.has_inject ? R.inject : 0,
                           R.xn, R.mixed, R.mix_xq, R.mix_xd, R.mix_xs, M, H.down_inject.rows};
            static const bool parallel_mix = !std::getenv("VJ_Q4_OLD_DRAFT_MIX");
            if (parallel_mix) R.q.dispatch(R.k.draft_mix, uka, true, 64, M, 1, 512);
            else R.q.dispatch(R.k.hc_up_mix_q5k, uka, true, 64, M, 1, 256);
        } else {
            HcUpMixKA uka{H.up.wq, H.up.wd, R.hc_raw, H.has_inject ? R.inject : 0,
                          R.xn, R.mixed, R.mix_xq, R.mix_xd, R.mix_xs, M, H.down_inject.rows, H.up.fmt, 0};
            static const bool full8 = !std::getenv("VJ_Q4_OLD_HC_FULL8") && !std::getenv("VJ_Q4_OLD_HC8") && !std::getenv("VJ_Q4_OLD_QUARTET8");
            static const bool short_tile = !std::getenv("VJ_Q4_OLD_HC_CHECK");
            if (one_row(M, kMultiUp)) {
                if (H.stripe.wq) {
                    uka.wq = H.stripe.wq;
                    uka.wd = H.stripe.wd;
                    R.q.dispatch(R.k.hc_stripe1, uka, true, 64, 1, 1, 1024);
                } else if (H.up.fmt == kWFmtQ8) R.q.dispatch(R.k.hc_up_streams, uka, true, 64, 1, 1, 1024);
                else R.q.dispatch(R.k.hc_up_mix_q4, uka, true, 64, 1, 1, 256);
            } else if (short_tile && M >= 2 && M <= 6 && H.up.fmt == kWFmtQ8) {
                R.q.dispatch(R.k.hc_check[M-2], uka, true, 64, 1, 1, 1024);
            } else if (full8 && M == 8u && H.up.fmt == kWFmtQ8) {
                R.q.dispatch(R.k.hc_full8, uka, true, 64, 1, 1, 1024);
            } else if (M >= 5u) {
                static const bool lanes = !std::getenv("VJ_Q4_OLD_HC_LANES_BATCH");
                const bool use_lanes = lanes && M > 8u && H.up.fmt == kWFmtQ8;
                const auto& q8 = use_lanes ? R.k.hc_lanes_batch : R.k.hc_up_mix_m8_q8;
                R.q.dispatch(H.up.fmt == kWFmtQ4 ? R.k.hc_up_mix_m8_q4 : q8, uka, true, 64, (M + 7u) / 8u, 1, H.up.fmt == kWFmtQ4 ? 256 : 1024);
            } else {
                R.q.dispatch(H.up.fmt == kWFmtQ4 ? R.k.hc_up_mix_m4_q4 : R.k.hc_up_mix_m4_q8, uka, true, 64, (M + 3u) / 4u, 1, H.up.fmt == kWFmtQ4 ? 256 : 1024);
            }
        }
    }

    void dispatch_allreduce_all_ranks(uint32_t M) {
        if (ranks <= 1u) return;
        // Slice to <= 8 rows (16384 floats <= kArCap) to never overflow inbox/flags!
        for (uint32_t row0 = 0; row0 < M; row0 += 8u) {
            const uint32_t slice = std::min<uint32_t>(8u, M - row0);
            const uint32_t cnt = slice * kD;
            const uint32_t gx = (cnt + 255u) / 256u;
            const uint32_t seq = ar_seq++;
            for (uint32_t r = 0; r < ranks; ++r) {
                vegajet::m5n::AllreduceKA ka{};
                ka.x = reinterpret_cast<float*>(rs[r].blk_out) + size_t(row0) * kD;
                for (uint32_t p = 0; p < ranks; ++p) {
                    ka.inbox[p] = rs[p].ar_inbox;
                    ka.flags[p] = rs[p].ar_flags;
                }
                ka.status = rs[r].ar_status;
                ka.me = r;
                ka.count = cnt;
                ka.seq = seq;
                ka.half = 1u;
                ka.tag = vegajet::m5n::kNoTag;
                rs[r].q.dispatch(rs[r].k.allreduce, ka, true, gx, 1, 1, 256, 0, true);
            }
        }
    }

    // Fused BAR0 Cell AllReduce (ranks=3) + HC Combine + Next-Site Grouped RMSNorm/Q8 in ONE launch!
    // Eliminates 80 launches/step on TP=3 and cuts BAR0 roundtrips in half via self-validating 8B cells.
    template <class NextNormFn>
    void dispatch_ar_hc_combine(uint32_t M, NextNormFn&& next_norm_for_rank, bool sent = false) {
        if (ranks == 1u) {
            auto& R = rs[0];
            HcCombineKA c{R.res_hc, R.blk_out, R.inject, next_norm_for_rank(0u), R.xn, R.xq, R.xd, R.xs, M, cfg.rms_eps};
            R.q.dispatch(R.k.hc_combine, c, true, kHc, M, 1, 256);
            return;
        }
        const uint32_t tag = ar_tag++;
        for (uint32_t r = 0; r < ranks; ++r) {
            auto& R = rs[r];
            ArHcCombineKA ka{};
            set_cells(ka.ar, r, M, tag);
            ka.hc = {R.res_hc, R.blk_out, R.inject, next_norm_for_rank(r), R.xn, R.xq, R.xd, R.xs, M, cfg.rms_eps};
            // The cells are uncached VRAM and every access bypasses the L1, so no cache has to be flushed for the other cards.
            // Measured: 0.3 ms less per token and 0.25 ms per check of 4, but 1 ms more with 32 rows, which keep the system scope.
            static const bool old = std::getenv("VJ_Q4_OLD_EXCHANGE");
            static const bool row = std::getenv("VJ_Q4_AR_ROW");
            static const bool compact = std::getenv("VJ_Q4_AR_COMPACT");
            const bool short_ar = !sent && !old && M >= 2 && M <= kArTraceRows;
            if (short_ar && R.trace_ar)
                R.q.dispatch(R.k.ar_trace, ka, true, kHc, M, 1, 256);
            else if (short_ar && row)
                R.q.dispatch(R.k.ar_row, ka, true, 1, M, 1, 1024);
            else if (short_ar && compact)
                R.q.dispatch(R.k.ar_compact, ka, true, kHc, M, 1, 256);
            else R.q.dispatch(sent ? R.k.ar_hc_receive : R.k.ar_hc_combine, ka, true, kHc, M, 1, 256, 0, M > 8u);
        }
    }

    // One launch for: last product of a block (attention output or experts) + exchange + residual + norm + both Q8 products of the next site.
    // Its 60 groups wait for each other on the card, so it needs one row and an otherwise empty card (every launch here has a barrier).
    bool can_merge(const DevHc* next, uint32_t M) const {
        return merge_sites && M == 1u && (!next || (next->down_inject.fmt == kWFmtQ8 && next->down_inject.cols == kHcDim &&
               next->down_inject.rows == (next->has_inject ? 260u : 256u) && next->up.fmt == kWFmtQ8 &&
               next->up.rows == kHcDim && next->up.cols == kHcLr));
    }
    bool can_merge_out(const DevMat& out, const DevHc* next, uint32_t M) const {
        return can_merge(next, M) && out.fmt == kWFmtQ8 && out.rows == kD && out.cols <= 4096u;
    }
    bool can_merge_moe(const DevLayer& L, const DevHc* next, uint32_t M) const {
        return can_merge(next, M) && (L.exp_gate_up.fmt == kWFmtQ4K || L.exp_gate_up.fmt == kWFmtQ5K) &&
               (L.exp_down.fmt == kWFmtQ5K || L.exp_down.fmt == kWFmtQ6K) && L.sh_down.fmt == kWFmtQ8;
    }
    // out(r): attention output matrix of card r, or null for the experts of layer(r). next(r): the next mix, or null.
    template <class Out, class Layer, class Next>
    void dispatch_merged_site(Out&& out, Layer&& layer, Next&& next) {
        const uint32_t tag = ranks > 1u ? ar_tag++ : 0u;
        for (uint32_t r = 0; r < ranks; ++r) {
            auto& R = rs[r];
            const DevHc* h = next(r);
            vegajet::m5n::AllreduceKA ar{};
            ar.status = R.ar_status;
            if (ranks > 1u) set_cells(ar, r, 1u, tag);
            const HcCombineKA hc{R.res_hc, R.blk_out, R.inject, h ? h->norm : 0ull, R.xn, R.xq, R.xd, R.xs, 1u, cfg.rms_eps};
            const uint64_t wq = h ? h->down_inject.wq : 0ull, wd = h ? h->down_inject.wd : 0ull;
            const uint32_t rows = h ? h->down_inject.rows : 0u;
            const SiteUpKA up{h ? h->up.wq : 0ull, h ? h->up.wd : 0ull, R.mixed, R.mix_xq, R.mix_xd, R.mix_xs};
            if (const DevMat* o = out(r)) {
                OutArHcDownKA ka{o->wq, o->wd, R.attn_xq, R.attn_xd, o->cols, 0u, ar, hc, wq, wd, R.hc_raw, rows, R.site_bar, R.bar60, R.bar4, up};
                R.q.dispatch(ranks > 1u ? R.k.site_out_ar : R.k.site_out, ka, true, 60, 1, 1, 256, 0, ranks > 1u);
            } else {
                const DevLayer& L = layer(r);
                const MoeDownKKA d{L.exp_down.wq, L.exp_down.wh, L.exp_down.wd, L.sh_down.wq, L.sh_down.wh, L.sh_down.wd,
                                   R.moe_hq, R.moe_hd, R.moe_hs, R.top_idx, R.top_w, R.sh_gate, R.blk_out, 1u, R.w.shard.ff, L.exp_down.fmt, L.sh_down.fmt};
                MoeDnArHcDownKA ka{d, ar, hc, wq, wd, R.hc_raw, rows, R.site_bar, R.bar60, R.bar4, up};
                const bool q6 = L.exp_down.fmt == kWFmtQ6K;
                R.q.dispatch(ranks > 1u ? (q6 ? R.k.site_moe_ar_q6k : R.k.site_moe_ar_q5k) : (q6 ? R.k.site_moe_q6k : R.k.site_moe_q5k), ka, true, 60, 1, 1, 256, 0, ranks > 1u);
            }
            R.bar60 += rows ? 180u : 60u;  // what the launch adds to its counters
            if (ranks > 1u) R.bar4 += 4u;
        }
    }
    // Two banks in turn while they fit: a card that is one exchange ahead must not overwrite cells its peers have not read yet.
    void set_cells(vegajet::m5n::AllreduceKA& ar, uint32_t r, uint32_t M, uint32_t tag) {
        constexpr size_t stride = RankState::cell_stride;
        const size_t bank = (tag & 1u) * (stride / 2u);
        ar.status = rs[r].ar_status;
        ar.me = r;
        ar.count = M * kD;
        ar.half = 1u;
        ar.tag = tag;
        for (uint32_t p = 0; p < ranks; ++p) {
            ar.tx[p] = rs[p].ar_cells + size_t(r) * stride + bank;
            ar.rx[p] = rs[r].ar_cells + size_t(p) * stride + bank;
        }
    }

    // All three producers peek at the next exchange. Only the matching
    // consumer advances ar_tag; prepared steps therefore keep the same
    // tag count, reset threshold and alternating banks as before.
    ProducerCells producer_cells(uint32_t rank) {
        vegajet::m5n::AllreduceKA ar{};
        set_cells(ar, rank, 1u, ar_tag);
        return {ar.tx[rank == 0 ? 1 : 0], ar.tx[rank == 2 ? 1 : 2], ar.tag, 0};
    }

    // skip_down: the merged launch does the product with exp_down.
    void dispatch_moe(RankState& R, const DevLayer& L, uint32_t M, bool skip_down = false, bool send = false) {
        const bool can_grp = !one_row(M, kMultiMoe) && !(L.exp_gate_up.fmt == kWFmtQ8 || L.exp_down.fmt == kWFmtQ8);
        static const bool join = !std::getenv("VJ_Q4_OLD_PLAN") && !std::getenv("VJ_Q4_ROUTER_CHECK");
        static const bool pack8 = !std::getenv("VJ_Q4_OLD_PLAN8") && !std::getenv("VJ_Q4_OLD_PACKED_PLAN");
        const bool joint = join && can_grp && M <= (pack8 ? 8u : 4u) && M <= tile4().router && !one_row(M, kMultiRouter) && cfg.top_k == 8u;
        if (one_row(M, kMultiRouter)) {
            // Fused high-occupancy 257-WG router logits + shared gate + last-WG softmax & top-K (-40 launches/step!)
            RouterFusedKA rfka{L.router, L.sh_gate_w, R.mixed, R.rlog, R.sh_gate, R.top_idx, R.top_w,
                               R.router_done, cfg.n_experts, cfg.top_k, L.router_is_f32 ? 1u : 0u, 1u};
            static const bool pair = std::getenv("VJ_Q4_ROUTER_PAIR");  // off: no gain
            if (pair) R.q.dispatch(R.k.router_pair, rfka, true, (cfg.n_experts+2u)/2u, 1, 1, 512);
            else {
                static const bool wave = !std::getenv("VJ_Q4_OLD_ROUTER_WAVE");
                const bool fixed = wave && rfka.n_experts == 256u && rfka.top_k == 8u;
                R.q.dispatch(fixed ? R.k.router_wave : R.k.router_fused_m1, rfka, true, cfg.n_experts + 1u, 1, 1, 256);
            }
        } else if (joint && M > 4u) {
            RouterFusedKA rfka{L.router, L.sh_gate_w, R.mixed, R.rlog, R.sh_gate, R.top_idx, R.top_w,
                               R.router_done, cfg.n_experts, cfg.top_k, L.router_is_f32 ? 1u : 0u, M};
            RouterPlanKA both{rfka, R.moe_tasks, R.moe_ntasks};
            R.q.dispatch(R.k.router_packed8, both, true, cfg.n_experts + 1u, 1, 1, 512);
        } else if (M <= tile4().router) {
            // Router, shared gate and choice of the experts in one launch per four rows; the tiles run side by side.
            for (uint32_t at = 0; at < M; at += 4u) {
                RouterFusedKA rfka{L.router, L.sh_gate_w, R.mixed + uint64_t(at) * kD * 4u, R.rlog + uint64_t(at) * cfg.n_experts * 4u, R.sh_gate + at * 4u,
                                   R.top_idx + uint64_t(at) * cfg.top_k * 4u, R.top_w + uint64_t(at) * cfg.top_k * 4u,
                                   R.router_done + at, cfg.n_experts, cfg.top_k, L.router_is_f32 ? 1u : 0u, std::min(4u, M - at)};
                if (joint) {
                    RouterPlanKA both{rfka, R.moe_tasks, R.moe_ntasks};
                    static const bool dual = std::getenv("VJ_Q4_ROUTER_DUAL");
                    if (dual && L.router_is_f32 && (M == 2 || M == 4))
                        R.q.dispatch(R.k.router_dual, both, true, cfg.n_experts/2 + 1u, 1, 1, 256);
                    else R.q.dispatch(R.k.router_plan, both, true, cfg.n_experts + 1u, 1, 1, 256);
                } else R.q.dispatch(R.k.router_fused_m4, rfka, at == 0u, cfg.n_experts + 1u, 1, 1, 256);
            }
        } else {
            RouterLogitsKA rlka{L.router, L.sh_gate_w, R.mixed, R.rlog, R.sh_gate, M, cfg.n_experts, L.router_is_f32 ? 1u : 0u, 0};
            static const bool pair8 = !std::getenv("VJ_Q4_OLD_ROUTER8");
            const bool paired = pair8 && L.router_is_f32;
            R.q.dispatch(paired ? R.k.router_logits_pair8 : R.k.router_logits_m8, rlka, true,
                         paired ? cfg.n_experts / 2u + 1u : cfg.n_experts + 1u, (M + 7u) / 8u, 1, 256);
            RouterTopkKA rtka{R.rlog, R.top_idx, R.top_w, M, cfg.n_experts, cfg.top_k, 0};
            R.q.dispatch(R.k.router_topk, rtka, true, M, 1, 1, 64);
        }

        const uint32_t ff = R.w.shard.ff;
        // For M >= 2 (multi-chat decode & prefill), use Grouped-by-Expert MoE when formats have grouped kernels!
        if (can_grp) {
            MoePlanKA pka{R.top_idx, R.moe_tasks, R.moe_ntasks, M, cfg.n_experts, cfg.top_k, 0};
            if (!joint) R.q.dispatch(R.k.moe_plan, pka, true, 1, 1, 1, 256);
            const uint32_t max_tasks = M * cfg.top_k + (M + 3u) / 4u;

            const bool use_f32_grp = !(L.exp_gate_up.fmt == kWFmtQ4 && L.sh_gate_up.fmt == kWFmtQ4) &&
                                     !(L.exp_down.fmt == kWFmtQ4 && L.sh_down.fmt == kWFmtQ4);
            MoeGrpUpKA uka{L.exp_gate_up.wq, L.exp_gate_up.wh, L.exp_gate_up.wd,
                           L.sh_gate_up.wq, L.sh_gate_up.wh, L.sh_gate_up.wd,
                           R.mix_xq, R.mix_xd, R.mix_xs, R.moe_tasks, R.moe_ntasks,
                           R.moe_hq, R.moe_hd, R.moe_hs, ff, 0};
            MoeGrpDownKA dka{L.exp_down.wq, L.exp_down.wh, L.exp_down.wd,
                             L.sh_down.wq, L.sh_down.wh, L.sh_down.wd,
                             R.moe_hq, R.moe_hd, R.moe_hs, R.top_w, R.sh_gate,
                             R.moe_tasks, R.moe_ntasks, R.moe_slot_out, ff, 0};
            if (use_f32_grp) {
                const auto& ku = (L.exp_gate_up.fmt == kWFmtQ4K) ? R.k.moe_up_grp_f32_q4k_q8
                               : (L.exp_gate_up.fmt == kWFmtQ5K) ? (L.sh_gate_up.fmt == kWFmtQ5K ? R.k.moe_up_grp_f32_q5k_q5k : R.k.moe_up_grp_f32_q5k_q8)
                               : R.k.moe_up_grp_f32_q4_q8;
                uka.single_pass = M <= 4u;
                static const bool tile = !std::getenv("VJ_Q4_OLD_CHECK_UP");
                const bool check = tile && uka.single_pass && L.sh_gate_up.fmt == kWFmtQ8 &&
                    (L.exp_gate_up.fmt == kWFmtQ4K || L.exp_gate_up.fmt == kWFmtQ5K);
                const auto& kc = L.exp_gate_up.fmt == kWFmtQ4K ? R.k.check_up_q4k : R.k.check_up_q5k;
                static const bool wide_up = !std::getenv("VJ_Q4_OLD_PREFILL_UP");
                const bool prefill = wide_up && !uka.single_pass && L.sh_gate_up.fmt == kWFmtQ8 &&
                    (L.exp_gate_up.fmt == kWFmtQ4K || L.exp_gate_up.fmt == kWFmtQ5K);
                const auto& kp = L.exp_gate_up.fmt == kWFmtQ4K ? R.k.prefill_up_q4k : R.k.prefill_up_q5k;
                static const bool up16 = std::getenv("VJ_Q4_UP16");  // off: 3974 -> 4404 us per 32 rows
                // Four-row checks have enough tasks to share each activation
                // across eight gate/up pairs without a second weight pass.
                static const bool check8 = std::getenv("VJ_Q4_UP_CHECK8");
                if (check8 && check && M == 4 && ff % 8u == 0)
                    R.q.dispatch(kp, uka, true, ff / 8u, max_tasks, 1, 512);
                else if (prefill && up16 && ff % 16u == 0)
                    R.q.dispatch(L.exp_gate_up.fmt == kWFmtQ4K ? R.k.up16_q4k : R.k.up16_q5k, uka, true, ff / 16u, max_tasks, 1, 1024);
                else
                    R.q.dispatch(prefill ? kp : check ? kc : ku, uka, true, ff / (uka.single_pass ? 4u : 8u), max_tasks, 1, prefill ? 512 : 256);

                const auto& kd = (L.exp_down.fmt == kWFmtQ6K) ? R.k.moe_dn_grp_f32_q6k_q8
                               : (L.exp_down.fmt == kWFmtQ5K) ? (L.sh_down.fmt == kWFmtQ5K ? R.k.moe_dn_grp_f32_q5k_q5k : R.k.moe_dn_grp_f32_q5k_q8)
                               : R.k.moe_dn_grp_f32_q4_q8;
                static const bool wide = !std::getenv("VJ_Q4_OLD_CHECK_DN");
                // A planner task still has at most four tokens for long chunks.
                // Share its quantized tile across 16 waves instead of four passes.
                // Up to 8 rows only: 1160 -> 1056 us there, but 2653 -> 3866 us with 32 rows.
                static const bool wide_batch = !std::getenv("VJ_Q4_OLD_PREFILL_DN");
                const bool check_dn = (M <= 4u ? wide : wide_batch && M <= 8u) && ff <= 256u && L.sh_down.fmt == kWFmtQ8 &&
                    (L.exp_down.fmt == kWFmtQ6K || L.exp_down.fmt == kWFmtQ5K);
                static const bool read_plan = !std::getenv("VJ_Q4_OLD_DN_PLAN");
                const bool parallel = read_plan && M <= 4;
                const auto& kw = L.exp_down.fmt == kWFmtQ6K ? (parallel ? R.k.dn_plan_q6k : R.k.check_dn_q6k)
                                                            : (parallel ? R.k.dn_plan_q5k : R.k.check_dn_q5k);
                R.q.dispatch(check_dn ? kw : kd, dka, true, kD / (ff <= 256u ? 128u : 64u), max_tasks, 1, check_dn ? 1024 : 256);
            } else {
                const auto& ku = (L.sh_gate_up.fmt == kWFmtQ4 ? R.k.moe_up_grp_q4_q4 : R.k.moe_up_grp_q4_q8);
                R.q.dispatch(ku, uka, true, ff / 32u, max_tasks, 1, 256);
                const auto& kd = (L.sh_down.fmt == kWFmtQ4 ? R.k.moe_dn_grp_q4_q4 : R.k.moe_dn_grp_q4_q8);
                R.q.dispatch(kd, dka, true, kD / (ff <= 256u ? 32u : 16u), max_tasks, 1, 256);
            }

            MoeReduceKA rka{R.moe_slot_out, R.blk_out, R.top_w, R.sh_gate, M, 0};
            R.q.dispatch(R.k.moe_reduce, rka, true, kD / 64u, M, 1, 64);
            return;
        }
        if (M == 1u && (L.exp_gate_up.fmt == kWFmtQ4K || L.exp_gate_up.fmt == kWFmtQ5K) &&
            (L.exp_down.fmt == kWFmtQ5K || L.exp_down.fmt == kWFmtQ6K)) {
            // High-occupancy M=1 path: 216 WGs (TP=3) / 576 WGs (1-card), back-to-back gate+up loads, L2-hot f32 -> LDS Q8!
            MoeUpKKA uka{L.exp_gate_up.wq, L.exp_gate_up.wh, L.exp_gate_up.wd,
                         L.sh_gate_up.wq, L.sh_gate_up.wh, L.sh_gate_up.wd,
                         R.mix_xq, R.mix_xd, R.mix_xs, R.top_idx, R.moe_hq, R.moe_hd, R.moe_hs,
                         1u, ff, L.exp_gate_up.fmt, L.sh_gate_up.fmt};
            const auto& ku = (L.exp_gate_up.fmt == kWFmtQ4K) ? R.k.moe_up_hiocc_q4k_q8
                           : (L.sh_gate_up.fmt == kWFmtQ5K ? R.k.moe_up_hiocc_q5k_q5k : R.k.moe_up_hiocc_q5k_q8);
            static const bool wide_up = !std::getenv("VJ_Q4_OLD_UP1");
            // The merged consumer still expects float slots. Never mix the
            // packed producer with it or with the old down kernels.
            static const bool pack_slots = (std::getenv("VJ_Q4_PACK_SLOTS") || std::getenv("VJ_Q4_PACK_AHEAD")) &&
                                           !std::getenv("VJ_Q4_OLD_SLOTS");
            const bool packed = pack_slots && wide_up && !skip_down && (ff == 160 || ff == 192) &&
                                L.sh_gate_up.fmt == kWFmtQ8 && L.sh_down.fmt == kWFmtQ8;
            if (packed)
                R.q.dispatch(L.exp_gate_up.fmt == kWFmtQ4K ? R.k.pack_up_q4k : R.k.pack_up_q5k, uka, true, ff/32u, 9u, 1, 1024);
            else if (wide_up && L.sh_gate_up.fmt == kWFmtQ8)
                R.q.dispatch(L.exp_gate_up.fmt == kWFmtQ4K ? R.k.up_wide_q4k : R.k.up_wide_q5k, uka, true, ff / 8u, 9u, 1, 512);
            else R.q.dispatch(ku, uka, true, ff / 8u, 9u, 1, 256);
            if (skip_down) return;

            MoeDownKKA dka{L.exp_down.wq, L.exp_down.wh, L.exp_down.wd,
                           L.sh_down.wq, L.sh_down.wh, L.sh_down.wd,
                           R.moe_hq, R.moe_hd, R.moe_hs, R.top_idx, R.top_w, R.sh_gate, R.blk_out,
                           1u, ff, L.exp_down.fmt, L.sh_down.fmt};
            const auto& kd = (L.exp_down.fmt == kWFmtQ6K) ? R.k.moe_down_f32_q6k_q8
                           : (L.sh_down.fmt == kWFmtQ5K ? R.k.moe_down_f32_q5k_q5k : R.k.moe_down_f32_q5k_q8);
            static const bool draft_slots = !std::getenv("VJ_Q4_OLD_DRAFT_SLOTS");
            if (send) {
                const bool q6 = L.exp_down.fmt == kWFmtQ6K;
                const auto& kernel = packed ? (q6 ? R.k.send_pack_q6k : R.k.send_pack_q5k)
                                            : (q6 ? R.k.send_down_q6k : R.k.send_down_q5k);
                SendDownKA arg{dka, producer_cells(R.w.shard.rank)};
                R.q.dispatch(kernel, arg, true, kD/16u, 1, 1, 576);
            } else if (packed) {
                R.q.dispatch(L.exp_down.fmt == kWFmtQ6K ? R.k.pack_down_q6k : R.k.pack_down_q5k, dka, true, kD/16u, 1, 1, 576);
            } else if (draft_slots && (ff == 160u || ff == 192u) && L.exp_down.fmt == kWFmtQ5K && L.sh_down.fmt == kWFmtQ5K) {
                R.q.dispatch(R.k.draft_slots, dka, true, kD / 16u, 1u, 1, 576);
            } else if ((ff == 160u || ff == 192u) && L.sh_down.fmt == kWFmtQ8) {
                static const bool pair = !std::getenv("VJ_Q4_OLD_SLOTS");
                const bool q6 = L.exp_down.fmt == kWFmtQ6K;
                const auto& slots = pair ? (q6 ? R.k.slots16_q6k : R.k.slots16_q5k)
                                         : (q6 ? R.k.slots_q6k : R.k.slots_q5k);
                R.q.dispatch(slots, dka, true, kD / (pair ? 16u : 8u), 1u, 1, 576);
            } else R.q.dispatch(kd, dka, true, kD / 16u, 1u, 1, 256);
            return;
        }
        if (L.exp_gate_up.fmt == kWFmtQ4K || L.exp_gate_up.fmt == kWFmtQ5K) {
            MoeUpKKA uka{L.exp_gate_up.wq, L.exp_gate_up.wh, L.exp_gate_up.wd,
                         L.sh_gate_up.wq, L.sh_gate_up.wh, L.sh_gate_up.wd,
                         R.mix_xq, R.mix_xd, R.mix_xs, R.top_idx, R.moe_hq, R.moe_hd, R.moe_hs,
                         M, ff, L.exp_gate_up.fmt, L.sh_gate_up.fmt};
            const auto& ku = (L.exp_gate_up.fmt == kWFmtQ4K) ? R.k.moe_up_q4k_q8
                           : (L.sh_gate_up.fmt == kWFmtQ5K ? R.k.moe_up_q5k_q5k : R.k.moe_up_q5k_q8);
            R.q.dispatch(ku, uka, true, ff / 32u, 9u * M, 1, 256);
        } else {
            MoeUpKA uka{L.exp_gate_up.wq, L.exp_gate_up.wd, L.sh_gate_up.wq, L.sh_gate_up.wd,
                        R.mix_xq, R.mix_xd, R.mix_xs, R.top_idx, R.moe_hq, R.moe_hd, R.moe_hs,
                        M, ff, L.exp_gate_up.fmt, L.sh_gate_up.fmt};
            const auto& ku = (L.exp_gate_up.fmt == kWFmtQ4)
                           ? (L.sh_gate_up.fmt == kWFmtQ4 ? R.k.moe_up_q4_q4 : R.k.moe_up_q4_q8)
                           : R.k.moe_up_q8_q8;
            R.q.dispatch(ku, uka, true, ff / 32u, 9u * M, 1, 256);
        }

        if (L.exp_down.fmt == kWFmtQ5K || L.exp_down.fmt == kWFmtQ6K) {
            MoeDownKKA dka{L.exp_down.wq, L.exp_down.wh, L.exp_down.wd,
                           L.sh_down.wq, L.sh_down.wh, L.sh_down.wd,
                           R.moe_hq, R.moe_hd, R.moe_hs, R.top_idx, R.top_w, R.sh_gate, R.blk_out,
                           M, ff, L.exp_down.fmt, L.sh_down.fmt};
            const auto& kd = (L.exp_down.fmt == kWFmtQ6K) ? R.k.moe_down_q6k_q8
                           : (L.sh_down.fmt == kWFmtQ5K ? R.k.moe_down_q5k_q5k : R.k.moe_down_q5k_q8);
            R.q.dispatch(kd, dka, true, kD / 16u, M, 1, 256);
        } else {
            MoeDownKA dka{L.exp_down.wq, L.exp_down.wd, L.sh_down.wq, L.sh_down.wd,
                          R.moe_hq, R.moe_hd, R.moe_hs, R.top_idx, R.top_w, R.sh_gate, R.blk_out,
                          M, ff, L.exp_down.fmt, L.sh_down.fmt};
            const auto& kd = (L.exp_down.fmt == kWFmtQ4)
                           ? (L.sh_down.fmt == kWFmtQ4 ? R.k.moe_down_q4_q4 : R.k.moe_down_q4_q8)
                           : R.k.moe_down_q8_q8;
            R.q.dispatch(kd, dka, true, kD / 16u, M, 1, 256);
        }
    }

    // Everything the packets of a step depend on. Tokens, positions and chat numbers are read by the cards from their input buffers.
    struct StepShape {
        uint32_t M = 0, n_seqs = 0;
        bool single = false, verify = false, qsa = false, pend = false, logits = false, merge = false;
        int src = -1;          // draft layer: h_src_mode, row of the hidden state; -1 = trunk
        uint32_t row = 0;
        bool operator==(const StepShape&) const = default;
    };
    // The next step is recorded while the cards run the current one; a wrong guess is thrown away.
    bool plan_ahead = true;
    bool prepared = false;
    StepShape prep_shape;
    // Host time of all steps in ms: gathering inputs, upload and recording, cards running, reading the choice.
    std::array<double, 4> phase_ms{};
    std::chrono::steady_clock::time_point phase_at{};
    void phase_start() { phase_at = std::chrono::steady_clock::now(); }
    void phase(size_t i) {
        const auto now = std::chrono::steady_clock::now();
        phase_ms[i] += std::chrono::duration<double, std::milli>(now - phase_at).count();
        phase_at = now;
    }
    std::optional<StepShape> expect;  // set by the caller before a step: what comes after it
    bool sparse_at(uint32_t pos) const { return ((pos + 1u) / kIdxPool) > (cfg.idx_budget / kIdxPool); }
    StepShape draft_shape(uint32_t M, uint32_t last_pos, int src, uint32_t row) const { return {M, 0, false, false, sparse_at(last_pos), false, true, merge_sites, src, src == 2 ? row : 0u}; }
    StepShape refresh_shape(uint32_t M, uint32_t last_pos) const { StepShape s = draft_shape(M, last_pos, 0, 0); s.logits = false; return s; }  // draft layer's cache only
    StepShape chunk_shape(uint32_t M, uint32_t last_pos) const { return {M, 1, M == 1u, false, sparse_at(last_pos), false, false, merge_sites}; }
    StepShape verify_shape(uint32_t M, uint32_t last_pos, uint32_t chats = 1) const { return {M, chats, M == chats, true, sparse_at(last_pos), false, true, merge_sites}; }
    uint32_t prep_tag = 0, prep_seq = 0;
    std::vector<std::pair<uint32_t, uint32_t>> prep_bar;
    void prepare(const StepShape& s) {
        if (!plan_ahead || prepared || rs[0].q.profile || ar_tag >= 64000u) return;
        prep_tag = ar_tag, prep_seq = ar_seq;
        prep_bar.clear();
        for (uint32_t r = 0; r < ranks; ++r) prep_bar.push_back({rs[r].bar60, rs[r].bar4});
        if (s.src < 0) record_step(s);
        else record_draft(s);
        prep_shape = s;
        prepared = true;
    }
    // Must come before any other launch.
    void drop_prepared() {
        if (!prepared) return;
        prepared = false;
        ar_tag = prep_tag, ar_seq = prep_seq;
        for (uint32_t r = 0; r < ranks; ++r) {
            rs[r].q.discard();
            rs[r].bar60 = prep_bar[r].first, rs[r].bar4 = prep_bar[r].second;
        }
    }
    void dispatch_full_attn(RankState& R, const FullAttnKA& a, bool sparse, bool separate_pool) {
        // A separate pool packet already waits for full_prep. Dense scores
        // only read Q and K; the values barrier joins scores and pool.
        // Sparse QSA needs pooled keys; fused prep still produces Q and K.
        static const bool overlap = !std::getenv("VJ_Q4_OLD_POOL_ORDER");
        const bool wait_scores = !overlap || !separate_pool || sparse;
        static const bool radix = !std::getenv("VJ_Q4_OLD_QSA");
        if (sparse && radix) {
            static_assert(kQsaMaxBlocks <= kAttnParts * 256u);
            AttnSplitKA ka{a, R.dense_scores, R.attn_partial, R.attn_done};
            static const bool wide = !std::getenv("VJ_Q4_OLD_QSA_PREFILL");
            if (wide && a.M >= 16u)
                R.q.dispatch(R.k.qsa_prefill, ka, true, ((a.max_seq >> 2) + 63u) / 64u, a.M, 1, 256);
            else R.q.dispatch(R.k.qsa_blocks, ka, true, ((a.max_seq >> 2) + 15u) / 16u, a.M, 1, 64);
            R.q.dispatch(R.k.qsa_select, ka, true, a.M, 1, 1, 256);
        } else if (sparse) R.q.dispatch(R.k.qsa_score, a, true, a.M, 1, 1, 256);
        // One pair of kernels for every row count, so that all paths round alike. VJ_Q4_ATTN=old: the kernels before it.
        static const bool split = [] { const char* e = std::getenv("VJ_Q4_ATTN"); return !e || std::string(e) != "old"; }();
        if (split && a.idx_budget <= kIdxBudget) {
            AttnSplitKA ka{a, R.dense_scores, R.attn_partial, R.attn_done};
            static const bool six = !std::getenv("VJ_Q4_OLD_SCORES_TEN");  // more rows are faster with ten waves
            static const bool quartet = !std::getenv("VJ_Q4_OLD_SPARSE_SCORES");
            const auto& scores = sparse && quartet ? R.k.sparse_scores :
                                 six && a.M <= 4u ? R.k.scores_six : R.k.attn_scores;
            R.q.dispatch(scores, ka, wait_scores, a.q_heads, a.M, kDenseScoreGroups, 256);
            static const bool ahead = std::getenv("VJ_Q4_VALUES1");
            static const bool check = !std::getenv("VJ_Q4_OLD_VALUES_CHECK");
            if (check && a.M == 4u) {
                R.q.dispatch(R.k.values_check, ka, true, a.q_heads, a.M, kAttnParts / 2u, 256);
                return;
            }
            static const bool pairs = !std::getenv("VJ_Q4_OLD_VALUES_PAIRS");
            static const bool strided = !std::getenv("VJ_Q4_OLD_SPARSE_VALUES");
            const auto& values = strided && sparse && a.M < 4u ? R.k.sparse_values :
                                 pairs && a.M > 4u ? R.k.values_pairs :
                                 ahead && a.M == 1u ? R.k.values_first : R.k.attn_values;
            R.q.dispatch(values, ka, true,
                         a.q_heads, a.M, a.M >= 4u ? kAttnParts / 4u : kAttnParts, 256);
            return;
        }
        if (!sparse && a.M >= 2 && a.M <= 4 && a.idx_budget <= kIdxBudget) {
            DenseAttnKA ka{a, R.dense_scores};
            R.q.dispatch(R.k.dense_scores, ka, wait_scores, a.q_heads, a.M, kDenseScoreGroups, 256);
            R.q.dispatch(R.k.dense_values, ka, true, 4u*a.q_heads, a.M, 1, 64);
        } else R.q.dispatch(R.k.full_attn, a, true, a.q_heads, a.M, 1, 256);
    }

    void record_step(const StepShape& shape) {
        const uint32_t M = shape.M, n_seqs = shape.n_seqs;
        const bool single_tok_per_seq = shape.single, verify_mode = shape.verify, need_qsa_score = shape.qsa, any_pend = shape.pend, compute_logits = shape.logits;
        for (uint32_t r = 0; r < ranks; ++r) {
            const MtpAddStreamsKA ma{rs[r].tok_emb, rs[r].zero_h, rs[r].res_hc, M, 0};
            rs[r].q.dispatch(rs[r].k.mtp_add_streams, ma, true, kHcDim / 256u, M, 1, 256);
        }
        uint32_t lin_i = 0, full_i = 0;
        bool have_mix = false;  // the last merged launch already produced the mixed input

        for (uint32_t il = 0; il < cfg.n_layers; ++il) {
            const bool is_full = cfg.is_full(il);
            const bool do_ple = cfg.has_ple && (il == cfg.ple_layer);
            const bool fused_prev_norm = (il > 0 && !do_ple);
            const DevLayer& L0 = rs[0].w.layers[il];
            const bool merge_out = can_merge_out(is_full ? L0.full_o : L0.lin_out, &L0.hc_ffn, M);
            // Decide for the entire rank set before recording any packets.
            // A receive-only consumer is legal only if every peer sends.
            static const bool push = std::getenv("VJ_Q4_PRODUCER") && !std::getenv("VJ_Q4_OLD_EXCHANGE");
            static const bool push_out = !std::getenv("VJ_Q4_OLD_SEND_OUT");
            static const bool push_down = !std::getenv("VJ_Q4_OLD_SEND_DOWN") && !std::getenv("VJ_Q4_OLD_SLOTS");
            const bool raw = push && !merge_sites && ranks == 3 && M == 1 && !verify_mode && compute_logits;
            bool send_out = raw && push_out && one_row(M, kMultiGemv);
            bool send_down = raw && push_down && one_row(M, kMultiMoe) && cfg.top_k == 8u;
            if (raw) for (uint32_t r = 0; r < ranks; ++r) {
                const auto& l = rs[r].w.layers[il];
                const auto& o = is_full ? l.full_o : l.lin_out;
                send_out &= o.fmt == kWFmtQ8 && o.rows == kD && o.cols >= 1024 && o.cols <= 2048;
                const uint32_t ff = rs[r].w.shard.ff;
                send_down &= (ff == 160 || ff == 192) && l.sh_down.fmt == kWFmtQ8 &&
                    (l.exp_gate_up.fmt == kWFmtQ4K || l.exp_gate_up.fmt == kWFmtQ5K) &&
                    (l.exp_down.fmt == kWFmtQ5K || l.exp_down.fmt == kWFmtQ6K);
            }

            for (uint32_t r = 0; r < ranks; ++r) {
                auto& R = rs[r];
                const auto& L = R.w.layers[il];

                if (do_ple) {
                    if (R.w.ple.key_proj.fmt != kWFmtBF16) {
                        NormQ8KA pnq{R.ple_emb, 0, 0, R.mix_xq, R.mix_xd, R.mix_xs, M, kD, kD, 1, cfg.rms_eps, 0};
                        R.q.dispatch(R.k.norm_q8, pnq, true, 1, M, 1, 256);
                    }
                    dispatch_gemv(R, R.w.ple.key_proj, R.ple_emb, R.mix_xq, R.mix_xd, R.mix_xs, R.ple_key, M, kD, kHcDim, true);
                    dispatch_gemv(R, R.w.ple.value_proj, R.ple_emb, R.mix_xq, R.mix_xd, R.mix_xs, R.ple_val, M, kD, kD, false);
                    PleMixKA pka{R.res_hc, R.ple_key, R.ple_val, R.w.ple.norm_key, R.w.ple.norm_query, R.w.ple.norm_conv,
                                 R.w.ple.conv_w, R.ple_conv_cache, R.ple_conv_snap,
                                 reinterpret_cast<uint64_t>(R.d_seq_ids), reinterpret_cast<uint64_t>(R.d_seq_starts),
                                 M, n_seqs, cfg.rms_eps, verify_mode ? 1u : 0u};
                    // HC down scratch is dead across PLE; only eight floats per row.
                    PleSplitKA split{pka, R.hc_raw};
                    R.q.dispatch(R.k.ple_gate, split, true, kHc, M, 1, 256);
                    R.q.dispatch(R.k.ple_conv, split, true, kHcDim / 128u, n_seqs, 1, 128);
                }

                // HC attn pre-mix (norm already fused into previous layer's hc_combine when fused_prev_norm!)
                dispatch_hc_mix(R, L.hc_attn, M, !fused_prev_norm, have_mix);

                if (!is_full) {
                    const uint32_t cdim_loc = (2u * R.w.shard.lin_qk + R.w.shard.lin_v) * kLinHeadDim;
                    const uint32_t vdim_loc = R.w.shard.lin_v * kLinHeadDim;
                    const auto& LC = R.lin_cache[lin_i];
                    dispatch_gemv_set(R, {{&L.lin_qkv, R.qkv}, {&L.lin_z, R.z}, {&L.lin_a, R.alpha}, {&L.lin_b, R.beta}},
                                      R.mixed, R.mix_xq, R.mix_xd, R.mix_xs, M, kD, true);
                    LinAttnStepKA lka{R.qkv, R.z, R.alpha, R.beta, L.lin_conv_w, L.lin_dt_bias, L.lin_ssm_a, L.lin_norm,
                                      LC.conv, LC.ssm, R.attn_xq, R.attn_xd, R.attn_xs,
                                      reinterpret_cast<uint64_t>(R.d_seq_ids), reinterpret_cast<uint64_t>(R.d_seq_starts),
                                      reinterpret_cast<uint64_t>(R.d_positions),
                                      LC.conv_snap, LC.pend_k, LC.pend_v, LC.pend_gb,
                                      reinterpret_cast<uint64_t>(R.d_pend_n),
                                      M, R.w.shard.lin_qk, R.w.shard.lin_v, cdim_loc, cdim_loc, vdim_loc,
                                      cfg.rms_eps, n_seqs, verify_mode ? 1u : 0u, 0u};
                    if (single_tok_per_seq && !verify_mode && !any_pend && !(multi & kMultiLin)) {
                        // Fused Conv1d + SiLU + L2 + GDN + RMSNorm + Sigmoid(z) + Q8 in ONE launch (-30 launches/step!)
                        R.q.dispatch(R.k.lin_conv_gdn_m1, lka, true, R.w.shard.lin_v, n_seqs, 1, 1024);
                    } else {
                        static const bool parallel_conv = !std::getenv("VJ_Q4_OLD_CONV4");
                        static const bool wide = !std::getenv("VJ_Q4_OLD_CONV8");
                        // step_batch limits each sequence to kQ4MaxCheck,
                        // even when a check packs more than eight total rows.
                        static const bool many = !std::getenv("VJ_Q4_OLD_CONV_MANY");
                        const bool short_check = parallel_conv && verify_mode &&
                            (M <= 4u || (wide && (M <= 8u || (many && !single_tok_per_seq))));
                        const auto& conv_check = M <= 4u ? R.k.lin_conv_check : R.k.lin_conv_check8;
                        R.q.dispatch(short_check ? conv_check : R.k.lin_conv, lka, true,
                                     2u * R.w.shard.lin_qk + R.w.shard.lin_v, n_seqs, 1, short_check ? (M <= 4 ? 512 : 256) : 128);
                        static const bool quad = !std::getenv("VJ_Q4_OLD_VERIFY_QUAD") &&
                            !std::getenv("VJ_Q4_VERIFY_GATES") && !std::getenv("VJ_Q4_OLD_VERIFY_LANES");
                        if (quad && verify_mode && M > 8u && n_seqs >= 4u)
                            R.q.dispatch(R.k.verify_quad, lka, true, 8u * R.w.shard.lin_v, n_seqs, 1, 256);
                        else R.q.dispatch(verify_mode ? R.k.lin_gdn_verify : R.k.lin_gdn, lka, true, 32u * R.w.shard.lin_v, n_seqs, 1, 64);
                        R.q.dispatch(R.k.lin_norm, lka, true, R.w.shard.lin_v, M, 1, 128);
                    }
                } else {
                    dispatch_gemv_set(R, {{&L.full_q_gate, R.full_qg}, {&L.full_k, R.full_k}, {&L.full_v, R.full_v}},
                                      R.mixed, R.mix_xq, R.mix_xd, R.mix_xs, M, kD, true);
                    dispatch_gemv(R, L.idx_q, R.mixed, R.mix_xq, R.mix_xd, R.mix_xs, R.idx_qk, M, kD, 640u, false);
                    dispatch_gemv(R, L.idx_k, R.mixed, R.mix_xq, R.mix_xd, R.mix_xs, R.idx_qk + 512u * 4u, M, kD, 640u, false);

                    FullPrepKA fpka{R.full_qg, R.full_k, R.full_v, R.idx_qk, L.full_q_norm, L.full_k_norm, L.idx_q_norm, L.idx_k_norm,
                                    R.full_cache[full_i].k, R.full_cache[full_i].v, R.full_cache[full_i].idx_raw, R.full_cache[full_i].idx_pool,
                                    reinterpret_cast<uint64_t>(R.d_seq_ids), reinterpret_cast<uint64_t>(R.d_positions),
                                    M, R.w.shard.full_q, max_seq, cfg.rms_eps};
                    const bool fused_prep = single_tok_per_seq && !(multi & kMultiPrep);
                    if (fused_prep) {
                        // Fused full_prep + idx_pool in ONE launch (-10 launches/step!)
                        R.q.dispatch(R.k.full_prep_fused, fpka, true, R.w.shard.full_q + 7u, M, 1, 256);
                    } else {
                        R.q.dispatch(R.k.full_prep, fpka, true, R.w.shard.full_q + 7u, M, 1, 256);
                        R.q.dispatch(R.k.idx_pool, fpka, true, M, 1, 1, 128);
                    }

                    FullAttnKA faka{R.full_qg, R.idx_qk, R.full_cache[full_i].k, R.full_cache[full_i].v, R.full_cache[full_i].idx_pool,
                                    R.top_blocks, R.attn_xq, R.attn_xd, R.attn_xs,
                                    reinterpret_cast<uint64_t>(R.d_seq_ids), reinterpret_cast<uint64_t>(R.d_positions),
                                    M, R.w.shard.full_q, R.w.shard.full_q0, max_seq, cfg.idx_budget, 0};
                    dispatch_full_attn(R, faka, need_qsa_score, !fused_prep);
                }
                const auto& o = is_full ? L.full_o : L.lin_out;
                if (send_out) {
                    SendOutKA arg{{o.wq,o.wd,R.attn_xq,R.attn_xd,R.attn_xs,R.blk_out,kD,o.cols,1,o.cols,kD,kWFmtQ8,0,1}, producer_cells(r)};
                    R.q.dispatch(R.k.send_out, arg, true, kD/16, 1, 1, 1024);
                } else if (!merge_out) {
                    dispatch_gemv(R, o, 0, R.attn_xq, R.attn_xd, R.attn_xs, R.blk_out, M, o.cols, kD, true);
                }
            }
            if (!is_full) ++lin_i; else ++full_i;

            // Fused BAR0 Cell AR (TP=3) + HC combine + FFN pre-mix norm in ONE launch!
            if (merge_out)
                dispatch_merged_site([&](uint32_t r) { const auto& L = rs[r].w.layers[il]; return is_full ? &L.full_o : &L.lin_out; },
                                     [&](uint32_t r) -> const DevLayer& { return rs[r].w.layers[il]; }, [&](uint32_t r) { return &rs[r].w.layers[il].hc_ffn; });
            else
                dispatch_ar_hc_combine(M, [&](uint32_t r) { return rs[r].w.layers[il].hc_ffn.norm; }, send_out);

            const bool next_is_ple = cfg.has_ple && (il + 1u == cfg.ple_layer);
            const bool fuse_next = (il + 1u < cfg.n_layers && !next_is_ple);
            auto next_mix = [&](uint32_t r) -> const DevHc* {
                if (il + 1u == cfg.n_layers) return compute_logits ? &rs[r].w.hc_head : nullptr;
                return fuse_next ? &rs[r].w.layers[il + 1u].hc_attn : nullptr;
            };
            const bool merge_moe = can_merge_moe(L0, next_mix(0u), M);

            for (uint32_t r = 0; r < ranks; ++r) {
                auto& R = rs[r];
                const auto& L = R.w.layers[il];
                dispatch_hc_mix(R, L.hc_ffn, M, false, merge_out); // norm already fused above!
                dispatch_moe(R, L, M, merge_moe, send_down);
            }

            if (merge_moe)
                dispatch_merged_site([](uint32_t) -> const DevMat* { return nullptr; }, [&](uint32_t r) -> const DevLayer& { return rs[r].w.layers[il]; }, next_mix);
            else
                dispatch_ar_hc_combine(M, [&](uint32_t r) -> uint64_t {
                return fuse_next ? rs[r].w.layers[il + 1u].hc_attn.norm
                                 : (il + 1u == cfg.n_layers ? rs[r].w.hc_head.norm : 0ull);
            }, send_down);
            have_mix = merge_moe && next_mix(0u);
        }

        // Final head mixer + LM Head + 64-WG Argmax
        if (compute_logits) {
            for (uint32_t r = 0; r < ranks; ++r) {
                auto& R = rs[r];
                dispatch_hc_mix(R, R.w.hc_head, M, false, have_mix); // norm fused in last layer's c2!
                if (R.w.lm_head.fmt == kWFmtQ6K) {
                    LmHeadQ6KKA lka{R.w.lm_head.wq, R.w.lm_head.wh, R.w.lm_head.wd, R.mix_xq, R.mix_xd, R.mix_xs,
                                    R.part_v1, R.part_i1, R.part_v2, 0, M, R.w.shard.voc, R.w.shard.voc0, 0};
                    static const bool short_head = !std::getenv("VJ_Q4_OLD_SHORT_HEAD");
                    if (one_row(M, kMultiHead)) R.q.dispatch(R.k.lm_head_q6k, lka, true, 64, 1, 1, 1024);
                    else if (short_head && (M == 2 || M == 3 || M == 5 || M == 6)) {
                        const auto& head = M == 2 ? R.k.head_two : M == 3 ? R.k.head_three : M == 5 ? R.k.head_five : R.k.head_six;
                        R.q.dispatch(head, lka, true, 64, 1, 1, 1024);
                    }
                    else if (M >= 5u) R.q.dispatch(R.k.lm_head_m8_q6k, lka, true, 64, (M + 7u) / 8u, 1, 1024);
                    else R.q.dispatch(R.k.lm_head_m4_q6k, lka, true, 64, (M + 3u) / 4u, 1, 1024);
                } else {
                    LmHeadKA lka{R.w.lm_head.wq, R.w.lm_head.wd, R.mix_xq, R.mix_xd, R.mix_xs,
                                 R.part_v1, R.part_i1, R.part_v2, 0, M, R.w.shard.voc, R.w.shard.voc0, R.w.lm_head.fmt};
                    if (one_row(M, kMultiHead)) R.q.dispatch(R.w.lm_head.fmt == kWFmtQ4 ? R.k.lm_head_q4 : R.k.lm_head_q8, lka, true, 64, 1, 1, 256);
                    else if (M >= 5u) R.q.dispatch(R.w.lm_head.fmt == kWFmtQ4 ? R.k.lm_head_m8_q4 : R.k.lm_head_m8_q8, lka, true, 64, (M + 7u) / 8u, 1, 256);
                    else R.q.dispatch(R.w.lm_head.fmt == kWFmtQ4 ? R.k.lm_head_m4_q4 : R.k.lm_head_m4_q8, lka, true, 64, (M + 3u) / 4u, 1, 256);
                }
                ArgmaxFinalKA fka{R.part_v1, R.part_i1, R.part_v2, R.out_id, R.out_v1, R.out_margin, M, 64};
                R.q.dispatch(R.k.argmax_final, fka, true, M, 1, 1, 64);
            }
        }
    }

    // Embeddings and n-gram rows of a batch, computed on the host.
    struct StepInputs {
        std::vector<int32_t> ids;
        std::vector<std::array<uint32_t, 16>> rows;
        std::vector<float> tok, ple;
    };
    StepInputs inputs, inputs_ahead;
    DraftInputs draft_inputs;
    const bool stage_inputs = !std::getenv("VJ_Q4_OLD_INPUTS");
    std::vector<BatchToken> batch_ahead;  // set by the caller before a step if it knows the next batch: gathered while the cards run

    // Adds the tokens to the history of their chats. Keeps `in` as it is if it already holds these tokens and rows.
    void gather(const std::vector<BatchToken>& batch, StepInputs& in, bool verify = false) {
        const size_t M = batch.size();
        std::vector<int32_t> ids(M);
        std::vector<std::array<uint32_t, 16>> rows(cfg.has_ple ? M : 0u);
        for (size_t m = 0; m < M; ++m) {
            auto& hist = seq_tok_hist[batch[m].seq_id];
            ids[m] = batch[m].token;
            if (cfg.has_ple) rows[m] = host.ple_rows(ids[m], hist);
            hist.push_back(ids[m]);
        }
        if (in.ids == ids && in.rows == rows) return;
        if (verify && stage_inputs && draft_inputs.reuse(host, ids, rows, in.tok, in.ple)) {
            in.ids = std::move(ids); in.rows = std::move(rows);
            return;
        }
        for (const auto& r : rows) host.request_ple(r);  // all pages are on their way before the first one is needed
        in.tok.resize(M * kD), in.ple.resize(rows.size() * kD);
        for (size_t m = 0; m < M; ++m) host.lookup_tok_embd(ids[m], in.tok.data() + m * kD);
        for (size_t m = 0; m < rows.size(); ++m) host.read_ple(rows[m], in.ple.data() + m * kD);
        in.ids = std::move(ids), in.rows = std::move(rows);
    }

    // Run a batch of M <= 32 tokens (grouped by contiguous seq_id!) through the full 40-layer trunk + LM head!
    // Mandatory HeatGuard pause before launching (outside timing).
    // If verify_mode=true: commits t=0 of each sequence to ssm_state, saves t=1..K into pend_* and conv_snap for exact rollback_seq().
    BatchOut step_batch(const std::vector<BatchToken>& batch, bool compute_logits = true,
                        std::vector<float>* h_nextn_out = nullptr, bool verify_mode = false) {
        const uint32_t M = uint32_t(batch.size());
        if (M == 0 || M > kMaxBatch) vjhsa::die("batch size must be 1..32");
        if (!heat->wait()) vjhsa::die("HeatGuard: cards did not cool down in time");
        phase_start();
        maybe_reset_ar_cells();

        // Build contiguous sequence runs + host embedding & PLE gathers
        std::vector<uint32_t> sids(M), poss(M), starts;
        starts.push_back(0u);
        uint32_t max_pos = 0;
        bool single_tok_per_seq = true;
        for (uint32_t m = 0; m < M; ++m) {
            sids[m] = batch[m].seq_id;
            poss[m] = batch[m].pos;
            if (poss[m] > max_pos) max_pos = poss[m];
            if (m > 0 && sids[m] != sids[m - 1]) starts.push_back(m);
            else if (m > 0) single_tok_per_seq = false;
        }
        starts.push_back(M);
        const uint32_t n_seqs = uint32_t(starts.size() - 1u);

        if (verify_mode) for (uint32_t s = 0; s < n_seqs; ++s)
            if (starts[s+1] - starts[s] > kQ4MaxCheck) vjhsa::die("too many check rows per sequence");

        std::swap(inputs, inputs_ahead);
        gather(batch, inputs, verify_mode);
        draft_inputs.clear();
        std::vector<float>& h_tok = inputs.tok;
        const std::vector<float>& h_ple_emb = inputs.ple;

        if (nudge) { for (float& v : h_tok) v = std::nextafter(v, INFINITY); inputs.ids.clear(); }

        const auto t0 = std::chrono::steady_clock::now();
        phase(0);

        // Upload tiny per-step inputs to all ranks
        for (uint32_t r = 0; r < ranks; ++r) {
            std::memcpy(reinterpret_cast<void*>(rs[r].tok_emb), h_tok.data(), h_tok.size() * 4u);
            if (cfg.has_ple) std::memcpy(reinterpret_cast<void*>(rs[r].ple_emb), h_ple_emb.data(), h_ple_emb.size() * 4u);
            std::memcpy(rs[r].d_seq_ids, sids.data(), M * 4u);
            std::memcpy(rs[r].d_positions, poss.data(), M * 4u);
            std::memcpy(rs[r].d_seq_starts, starts.data(), (n_seqs + 1u) * 4u);
        }

        const bool need_qsa_score = ((max_pos + 1u) / kIdxPool) > (cfg.idx_budget / kIdxPool);
        bool any_pend = false;
        for (uint32_t s = 0; s < n_seqs; ++s) {
            if (rs[0].d_pend_n[sids[starts[s]]] != 0u) any_pend = true;
        }
        const StepShape shape{M, n_seqs, single_tok_per_seq, verify_mode, need_qsa_score, any_pend && single_tok_per_seq && !verify_mode, compute_logits, merge_sites};
        if (!(prepared && prep_shape == shape)) {
            drop_prepared();
            record_step(shape);
        }
        prepared = false;
        phase(1);

        // Ring doorbells on all ranks simultaneously and wait!
        for (uint32_t r = 0; r < ranks; ++r) rs[r].q.submit();
        // Plain decoding: the same shape again, one position further.
        if (expect) prepare(*expect);
        else if (single_tok_per_seq && !verify_mode && compute_logits) prepare({M, n_seqs, true, false, sparse_at(max_pos + 1u), false, true, merge_sites});
        expect.reset();
        if (!batch_ahead.empty()) {
            gather(batch_ahead, inputs_ahead);
            for (const BatchToken& t : batch_ahead) seq_tok_hist[t.seq_id].pop_back();
            batch_ahead.clear();
        }
        for (uint32_t r = 0; r < ranks; ++r) rs[r].q.wait();
        phase(2);
        check_ar_status();
        // If normal mode (not verify), any pending drafts for sequences in this batch have now been replayed & committed!
        if (!verify_mode) {
            for (uint32_t s = 0; s < n_seqs; ++s) {
                const uint32_t sid = sids[starts[s]];
                for (uint32_t r = 0; r < ranks; ++r) rs[r].d_pend_n[sid] = 0u;
            }
        }

        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        BatchOut out;
        out.step_ms = ms;
        if (h_nextn_out) {
            h_nextn_out->resize(size_t(M) * kHcDim);
            sys->from_device(h_nextn_out->data(), reinterpret_cast<void*>(rs[0].res_hc), h_nextn_out->size() * 4u);
        }
        if (compute_logits) {
            out.tokens.assign(M, 0);
            out.val1.assign(M, -1e30f);
            out.margin.assign(M, 0.0f);
            std::vector<float> best2(M, -1e30f);
            std::vector<uint32_t> rid(M);
            std::vector<float> rv1(M), rmarg(M);
            for (uint32_t r = 0; r < ranks; ++r) {
                std::memcpy(rid.data(), reinterpret_cast<const void*>(rs[r].out_id), M * 4u);
                std::memcpy(rv1.data(), reinterpret_cast<const void*>(rs[r].out_v1), M * 4u);
                std::memcpy(rmarg.data(), reinterpret_cast<const void*>(rs[r].out_margin), M * 4u);
                for (uint32_t m = 0; m < M; ++m) {
                    const float rv2 = rv1[m] - rmarg[m];
                    if (rv1[m] > out.val1[m]) {
                        best2[m] = std::max(out.val1[m], rv2);
                        out.val1[m] = rv1[m];
                        out.tokens[m] = rid[m];
                    } else {
                        best2[m] = std::max(best2[m], rv1[m]);
                    }
                }
            }
            for (uint32_t m = 0; m < M; ++m) out.margin[m] = out.val1[m] - best2[m];
        }
        phase(3);
        return out;
    }

    void record_draft(const StepShape& shape) {
        const uint32_t M = shape.M;
        const bool compute_logits = shape.logits;
        for (uint32_t r = 0; r < ranks; ++r) {
            auto& R = rs[r];
            // Read in place: the norm finishes before mtp_add_streams writes res_hc.
            const uint64_t h_src = shape.src >= 3 ? R.mtp_h : shape.src == 1 ? R.mtp_h_saved : R.res_hc + uint64_t(shape.row) * kHcDim * 4u;

            if (shape.src == 4) {
                RowGatherKA g{R.res_hc, R.mtp_h, reinterpret_cast<uint64_t>(R.d_rows), kHcDim, 0};
                R.q.dispatch(R.k.row_gather, g, true, kHcDim / 256u, M, 1, 256);
            }

            const auto& MP = R.w.mtp;
            // e_norm (group_dim=2048, n_groups=1) -> fc_embedding @ e_norm -> mtp_eproj[M, 2048]
            NormQ8KA ne{R.mtp_e, MP.enorm, R.mixed, R.mix_xq, R.mix_xd, R.mix_xs, M, kD, kD, 1, cfg.rms_eps, 0};
            const auto norm = [&](const NormQ8KA& a, bool barrier) {
                static const bool stripes = !std::getenv("VJ_Q4_OLD_NORM_STRIPES");
                R.q.dispatch(stripes ? R.k.draft_norm : R.k.norm_q8, a, barrier,
                             stripes ? a.group_dim / 256u : 1u, M, 1, 256);
            };
            norm(ne, true);
            // h_norm has separate input and scratch. The projection barrier
            // joins both norms before either product reads its activation.
            NormQ8KA nh{h_src, MP.hnorm, R.xn, R.xq, R.xd, R.xs, M, kHcDim, kHcDim, 1, cfg.rms_eps, 0};
            static const bool pair_norm = !std::getenv("VJ_Q4_OLD_DRAFT_NORMS");
            if (pair_norm) norm(nh, false);
            dispatch_gemv(R, MP.fc_embedding, R.mixed, R.mix_xq, R.mix_xd, R.mix_xs, R.mtp_eproj, M, kD, kD, true);
            if (!pair_norm) norm(nh, true);
            // Without the norm pair, h_norm is the preceding packet and
            // fc_hidden must wait. mtp_add_streams joins both products.
            static const bool pair_fc = !std::getenv("VJ_Q4_OLD_DRAFT_FC");
            dispatch_gemv(R, MP.fc_hidden, R.xn, R.xq, R.xd, R.xs, R.mtp_hproj, M * kHc, kD, kD, !(pair_norm && pair_fc));

            MtpAddStreamsKA ma{R.mtp_eproj, R.mtp_hproj, R.res_hc, M, 0};
            R.q.dispatch(R.k.mtp_add_streams, ma, true, kHcDim / 256u, M, 1, 256);

            // MTP full attention + QSA layer
            const auto& L = MP.layer;
            const bool merge_out = can_merge_out(L.full_o, &L.hc_ffn, M);
            dispatch_hc_mix(R, L.hc_attn, M, true);
            dispatch_gemv_set(R, {{&L.full_q_gate, R.full_qg}, {&L.full_k, R.full_k}, {&L.full_v, R.full_v}},
                              R.mixed, R.mix_xq, R.mix_xd, R.mix_xs, M, kD, true);
            dispatch_gemv(R, L.idx_q, R.mixed, R.mix_xq, R.mix_xd, R.mix_xs, R.idx_qk, M, kD, 640u, false);
            dispatch_gemv(R, L.idx_k, R.mixed, R.mix_xq, R.mix_xd, R.mix_xs, R.idx_qk + 512u * 4u, M, kD, 640u, false);

            FullPrepKA fpka{R.full_qg, R.full_k, R.full_v, R.idx_qk, L.full_q_norm, L.full_k_norm, L.idx_q_norm, L.idx_k_norm,
                            R.mtp_cache.k, R.mtp_cache.v, R.mtp_cache.idx_raw, R.mtp_cache.idx_pool,
                            reinterpret_cast<uint64_t>(R.d_seq_ids), reinterpret_cast<uint64_t>(R.d_positions),
                            M, R.w.shard.full_q, max_seq, cfg.rms_eps};
            R.q.dispatch(R.k.full_prep, fpka, true, R.w.shard.full_q + 7u, M, 1, 256);
            R.q.dispatch(R.k.idx_pool, fpka, true, M, 1, 1, 128);

            FullAttnKA faka{R.full_qg, R.idx_qk, R.mtp_cache.k, R.mtp_cache.v, R.mtp_cache.idx_pool,
                            R.top_blocks, R.attn_xq, R.attn_xd, R.attn_xs,
                            reinterpret_cast<uint64_t>(R.d_seq_ids), reinterpret_cast<uint64_t>(R.d_positions),
                            M, R.w.shard.full_q, R.w.shard.full_q0, max_seq, cfg.idx_budget, 0};
            dispatch_full_attn(R, faka, shape.qsa, true);
            if (!merge_out) dispatch_gemv(R, L.full_o, 0, R.attn_xq, R.attn_xd, R.attn_xs, R.blk_out, M, R.w.shard.full_q * 256u, kD, true);
        }
        const auto layer = [&](uint32_t r) -> const DevLayer& { return rs[r].w.mtp.layer; };
        const bool merge_out = can_merge_out(layer(0u).full_o, &layer(0u).hc_ffn, M);
        const auto next_mix = [&](uint32_t r) -> const DevHc* { return compute_logits ? &rs[r].w.mtp.hc_head : nullptr; };
        const bool merge_moe = can_merge_moe(layer(0u), next_mix(0u), M);
        if (merge_out) dispatch_merged_site([&](uint32_t r) { return &layer(r).full_o; }, layer, [&](uint32_t r) { return &layer(r).hc_ffn; });
        else dispatch_ar_hc_combine(M, [&](uint32_t r) { return layer(r).hc_ffn.norm; });
        for (uint32_t r = 0; r < ranks; ++r) {
            auto& R = rs[r];
            const auto& L = R.w.mtp.layer;
            dispatch_hc_mix(R, L.hc_ffn, M, false, merge_out);
            dispatch_moe(R, L, M, merge_moe);
        }
        if (merge_moe) dispatch_merged_site([](uint32_t) -> const DevMat* { return nullptr; }, layer, next_mix);
        else dispatch_ar_hc_combine(M, [&](uint32_t r) -> uint64_t {
            return compute_logits ? rs[r].w.mtp.hc_head.norm : 0ull;
        });
        for (uint32_t r = 0; r < ranks; ++r) {
            auto& R = rs[r];
            if (compute_logits) {
                dispatch_hc_mix(R, R.w.mtp.hc_head, M, false, merge_moe);
                const bool compact = !R.w.draft_ids.empty();
                if (R.w.lm_head.fmt == kWFmtQ6K) {
                    // Keep all 64 partials live for occupancy, shorten each group's loop.
                    const auto& head = compact ? R.w.draft_head : R.w.lm_head;
                    LmHeadQ6KKA lka{head.wq, head.wh, head.wd, R.mix_xq, R.mix_xd, R.mix_xs,
                                    R.part_v1, R.part_i1, R.part_v2, 0, M, head.rows, compact ? 0u : R.w.shard.voc0, 0};
                    if (M == 1u) R.q.dispatch(R.k.lm_head_q6k, lka, true, 64, 1, 1, 1024);
                    else if (M >= 5u) R.q.dispatch(R.k.lm_head_m8_q6k, lka, true, 64, (M + 7u) / 8u, 1, 1024);
                    else R.q.dispatch(R.k.lm_head_m4_q6k, lka, true, 64, (M + 3u) / 4u, 1, 1024);
                } else {
                    LmHeadKA lka{R.w.lm_head.wq, R.w.lm_head.wd, R.mix_xq, R.mix_xd, R.mix_xs,
                                 R.part_v1, R.part_i1, R.part_v2, 0, M, R.w.shard.voc, R.w.shard.voc0, R.w.lm_head.fmt};
                    if (M == 1u) R.q.dispatch(R.w.lm_head.fmt == kWFmtQ4 ? R.k.lm_head_q4 : R.k.lm_head_q8, lka, true, 64, 1, 1, 256);
                    else if (M >= 5u) R.q.dispatch(R.w.lm_head.fmt == kWFmtQ4 ? R.k.lm_head_m8_q4 : R.k.lm_head_m8_q8, lka, true, 64, (M + 7u) / 8u, 1, 256);
                    else R.q.dispatch(R.w.lm_head.fmt == kWFmtQ4 ? R.k.lm_head_m4_q4 : R.k.lm_head_m4_q8, lka, true, 64, (M + 3u) / 4u, 1, 256);
                }
                ArgmaxFinalKA fka{R.part_v1, R.part_i1, R.part_v2, R.out_id, R.out_v1, R.out_margin, M, 64};
                fka.return_second = compact;
                R.q.dispatch(R.k.argmax_final, fka, true, M, 1, 1, 64);
            }
        }
    }

    // Run 1 MTP draft / KV-refresh step for M rows.
    // h_src_mode: 0 = read from rs[r].res_hc, 1 = read from rs[r].mtp_h_saved, 2 = read row h_src_row of rs[r].res_hc (output of the last draft), 3 = upload h_in_host.
    BatchOut mtp_step_batch(const std::vector<BatchToken>& batch, bool from_current_res_hc = true,
                            const float* h_in_host = nullptr, bool compute_logits = true, int h_src_mode = -1, uint32_t h_src_row = 0,
                            const uint32_t* h_rows = nullptr) {
        const uint32_t M = uint32_t(batch.size());
        if (M == 0 || M > kMaxBatch) vjhsa::die("MTP batch must be 1..32");
        if (!heat->wait()) vjhsa::die("HeatGuard: cards hot");
        phase_start();
        maybe_reset_ar_cells();
        if (h_src_mode < 0) h_src_mode = (!from_current_res_hc && h_in_host) ? 3 : 0;
        if (h_src_mode == 3 && !h_in_host) vjhsa::die("draft layer: no hidden state given");
        if ((h_src_mode == 4) != (h_rows != nullptr)) vjhsa::die("draft layer: mode 4 needs the rows of the hidden states");

        std::vector<uint32_t> sids(M), poss(M);
        uint32_t max_pos = 0;
        std::vector<float> h_e(size_t(M) * kD);
        for (uint32_t m = 0; m < M; ++m) {
            sids[m] = batch[m].seq_id;
            poss[m] = batch[m].pos;
            if (poss[m] > max_pos) max_pos = poss[m];
            host.lookup_tok_embd(batch[m].token, h_e.data() + size_t(m) * kD);
        }

        const auto t0 = std::chrono::steady_clock::now();
        phase(0);
        for (uint32_t r = 0; r < ranks; ++r) {
            auto& R = rs[r];
            std::memcpy(reinterpret_cast<void*>(R.mtp_e), h_e.data(), h_e.size() * 4u);
            if (h_src_mode == 3) sys->to_device(reinterpret_cast<void*>(R.mtp_h), h_in_host, size_t(M) * kHcDim * 4u);
            std::memcpy(R.d_seq_ids, sids.data(), M * 4u);
            std::memcpy(R.d_positions, poss.data(), M * 4u);
            if (h_rows) std::memcpy(R.d_rows, h_rows, M * 4u);
        }
        StepShape shape = draft_shape(M, max_pos, h_src_mode, h_src_row);
        shape.logits = compute_logits;
        if (!(prepared && prep_shape == shape)) {
            drop_prepared();
            record_draft(shape);
        }
        prepared = false;
        phase(1);
        for (uint32_t r = 0; r < ranks; ++r) rs[r].q.submit();
        if (compute_logits && stage_inputs && !draft_inputs.ids.empty())
            draft_inputs.stage(host, batch.back().token, h_e.data() + size_t(M-1)*kD);
        if (expect) prepare(*expect);
        expect.reset();
        for (uint32_t r = 0; r < ranks; ++r) rs[r].q.wait();
        phase(2);
        check_ar_status();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        BatchOut out;
        out.step_ms = ms;
        if (compute_logits) {
            out.tokens.assign(M, 0); out.val1.assign(M, -1e30f); out.margin.assign(M, 0.0f);
            std::vector<float> best2(M, -1e30f);
            std::vector<uint32_t> rid(M); std::vector<float> rv1(M), rmarg(M);
            for (uint32_t r = 0; r < ranks; ++r) {
                std::memcpy(rid.data(), reinterpret_cast<const void*>(rs[r].out_id), M * 4u);
                std::memcpy(rv1.data(), reinterpret_cast<const void*>(rs[r].out_v1), M * 4u);
                std::memcpy(rmarg.data(), reinterpret_cast<const void*>(rs[r].out_margin), M * 4u);
                for (uint32_t m = 0; m < M; ++m) {
                    const auto& ids = rs[r].w.draft_ids;
                    const float rv2 = ids.empty() ? rv1[m] - rmarg[m] : rmarg[m];
                    if (rv1[m] > out.val1[m]) {
                        best2[m] = std::max(out.val1[m], rv2);
                        out.val1[m] = rv1[m];
                        out.tokens[m] = ids.empty() ? rid[m] : ids.at(rid[m]);
                    }
                    else best2[m] = std::max(best2[m], rv1[m]);
                }
            }
            for (uint32_t m = 0; m < M; ++m) out.margin[m] = out.val1[m] - best2[m];
        }
        phase(3);
        return out;
    }

    void copy_res_hc_to_saved(uint32_t rows, uint32_t src_row = 0) {
        for (uint32_t r = 0; r < ranks; ++r) {
            sys->copy(reinterpret_cast<void*>(rs[r].mtp_h_saved),
                      reinterpret_cast<uint8_t*>(rs[r].res_hc) + size_t(src_row) * kHcDim * 4u,
                      size_t(rows) * kHcDim * 4u);
        }
    }

    void print_profile(uint32_t steps) const {
        if (rs.empty() || rs[0].q.times.empty()) return;
        std::vector<std::pair<double, std::string>> rows;
        for (auto& [name, p] : rs[0].q.times) rows.push_back({p.second / steps, name + " (n=" + std::to_string(p.first / steps) + ")"});
        std::sort(rows.rbegin(), rows.rend());
        std::printf("\n--- Profile (rank 0, us/step over %u steps, span=%.1f us, idle=%.1f us) ---\n",
                    steps, rs[0].q.span_us / steps, rs[0].q.idle_us / steps);
        for (size_t i = 0; i < std::min<size_t>(rows.size(), 20); ++i)
            std::printf("  %7.1f us  %s\n", rows[i].first, rows[i].second.c_str());
    }
};

}  // namespace vegajet::q4
