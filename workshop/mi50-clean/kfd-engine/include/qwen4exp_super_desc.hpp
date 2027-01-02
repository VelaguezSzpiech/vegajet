#pragma once
#include <stdint.h>

// Shared ABI-identical host/device descriptor structs for 240-WG Persistent 60-CU Super-Kernels.
// Keeps AQL kernargs <= 40 bytes and cuts per-token AQL launches from 595 -> ~101!

struct SuperRuntimeDesc {
    uint64_t res_hc;
    uint64_t xn;
    uint64_t xn_q8;
    uint64_t xn_d;
    uint64_t hc_lo_part; // [960] FP32 (320 rows x 3-way Split-K!)
    uint64_t hc_rms_part;// [64]  FP32 (4 streams x 10 WGs partial sq + [40..43] inv_rms!)
    uint64_t hc_inject;  // [4] FP32
    uint64_t hc_bar;     // [16] UINT32
    uint64_t mixed;
    uint64_t mixed_f16;
    uint64_t mixed_q8;
    uint64_t mixed_d;
    uint64_t mixed_sum8;
    uint64_t branch;     // [3 * 2560] FP32 (slot 0 for single, slots 0..2 for 3-way Split-E MoE Down!)
    // GDN scratch
    uint64_t qkv_local;
    uint64_t z_local;
    uint64_t alpha;
    uint64_t beta;
    uint64_t qk_norm;
    uint64_t gdn_out;
    uint64_t gdn_out_q8;
    uint64_t gdn_out_d;
    // QSA scratch
    uint64_t q_full;
    uint64_t k_cur;
    uint64_t v_cur;
    uint64_t kv_page_tbl;
    uint64_t qsa_splitk;
    uint64_t attn_out;
    uint64_t attn_out_q8;
    uint64_t attn_out_d;
    uint64_t idx_qk_buf;
    // MoE scratch
    uint64_t router_logits;
    uint64_t expert_ids;
    uint64_t expert_wts;
    uint64_t sh_gate;
    uint64_t moe_inter;
    uint64_t moe_inter_q8;
    uint64_t moe_inter_d;
    uint64_t sh_inter;
    uint64_t sh_inter_q8;
    uint64_t sh_inter_d;
    // Interconnect mailbox
    uint64_t ar_payload;
    uint64_t ar_flags;
    uint64_t trace; // [128, 16] uint64_t s_memrealtime() hardware timestamps (10 ns/tick!)
    float    rms_eps;
    float    rope_theta;
};

struct LayerGdnDesc {
    uint64_t hc_norm;
    uint64_t hc_down_qs;
    uint64_t hc_down_ds;
    uint64_t hc_up_qs;
    uint64_t hc_up_ds;
    uint64_t hc_inject;
    uint64_t qkvz_qs;
    uint64_t qkvz_ds;
    uint64_t ssm_ab;
    uint64_t cw_q;
    uint64_t cw_k;
    uint64_t cw_v;
    uint64_t conv_hist;
    uint64_t ssm_a;
    uint64_t dt_bias;
    uint64_t gdn_state;
    uint64_t ssm_norm;
    uint64_t ssm_out_qs;
    uint64_t ssm_out_ds;
};

struct LayerQsaDesc {
    uint64_t hc_norm;
    uint64_t hc_down_qs;
    uint64_t hc_down_ds;
    uint64_t hc_up_qs;
    uint64_t hc_up_ds;
    uint64_t hc_inject;
    uint64_t qkv_qs;
    uint64_t qkv_ds;
    uint64_t q_norm;
    uint64_t k_norm;
    uint64_t kv_k;
    uint64_t kv_v;
    uint64_t idx_qk_proj;
    uint64_t idx_q_norm;
    uint64_t idx_k_norm;
    uint64_t idx_k_raw;
    uint64_t idx_k_pool;
    uint64_t out_qs;
    uint64_t out_ds;
};

struct LayerMoeDesc {
    uint64_t hc_norm;
    uint64_t hc_down_qs;
    uint64_t hc_down_ds;
    uint64_t hc_up_qs;
    uint64_t hc_up_ds;
    uint64_t hc_inject;
    uint64_t router_f16;
    uint64_t sh_gate_qs;
    uint64_t sh_gate_ds;
    uint64_t sh_up_qs;
    uint64_t sh_up_ds;
    uint64_t exps_gu;
    uint64_t exps_down_qs;
    uint64_t exps_down_ds;
    uint64_t sh_down_qs;
    uint64_t sh_down_ds;
};

struct MtpStepDesc {
    // MTP weights
    uint64_t enorm;
    uint64_t hnorm;
    uint64_t eh_proj_qs;
    uint64_t eh_proj_ds;
    uint64_t hc_attn_norm;
    uint64_t hc_attn_di_qs;
    uint64_t hc_attn_di_ds;
    uint64_t hc_attn_up_qs;
    uint64_t hc_attn_up_ds;
    uint64_t attn_qkv_qs;
    uint64_t attn_qkv_ds;
    uint64_t attn_q_norm;
    uint64_t attn_k_norm;
    uint64_t attn_out_qs;
    uint64_t attn_out_ds;
    uint64_t hc_ffn_norm;
    uint64_t hc_ffn_di_qs;
    uint64_t hc_ffn_di_ds;
    uint64_t hc_ffn_up_qs;
    uint64_t hc_ffn_up_ds;
    uint64_t router_f16;
    uint64_t sh_gate_qs;
    uint64_t sh_gate_ds;
    uint64_t sh_up_qs;
    uint64_t sh_up_ds;
    uint64_t sh_down_qs;
    uint64_t sh_down_ds;
    uint64_t exps_gate_qs;
    uint64_t exps_gate_ds;
    uint64_t exps_up_qs;
    uint64_t exps_up_ds;
    uint64_t exps_down_qs;
    uint64_t exps_down_ds;
    uint64_t hc_head_norm;
    uint64_t hc_head_down_qs;
    uint64_t hc_head_down_ds;
    uint64_t hc_head_up_qs;
    uint64_t hc_head_up_ds;
    // Runtime scratch & KV
    uint64_t eh_cat_q8;
    uint64_t eh_cat_d;
    uint64_t mtp_res_hc;
    uint64_t xn;
    uint64_t xn_q8;
    uint64_t xn_d;
    uint64_t hc_lo;
    uint64_t hc_inject;
    uint64_t hc_bar;
    uint64_t mixed;
    uint64_t mixed_f16;
    uint64_t mixed_q8;
    uint64_t mixed_d;
    uint64_t mixed_sum8;
    uint64_t branch;
    uint64_t q_full;
    uint64_t kv_k;
    uint64_t kv_v;
    uint64_t kv_page_tbl;
    uint64_t qsa_splitk;
    uint64_t attn_out;
    uint64_t attn_out_q8;
    uint64_t attn_out_d;
    uint64_t router_logits;
    uint64_t expert_ids;
    uint64_t expert_wts;
    uint64_t sh_gate;
    uint64_t moe_inter;
    uint64_t moe_inter_q8;
    uint64_t moe_inter_d;
    uint64_t sh_inter;
    uint64_t sh_inter_q8;
    uint64_t sh_inter_d;
    uint64_t ar_payload;
    uint64_t ar_flags;
    float    rms_eps;
    float    rope_theta;
};
