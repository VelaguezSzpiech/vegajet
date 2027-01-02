| Rank 0 symbol | Before | After | VGPR after |
|---|---:|---:|---:|
| `vj_ds41_engram` | 512 | 2 | 18 |
| `vj_ds41_engram_gather` | 512 | 0 | — |
| `vj_ds41_fp4_row_fast_m` | 32 | 32 | 13 |
| `vj_ds41_hc_post` | 80 | 80 | 16 |
| `vj_ds41_hc_pre` | 1 | 1 | 14 |
| `vj_ds41_hc_pre_fused` | 80 | 80 | 40 |
| `vj_ds41_idx_score_m` | 16 | 16 | 22 |
| `vj_ds41_idx_select_fast_m` | 16 | 16 | 27 |
| `vj_ds41_pool_m` | 4 | 4 | 23 |
| `vj_ds41_trunk_gemv_b` | 10752 | 0 | — |
| `vj_ds41_verify_csa_attn_m` | 80 | 80 | 40 |
| `vj_ds41_verify_rms` | 4 | 4 | 24 |
| `vj_ds41_verify_rms_pair` | 40 | 40 | 24 |
| `vj_ds41_verify_rope_ring_long_m` | 80 | 80 | 30 |
| `vj_ds41_verify_router_logits` | 40 | 40 | 32 |
| `vj_mla_olora_w4_v2` | 40 | 40 | 38 |
| `vj_prefill_gemm_q8_64x64_kernel` | 19 | 19 | 59 |
| `vj_prefill_moe_q3_combine` | 40 | 40 | 9 |
| `vj_prefill_moe_q3_dn8` | 40 | 40 | 51 |
| `vj_prefill_moe_q3_dns8` | 40 | 40 | 49 |
| `vj_prefill_moe_q3_gu8` | 40 | 40 | 55 |
| `vj_prefill_moe_q3_prep` | 40 | 40 | 13 |
| `vj_router_sqrtsf_topp_r3k6` | 40 | 40 | 15 |
| `vj_vm_batch_ar_kernel` | 80 | 80 | 25 |
| `vj_vm_gemm_q4_kernel` | 48 | 88 | 33 |
| `vj_vm_gemm_q8_kernel` | 0 | 1 | 30 |
| `vj_vm_gemm_w4a8_lds_kernel` | 80 | 81 | 51 |
| `vj_vm_quant_batch_kernel` | 44 | 46 | 21 |
| **Total** | **12,800** | **1,070** | |

### Outer dispatch groups

Owner is the plan launch entering emission. Ring groups include index and CSA packets; K7 groups include the down epilogue and AR. Role is the first role of that group, not necessarily every subpacket’s weight.

| Owner tag | First role | Symbol | Before | After |
|---|---|---|---:|---:|
| `csa_pool` | `attn_comp_norm.weight` | `vj_ds41_pool_m` | 4 | 4 |
| `csa_rope_ring_fused` | `-` | `vj_ds41_fp4_row_fast_m` | 32 | 32 |
| `csa_rope_ring_fused` | `-` | `vj_ds41_idx_score_m` | 16 | 16 |
| `csa_rope_ring_fused` | `-` | `vj_ds41_idx_select_fast_m` | 16 | 16 |
| `csa_rope_ring_fused` | `-` | `vj_ds41_verify_csa_attn_m` | 80 | 80 |
| `csa_rope_ring_fused` | `-` | `vj_ds41_verify_rope_ring_long_m` | 80 | 80 |
| `engram` | `engram_q.weight` | `vj_ds41_engram` | 512 | 2 |
| `engram_kv_gather` | `-` | `vj_ds41_engram_gather` | 512 | 0 |
| `hc_boundary_fused` | `-` | `vj_ds41_hc_post` | 40 | 40 |
| `hc_boundary_fused` | `-` | `vj_ds41_hc_pre_fused` | 40 | 40 |
| `hc_boundary_fused` | `-` | `vj_vm_batch_ar_kernel` | 40 | 40 |
| `hc_pre` | `-` | `vj_ds41_hc_pre` | 1 | 1 |
| `hc_pre_fused` | `-` | `vj_ds41_hc_pre_fused` | 40 | 40 |
| `k7_gu` | `-` | `vj_ds41_hc_post` | 40 | 40 |
| `k7_gu` | `-` | `vj_prefill_moe_q3_combine` | 40 | 40 |
| `k7_gu` | `-` | `vj_prefill_moe_q3_dn8` | 40 | 40 |
| `k7_gu` | `-` | `vj_prefill_moe_q3_dns8` | 40 | 40 |
| `k7_gu` | `-` | `vj_prefill_moe_q3_gu8` | 40 | 40 |
| `k7_gu` | `-` | `vj_prefill_moe_q3_prep` | 40 | 40 |
| `k7_gu` | `-` | `vj_vm_batch_ar_kernel` | 40 | 40 |
| `quant_f32` | `-` | `vj_vm_quant_batch_kernel` | 4 | 4 |
| `rms_quant` | `indexer.k_norm.weight` | `vj_ds41_verify_rms` | 4 | 4 |
| `rms_quant_pair` | `attn_q_a_norm.weight` | `vj_ds41_verify_rms_pair` | 40 | 40 |
| `router` | `exp_probs_b.bias` | `vj_router_sqrtsf_topp_r3k6` | 40 | 40 |
| `router_logits` | `ffn_gate_inp.weight` | `vj_ds41_verify_router_logits` | 40 | 40 |
| `trunk_gemv` | `attn_comp_gate.weight` | `vj_prefill_gemm_q8_64x64_kernel` | 3 | 3 |
| `trunk_gemv` | `attn_comp_kv.weight` | `vj_prefill_gemm_q8_64x64_kernel` | 4 | 4 |
| `trunk_gemv` | `attn_o_b.weight` | `vj_vm_gemm_q4_kernel` | 40 | 40 |
| `trunk_gemv` | `attn_o_b.weight` | `vj_vm_quant_batch_kernel` | 40 | 40 |
| `trunk_gemv` | `attn_q_b.weight` | `vj_ds41_trunk_gemv_b` | 10240 | 0 |
| `trunk_gemv` | `attn_q_b.weight` | `vj_vm_gemm_q4_kernel` | 0 | 40 |
| `trunk_gemv` | `engram_kv.weight` | `vj_ds41_trunk_gemv_b` | 512 | 0 |
| `trunk_gemv` | `engram_kv.weight` | `vj_vm_gemm_q8_kernel` | 0 | 1 |
| `trunk_gemv` | `engram_kv.weight` | `vj_vm_gemm_w4a8_lds_kernel` | 0 | 1 |
| `trunk_gemv` | `engram_kv.weight` | `vj_vm_quant_batch_kernel` | 0 | 2 |
| `trunk_gemv` | `indexer.attn_k.weight` | `vj_prefill_gemm_q8_64x64_kernel` | 4 | 4 |
| `trunk_gemv` | `indexer.attn_q_b.weight` | `vj_vm_gemm_q4_kernel` | 8 | 8 |
| `trunk_gemv` | `indexer.proj.weight` | `vj_prefill_gemm_q8_64x64_kernel` | 8 | 8 |
| `trunk_gemv_dual` | `attn_q_a.weight` | `vj_vm_gemm_w4a8_lds_kernel` | 80 | 80 |
| `wo_a` | `attn_o_a.weight` | `vj_mla_olora_w4_v2` | 40 | 40 |
