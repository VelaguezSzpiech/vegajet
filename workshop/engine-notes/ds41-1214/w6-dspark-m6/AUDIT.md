# gfx906 resource audit (compile-only, `hipcc --offload-arch=gfx906 -O3`)

Source: `-Rpass-analysis=kernel-resource-usage` + `llvm-objdump -d --mcpu=gfx906`. Nothing was executed on a GPU.

| object | kernel | VGPR | SGPR | LDS B | scratch B/lane | spills v/s | waves/SIMD | `.text` B |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| vj_dspark_markov_draft | `vj_dspark_markov_init_bf16` | 19 | 36 | 16 | 0 | 0/0 | 10 | 14304 |
| vj_dspark_markov_draft | `vj_dspark_markov_init_f16` | 19 | 36 | 16 | 0 | 0/0 | 10 | 14304 |
| vj_dspark_markov_draft | `vj_dspark_markov_step_bf16` | 47 | 52 | 4136 | 0 | 0/0 | 5 | 14304 |
| vj_dspark_markov_draft | `vj_dspark_markov_step_f16` | 43 | 52 | 4136 | 0 | 0/0 | 5 | 14304 |
| vj_dspark_markov_draft | `vj_dspark_markov_resolve_bf16` | 19 | 34 | 0 | 0 | 0/0 | 10 | 14304 |
| vj_dspark_markov_draft | `vj_dspark_markov_resolve_f16` | 19 | 34 | 0 | 0 | 0/0 | 10 | 14304 |
| vj_dspark_markov_draft | `vj_dspark_block_attn_dh512` | 33 | 32 | 0 | 0 | 0/0 | 7 | 14304 |
| vj_dspark_markov_draft | `vj_dspark_block_attn_dh256` | 23 | 32 | 0 | 0 | 0/0 | 10 | 14304 |
| vj_verify_tropical_argmax_tp3 | `vj_wm_union_gemv_fp4_m6` | 69 | 56 | 1024 | 0 | 0/0 | 3 | 25608 |
| vj_verify_tropical_argmax_tp3 | `vj_wm_swiglu_route` | 11 | 12 | 0 | 0 | 0/0 | 10 | 25608 |
| vj_verify_tropical_argmax_tp3 | `vj_wm_head_gemv_bf16_m6` | 73 | 42 | 12288 | 0 | 0/0 | 3 | 25608 |
| vj_verify_tropical_argmax_tp3 | `vj_verify_lmhead_tropical_bf16_m6` | 72 | 58 | 12488 | 0 | 0/0 | 3 | 25608 |
| vj_verify_tropical_argmax_tp3 | `vj_verify_resolve_accept` | 8 | 44 | 144 | 0 | 0/0 | 10 | 25608 |

scratch_* instructions: vj_dspark_markov_draft=0, vj_verify_tropical_argmax_tp3=0
v_dot2_f32_f16 present: vj_dspark_markov_draft=0, vj_verify_tropical_argmax_tp3=64

**GATE PASS: 0 scratch bytes, 0 spills, 0 scratch instructions on all kernels**
