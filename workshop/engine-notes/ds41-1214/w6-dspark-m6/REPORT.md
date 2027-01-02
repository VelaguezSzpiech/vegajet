# REPORT -- 3-layer DSpark drafter + weight-major M=6 verifier + confidence truncation + sharded tropical argmax

Workspace: `/srv/dev-bulk/builds/vj-ds41-1214/w6-dspark-m6` (offline: CPU, `hipcc --offload-arch=gfx906` compile only; **no GPU, `/dev/kfd`, `gpuq` or `rocm-smi` was touched**; the
live Genesis tree and the reference directory were only read). Regenerate everything with `./run_all.sh`.

## 1. Deliverables

| item | file |
|---|---|
| architecture audit, exact footprint, per-step read bytes | `DSPARK_SPEC.md` |
| drafter kernels (Markov rank-256 projection, confidence early-exit chain, block attention) | `vj_dspark_markov_draft.hip` (+ `vj_dspark_common.h`) |
| verifier helpers (fp4 union GEMV, SwiGLU, lm_head GEMV, fused sharded tropical argmax, accept) | `vj_verify_tropical_argmax_tp3.hip` |
| gfx906 resource audit | `AUDIT.md`, `audit.json` |
| numpy reference + parity vs the real model.py | `dspark_ref.py`, `test_dspark_parity.py` |
| kernel sources executed on CPU (hip_emu) vs Python fixtures | `emu/`, `gen_fixtures.py` |
| byte accounting + roofline | `dspark_model.py`, this file |

### Scope: what is and is not in this module

Implemented and tested here: the DSpark-specific pieces (block attention core, Markov rank-256 chain with on-device confidence early-exit, 3-rank tropical argmax with
8 B/token mailbox, greedy accept + next-anchor hand-off) and the verifier-side helpers (fp4 union GEMV, SwiGLU, lm_head GEMV).
**Not implemented** (needed to run a complete 3-layer draft step; expected to reuse the existing Genesis kernels or to be written next): fp8 block-scaled dense GEMVs (`wq_a`, `wq_b`,
`wkv`, `wo_a/wo_b`, `main_proj`, shared expert), hyper-connection mixing + Sinkhorn (`hc_mixes`, `hc_pre/post`), the sqrtsoftplus top-k router with correction bias, RMSNorm / RoPE
elementwise kernels, ring seeding for multi-token acceptance, fp8 quant-dequant of kv / o, and the host-side launch graph. `vj_dspark_block_attn_*` and the Markov chain were
verified in isolation against the parity-checked Python functions, not as one fused draft step.

## 2. Correctness evidence

### 2.1 Reference parity (`test_dspark_parity.py`, torch-CPU)

The **real** `model.py` (`Transformer.forward_spec` with 3 `DSparkBlock`s, MoE, hyper-connections, Markov head, confidence head) is imported read-only on a tiny fixture
(dim 64, 4 heads, 3 layers, 8 experts top-3, block 5, window 8, vocab 96, rank 16) and compared with the independent numpy `dspark_ref.py`
over a 12-token prefill (wraps the window ring) and 4 draft steps. Stand-ins: the tilelang kernels `sparse_attn` / `hc_split_sinkhorn` are torch transcriptions of `kernel.py`,
`act_quant` is the identity, weights are fp32. Quantisation noise and the real 5120-wide shapes are therefore **not** covered.

```
PASS A0 prefill returns None (both)
PASS A1 draft token ids (block_size+1 incl. anchor) identical
PASS A2 logits incl. Markov bias match  max|d|=1.91e-06
PASS A3 confidence head matches  max|d|=2.86e-06
PASS A4 per-layer routed expert ids identical (3 layers x 5 tokens, top-3)
PASS B1 greedy speculative output == plain greedy (lossless)  39 verify steps for 40 tokens
PASS B2 confidence truncation stays lossless  verify widths M=[2]
PASS B3 verifier width M in [2, block_size+1] (full: M==6)
PASS B4 accept_greedy all accepted -> bonus token
PASS B5 accept_greedy first mismatch -> correction token
PASS B6 accept_greedy zero accepted still emits 1 token
PASS B7 noisy-oracle drafts: lossless with and without truncation
PASS B8 truncation narrows the verifier (mean M smaller) at modest tau cost  full: M=6.00 tau=3.85 | p_min=.65: M=4.05 tau=3.21
PASS C1 token mode stops at first p<0.65
PASS C2 min_keep floor -> M>=2
PASS C3 all confident -> keep 5 (M=6)
PASS C4 cumulative mode more aggressive
PASS C5 matches brute-force definition on 500 random vectors
PASS D1 sampled acceptance: first emitted token ~ target p (TV<0.01)  TV=0.0042
PASS E1 real vocab split 129280 -> 43094/43093/43093
PASS E2 sharded == np.argmax (M=6, V=129280)
PASS E3 wire payload = 8 B/token
PASS E4 winners placed on shard boundaries
PASS E5 ties resolve to lowest global id; -0.0==+0.0; NaN ordered below everything  [np.int64(10), np.int64(43093), np.int64(0), np.int64(99999)]
PASS E6 all-negative logits (sign-flip key path)
PASS E7 BAR0 bytes: fp32 logits / 8 B payload  517120 B -> 8 B = 64640x
T0 tropical words        : ok
T1 block attention case 0 : Dh=512 H=3 B=5 n_win=7  max|d|=9.54e-07
T1 block attention case 1 : Dh=512 H=2 B=5 n_win=128  max|d|=8.34e-07
T1 block attention case 2 : Dh=256 H=2 B=3 n_win=1  max|d|=2.38e-07
T2 markov chain x3 ranks : 32 distinct truncation behaviours (24 with early exit), bf16 + f16
T2b Gumbel-max sampling  : ok (3 ranks agree, pick == host argmax of same noise)
T2c peer-timeout         : status=0x1 ids[1]=0xdead (bounded, no hang)
T3 fp4 expert pipeline   : gate/up max|d|=3.05e-05  y max|d|=1.46e-03 (|y|max=23431.5)  routes=12 active=4
T3b fp4 odd rows/5 tokens: per-route mismatches=0 accumulate mismatches=0 (rows=71 cols=160)
T4a weight-major head GEMV: M=2/4/6 from DraftCtl, D=1032 (tail tile), rows 101/100/100 ok
T4b fused tropical argmax + accept: 20 cases x 3 ranks, 0 wrong (8 B/token mailbox only)
T4c verifier Gumbel-max  : ok

EMU PARITY: 3284 checks, 0 failures
PASS F  hip_emu kernel parity binary exit 0

ALL PASS
```

### 2.2 Kernel sources on CPU (`emu/test_kernels_emu.cpp`)

The actual `.hip` files are `#include`d into a g++ program through a small HIP emulation layer (one fiber per work-item, block/wave barriers, 3 emulated ranks with
shared mailbox arrays) and compared with fixtures written by the Python reference (`gen_fixtures.py`): block attention vs `block_attention_core` (the function the model.py
parity covers), Markov chain + truncation vs `markov_chain_ref` / `truncate_by_confidence`, fp4 expert pipeline vs a float64 model using the checkpoint's own `FP4_TABLE`
from `convert.py`, lm_head tropical + greedy accept vs `tropical_argmax_sharded` / `accept_greedy`. Mutation check: injecting an inverse-RoPE sign error, dropping the
`min_keep` clamp, swapping the fp4 nibble order or an off-by-one in the accept loop each produces test failures.

```
T0 tropical words        : ok
T1 block attention case 0 : Dh=512 H=3 B=5 n_win=7  max|d|=9.54e-07
T1 block attention case 1 : Dh=512 H=2 B=5 n_win=128  max|d|=8.34e-07
T1 block attention case 2 : Dh=256 H=2 B=3 n_win=1  max|d|=2.38e-07
T2 markov chain x3 ranks : 32 distinct truncation behaviours (24 with early exit), bf16 + f16
T2b Gumbel-max sampling  : ok (3 ranks agree, pick == host argmax of same noise)
T2c peer-timeout         : status=0x1 ids[1]=0xdead (bounded, no hang)
T3 fp4 expert pipeline   : gate/up max|d|=3.05e-05  y max|d|=1.46e-03 (|y|max=23431.5)  routes=12 active=4
T3b fp4 odd rows/5 tokens: per-route mismatches=0 accumulate mismatches=0 (rows=71 cols=160)
T4a weight-major head GEMV: M=2/4/6 from DraftCtl, D=1032 (tail tile), rows 101/100/100 ok
T4b fused tropical argmax + accept: 20 cases x 3 ranks, 0 wrong (8 B/token mailbox only)
T4c verifier Gumbel-max  : ok

EMU PARITY: 3284 checks, 0 failures
```

What this does **not** prove: memory ordering / coherence across GPUs, scheduling, occupancy or speed.

## 3. gfx906 compile + resource audit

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

Notes: forcing `__launch_bounds__(.., 4)` to reach <= 64 VGPRs on the two big GEMVs introduced scratch spills (16-24 B/lane), so the natural allocation (69-73 VGPRs,
3 waves/SIMD) is kept to honour the **0 scratch bytes** gate. The disassembly contains 64 `v_dot2_f32_f16` in the union GEMV (2 rows x 2 tokens x 16).

## 4. Roofline (3x MI50, bandwidth model -- not a measurement)

**Calibration (all from the Genesis tree on this rig, none measured on DeepSeek-V4.1):** warm HBM2 read **841.4 GB/s per card** (peak stream 955.4),
BAR0 all-reduce `t = 2.5 us + bytes / 8.7 GB/s` (fit in `ds-m6-verify-superopt/SUMMARY.md` section 0, fp16 wire, 2 per layer),
dispatch gaps 19.0 us/layer. Per step: `t = bytes / (3 x 841.4 GB/s) + 80 x t_AR(M) + 40 x 19 us`. Weights stream once per step regardless of M
(weight-major); only the routed-expert **union** grows with M: `U(M) = 384 (1 - (1 - 6/384)^M)`.

**Main-model verifier cost per step** (40 layers, fp8 attention/shared + fp4 experts + bf16 wo_a/lm_head; compressor, indexer, engram and KV traffic are **not** modelled, which
flatters both columns equally):

| M | unique experts/layer (rho=0) | (rho=0.35) | HBM read GB | mem ms | AR ms | gaps ms | verify ms (rho=0) | verify ms (rho=0.35) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 6.0 | 6.0 | 13.98 | 5.54 | 0.29 | 0.76 | **6.59** | 6.59 |
| 2 | 11.9 | 9.8 | 18.42 | 7.30 | 0.39 | 0.76 | **8.45** | 7.83 |
| 3 | 17.7 | 13.6 | 22.79 | 9.03 | 0.48 | 0.76 | **10.27** | 9.05 |
| 4 | 23.4 | 17.3 | 27.10 | 10.73 | 0.58 | 0.76 | **12.07** | 10.25 |
| 5 | 29.1 | 21.0 | 31.33 | 12.41 | 0.67 | 0.76 | **13.84** | 11.44 |
| 6 | 34.6 | 24.6 | 35.50 | 14.07 | 0.76 | 0.76 | **15.59** | 12.61 |

**DSpark drafter step** (3 layers, 5 rows, shared lm_head, rho=0): `1.42 ms` (3.14 GB; mem 1.25 + AR 0.07 + launch gaps 0.10).
Early exit shortens it:

| Markov steps executed | draft ms | HBM read GB |
|:--|--:|--:|
| 1 | 1.261 | 2.88 |
| 2 | 1.301 | 2.95 |
| 3 | 1.340 | 3.01 |
| 4 | 1.380 | 3.08 |
| 5 | 1.420 | 3.14 |

Raw baseline: M=1 target step = **6.59 ms = 152 tok/s** (13.98 GB read; mem 5.54 + AR 0.29 + gaps 0.76).
`tau` = tokens emitted per verify step (accepted drafts + 1), ceiling 6. The truncated columns model per-position acceptance `p_i ~ Beta(4a, 4(1-a))` with a calibrated confidence head
(assumption) and `a` solved so that the *untruncated* tau equals the row label; tau' is what remains after truncation at `p_min = 0.65`.

### Routing independent/uniform (rho = 0) -- pessimistic baseline

| tau (untruncated) | M=1 raw tok/s | M=6 DSpark ms/step | M=6 DSpark tok/s | speedup | p_min=0.65: tau' | mean M | ms/step | tok/s | speedup | expert-bound speedup |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 2.5 | 152 | 17.01 | 147 | **0.97x** | 1.88 | 2.45 | 10.54 | 178 | **1.17x** | 0.43x |
| 3.0 | 152 | 17.01 | 176 | **1.16x** | 2.30 | 3.01 | 11.56 | 199 | **1.31x** | 0.52x |
| 3.5 | 152 | 17.01 | 206 | **1.36x** | 2.83 | 3.68 | 12.79 | 222 | **1.46x** | 0.61x |
| 4.0 | 152 | 17.01 | 235 | **1.55x** | 3.44 | 4.36 | 14.02 | 246 | **1.62x** | 0.69x |
| 4.5 | 152 | 17.01 | 265 | **1.74x** | 4.10 | 4.96 | 15.11 | 271 | **1.79x** | 0.78x |

### Routing correlation rho = 0.35 (unique experts shrink by 35 % of the way to perfect overlap)

| tau (untruncated) | M=1 raw tok/s | M=6 DSpark ms/step | M=6 DSpark tok/s | speedup | p_min=0.65: tau' | mean M | ms/step | tok/s | speedup | expert-bound speedup |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 2.5 | 152 | 13.94 | 179 | **1.18x** | 1.88 | 2.45 | 9.57 | 196 | **1.29x** | 0.61x |
| 3.0 | 152 | 13.94 | 215 | **1.42x** | 2.30 | 3.01 | 10.25 | 224 | **1.48x** | 0.73x |
| 3.5 | 152 | 13.94 | 251 | **1.66x** | 2.83 | 3.68 | 11.09 | 256 | **1.69x** | 0.85x |
| 4.0 | 152 | 13.94 | 287 | **1.89x** | 3.44 | 4.36 | 11.92 | 289 | **1.90x** | 0.98x |
| 4.5 | 152 | 13.94 | 323 | **2.13x** | 4.10 | 4.96 | 12.66 | 324 | **2.13x** | 1.10x |

### rho = 0.6

| tau (untruncated) | M=1 raw tok/s | M=6 DSpark ms/step | M=6 DSpark tok/s | speedup | p_min=0.65: tau' | mean M | ms/step | tok/s | speedup | expert-bound speedup |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 2.5 | 152 | 11.74 | 213 | **1.40x** | 1.88 | 2.45 | 8.87 | 212 | **1.40x** | 0.86x |
| 3.0 | 152 | 11.74 | 255 | **1.68x** | 2.30 | 3.01 | 9.32 | 247 | **1.63x** | 1.03x |
| 3.5 | 152 | 11.74 | 298 | **1.96x** | 2.83 | 3.68 | 9.87 | 287 | **1.89x** | 1.20x |
| 4.0 | 152 | 11.74 | 341 | **2.25x** | 3.44 | 4.36 | 10.42 | 331 | **2.18x** | 1.38x |
| 4.5 | 152 | 11.74 | 383 | **2.53x** | 4.10 | 4.96 | 10.90 | 376 | **2.48x** | 1.55x |

Break-even tau (untruncated M=6 vs raw M=1): **2.58** (rho 0), **2.11** (rho 0.35), **1.78** (rho 0.6).

"expert-bound speedup" = `tau x U(1)/U(6)`: the gain if the routed experts, not the whole model, were the bottleneck (e.g. paged from host/NVMe): with uniform routing
it stays **below 1 for every tau <= 4.5** because six tokens touch 34.6 experts per layer instead of 6.

### How to read this honestly

1. At rho = 0 the M=6 verify costs 2.37x an M=1 step; speculative decoding only pays above tau ~ 2.6. Truncation helps most at low tau
   (it trims verifier width), and costs ~0.4-0.7 tau at high tau; at tau >= 4.5 it is a wash.
2. The 3.14 GB drafter step is dominated by the **shared lm_head** (1.32 GB, 42 %) and the routed-expert union (0.81 GB). Skipping the Markov tail saves only 66 MB per step; the
   large lever left is the lm_head read for rows that will be truncated anyway (not possible while confidence depends on the sampled Markov token), or a restricted-vocabulary draft head.
3. The total checkpoint is 510.3 GB (the 40 x 384 routed experts of the target alone are 289 GB of fp4); it cannot be HBM-resident on 3 cards. The HBM-roofline above is valid only for the **hot working set**; whatever
   expert paging Genesis uses for the target model dominates and then the "expert-bound" column is the relevant one. This module's own 8.03 GB footprint is resident either way.
4. Missing from the model: compressor/indexer/engram/KV-read traffic of the target, EP load imbalance, the ring-seeding step for multi-token acceptance, fp8 act-quant work,
   PCIe contention. Treat the absolute tok/s as an upper bound on this stack and the **ratios** as the useful output.

## 5. Open items / risks

* Kernels have never executed on a GPU: cross-GPU coherence of the mailbox (system-scope atomics + `__threadfence`), the last-block-done pattern across CUs, and real occupancy/bandwidth are untested.
* Confidence semantics are assumed; `mtp.*` dtypes are inferred (shards absent); mutation tests cover the logic, not the numerics of fp8 act-quant (identity in fixtures).
* `vj_wm_union_gemv_fp4_m6` uses fp16 activations; Genesis kernels use fp32/int8. Numerics vs the fp8-activation reference path are not characterised.
* Integration into the Genesis kernel manifest / hsaco gate (`hsaco_gates.txt`, `-mllvm -disable-machine-licm`, VGPR <= 64 for `tiled`) was **not** done -- the two big GEMVs exceed 64 VGPRs and would need a waiver or a re-tile.
