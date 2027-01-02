# w18-vm-lower-ds41 — Unified DS41 engine & harness report

All work CPU-only. No GPU, `/dev/kfd`, `gpuq` or `rocm-smi` was touched; `$EXP/src` and `vj-models-prep` were not edited. Compile-only `hipcc --offload-arch=gfx906` for the HSACO gate.

## 1. Status summary

| Item | Result |
|---|---|
| Build `ninja -j12 vegajet vj_fp8_pack vj_vm_plan_probe` (+ full `ninja`) | OK (full: 0 failed) |
| Dry-lower `ds41-realslice` (layers 0, 2–9) | **9/9 lowered, 0 generic fallbacks, 0 bad descriptors** |
| Dry-lower `ds41-mini13` (10 backbone + 3 DSpark) | **13/13 lowered (10/10 + 3/3), 0 fallbacks, 0 bad** |
| Dry-lower full 40L + 3 DSpark | 43/43 lowered, 0 fallbacks, 0 bad |
| Loader name map | 96,085/96,085 tensors classified, 0 unknown (266 vision/aligner); 47,589/47,589 `.scale` companions resolve |
| HSACO split gate (compile-only) | 34/34 (17 objects x therock, rocm641); max .text 24,036 B, max VGPR 63, 0 spill/scratch |
| ctest | **360 / 367 pass**, 4 skipped, 7 failed (see §4) |
| privacy_audit | PASS rc=0 (working tree only; history scan skipped, baseline commit absent from this clone) |
| Numeric parity | **NOT possible**: no numeric DS41 engine exists (see §6) |

## 2. Honest definitions (read before trusting "0 fallbacks")

* **generic fallback** = an op in the plan with no annotation / no opcode mapping. 0 everywhere.
* **kernel-capability gap** = the op maps to a VM kernel that has no opcode/semantics for it. These are listed in `TokenPlan::missing` (Ling precedent, no new `vm::Flag` bits) and are NOT counted as fallbacks. They are real work not yet done:
  1. mHC Sinkhorn residual mixing (43 layers); HcReduce/HcPost implement independent-mix iHC only.
  2. sqrtsoftplus router with bias_vl, norm_topk_prob, scale 1.5 (43 layers); MoeRouterTopK has softmax and sigmoid only.
  3. grouped block-diagonal wo_a, o_groups=8 (43 layers).
  4. two-level candidate selection (layers 20, 24, 28, 32, 36).
  5. `vj_vm_mla_block` / `vj_vm_index_block` have no GemvQ4Dot8 (opcode 7), so the W4 attention trunk has no VM kernel yet.
* **straight coverage** (w13 `straight_coverage_report`): 0/43 layers straight, all 7 MLA shapes FALLBACK (engine ships no MLA straight program). w13 warns +2,200 to +3,400 us/tok for generic fallback; the sim numbers below do not include that penalty.
* **fit unverified** (lowered but not numerically validated): KPoolGate vs DS41 compressor, LatentAttention with V=K and inverse RoPE, Engram (HY4 form vs q·k gate), complex-YaRN RoPE + FP8/FP4 KV quant, FP8_BLOCK trunk via Q8 repack (+6% bytes).

## 3. Dry-lower output (exact)

Commands (`$WORK/build-cpu`, model = w16 real fixture):
```
vegajet plan <fixture> --plan-only --slice realslice
vegajet plan <fixture> --plan-only --slice mini13
vegajet plan <fixture> --plan-only            # full 40L + 3 DSpark
vj_vm_plan_probe <fixture> --ds41 --slice realslice   # same engine, same result
```
Raw files: `reports/dry_realslice.txt`, `reports/dry_mini13.txt`, `reports/dry_full40.txt`; plan JSON (schema `ds41-plan/1`): `reports/plan_*.json`.

### 3.1 ds41-realslice
```
loader name map: 96085 tensors, 96085 classified (266 vision/aligner), 0 unknown; 47589 / 47589 .scale companions resolve to a weight
DS41 dry-lower: model /srv/dev-bulk/builds/vj-ds41-1214/w16-step0-p0-fixes/real-fixture, recipe b-trunk-w4, TP=3, kept experts 160
  ----------------------------------------------------------------------------------------------------------------
  layer class                rat  idx  eng launch   fb  bad |  attn MB   idx MB   cmp MB   rtr MB routed MB |  total MB  rank0 MB
   0    window-only            0    -    -     2    0    0 |    89.96     0.00     0.00     1.64    75.20 |    190.66     76.04
   2    ratio-2 kv-source      2  yes    -     4    0    0 |    89.96     3.19     5.57     1.64    75.20 |    199.43     84.80
   3    ratio-2 non-source     2    -    -     2    0    0 |    89.96     0.00     0.00     1.64    75.20 |    190.66     76.04
   4    ratio-2 non-source     2    -    -     2    0    0 |    89.96     0.00     0.00     1.64    75.20 |    190.66     76.04
   5    ratio-2 non-source     2    -    -     2    0    0 |    89.96     0.00     0.00     1.64    75.20 |    190.66     76.04
   6    ratio-2 non-source     2    -    -     2    0    0 |    89.96     0.00     0.00     1.64    75.20 |    190.66     76.04
   7    ratio-2 non-source     2    -    -     2    0    0 |    89.96     0.00     0.00     1.64    75.20 |    190.66     76.04
   8    ratio-2 kv-source      2  yes    -     4    0    0 |    89.96     3.19     5.57     1.64    75.20 |    199.43     84.80
   9    ratio-2 non-source     2    -    -     2    0    0 |    89.96     0.00     0.00     1.64    75.20 |    190.66     76.04
  head: 1 launch(es), 703.293 MB, rank0 234.438 MB;  DSpark extras (main_proj + markov/confidence heads): 0 MB
  LOWERED: 9/9 backbone layers; 0/0 DSpark blocks | generic fallbacks 0 | bad descriptors 0
  per-token active bytes: 2436.789 MB whole model (selected layers + head), critical rank0 936.293 MB (0.9363 GB)
  w13 validate_config: ok
  straight coverage rank0: mla 0/43 layers straight (7 program shapes, 0 registered); ffn pre/post not evaluated here
  window-only [0,1] 0/2 FALLBACK
WARNING: generic fallback for window-only (layers 0,1): risk +2,200 to +3,400 us/tok (checklist item 3)
  ratio-2 non-source [3,4,5,6,7,9,10,11,12,13,15,16,17,18,19] 0/15 FALLBACK
WARNING: generic fallback for ratio-2 non-source (layers 3,4,5,6,7,9,10,11,12,13,15,16,17,18,19): risk +2,200 to +3,400 us/tok (checklist item 3)
  ratio-2 kv-source [2,8,14] 0/3 FALLBACK
WARNING: generic fallback for ratio-2 kv-source (layers 2,8,14): risk +2,200 to +3,400 us/tok (checklist item 3)
  ratio-1 kv+index [20] 0/1 FALLBACK
WARNING: generic fallback for ratio-1 kv+index (layers 20): risk +2,200 to +3,400 us/tok (checklist item 3)
  ratio-1 non-source [21,22,23,25,26,27,29,30,31,33,34,35,37,38,39] 0/15 FALLBACK
WARNING: generic fallback for ratio-1 non-source (layers 21,22,23,25,26,27,29,30,31,33,34,35,37,38,39): risk +2,200 to +3,400 us/tok (checklist item 3)
  ratio-1 index-only [24,28,32,36] 0/4 FALLBACK
WARNING: generic fallback for ratio-1 index-only (layers 24,28,32,36): risk +2,200 to +3,400 us/tok (checklist item 3)
  dspark-mtp window [40,41,42] 0/3 FALLBACK
WARNING: generic fallback for dspark-mtp window (layers 40,41,42): risk +2,200 to +3,400 us/tok (checklist item 3)
  kernel-capability gaps (TokenPlan::missing, NOT counted as fallbacks):
    - vj_vm_mla_block has no VM opcode 7 [18 layer(s)]
    - mHC Sinkhorn residual mixing (hc_sinkhorn_iters=20 doubly-stochastic comb): HcReduce / HcPost implement the independent-mix iHC only [9 layer(s)]
    - sqrtsoftplus router with noaux_tc bias / bias_vl, norm_topk_prob and routed_scaling_factor 1.5: MoeRouterTopK honours softmax and SigmoidRouter only [9 layer(s)]
    - grouped (block-diagonal over o_groups=8) wo_a projection: GemvQ8Dp4a / GemvQ4Dot8 are single dense GEMVs [9 layer(s)]
    - vj_vm_index_block has no VM opcode 7 [2 layer(s)]
  opcode fit not yet verified numerically:
    - KPoolGate is the HY4 gated pool (softmax(gate + ape) . value); the DS41 Compressor pools `ratio` tokens with a learned softmax gate and no ape (ratio 1 = plain projection + norm)
    - LatentAttention absorbs a per-head v_b; DS41 attends over the shared latent itself (V = K), adds attn_sink and applies an inverse RoPE to the output
    - EngramRows/Gate/Delta are the HY4 form (lookup_norm, pre_gamma, hc_scale); DS41 Engram gates with q_weight * k_weight and copysign(sqrt|dot|), values from wkv
    - QkNormRopeKv: DS41 RoPE is adjacent-pair complex with YaRN (core/vj_rope_complex_yarn.hpp); window KV is stored FP8 (E4M3), compressed KV FP4-act-quant (16 / E4M3)
    - FP8_BLOCK trunk tensors (wq_a, wkv, wo_a, compressor) run as GemvQ8Dp4a: needs the load-time FP8 -> Q8 repack (+6% bytes) or an FP8-block GEMV
```

### 3.2 ds41-mini13
```
loader name map: 96085 tensors, 96085 classified (266 vision/aligner), 0 unknown; 47589 / 47589 .scale companions resolve to a weight
DS41 dry-lower: model /srv/dev-bulk/builds/vj-ds41-1214/w16-step0-p0-fixes/real-fixture, recipe b-trunk-w4, TP=3, kept experts 160
  ----------------------------------------------------------------------------------------------------------------
  layer class                rat  idx  eng launch   fb  bad |  attn MB   idx MB   cmp MB   rtr MB routed MB |  total MB  rank0 MB
   0    window-only            0    -    -     2    0    0 |    89.96     0.00     0.00     1.64    75.20 |    190.66     76.04
   1    window-only            0    -  yes     3    0    0 |    89.96     0.00     0.00     1.64    75.20 |    348.19    233.56
   2    ratio-2 kv-source      2  yes    -     4    0    0 |    89.96     3.19     5.57     1.64    75.20 |    199.43     84.80
   3    ratio-2 non-source     2    -    -     2    0    0 |    89.96     0.00     0.00     1.64    75.20 |    190.66     76.04
   14   ratio-2 kv-source      2  yes  yes     5    0    0 |    89.96     3.19     5.57     1.64    75.20 |    356.96    242.33
   19   ratio-2 non-source     2    -    -     2    0    0 |    89.96     0.00     0.00     1.64    75.20 |    190.66     76.04
   20   ratio-1 kv+index       1  yes    -     4    0    0 |    89.96     3.19     2.79     1.64    75.20 |    196.64     82.02
   21   ratio-1 non-source     1    -    -     2    0    0 |    89.96     0.00     0.00     1.64    75.20 |    190.66     76.04
   24   ratio-1 index-only     1  yes    -     4    0    0 |    89.96     3.12     0.00     1.64    75.20 |    193.79     79.16
   39   ratio-1 non-source     1    -    -     2    0    0 |    89.96     0.00     0.00     1.64    75.20 |    190.66     76.04
  m0    dspark-mtp window      0    -    -     2    0    0 |    89.96     0.00     0.00     1.31    37.60 |    152.73     63.17
  m1    dspark-mtp window      0    -    -     2    0    0 |    89.96     0.00     0.00     1.31    37.60 |    152.73     63.17
  m2    dspark-mtp window      0    -    -     2    0    0 |    89.96     0.00     0.00     1.31    37.60 |    152.73     63.17
  head: 1 launch(es), 703.293 MB, rank0 234.438 MB;  DSpark extras (main_proj + markov/confidence heads): 144.943 MB
  LOWERED: 10/10 backbone layers; 3/3 DSpark blocks | generic fallbacks 0 | bad descriptors 0
  per-token active bytes: 2951.612 MB whole model (selected layers + head), critical rank0 1336.489 MB (1.3365 GB)
  w13 validate_config: ok
  straight coverage rank0: mla 0/43 layers straight (7 program shapes, 0 registered); ffn pre/post not evaluated here
  window-only [0,1] 0/2 FALLBACK
WARNING: generic fallback for window-only (layers 0,1): risk +2,200 to +3,400 us/tok (checklist item 3)
  ratio-2 non-source [3,4,5,6,7,9,10,11,12,13,15,16,17,18,19] 0/15 FALLBACK
WARNING: generic fallback for ratio-2 non-source (layers 3,4,5,6,7,9,10,11,12,13,15,16,17,18,19): risk +2,200 to +3,400 us/tok (checklist item 3)
  ratio-2 kv-source [2,8,14] 0/3 FALLBACK
WARNING: generic fallback for ratio-2 kv-source (layers 2,8,14): risk +2,200 to +3,400 us/tok (checklist item 3)
  ratio-1 kv+index [20] 0/1 FALLBACK
WARNING: generic fallback for ratio-1 kv+index (layers 20): risk +2,200 to +3,400 us/tok (checklist item 3)
  ratio-1 non-source [21,22,23,25,26,27,29,30,31,33,34,35,37,38,39] 0/15 FALLBACK
WARNING: generic fallback for ratio-1 non-source (layers 21,22,23,25,26,27,29,30,31,33,34,35,37,38,39): risk +2,200 to +3,400 us/tok (checklist item 3)
  ratio-1 index-only [24,28,32,36] 0/4 FALLBACK
WARNING: generic fallback for ratio-1 index-only (layers 24,28,32,36): risk +2,200 to +3,400 us/tok (checklist item 3)
  dspark-mtp window [40,41,42] 0/3 FALLBACK
WARNING: generic fallback for dspark-mtp window (layers 40,41,42): risk +2,200 to +3,400 us/tok (checklist item 3)
  kernel-capability gaps (TokenPlan::missing, NOT counted as fallbacks):
    - vj_vm_mla_block has no VM opcode 7 [26 layer(s)]
    - mHC Sinkhorn residual mixing (hc_sinkhorn_iters=20 doubly-stochastic comb): HcReduce / HcPost implement the independent-mix iHC only [13 layer(s)]
    - sqrtsoftplus router with noaux_tc bias / bias_vl, norm_topk_prob and routed_scaling_factor 1.5: MoeRouterTopK honours softmax and SigmoidRouter only [13 layer(s)]
    - grouped (block-diagonal over o_groups=8) wo_a projection: GemvQ8Dp4a / GemvQ4Dot8 are single dense GEMVs [13 layer(s)]
    - vj_vm_index_block has no VM opcode 7 [4 layer(s)]
    - two-level candidate selection (candidate_source_layer_id: blocks of 8, top-2048, then index_topk 512): IndexerTopK is single-level [2 layer(s)]
  opcode fit not yet verified numerically:
    - KPoolGate is the HY4 gated pool (softmax(gate + ape) . value); the DS41 Compressor pools `ratio` tokens with a learned softmax gate and no ape (ratio 1 = plain projection + norm)
    - LatentAttention absorbs a per-head v_b; DS41 attends over the shared latent itself (V = K), adds attn_sink and applies an inverse RoPE to the output
    - EngramRows/Gate/Delta are the HY4 form (lookup_norm, pre_gamma, hc_scale); DS41 Engram gates with q_weight * k_weight and copysign(sqrt|dot|), values from wkv
    - QkNormRopeKv: DS41 RoPE is adjacent-pair complex with YaRN (core/vj_rope_complex_yarn.hpp); window KV is stored FP8 (E4M3), compressed KV FP4-act-quant (16 / E4M3)
    - FP8_BLOCK trunk tensors (wq_a, wkv, wo_a, compressor) run as GemvQ8Dp4a: needs the load-time FP8 -> Q8 repack (+6% bytes) or an FP8-block GEMV
```

### 3.3 Full 40L (summary lines; full text in reports/dry_full40.txt)
```
  LOWERED: 40/40 backbone layers; 3/3 DSpark blocks | generic fallbacks 0 | bad descriptors 0
  per-token active bytes: 8689.635 MB whole model (selected layers + head), critical rank0 3635.709 MB (3.6357 GB)
  w13 validate_config: ok
  straight coverage rank0: mla 0/43 layers straight (7 program shapes, 0 registered); ffn pre/post not evaluated here
```

## 4. ctest and privacy_audit

`ctest -j6` in `build-cpu`: **98% passed, 7 failed of 367** (log `ctest_full.log`). New tests `test_ds41_names`, `test_vm_lower_ds41` and the ported w16/w13 tests pass. `test_hsaco_manifest` was updated: its pin (63 entries) was already stale against `$EXP` (which registers 70); it now checks the pinned 63 field-for-field as a subset and pins the 17 new `ds41_step0` entries by lane count.

Failures (7): `test_model_blueprints` (expects absolute dir env), `test_tools` (import error `test_tools_fr_spec_table`), `test_cli_reference` (doc/code env-var list), `test_interp_dense_qwen3` (vminterp region overrun in FlashDecodeGqa), `test_offline_ref_hy4_tp3` (G1–G3 gap inventory), `test_universal_e2e` (zero-width K slice), `test_vm_layer_program` (host/kernel opcode-set mismatch). None touches files I changed (my diff vs `$EXP` is limited to plan/rig_planner/layer_plan/op_desc/CMake/manifest/hsaco_gates). I judge them pre-existing, **but I did not run an untouched `$EXP` baseline ctest** (no `$EXP` test binaries are built), so this is unverified. w16 recorded `test_tools`, `test_cli_reference`, `test_interp_dense_qwen3`, `test_universal_e2e` as baseline failures.

`bash tools/privacy_audit.sh` → `PRIVACY AUDIT: PASS`, rc=0 (`privacy_audit.log`). Git-history scan skipped (baseline commit not in this clone, same as w16).

## 5. Harness (`ds41_harness.py`)

`python3 -I ds41_harness.py --self-test` → SELF-TEST PASS. Modes `plan`, `parity`, `bench`. Outputs: `reports/harness_plan_realslice.txt`, `reports/harness_plan_full40.txt`. `plan` mode exits 1 while any kernel gap is in `missing` (deliberate: the plan is not launchable).

### 5.1 `--mode plan` on the full 40L model
```
  from lowered plan: 99 launches/token, rank-0 active 3.6357 GB (routed 1.2586 + other 2.3771), chunk weights 33.59 GB

    L class  cr idx eng launch  attn MB routed MB shared MB  total MB  rank MB fb bad
    0 window-only  0   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
    1 window-only  0   0   1      3    89.96     75.20     19.91    348.19   233.56  0   0
    2 ratio-2 kv-source  2   1   0      4    89.96     75.20     19.91    199.43    84.80  0   0
    3 ratio-2 non-source  2   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
    4 ratio-2 non-source  2   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
    5 ratio-2 non-source  2   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
    6 ratio-2 non-source  2   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
    7 ratio-2 non-source  2   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
    8 ratio-2 kv-source  2   1   0      4    89.96     75.20     19.91    199.43    84.80  0   0
    9 ratio-2 non-source  2   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   10 ratio-2 non-source  2   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   11 ratio-2 non-source  2   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   12 ratio-2 non-source  2   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   13 ratio-2 non-source  2   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   14 ratio-2 kv-source  2   1   1      5    89.96     75.20     19.91    356.96   242.33  0   0
   15 ratio-2 non-source  2   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   16 ratio-2 non-source  2   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   17 ratio-2 non-source  2   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   18 ratio-2 non-source  2   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   19 ratio-2 non-source  2   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   20 ratio-1 kv+index  1   1   0      4    89.96     75.20     19.91    196.64    82.02  0   0
   21 ratio-1 non-source  1   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   22 ratio-1 non-source  1   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   23 ratio-1 non-source  1   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   24 ratio-1 index-only  1   1   0      4    89.96     75.20     19.91    193.79    79.16  0   0
   25 ratio-1 non-source  1   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   26 ratio-1 non-source  1   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   27 ratio-1 non-source  1   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   28 ratio-1 index-only  1   1   0      4    89.96     75.20     19.91    193.79    79.16  0   0
   29 ratio-1 non-source  1   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   30 ratio-1 non-source  1   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   31 ratio-1 non-source  1   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   32 ratio-1 index-only  1   1   0      4    89.96     75.20     19.91    193.79    79.16  0   0
   33 ratio-1 non-source  1   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   34 ratio-1 non-source  1   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   35 ratio-1 non-source  1   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   36 ratio-1 index-only  1   1   0      4    89.96     75.20     19.91    193.79    79.16  0   0
   37 ratio-1 non-source  1   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   38 ratio-1 non-source  1   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0
   39 ratio-1 non-source  1   0   0      2    89.96     75.20     19.91    190.66    76.04  0   0

  DECODE / DSPARK (silicon-calibrated)
  DECODE M=1 (Gen2 regime, plan bytes)          :   96.4 tok/s (10.37 ms)
  DECODE M=1 (PW24 regime)                      :  111.8 tok/s (8.95 ms)
  DSPARK M=6 (Gen2) tau 3.5/4.0/4.5 :  153.0 /  174.8 /  196.7 tok/s (step 22.88 ms)
  DSPARK M=6 (PW24) tau 3.5/4.0/4.5 :  182.1 /  208.1 /  234.2 tok/s (step 19.22 ms)

  PREFILL scenario                         |  TTFT (ms) | Eff. Prefill
  ----------------------------------------------------------------------
  pp512   unbatched (no VJ_FAST_PREFILL)   |     5309.1 |       96 tok/s
  pp512   FULL STACK (cold)                |      303.8 |     1686 tok/s
  pp2048  FULL STACK (cold)                |     1212.3 |     1689 tok/s
  pp8192  FULL STACK (cold)                |     4846.6 |     1690 tok/s
  pp32768 FULL STACK (cold 32K)            |    19383.6 |     1691 tok/s
  pp32768 FULL STACK + 90% Radix hit       |     1941.2 |    16880 tok/s

  SELF-CHECK vs calibrated_ds41_sim.py hardcoded totals
    rank-0 GB/token : plan 3.6357 | sim(trunk-w4) 3.1038 | sim(verbatim) 3.8382 | delta vs trunk-w4 +0.5319 GB (+17.1%)
    M=1 Gen2 ms     : plan 10.37 | sim 8.79 | delta +1.58 ms
    M=6 Gen2 step   : plan 22.88 | sim 20.21 | delta +2.67 ms
    launches        : plan 99 | sim assumes ~80
```

### 5.2 `--mode plan` on ds41-realslice (decode/prefill part)
```
  from lowered plan: 23 launches/token, rank-0 active 0.9363 GB (routed 0.2601 + other 0.6762), chunk weights 7.13 GB

    L class  cr idx eng launch  attn MB routed MB shared MB  total MB  rank MB fb bad

  DECODE / DSPARK (silicon-calibrated)
  DECODE M=1 (Gen2 regime, plan bytes)          :  328.8 tok/s (3.04 ms)
  DECODE M=1 (PW24 regime)                      :  381.9 tok/s (2.62 ms)
  DSPARK M=6 (Gen2) tau 3.5/4.0/4.5 :  396.0 /  452.6 /  509.2 tok/s (step 8.84 ms)
  DSPARK M=6 (PW24) tau 3.5/4.0/4.5 :  540.4 /  617.6 /  694.8 tok/s (step 6.48 ms)

  PREFILL scenario                         |  TTFT (ms) | Eff. Prefill
  ----------------------------------------------------------------------
  pp512   unbatched (no VJ_FAST_PREFILL)   |     1557.0 |      329 tok/s
  pp512   FULL STACK (cold)                |       82.7 |     6192 tok/s
  pp2048  FULL STACK (cold)                |      328.0 |     6243 tok/s
  pp8192  FULL STACK (cold)                |     1309.5 |     6256 tok/s
  pp32768 FULL STACK (cold 32K)            |     5235.2 |     6259 tok/s
  pp32768 FULL STACK + 90% Radix hit       |      524.8 |    62440 tok/s

  SELF-CHECK vs calibrated_ds41_sim.py hardcoded totals
    rank-0 GB/token : plan 0.9363 | sim(trunk-w4) 3.1038 | sim(verbatim) 3.8382 | delta vs trunk-w4 -2.1675 GB (-69.8%)
    M=1 Gen2 ms     : plan 3.04 | sim 8.79 | delta -5.75 ms
    M=6 Gen2 step   : plan 8.84 | sim 20.21 | delta -11.37 ms
    launches        : plan 23 | sim assumes ~18
```

### 5.3 Plan-vs-sim byte delta
Plan rank-0 bytes (3.636 GB/token) exceed the old hard-coded sim total (3.104 GB, trunk-w4) by +0.532 GB (+17%). Routed and router bytes match the sim exactly. The sim omitted mHC fns (0.157 GB), Engram (0.315 GB) and compressor/indexer reads. Predicted M=1 is therefore **96.4 tok/s (Gen2)** / 111.8 (PW24), not the ~113.7 of the earlier memo, and excludes the +2.2–3.4 ms generic-fallback risk and the kernel gaps above. Launches/token 99 vs ~80 assumed. Cheap win: the Engram wkv is replicated on every rank; sharding it saves ~0.21 GB/rank.

## 6. Parity limitation

`--mode parity` has golden-integrity and per-layer comparison logic (self-tested), but the engine has no numeric path for the real model (w14's runner is a tiny-model C++ twin). It prints "engine numeric path not available: lowering-only" (rc 3) unless the binary embeds marker `ds41-dump-hidden/1` and supports `vegajet run <model> --layers 0,2-9 --tokens a,b,c --dump-hidden out.npz`. No parity claim is made.

## 7. HSACO split gate

17 objects (router r1–6 x k3/6, `olora_mt{1,2,4,8}`, `kv_ring`) x (therock, rocm641) = 34/34 PASS. Gate: .text <= 24,576 B, VGPR <= 64, 0 spill, 0 scratch, lds_dword=0, s_bfe_i64=0, buffer_wbinvl1=0. Logs: `hsaco-split-build/audit_{therock,rocm641}.txt`, script `src/scripts/ds41_hsaco_split.sh OUT BT_DIR`.

## 8. What was ported / not ported

Ported: w16 (safetensors_reader, vjpack_manifest, vj_fp8_pack, rig_planner, model_desc_from_source, hsaco split), w4 layer_plan KV-share patch, w13 complex-RoPE + Day-1 guards (wired into the plan), 1214 name map (`models/ds41_names.*`), lowering (`core/vm_lower_ds41*.cpp`).
**Not ported:** w6, w9, w12 kernels and w14 e2e; hence the dspark, bucket, pg, subwave and wm kernel names are not in `hsaco_gates.txt`. `$WORK/src` has a private `git init` (snapshot commits) only so `privacy_audit.sh` has a HEAD.

## 9. Launching `Pass-DS41-1` (NOT executed here)

Prerequisites: human-authorized GPU slot and `gpuq explain --cards 3` free of blockers. Then (TP=3 live bench through the harness; refits if error exceeds ±5%):
```
DS41_GPU_APPROVED=1 python3 -I /srv/dev-bulk/builds/vj-ds41-1214/w18-vm-lower-ds41/ds41_harness.py --mode bench \
  --model /srv/dev-bulk/builds/vj-ds41-1214/w16-step0-p0-fixes/real-fixture --plan-json /srv/dev-bulk/builds/vj-ds41-1214/w18-vm-lower-ds41/reports/plan_full40.json --execute
```
which shells out to exactly:
```
/usr/local/bin/gpuq run --cards 3 --wait 30 --max-sec 300 --purpose ds41-bench -- \
  /srv/dev-bulk/builds/vj-ds41-1214/w18-vm-lower-ds41/build-cpu/vegajet bench /srv/dev-bulk/builds/vj-ds41-1214/w16-step0-p0-fixes/real-fixture --tp 3 --tokens 128
```
with `/srv/dev-bulk/builds/vj-ds41-1214/w16-step0-p0-fixes/real-fixture=/srv/dev-bulk/builds/vj-ds41-1214/w16-step0-p0-fixes/real-fixture`. Caveat: the bench exercises the existing engine path, not the new DS41 lowering, which is not launchable until the kernel gaps in §2 are closed. Treat Pass-DS41-1 as a gate on gap closure, not a performance claim.
