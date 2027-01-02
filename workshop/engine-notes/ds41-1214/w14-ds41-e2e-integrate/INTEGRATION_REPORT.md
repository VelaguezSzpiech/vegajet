# w14 – DS41-1214 unified integration + end-to-end executable twin

Workspace: `$WORK=/srv/dev-bulk/builds/vj-ds41-1214/w14-ds41-e2e-integrate`. Tree `src/`, CPU build `build-cpu/` (`ninja -j12`, nice 10).
**No GPU was touched** (no `/dev/kfd`, `gpuq`, `rocm-smi`). Only host CPU, `hipcc --offload-arch=gfx906` compile-only, `vj_hsaco_gate`, `vj_isa_scan`.

## 0. Bottom line (read this first)

* The tree compiles (801 targets + the new runner), `privacy_audit.sh` returns rc=0, every DS41 `.hip` kernel passes the HSACO gate under the project toolchain (TheRock 7.12).
* `e2e_ds41_twin_test` runs a real prefill / decode / M=6 verify / DSpark spec loop / radix hit on a complete 2-layer + 1-DSpark checkpoint with 1214's tensor names, **after** score → pack → index → verify-pack. Tokens match the reference on every compared step, M=6 batched verify equals 6 sequential M=1 bit-for-bit, spec output equals plain greedy, radix turn 2 recomputes only the 3 new tokens and is bit-identical to a full prefill.
* **Numerical agreement with the reference is NOT tight** and I will not claim otherwise: logit cosine 0.93 against the unquantised source weights (that is quantisation noise of Q2/Q3/Q4 on random Gaussian weights), and relL2 0.03–0.09 against a reference run on the *dequantised pack weights* even when the runner uses the reference arithmetic. The residual is not fully explained (section 5.3). It is consistent with discrete fp8/fp4 activation-quantisation flips amplified through 2 layers, but I did not prove that.
* Several things the prompt asked to execute for real were **not** wired in (section 6). They are listed as gaps, not passes.

## 1. Pass/fail matrix

| module | integrated in tree | compiled | tested here | status |
|---|---|---|---|---|
| w3 router (`vj_router_*`) | yes | HSACO gate PASS | **runner calls `vj_router_wave_host<1,6>/<1,3>`**; indices identical to the reference on all 16 prompt tokens × 2 layers; weights max diff 7e-4 / 1.3e-2 (L0/L1, after quant noise in layer-1 input) | PASS (host emulation only, kernel never run) |
| w4 KV-share / o_lora / ring (`vj_mla_olora_sliding_delta`) | yes + `layer_plan_kvshare_delta.patch` + `optional_safetensors_text_config.patch` applied | gate PASS after VGPR fix | kernels **not executed**; the runner's attention is plain C++ following `model.py` | gate only. GAP: no in-tree emulation parity run |
| w6 DSpark markov / tropical argmax | yes | gate PASS after VGPR/fence fix | w6's own emulation parity on the modified sources: 3284 checks, 0 failures. Runner's DSpark draft is plain C++ (not the kernels) | partial |
| w9 grouped MoE (`vjpg` primitives, `bucket_sort_host`) | yes | gate PASS | runner executes `unpack_block/dot32/block_acc/quant_block32` + `bucket_sort_host` on the raw stored Q2/Q3 planes | PASS for the primitives; the full lane/tile kernel is not run |
| w9 Engram cache / io_uring | sources registered in `vegajet_core`, compile | yes | **not exercised by the runner** (runner reads the engram table from the pack) | GAP, plus layout finding 4.6 |
| w10 radix prefix cache | yes | yes | **used for real**: acquire / alloc_private / ring snapshots / commit / `plan_prefill`, `validate()` ok | PASS |
| w12 sub-wave GEMV | yes | gate PASS | not executed; layout mismatch with pack found (4.7) | GAP |
| w13 RoPE complex/YaRN | yes | yes | **used for real** (`build_table`, `rotate_tail_at`) in every attention + DSpark block | PASS |
| w13 day-1 guards | yes | yes | `validate_config` on the tiny config reports exactly the 5 expected deviations from real 1214 values (eps, rope_factor, original_seq_len, n_layers, n_mtp) — i.e. it works, it was not run on the real 1214 config (not available on disk); `plan_ar_tiles(M=6,d=256)` → tile256, 6 tiles | PASS (tiny) |
| w7 scorer | `tools/ds41/score_ds41_from_calib.py` | n/a | ranked 16 experts in each block; `tools/vj_expert_score_ds41.py` (w2, buggy) replaced by a deprecation shim that delegates to it; original kept in `$WORK/superseded_w2_vj_expert_score_ds41.py` | PASS |
| pack tool (`vj_fp8_pack`, `safetensors_reader`) | yes, 4 fixes (section 4) | yes | `ctest -R "trunk_w4|vjpack|safetensors"` 8/8; pack of the tiny ckpt passes `--verify-index --verify-pack` | PASS |

## 2. Unified HSACO gate (full table: `HSACO_GATE_TABLE.therock.md`, 64 kernels / 9 objects)

Toolchain: TheRock 7.12 (the project's reference). **OVERALL PASS**. Every kernel: 0 scratch, 0/0 spills, `s_bfe_i64=0`, `buffer_wbinvl1=0`, scratch/lds-dma instructions 0, VGPR ≤ 62.

| kernel (object) | VGPR | SGPR | spills | LDS B |
|---|---:|---:|---|---:|
| `window_ring_write_kernel` (w4, was 88) | 47 | – | 0/0 | 0 |
| `olora_wo_a<8>` (w4, max of w4) | 62 | – | 0/0 | 0 |
| `vj_pg_swiglu_quant` (w9, max of w9) | 62 | – | 0/0 | 0 |
| tropical union / head GEMV (w6, were 69/73/72) | 52 / 52 / 53 | – | 0/0 | 0 |
| router r1k3 … r5k6 (w3) | 20–36 | 42–54 | 0/0 | 0 |
| `vj_subwave_w4_k1280_l8/l16`, repack (w12) | 28 / 32 / 12 | 16 | 0/0 | 0 |
| base `vj_moe_dot8` (8 kernels) / `vj_moe_weight_major_f16` | 44–48 / 36 | – | 0/0 | 3.5–7.7 KB (declared LDS, no LDS-direct loads) |

Per-kernel rule is applied (AGENTS.md: "below 24,576 bytes per kernel"). Object-level `.text` is larger for several objects (router 164 KB, `vj_moe_dot8` 36.9 KB, tropical 24.5 KB) because one object holds many kernels; the biggest single kernel is 24,036 B (router). Strictly read as "whole object ≤ 24,576 B" the router and base `vj_moe_dot8` objects would fail; that reading is not what the gate tool implements. **Please confirm that interpretation.**

Under ROCm 6.4.1 (`HSACO_GATE_TABLE.rocm641.md`): the 7 DS41 objects pass; base `vj_moe_dot8` FAILS (private spills 8–28 B in 3 kernels) and the tropical object is 24,584 B (8 B over) — both pass under TheRock 7.12. Toolchain mismatch, not a regression from this work, but a 6.4.1 build must not be used for GPU.

## 3. End-to-end numbers (runner vs independent numpy port of `model.py`)

Checkpoint: `tiny-ds41-1214-full` (vocab 512, dim 256, 2 layers + 1 MTP/DSpark, 16 routed experts top-6 pruned to 10 by the w7 score, MTP 4 experts top-3, hc 4, window 8, ratios [0,2,0], engram on layer 1, DSpark block 5). 167 pack-index entries, 13.7 MB. Prompt A = 16 tokens, B = A + 3.

Reference caveat: **torch/safetensors/tilelang are not installed**, so `model.py` could not be executed. The reference is a numpy port written by a forked agent from `model.py`/`kernel.py` (`e2e/ref_model.py`, bf16-emulating and fp32 variants). Faithfulness to `model.py` is unverified beyond reading.

Logit comparison (`cos_min` / `relL2_max` over all compared rows; "native" = runner's own w9-style int8 routed path; "routed-ref" = runner with routed experts on dequantised weights + fp8 act-quant, weight applied before `w2` as in `model.py`):

| reference | runner mode | prefill A (16 rows) | 4× M=1 decode | argmax vs ref (decode) |
|---|---|---|---|---|
| fp32, **source** weights | native | 0.928 / 0.389 | 0.938 / 0.351 | 4/4 |
| bf16, **source** weights | native | 0.924 / 0.396 | 0.935 / 0.358 | 4/4 |
| fp32, **dequantised-pack** weights | native | 0.991 / 0.136 | 0.991 / 0.131 | 4/4 |
| fp32, dequantised-pack weights | routed-ref | 0.996 / 0.086 | 0.9996 / 0.028 | 4/4 |
| bf16, dequantised-pack weights | native | 0.983 / 0.182 | 0.956 / 0.296 | 3/4 |
| bf16, dequantised-pack weights | routed-ref | 0.978 / 0.208 | 0.956 / 0.297 | 3/4 |

Reading: against source weights the gap is the Q2/Q3/Q4 + FP8 quantisation of random weights (the agent measured weight cos 0.938 / relL2 0.376 at pack time), so the 0.93 cosine is expected and says nothing about integration. Against the dequantised-pack reference the remaining gap shrinks as the arithmetic is made identical (0.131 → 0.028 decode relL2). Token parity: 4/4 greedy tokens match the fp32 references; vs the bf16 reference 3/4, because several top-1/top-2 logit gaps are < 0.2 on this random twin (the agent's own bf16-vs-fp32 references diverge after 6 tokens). **Token identity against a bf16 reference is not guaranteed on this fixture.**

Scenario checks (all from `logs/e2e_*.log`, identical across the 8 runs):

* **M=6 DSpark verify vs 6× M=1**: max |Δlogit| = 0, argmax 6/6 (own-consistency; reference has no batched path either, since `model.py` cannot batch >1 token at `start_pos>0`).
* **Spec loop vs plain greedy (N=12)**: identical in both modes. Own drafter: 6 rounds, **0 accepted** (random drafter never agrees — same as the reference). Oracle drafts (plain stream as drafts): 2 rounds, 9 accepted (accept>0 and truncate/rollback exercised), stream identical. Draft *quality* is therefore not demonstrated; draft logits were not compared with `draft_j_logits.npy` (not done).
* **Radix (w10), block 4, ring 8**: turn 1 matched 0 / computed 16; **turn 2 matched 16, computed 3** (0 recomputed prefix tokens); hit logits vs full prefill of B: max |Δ| = 0; cos vs reference 0.99868. Re-sending A matches 12 (min-suffix keeps 1 block). `validate()` ok. Chunked prefill (4-token chunks) equals one-shot prefill exactly.
* Layer intermediates vs reference (fp32-dirweights, routed-ref): L0 attn out relL2 0.0046 (0.0 for 15/16 tokens; one fp8 flip), L0 ffn 0.012, L1 attn 0.034, L1 ffn 0.077, engram 0.014; router indices identical; indexer top-k identical for all positions; compressor latent 0.07 (native).

## 4. Real bugs found and fixed

1. **`window_ring_write_kernel` used 88 VGPR** (limit 64). `amdgpu_waves_per_eu(4,4)` forced ≤64 but spilled 40 VGPR (rejected). Fixed by a two-pass rewrite (amax/e8m0 scale pass, then quantise/store) → 47 VGPR, 0 spills; bit-identical to the original on 72 emulation cases (D∈{512,64,128}, ring/no-ring, bf16/fp8).
2. **w6 tropical kernels 69/73/72 VGPR.** Row-outer restructuring of the union GEMV and `#pragma unroll 3` on the head staging loop → 52/52/53. w6's emulation parity re-run on the modified sources: 3284 checks, 0 failures.
3. **`buffer_wbinvl1` emitted by `__threadfence()`** in dspark ×4 and tropical ×2 even though `vj_isa_scan` reported OK. Replaced by `VJ_FENCE_RELEASE_AGENT()` (`__builtin_amdgcn_fence(release,"agent")`; `__threadfence()` under `VJ_HIP_EMU`). Now 0. **Correctness of the weaker fence rests on readers using agent-scope atomic loads; this must be validated on GPU.**
4. **Pack tool converted 0 tensors on 1214-named checkpoints** (all found by the forked agent, reviewed and applied by me): (a) `scale_of()` did not probe `<prefix>.weight → <prefix>.scale`; (b) FP4 experts stored as I8 `[rows,K/2]` + E8M0 `[rows,K/32]` were not recognised as F4_E2M1FN; (c) `layer_of()` required `.layers.` with a leading dot so `layers.N.*` names had no layer id, which disabled pruning and (d) made `mtp.0` experts get pruned with block 0's keep list; also drafter detection missed a leading `mtp.0.`. Files: `core/safetensors_reader.cpp`, `tools/vj_fp8_pack.cpp`.
5. **w2's expert scorer** superseded by w7's (deprecation shim, see matrix).
6. **Engram row layout mismatch (found by reading, not demonstrated at runtime).** w5/w9 `EngramStreamer` / `vj_engram_pack4` assume 264-byte interleaved rows (256 FP8 + 8 E8M0). In the 1214 safetensors the table is stored as two tensors: `embed.scale` `[rows,8]` and `embed.weight` `[rows,256]`. Pointing `data_offset` at `embed.weight` with a 264 stride reads garbage. Needs either an interleave-repack step (~203 GB of writes for the real table) or a two-region read. **Not fixed.**
7. **w12 sub-wave GEMV needs row-interleaved planes** (codes then meta per row); the pack stores planar planes (all `qs` then all `dm`). A repack step is required before the kernels can consume pack data. **Not implemented**; w12 is gate-only here.
8. **Semantic difference worth a decision:** `model.py` multiplies the routing weight into the expert hidden *before* `w2` (and its act-quant); w9's path applies it when combining `w2` outputs. Numerically close but not identical (it was a visible part of the 0.131 → 0.028 relL2 gap above). The runner's "native" mode follows w9; "routed-ref" follows `model.py`.
9. Privacy: removed `$MNT/e/...` paths and model-name strings from comments in 8 files so `privacy_audit.sh` is rc=0. Identifiers containing `ds41` (namespace, filenames, `VJ_DS41_STRICT_STRAIGHT`) remain in `core/` and `ops/kernels/`; the audit does not flag them, but they are not model-agnostic in the strict sense of the prompt.
10. Harness bug in the fixture script (`run_pipeline.sh`: `tail -3` with several files aborted under `set -e`) fixed by the agent.

## 5. Build / test status

1. CPU build: `ninja -j12` OK. New CMake: 3 core `.cpp` in `vegajet_core`, 7 `vj_add_hsaco` (non-CPU-only block), 54 lines in `ops/kernels/hsaco_gates.txt`, `cmake/lanes/ds41_e2e.cmake` (target `e2e_ds41_twin_test`; ctest entry only when `VJ_DS41_E2E_DIR` is set, because the fixture lives outside the tree).
2. `ctest` (349 tests): first full run 343 pass. Failures: `test_cli_reference`, `test_tools`, `test_interp_qwen4exp_e2e`, `test_interp_dense_qwen3`, `test_universal_e2e` (the same 5 w11 recorded; I did not investigate their causes) and `test_packaging_setup_wizard`, which only exceeded my 300 s limit and **passes alone in 480 s**. A final full run is in `build-cpu/ctest_final.log` (see appendix).
3. Unexplained residual: with identical weights and (routed-ref) identical arithmetic the runner still differs from the reference by ~1.2% at L0 FFN output uniformly across tokens. Candidate causes, none proven: w3 router's fast-math weights (max 7e-4 abs diff vs the reference's exact sqrt-softplus), the order/rounding of the sinkhorn / mHC fp32 sums, the reference's fp32-vs-double accumulation. An hc/ffn per-component bisect against `block_intermediates_*.npz` would settle it.
4. The numpy engram hash multipliers use numpy's `default_rng` and are exported to `e2e/engram_hash_params.json` by `e2e/gen_engram_sidecar.py`; the runner hashes in C++ with that sidecar. Hash ids were not cross-checked against torch (none installed) nor against `engram_hash_ids.json` row by row in C++ (indirectly: engram output relL2 0.014 vs reference).
5. The tiny twin uses `index_head_dim=64` (not 32) because the RoPE tail is 64 wide; `q_weight`/`k_weight` stored BF16 is a guess (real shard not on disk); the token map is a stand-in (no tokenizer).

## 6. Gaps / not done (honest list)

* Not exercised at all: w4 kernels (ring write / idx build / kv gather / olora) even in emulation against the runner; w12 sub-wave GEMV; w9 Engram cache + io_uring; w6 kernels against the runner (only w6's own emu test). The runner's attention, compressor, indexer, hyper-connection mixing, engram gate and DSpark block are plain fp32 C++, not those modules.
* `vj_hc_mix` / `vj_flash_latent` (vj-models-prep) are not in this tree.
* Draft logits of the DSpark stage were not compared against `draft_j_logits.npy`; drafter acceptance on the random twin is 0.
* No test of the real 1214 config in `validate_config` (not available), only the tiny config.
* Reference is a numpy port, not `model.py` (see section 3).
* Real checkpoint sizes, Engram 203 GB repack, TP=3 behaviour: nothing measured.

## 7. GPU bring-up checklist (not executed; needs `gpuq`, TheRock 7.12 build)

1. `build-gpu` with TheRock 7.12 (never 6.4.1); re-run `scripts/gate_all.sh therock` on the produced HSACOs.
2. Validate the release-fence replacement of `__threadfence()` (dspark / tropical) with a multi-wave stress and checksum under `gpuq run --cards 1`.
3. Run each DS41 kernel against its emulation reference (w3 router, w4 ring/gather/olora, w6 markov/tropical TP=3, w9 grouped MoE, w12 sub-wave) at the tiny shapes, then real shapes.
4. Decide and implement the Engram layout (interleave repack vs two-region read) and the w12 planar→row-interleaved repack, then verify rows against `PackStore`.
5. Provide `vj_hc_mix` / `vj_flash_latent`; compare against the C++ twin's hyper-connection and sparse attention.
6. Bring up the engine: `vegajet --tp 3 --raw -n 16 --sweep 3`, then spec decode with the DSpark verify path.
7. Re-run the E2E twin with a trained-like (non-random) tiny checkpoint so greedy margins are not < 0.2.

## 8. Reproduce

```
cd $WORK/build-cpu && nice -n 10 ninja -j12 e2e_ds41_twin_test
E=$WORK/e2e
./e2e_ds41_twin_test $E/tiny-ds41-1214-full.vjpack $E/tiny-ds41-1214-full/inference_config.json $E/engram_hash_params.json $E/ref/fp32_dirweights
VJ_E2E_ROUTED_REF=1 ...   # routed experts on dequantised weights, reference arithmetic
VJ_E2E_TRACE_DIR=dir ...  # per-layer attn/ffn/router/engram/indexer traces for prefill A
... $E/ref/fp32 --dump out WEIGHT_LIST SRC_DUMP   # write dequantised pack weights as .npy (used to build ref/pack_dump)
bash scripts/gate_all.sh therock                   # HSACO gate table
```

Fixture pipeline: `e2e/run_pipeline.sh` (score → pack → index → verify), `e2e/run_ref.sh --weights src|<dir>` (reference).
Logs: `logs/e2e_*.log`, `privacy_audit.log`, `build-cpu/ctest*.log`.

## Appendix: final ctest

Final full `ctest -j4 --timeout 900` after all changes: see `build-cpu/ctest_final.log`. Only the 5 pre-existing failures remain (`test_tools`, `test_cli_reference`, `test_interp_dense_qwen3`, `test_interp_qwen4exp_e2e`, `test_universal_e2e`); `test_packaging_setup_wizard` passes with the 900 s timeout. These 5 were not investigated, so I cannot say they are unrelated to this tree beyond that w11 recorded the same set before my changes.
