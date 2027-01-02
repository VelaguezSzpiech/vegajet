# w33 — DS41 executor front-end + w29 bug-fix integration

Workspace `/srv/dev-bulk/builds/vj-ds41-1214/w33-ds41-executor-and-w29-fixes` (`src/` rsynced from w28, no `.git`). CPU and TheRock 7.12 compile-only. No GPU, `/dev/kfd`, `gpuq` or `rocm-smi` was touched, and `w28/src`, `w24/src` and `$EXP/src` are unmodified.

## Bottom line

- **Part B (the 8 w29 fixes): all 8 landed and verified offline.** Details below.
- **Part A.2 (`vj_fp8_pack` root-cause fix + test): done.**
- **Part A.1 (real pack executor): NOT done. `VJ-E0019` is still there.**
  - `vegajet bench <pack> --tp 3 --n-predict 16 --sweep 3` without `--dry-run` still exits 3 with `VJ-E0019`. The message now lists exactly what is missing.
  - **Pass-DS41-1 cannot run live from this tree yet.**
  - The deliverable "`VJ-E0019` GONE" is not met. Removing the code without the executor behind it would only have hidden the gap.

## Part B: the 8 w29 fixes

| # | Fix | Where | Evidence |
|---|---|---|---|
| 1 | **mHC pre-mix pipeline (Trap 4a).** Seed `$premix0 = [1,0,0,0]` (host write, uploaded once at engine setup). Attention `hc_pre` reads the previous block's `$fpre` (first block of a chain: `$premix0`). FFN `hc_pre` reads this block's `apre`. The head collapse reads the last block's `$fpre`. | `core/vm_lower_ds41.cpp`, `core/vm_engine.cpp` (value sizes, seed upload) | `test_mhc_pipeline_skew` PASS (see notes) |
| 2 | **`pos_patches` on every path (Trap 2).** `VmEngine::patch_positions(Replica&, pos)` is called from `step()`. `prefill_chunk`, `verify_batch`, `step_decode_batch` and `mtp_run` call `patch_rows_or_refuse`. `StepUploads::word()` falls back to a synchronous upload when `!capacity` and checks `s.word()`: it flushes and retries on overflow, then fails loudly. | `core/vm_engine.{hpp,cpp}` | builds, no regressions. No unit test: it needs a KFD backend. |
| 3 | **iHC refusal on DS41 (4-extra).** The head collapse is now a standalone `hc_pre` launch. A DS41 plan can only reach the iHC binder's `base/scale` demand through the `VJ_DS41_HC=0` fallback, and that now fails with a named message. `vmplan::is_ds41_plan(plan)` is a model-agnostic check on the lowered plan, with no model names. | `core/vm_lower_ds41.cpp`, `core/vm_layer_program.hpp`, `core/vm_engine.cpp` | `test_mhc_pipeline_skew` |
| 4 | **Config alias table.** HF keys and shipped-checkpoint keys are both read, first present wins: `hidden_size`/`dim`, `num_hidden_layers`/`n_layers`, `sliding_window`/`window_size`, `routed_scaling_factor`/`route_scale`, `rms_norm_eps`/`norm_eps`, `scoring_func`/`score_func`, `kv_source_layer_ids`/`kv_source_layers`, `index_source_layer_ids`/`index_source_layers`, `candidate_source_layer_id`/`candidate_source_layer`, `dspark_num_experts_per_tok`/`dspark_n_activated_experts`, plus `n_heads`, `n_activated_experts`, `n_mtp_layers`, `rope_head_dim` and the flat YaRN keys. `norm_topk_prob` defaults to true when absent (the `model.py` default). MTP router is now 128 experts, top-3 (`dspark_n_routed_experts`), and each router launch carries `n_experts`. | `core/vm_lower_ds41.cpp` | `test_ds41_config_aliases` PASS; real-config check below |
| 5 | **TP=3 `wo_a` geometry.** Chose the replicated mixer. `ds41_replicate_mixer(spec, tp)` is true for tp>1 unless `VEGAJET_REPLICATE_MIXER=0` is set and 8 groups, 64 heads and the column counts divide evenly (TP 2 and 4). TP=3 always replicates, since 8 % 3 = 2. No mixer AllReduce is emitted, and `attn_q_b`, `attn_o_a`, `attn_o_b` go into `replicated_roles`. The report accounts rank bytes as whole. | `core/vm_lower_ds41{,_report}.cpp` | `test_mhc_pipeline_skew` (tp 1/2/3, env on/off) |
| 6 | **`HcNorm` `HcFlat`.** Workgroup 0 alone reduces and writes. The other workgroups return and meet it at the next `GridBarrier`. Per-thread accumulation order is unchanged. | `ops/kernels/vj_universal_vm.hip` | `vj_universal_vm`: 62 VGPR, 0 spills, `.text` **24,460 B** (was 24,516), `private_segment_fixed_size = 0` |
| 7 | **BAR0 fence.** `ar::ar_fence_system()` replaces `__atomic_thread_fence(RELEASE)`. | `ops/kernels/vj_vm_bar0_ar_batch.hip` | `llvm-objdump`: `buffer_wbinvl1` count 0 → 1 in `vj_vm_bar0_ar_batch.hsaco` |
| 8 | **AQL slot guard + 7 `VJ_DS41_*` toggles.** `VmEngine::create` refuses a plan where `launches + 2 > 2048`. `VJ_DS41_{HC,AUX,OLORA,KVRING,ROUTER,CAND,DSPARK}` default to 1 and are read in `load_ds41_spec`. 0 selects the in-launch fallback or a named gap. `DSPARK=0` drops the MTP blocks. | `core/vm_lower_ds41.{hpp,cpp}`, `core/vm_engine.cpp` | `test_ds41_config_aliases` (all 7 parse); the guard has no test. |

Notes on fix 1:
- The `$premix0` seed (`model.py` `make_identity_pre_mix`) and a carried `$fpre` replace the old binding. The DSpark chain carries `$mfpre`, so the backbone head never reads the drafter's coefficient.
- The head collapse is now standalone, so the full plan is 804 launches (803 + 1), well under the 2,048 guard.
- `test_mhc_pipeline_skew` walks the lowered plan with a unique identity per coefficient, so `apre != fpre` by construction. It checks the exact producer of every `HcReduce` for 3 backbone blocks, 1 DSpark block and the head. It also shows the old wiring is rejected.
- `test_vm_lower_ds41`'s `hc_pre` count changed 86 → 87 for the new head launch.

Deviation on fix 3: a blanket `&& !is_ds41` at the `ihc` flag would have broken the DS41 `HcNorm` HcFlat and `MoeExpertCombine` binding, which live inside that flag. Removing the head's in-launch `HcReduce` removes the actual `base.weight` failure instead.

## Part A.2: pack tool root cause

- **Cause.** `tools/vj_fp8_pack.cpp` row-sliced any 1-D tensor whose extent equalled the block's expert count. A block with 24 experts also owns the 24-float `hc_attn_base` / `hc_ffn_base`.
- **Fix.** Only names in the router's namespace slice: `.gate.`, `gate_inp`, `exp_probs_b`, `e_score_correction`, `.router.`.
- **Test.** `test_hc_base_no_truncate`: the new tool keeps rows = 24 and slices `gate.bias` and `gate.weight` to the kept 10. **The w28 tool fails the same test** (rows = 10).
- **Not repacked.** `pack-b-w4` on `$MNT/h` was not rewritten, so it still has 18 truncated tensors.
- **Source overrides.** `bringup::resolve_source_overrides` reads all 18 in full from `$MNT/h/LocalAI/ds41-mini13/source`. It proves each pack payload is a byte prefix of the real tensor (1,728 B read, 720 B held by the pack). The dry-run prints this.

## Part A.1: what exists and what is missing

**Exists and verified:**
- `VmEngine::Options::plan_override`: `lower_ds41`'s plan replaces `build_token_plan`, including in the factory's rank-bound pre-check.
- Plan lowering and the AQL guard.
- The `$premix0` seed upload.
- Verified `source_overrides` buffers.
- The preflight path: `open_and_plan` and the dry-run.

**Missing: the pack → `VmEngine` binder.** `VmEngine::create` and `setup_replica` (about 3,700 lines) bind weights by GGUF name (`blk.N.<role>`) from a `universal::Executor` built on a GGUF description. A pack has none of that:
1. No `Executor` can be built from a pack (the `TensorSpec` list under `blk.N.role` names, `FormatDecision`, `blueprint::Description`).
2. `WeightStreamer` has no `blk.N.role` → HF-name alias.
3. Routed experts are per-expert pack tensors, but the binder reads one 3-D tensor and calls `image_experts`.
4. The `source_overrides` buffers are not yet served by the streamer.
5. FP8-block trunk tensors need the FP8 → Q8 repack at upload, which is not written.
6. The per-layer hidden tap for `--dump-hidden` is not in the engine step.

I could not verify any of this without running `VmEngine::create` against a DS41 plan. Nothing here has ever done that.

**Also not done:**
- DSpark head wiring (Trap 5 from w29). `pack-b-w4`'s MTP blocks hold 10 of 128 experts, so it needs `VJ_DS41_DSPARK=0` anyway.
- The launch-fusion work.

## Verification

| Check | Result |
|---|---|
| `build-cpu` (`ninja`, `-j12`) | rc=0, `vegajet` linked |
| `build-gpu` (TheRock 7.12, `gfx906`) | rc=0, `vegajet` + 90 `.hsaco` |
| `vj_hsaco_gate` | rc=0, 90 PASS, no FAIL (waiver warnings are pre-existing) |
| `vj_isa_scan` | rc=0, all OK, `lds_dword = 0` |
| `ds41_abi_check.py` | 25 PASS, 0 FAIL |
| `private_segment_fixed_size` | 0 on all 405 kernels (including `vj_universal_vm`) |
| `s_bfe_i64` | 0 in every DS41 object. **2 in `vj_flash_decode_splitkv.hsaco`**: byte-identical to w28's, not on the DS41 path, left alone. This misses the "0 everywhere" gate. |
| `bench <pack> --tp 3 --dry-run` (GPU build) | rc=0, `dry-run: PASS`, 250 launches/token (was 249: +1 head `hc_pre`), "source overrides: 18 tensor(s) read in full" |
| `bench ... --n-predict 16 --sweep 3` (no `--dry-run`) | rc=3, `VJ-E0019` (honest stop, see above) |
| `ctest` (CPU, 377 tests) | 7 failures, identical to w28's baseline (`test_model_blueprints`, `test_tools`, `test_cli_reference`, `test_interp_dense_qwen3`, `test_offline_ref_hy4_tp3`, `test_universal_e2e`, `test_vm_layer_program`). `test_universal_e2e` and `test_vm_layer_program` print the same output as w28. The 3 new tests plus `test_vm_lower_ds41` and `test_ds41_bringup_units` pass. |
| `test_packaging_setup_wizard` | Timed out under load in the first parallel run. It passes alone (453 s) and was excluded from the final run. |
| `tools/privacy_audit.sh` | rc=0, run on a throwaway git copy because the mandated rsync drops `.git` (working-tree scan only, same limitation as w28) |

**`plan --plan-only` on the real checkpoint:**
- `build-cpu/vegajet plan $MNT/e/models-test/deepseek-v4.1-flash-1214 --plan-only` **fails as given**: `index names a missing shard: model-00028-of-00048.safetensors`. The download is still running (27 of 48 shards on disk). This is not a config problem.
- To check the config, I copied the real shipped root `config.json` and the real `inference/config.json` next to the w16 real-tensor-header fixture (`cfgcheck/`). **Both plan identically** (96,085 tensors, 0 unknown, every `.scale` resolved), differing only in a norm_topk_prob default-warning line.
- w28's binary fails on the `inference/config.json` spelling with "does not carry a consistent layer table", so the fix is real.
- Re-run the exact command once the download finishes.

## Pass-DS41-1 command

Do not run this until the executor exists. Today it prints `VJ-E0019` and exits 3. It is the command to use once the binder is in (it needs `gpuq` clear and your approval):

```
W=/srv/dev-bulk/builds/vj-ds41-1214/w33-ds41-executor-and-w29-fixes
/usr/local/bin/gpuq run --cards 0,1,2 --wait 30 --max-sec 300 --purpose ds41-pass1 -- \
  env VEGAJET_HSACO_DIR=$W/build-gpu/hsaco VJ_DS41_DSPARK=0 \
  $W/build-gpu/vegajet bench $MNT/h/LocalAI/ds41-mini13/pack-b-w4 --tp 3 --n-predict 16 --sweep 3 \
  --dump-hidden $W/hidden.npz
```

First live run: leave the other `VJ_DS41_*` toggles at 1 (the default) and bisect with `VJ_DS41_HC=0`, `VJ_DS41_ROUTER=0` and so on if it misbehaves.
Expect TP=3 to run the replicated mixer, which reads the full `wo_a` bf16 (67 MB/layer) on every rank. That is a performance cost, not a correctness one.
