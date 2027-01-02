# W4A4_dot8 trunk conversion in `vj_fp8_pack` (Checklist #1) - REPORT

Offline only: CPU, compilers, Python. No GPU, `/dev/kfd`, `gpuq` or `rocm-smi` was touched. Worked in `$WORK/src`
(copy of `w2-pack-prep/src`, `build*` excluded), built in `$WORK/build-cpu` under `nice -n 10`, `-j12`.

## 1. Verdict

* `--trunk-w4` is implemented, model-agnostic, indexed and verified. Every converted tensor round-trips through
  `--verify-pack`, `--write-index` and `--verify-index`.
* Exact full-1214 saving, critical rank, per token: **1,237.2 MB** with the head left FP8 (default),
  **1,333.7 MB** with `--head-w4`. The second matches the checklist's -1,334 MB.
* **Not proven, and cannot be offline:** the teacher-forced 192-token KL per W4 role that the checklist requires
  before W4 may ship (section 6). Fidelity below is weight-level on synthetic Gaussian twins, not on the real model.
* Not yet consumable: nothing in the engine reads `VJ_Q4_DOT8` or `FP8_BLOCK` trunk planes from a pack. That is the
  Phase-3 consumer work (checklist landmine item 3: a role whose consumer cannot run it silently drops the layer
  off the straight path).

## 2. What changed (all inside `$WORK/src`)

| File | Change |
|---|---|
| `tools/vj_fp8_pack.cpp` | `--trunk-w4`, `--head-w4`, `--trunk-w4-roles`, `--trunk-fp8-roles`, `--trunk-keep-roles`. New converters `convert_q4` (VJ_Q4_DOT8) and `convert_fp8` (block-scaled E4M3, nearest-even, saturating). `make_reference` now accepts an unscaled F32/F16/BF16 weight. Verification decodes Q4 and FP8 planes from the stored bytes alone, computes the W4A4 projection check (`--wx`) with the dot8 arithmetic, and prints `ROLE|...` per-role fidelity and a `LEDGER|...` byte table. |
| `core/vjpack_manifest.hpp` | `kIndexFp8BlockFormat = 0xFFFFFFFE` index format id (no change to `NativeFormat`). |
| `tools/vj_tiny_struct_gen.py` | optional `mla_roles` spec key: writes `attn.{wq_a,wq_b,wkv,wo_a(BF16, no scale),wo_b}` so a twin has every role the policy touches. |
| `tests/test_trunk_w4_pack.py`, `CMakeLists.txt` | `test_trunk_w4_pack` (skips with 77 if numpy is missing). |

Role selection is by **leaf name** and role class only; no model name appears in `core/`, `ir/` or `ops/kernels/`
(`bash tools/privacy_audit.sh` rc=0). Defaults, each replaceable from the command line:

| Policy (checklist #1) | Mechanism | Result |
|---|---|---|
| routed experts | unchanged `--recipe b`: FP4-UE8M0 -> `VJ_Q2_DOT8` (w1,w3) / `VJ_Q3_DOT8` (w2), no FWHT on an FP4 bank | unchanged |
| `wq_b`, `wo_b` (`--trunk-w4-roles`) | `VJ_Q4_DOT8` | 0.5625 B/weight |
| shared experts `w1,w2,w3` | by role class | `VJ_Q4_DOT8` |
| `lm_head` | `--head-w4` only | `VJ_Q4_DOT8`, default stays as stored |
| `wo_a` BF16 (`--trunk-fp8-roles`) | `FP8_BLOCK`: E4M3 codes + FP32 scale grid, block = the source's declared `block_quant` (128x128 if none) | 2 -> ~1.0002 B/weight |
| `wq_a`, `wkv` (`--trunk-keep-roles`) | verbatim, never requantised | unchanged |
| router gate, embedding, norms, mHC params | never matched (Router/Embed/Norm classes, 1-D) | verbatim |

`VJ_Q4_DOT8` is the engine's existing 4-bit dot8 format: 8 signed nibbles per word, FP16 scale per 32 (amax/7). Stored as
`rows*cols/2 + align4(rows*cols/16)` bytes. No rotation on the trunk.

## 3. Measured on the twins (`--recipe b --trunk-w4 --verify-pack --wx --stride 1`)

`tiny-ds41-1214` (the copy of w2's twin) has no `wq_b/wo_a/wo_b`, so it only exercises shared experts. I added
`tiny-trunk` (same spec plus `mla_roles`) to cover every role. Logs: `runs/*.log`.

End-to-end = source values vs stored planes (weight-only). `y=Wx` = projection through int4 activations
(Laplace-ish, A4), so it includes the activation quantisation and is the W4**A4** number.

| role (tiny-trunk) | format | tensors | cosine | relL2 | y=Wx cosine | y=Wx relL2 |
|---|---|---:|---:|---:|---:|---:|
| `attn.wq_b` | VJ_Q4_DOT8 | 2 | 0.997612 | 0.069187 | 0.990928 | 0.134813 |
| `attn.wo_b` | VJ_Q4_DOT8 | 2 | 0.997540 | 0.070308 | 0.991532 | 0.131120 |
| `mlp.shared_experts.w1` | VJ_Q4_DOT8 | 2 | 0.997625 | 0.069010 | 0.989490 | 0.146997 |
| `mlp.shared_experts.w2` | VJ_Q4_DOT8 | 2 | 0.997535 | 0.070311 | 0.991736 | 0.129568 |
| `mlp.shared_experts.w3` | VJ_Q4_DOT8 | 2 | 0.997624 | 0.069037 | 0.992255 | 0.125662 |
| `lm_head` (`--head-w4`) | VJ_Q4_DOT8 | 1 | 0.997546 | 0.070162 | 0.991322 | 0.132520 |
| `attn.wo_a` (BF16 -> FP8) | FP8_BLOCK | 2 | 0.999648 | 0.026541 | n/a | n/a |
| routed `w1` / `w3` (reference, unchanged) | Q2 | 20 | 0.9351 / 0.9346 | 0.360 / 0.362 | 0.922 / 0.917 | 0.395 / 0.411 |
| routed `w2` (reference, unchanged) | Q3 | 20 | 0.9909 | 0.141 | 0.982 | 0.194 |

`tiny-ds41-1214` (shared experts only): cosine 0.99752-0.99760, relL2 0.0694-0.0706 weight-only; y=Wx cosine 0.9900-0.9917, relL2 0.129-0.141 (`--trunk-w4` run).

Read honestly:
* The FP8 re-store of `wo_a` is not "zero" error: E4M3 has 3 mantissa bits, so relL2 is 2.7% (cosine 0.99965). It is
  4x better than W4, and halves the bytes, but it is a number to carry into the KL test.
* W4 relL2 is about 7% on Gaussian weights. Real weights have heavier tails, so expect it to be worse. These are not
  the real model's numbers.
* Twin weights are i.i.d. Gaussian and tiny. They check the arithmetic and the plumbing, not model quality.

### Exact bytes on the twins (verbatim-FP8 trunk vs `--trunk-w4`, same recipe b)

| twin | verbatim trunk payload | `--trunk-w4` payload | saved | `--head-w4` payload |
|---|---:|---:|---:|---:|
| `tiny-ds41-1214` | 2,359,312 | 2,273,296 | **86,016** | n/a (head also exercised on tiny-trunk) |
| `tiny-trunk` | 2,539,536 | 2,401,360 | **138,176** | 2,344,016 (saves 195,520) |

The tool's own `LEDGER|` delta equals the file-size delta on both twins to the byte. `test_trunk_w4_pack` asserts that.
Per-role ledger (tiny-trunk, 2 layers): `wq_b` 49,344 -> 27,648; `wo_b` 32,896 -> 18,432; `wo_a` 32,768 -> 16,448;
each shared projection 65,792 -> 36,864; `lm_head` 131,584 -> 73,728 (with `--head-w4`).

## 4. Full-1214 byte delta (`scripts/full1214_delta.py`, output `runs/full1214_delta.json`)

Geometry from `w8-xray-extrapolation/model/ds41_model.py` (D 5120, 40 layers, 64 heads, q_lora 1280, o_groups 8,
o_lora 1024, shared inter 2304, vocab 129280, TP 3). Same byte formulas as `stored_bytes()`. Baseline is what the w2 pack
stores today (FP8 1 B/weight, `wo_a` BF16 2 B/weight). FP8 grid block for `wo_a`: 128.

Per layer, MB (1 MB = 1e6 B). "Full" = whole tensor, "rank 0" = critical rank under the TP split (22/64 heads, 3/8 groups, 768 shared rows, 43,094 vocab rows).

| role | full: verbatim | full: `--trunk-w4` | rank 0: verbatim | rank 0: `--trunk-w4` | rank 0 saved |
|---|---:|---:|---:|---:|---:|
| `wq_a` | 6.554 | 6.554 | 6.554 | 6.554 | 0.000 |
| `wkv` | 2.621 | 2.621 | 2.621 | 2.621 | 0.000 |
| `wq_b` | 41.943 | 23.593 | 14.418 | 8.110 | 6.308 |
| `wo_a` | 67.109 | 33.563 | 25.166 | 12.586 | 12.580 |
| `wo_b` | 41.943 | 23.593 | 15.729 | 8.847 | 6.881 |
| `shared_experts(w1+w2+w3)` | 35.389 | 19.907 | 11.796 | 6.636 | 5.161 |
| `lm_head` (FP8 default / `--head-w4`) | 661.914 | 372.326 | 220.641 | 124.111 | 96.531 (head only) |

| totals, per token | verbatim FP8 trunk | `--trunk-w4` (head FP8) | `--trunk-w4 --head-w4` |
|---|---:|---:|---:|
| rank 0, MB | 3,272.0 | 2,034.8 | 1,938.3 |
| saved vs verbatim, MB | | **1,237.2** | **1,333.7** |
| whole model (all ranks), MB | 8,484.3 | 5,055.1 | 4,765.5 |
| whole-model saved, MB | | 3,429.2 | 3,718.8 |

Cross-checks: the sim model's own `MIX` attention figure is 38.715 MB/layer against this tool's 38.718 (the 0.003 is the
`wo_a` FP8 scale grid the model leaves out); `W4` shared expert 6.636 vs 6.636; LM head 220.641 / 124.111 both identical.
With a 32x32 grid for `wo_a` the saving drops by 1.8 MB (1,331.9 MB with head W4), see `runs/full1214_delta_b32.json`.

### Plug-in for `calibrated_ds41_sim.py` / `ds41_model.py` (rank 0, MB)

```json
{
 "attn_mb_per_layer": {
  "FP8_verbatim(wo_a bf16)": 64.487424,
  "MIX(q_a,kv FP8; q_b,wo_b W4; wo_a FP8)": 38.718464
 },
 "shexp_mb_per_layer": {
  "FP8": 11.79648,
  "W4": 6.63552
 },
 "lmhead_mb": {
  "FP8": 220.64128,
  "W4": 124.11072
 },
 "trunk_total_mb_per_token": {
  "verbatim_fp8": 3271.99744,
  "trunk_w4_head_fp8": 2034.80064,
  "trunk_w4_head_w4": 1938.27008
 },
 "saved_mb_per_token": {
  "trunk_w4_head_fp8": 1237.1968,
  "trunk_w4_head_w4": 1333.72736
 }
}
```

Map: `ATTN[...]` <- `attn_mb_per_layer`, `SHEXP` <- `shexp_mb_per_layer`, `LMHEAD_MB` <- `lmhead_mb`. The
checklist's E case assumes the head is W4, so use the `trunk_w4_head_w4` totals for it; the default pack leaves the
head FP8, which gives back 96.5 MB/token of the saving.

## 5. Verification run

| check | result |
|---|---|
| build (`ninja -j12`, nice 10, 803 targets) | rc=0; `vj_fp8_pack.cpp` compiles with no warning (the one warning in `vm_engine.cpp` is unchanged source) |
| `ctest` | 349 tests: 340 passed, 4 skipped, **5 failed**: `test_tools`, `test_cli_reference`, `test_interp_dense_qwen3`, `test_interp_qwen4exp_e2e`, `test_universal_e2e`. The same five fail in w2's recorded `logs/ctest.log` (348 tests), so they predate this work; I did not investigate them. `test_trunk_w4_pack` passes. |
| `bash tools/privacy_audit.sh` | rc=0, `PRIVACY AUDIT: PASS` (working-tree scan only: the baseline commit is not in this clone, same note as w2) |
| `--write-index`, `--verify-index`, `--verify-pack` | rc=0 on both twins, baseline and `--trunk-w4` |

## 6. Open items, risks and a finding

1. **Finding in the existing w2 pack (not changed):** a verbatim block-FP8 weight loses its scale grid when the
   companion is named `*_scale_inv` / `*.scale_inv`. The planning loop skips those names before the "keep the companion
   of a verbatim weight" step, so the baseline pack stores `wq_a`/`wkv`/`wq_b`/`wo_b`/shared FP8 codes with no
   scales (the code comment says the opposite). The twin trunk uses that naming; I do not know the real checkpoint's.
   If the real one does too, the verbatim baseline cannot be decoded without the checkpoint, and `wq_a`/`wkv`
   (which this policy keeps verbatim) are affected. The byte cost is tiny (about 1.6 KB/layer for `wq_a` at a 128 block),
   the correctness cost is not. `--trunk-w4` is unaffected for the converted roles (their scales are folded in). I left the
   baseline behaviour alone so the A/B compares like with like; the ledger counts only bytes the pack really stores.
2. **KL gate not done:** the checklist requires a teacher-forced 192-token KL vs FP8 for every W4 role
   (`wq_b`, `wo_b`, shared experts, head). Needs the real weights and a runtime. The `wkv`/`wq_a` exclusion follows the Opus D note.
3. **No consumer yet:** `VJ_Q4_DOT8` / `FP8_BLOCK` trunk tensors need MLA/FFN kernel and loader support
   (`vm_weight_upload`) before a pack can be run. `FP8_BLOCK` uses index format id `0xFFFFFFFE`, `group` = column block;
   the row block is the pack's `block_quant` (or `group` when none).
4. Role lists are leaf-name conventions (`wq_b`, `wo_b`, `q_b_proj`, `wo_a`, `wq_a`, `wkv`, `q_a_proj`, `kv_a_proj`,
   `kv_proj`) plus role classes. A checkpoint that spells them differently needs the flags. I could not read the real
   1214 tensor index through the sanctioned storage paths (`$AI_MODELS` has no 1214 folder), so the leaf names `wq_b/wo_a/wo_b/wkv/wq_a` come from the w8 docs, and
   the real head tensor name is unverified; `--head-w4` matches the `Output` role or a leaf named `head`.
5. Layout fit: `wq_b` K=1280 and `wo_b` K=3072 are multiples of 32; a role with other K stays verbatim and is counted on the
   `trunk policy` line (0 on both twins).

## 7. Reproduce

```
cd $WORK && runs/run_trunk.sh tiny-ds41-1214 tiny-trunk        # pack, index, verify (base and --trunk-w4)
python3 -I scripts/full1214_delta.py 128 runs/full1214_delta.json
cd build-cpu && ctest -j8; cd ../src && bash tools/privacy_audit.sh
```
