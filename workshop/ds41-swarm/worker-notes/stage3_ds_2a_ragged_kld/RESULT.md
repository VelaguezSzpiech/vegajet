# Stage 3 Phase 2a + KLD Gate — Offline Result

Work executed strictly offline inside the isolated copy `/tmp/stage3_2a_build` (rsynced from
`/srv/dev-bulk/vj-ds41-swarm/repo` excluding `build-gpu`). No `/dev/kfd`, no `gpuq`, and no writes to the live repo.

## Deliverables

- `lane.patch` — unified diff against `/srv/dev-bulk/vj-ds41-swarm/repo` (verified `git apply --check` PASS).
- `model.recipe_e.vjscore` — 40-layer non-uniform ragged keep-list, total **5440** kept experts.
- `RESULT.md` — this report.

## 1. Phase 2a — Per-Layer `kept_experts[L]` (0 Kernel Rewrites)

Wired per-layer routed-expert / router row counts through the host path:

- `core/vm_lower_ds41.hpp`: `layer_kept_experts(spec, layer)` helper (backbone uses `packed_router_rows`,
  MTP uses `mtp_n_experts`, fallback checkpoint `n_experts`); per-layer `Ds41LayerReport::kept_experts`.
- `core/ds41_bringup.cpp`: unconditionally records every backbone block's effective kept count from
  `manifest.prune.layers` (or the pack router image rows), not only when a fast-router toggle is armed.
- `core/vm_lower_ds41.cpp`: router / router-logits / K7 / router-fused launch attrs carry the layer's
  `n_experts`; fast-prefill `moe_experts` is per layer; head resets to checkpoint `n_experts`.
- `core/vm_lower_ds41_report.cpp`: per-layer router rows (gate weight + routing bias) sized from that layer's
  kept count; per-layer `kept_experts` added to report struct and JSON (`ds41-plan/1`, additive).
- `core/vm_weight_upload.cpp` + `models/ds41_pack_binder.cpp`: backbone full-row router/bias load-time remap to
  the manifest keep list in stored dense order (already-sliced packer routers stay untouched); executor
  `TensorSpec` router row count matches the remapped alias. Existing MTP remap path unchanged.
- `core/ds41_dispatch_hot.cpp`: non-paired batch logits path accepts dynamic layer rows; the fixed-136
  `vj_ds41_verify_router_top6_136` path remains explicitly guarded to 136 rows, so non-136 ragged layers fall
  back to generic 2-launch / dynamic `verify_router_onepass` (6..384 rows) and never hit a hardcoded-136 router.

### Recipe E allocation (`model.recipe_e.vjscore`)

Generated from `/srv/dev-bulk/builds/vj-ds41-1214/w25-rolling-razor-scorer/layer_scores/layer_*.json`
(40/40 layers, 384 experts each). Keep lists are taken in descending score order. Baseline 136/layer = 5440;
experts shifted from the most-redundant top-136-mass layers to the worst-mass layers (total remains 5440):

| Shift | Layers | Kept | Top-136 mass |
|---|---|---:|---:|
| Receivers | L19, L23, L05, L20, L21, L07 | 160, 152, 144, 144, 144, 144 | 74.70%, 75.04%, 81.45%, 83.37%, 83.56%, 77.58% |
| Donors | L39, L01, L38, L02 | 112, 120, 120, 120 | 93.80%, 93.14%, 91.73%, 89.02% |
| Unchanged | remaining layers | 136 | — |

## 2. DS4.1 `--dump-logits` (`VJLG v1`) for `eval/kld.py`

- Added reusable streaming writer `core/vjlg_dump.{hpp,cpp}`: 16-byte little-endian header
  (`u32 magic 0x474C4A56`, `version 1`, `n_pos`, `V_tot`) + `n_pos x V_tot` float32 rows; rejects vocabulary
  mismatch; writes a valid header on flush.
- `core/vm_engine.{hpp,cpp}`: `Options::dump_logits_path`, env fallback `VEGAJET_LOGITS_DUMP`, per-call capture
  of the final prefill position's full-vocab logits (handles TP-sharded vocab partitions via `head_row0`),
  `flush_logits_dump()`, and fail-closed refusal if the plan uses the fast/screen head that does not materialize
  full logits.
- `cli/bench.cpp`: DS4.1 pack path wires `--dump-logits FILE`; before DS4.1 defaults resolve it forces
  `VJ_DS41_FAST_HEAD=0`, `VJ_DS41_ZERO_VM_BLOCKS=0`, `VJ_DS41_HEAD_Q2_SCREEN=0` so the bytecode LM head writes
  full logits. With no explicit prompt it dumps the same 4 held-out prompts as the Ornith gate (one VJLG row per
  prefill); with `--prompt` or `VJ_PROMPT_IDS` it dumps that input. `bringup::Options::dump_logits` validates
  dry-run writability and prints the `VJLG v1` line.
- Existing `VEGAJET_LOGITS_DUMP` sampler JSONL behavior (`core/sampler_stack.cpp`) is untouched.

## 3. Verification (all CPU, no device)

Built CPU-only in `/tmp/stage3_2a_build/build-cpu` with CMake/Ninja and ran:

```
ctest --test-dir /tmp/stage3_2a_build/build-cpu -R \
 "test_ds41_(ragged_experts|logits_dump|logits_dump_kld|mtp_prune_remap|bringup_units|verify_router_onepass_cpu|router_onepass_cpu|verify_batch_boundary|fast_verify)$|test_sampler_logits_dump|golden_tools_cpu"
```

Result: **11/11 passed**, including:

- `test_ds41_ragged_experts` (new): synthetic non-uniform 120/160-row pack router remap + lowering per-layer
  `n_experts`/`moe_experts` + 136-only router exclusion + per-layer report/router bytes/JSON.
- `test_ds41_logits_dump` and `test_ds41_logits_dump_kld` (new): valid `VJLG v1` header/size/float round-trip
  and `eval/kld.py` self-check (identical dump -> 0 KLD; shifted dump -> positive KLD; threshold pass/fail).
- Existing Recipe D 136 tests: `test_ds41_mtp_prune_remap`, `test_ds41_bringup_units`,
  `test_ds41_verify_router_onepass_cpu`, `test_ds41_router_onepass_cpu`, `test_ds41_verify_batch_boundary`,
  `test_ds41_fast_verify`, `test_sampler_logits_dump`, `golden_tools_cpu` all green.

`git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check /srv/dev-bulk/vj-ds41-swarm/stage3_ds_2a_ragged_kld/lane.patch`
returned **PASS**. (The repo has pre-existing uncommitted changes; `lane.patch` is relative to its current working
tree.)
