# w24-wire-ds41-gpu-ops — DS41 standalone dispatches, `TokenPlan::missing` 5 -> 0, TheRock 7.12 `build-gpu`

Offline only: CPU, compilers, TheRock 7.12 (`/srv/dev/opt/therock-7.12`, `--offload-arch=gfx906`). No GPU, `/dev/kfd`, `gpuq` or `rocm-smi` was touched. `$EXP/src`, `vj-models-prep` and `w18-vm-lower-ds41/src` were only read. Workspace: `src/` (rsync of w18 + the changes below), `build-cpu/`, `build-gpu/`, raw logs in `reports/`.

## 0. Read this first (what "closed" means here)

| Claim | Status |
|---|---|
| `TokenPlan::missing` 5 -> 0 on realslice, mini13, full 43 | **Yes** (plan level, section 2). |
| Every named gap has a gated gfx906 kernel and a tested kernarg packer | **Yes** (sections 3, 5). |
| Engine dispatch code (`vm_engine.cpp`) written and compiled | **Yes, but never executed.** There is no GPU or mock backend run of a DS41 plan; I could not verify `VmEngine::create` accepts it. |
| Kernels numerically verified | **No.** Only the mHC math (host copy of the device math vs a double-precision transcription of `kernel.py`) and the SwiGLU clamp are checked on CPU. No kernel was executed. The candidate-selection kernel has no numeric check at all. |
| `Pass-DS41-1` is ready to run live | **No.** Known blockers in section 7. The command in section 8 is given as requested, but I expect it to fail closed (not to compute wrong numbers) until those are resolved. |
| Every `.hsaco` passes the hard gate | **Project gate (`vj_hsaco_gate` + `vj_isa_scan`): 89/89.** Under the stricter per-object reading of your gate, 33 of 89 objects fail (section 5.3); 29 are untouched pre-existing objects, 4 are `vj_moe_dot8` / `_swl10` / `vj_universal_vm` / `_nolicm` (multi-kernel objects that pass per kernel). Everything I added or changed passes the per-kernel reading except the pre-existing `wbinvl1` count in `vj_universal_vm`. |

## 1. Before / after

| | w18 | w24 |
|---|---|---|
| `TokenPlan::missing` (all three slices) | 5 gaps (4 on realslice) | **0** |
| generic fallbacks / bad descriptors | 0 / 0 | 0 / 0 |
| backbone launches per token (full 40L, excl. head and MTP) | ~2 per layer | **748** (18-20 per layer) |

The launch count is a real cost: every new kernel is its own dispatch. w18's 99 launches/token plan (10.4 ms Gen2) is now ~750; Ling's X-ray put roughly 10 us on each standalone launch gap, so expect several ms/token of launch overhead until the hc / bf16 / router launches are fused. I did not measure it.

## 2. Plan gate (`build-cpu`, `vegajet plan <fixture> --plan-only`)

Fixture = w16 real-fixture. Raw output: `reports/dry_slicerealslice.txt`, `reports/dry_slicemini13.txt`, `reports/dry_full43.txt` (the file names come from my loop; contents are as labelled).

| model | LOWERED | generic fallbacks | bad descriptors | `TokenPlan::missing` |
|---|---|---|---|---|
| ds41-realslice | 9/9 backbone, 0/0 DSpark | 0 | 0 | **0** |
| ds41-mini13 | 10/10 backbone, 3/3 DSpark | 0 | 0 | **0** |
| full 1214 | 40/40 backbone, 3/3 DSpark | 0 | 0 | **0** |

`vegajet plan` now prints a `TokenPlan::missing = N` line. The "opcode fit not yet verified numerically" list from w18 (KPoolGate vs the DS41 compressor, LatentAttention with V = K, Engram form, RoPE/KV quant, FP8 trunk repack) is unchanged and still open; it is not `missing` but it still blocks numeric parity.

`tests/test_vm_lower_ds41.cpp` was inverted: it now asserts `missing` is empty, that every launch's ops are runnable by its kernel, and the standalone launch counts over all 43 blocks (router 43, hc_split/pre/post 86 each, wo_a 43, ring_write 43, f32_to_bf16 86, cand_select 1 + cand_apply 4).

## 3. The five gaps

Design: five new standalone `vmplan::Kernel` kinds (`Ds41Aux/Router/OLora/KvRing/Cand`, `is_standalone`, one dispatch per launch, `Launch::tag` picks the dispatch, `Launch::attrs` carries the checkpoint constants so the engine reads no model names). Packers: `core/vm_ds41_dispatch.{hpp,cpp}`. Lowering: `core/vm_lower_ds41.cpp` (a gap is only closed when the checkpoint's shape fits a built kernel; otherwise the named gap is still emitted). Engine: `core/vm_engine.cpp` (value sizes, object loading, `pack_standalone` branch, per-token position patching).

1. **mHC Sinkhorn.** The `vj-models-prep` `vj_hc_mix` was **not ported**: it is the ERNIE/mHC-paper form (`alpha * tanh(raw) + bias`, optional `exp`, different Sinkhorn start) and does not match this checkpoint. New `vj_ds41_hc.hip` transcribes the checkpoint's own `inference/kernel.py` `hc_split_sinkhorn_kernel` (sigmoid + eps pre, 2*sigmoid post, row-softmax + eps comb, 1 column step + (iters-1) row/column steps) and `model.py` `hc_pre` / `hc_post` (`y[k] = post[k] f + sum_j comb[j][k] res[j]`), plus an f32->bf16 cast. Assumption not verified: `mixes` arrive already scaled by `rsqrt(mean(x^2)+norm_eps)` over the flattened stream (the plan's HcNorm + GemvF32 pair must do this).
2. **Router.** w16's `vj_router_r{1..6}k{3,6}` wired. Variant = `R = ceil(n_experts/64)`, `K = top_k`, chosen from the bound logits width (`select_router_variant`; 160 experts, top-6 -> `r3k6`). `route_scale` 1.5 from the attrs; `norm_topk_prob` required true (the built variants always renormalise); the kernel unconditionally writes `k_eff_out`, so the engine allocates a scratch word for it.
3. **Grouped wo_a + window ring.** w16's `vj_mla_olora_mt{1,2,4,8}` (tile by m; m > 8 refused) and `vj_mla_kv_ring` wired. The kernels read **bf16**, the VM keeps fp32, so the lowering inserts f32->bf16 casts before wo_a and before the ring write. The ring write's `start_pos` is a by-value kernarg; the engine patches it per token (`RankState::pos_patches`, applied at the top of `VmEngine::step`). `idx_build` and `kv_gather` (the shared KV-source lookup) have packers and are gated, but are **not** in the plan: the VM's LatentAttention does not consume a gathered buffer, so wiring them would only claim a dataflow that does not exist.
4. **Two-level candidates.** `vj-models-prep` has no `vj_flash_latent*`, so `vj_ds41_cand.hip` is new, from `model.py` `select_candidate_blocks`: block max, pinned newest block, exact 4-pass radix select of the 2048th key (ties: lowest block index, deterministic), expanded to a mask; plus a level-two mask-apply. Layer 20 emits `cand_select` (writes `$cand`), layers 24/28/32/36 emit `cand_apply` before `IndexerTopK`. The compressed length is a by-value kernarg patched per token as `(pos+1)/ratio`. **Not executed, no numeric check.**
5. **Opcode 7 + SwiGLU clamp.**
   - `GemvQ4Dot8` is dispatched in `vj_vm_mla_block` and `vj_vm_index_block` through a new forced-inline `gemv_q4_dot8_dense` (the dense, 4-bit-activation, non-expert path of `gemv_q4`, same arithmetic) and added to both host opcode lists. Two earlier attempts were rejected by the gate and replaced: routing through the outlined `gemv_f32` gave 48 B of private segment in all 9 block kernels; calling the generic `gemv_q4` inline put `vj_vm_mla_block` at 25,016 B (> 24,576). Final: scratch 0, mla 24,120 B, index 20,316 B.
   - `vj_swiglu_apply(limit=10)` at the 4 call sites of `vj_moe_dot8.hip` is behind `-DVJ_SWIGLU_CLAMP=1 -DVJ_SWIGLU_LIMIT=10.0f`, built as its own object `vj_moe_dot8_swl10` (min / `v_med3_f32` form; the helper from `vj_router_math.h` spilled 8 B). The default `vj_moe_dot8.hsaco` is **byte-identical** to before (sha256 prefix `b0a4d565...` both) and no kernel ABI changed. Nothing in the engine selects the `swl10` object yet.
   - Note: the lowering sends the W4 trunk through `GemvQ4Dot8` (4-bit activations), but the plan feeds it `QuantizeF32` (int8) activations. Whether Dot8 or the existing `GemvQ4A8` (int8 acts, already dispatchable in the MLA block) is the right op for this trunk is unresolved; I implemented what the task asked for.

## 4. Build and tests

`build-cpu` (`-DVEGAJET_CPU_ONLY=ON`): `ninja` OK, including `vegajet`, `vj_vm_plan_probe`, `vj_hsaco_gate`, `vj_isa_scan`. `build-gpu` (`-DVEGAJET_CPU_ONLY=OFF -DVEGAJET_GFX_ARCH=gfx906 -DVEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12`): `ninja` rc=0 (second run after the fixes in 3.5; first run failed on those two kernels and is kept as `reports/build-gpu.log`), `build-gpu/vegajet` links (10.0 MB ELF). Logs: `reports/build-gpu2.log`.

ctest, `build-cpu`, full run (`reports/ctest_full.log`): **98%: 361 of 368 pass, 4 skipped, 7 failed**.
Failed: `test_model_blueprints`, `test_tools`, `test_cli_reference`, `test_interp_dense_qwen3`, `test_offline_ref_hy4_tp3`, `test_universal_e2e`, `test_vm_layer_program`. This is exactly the set w18 listed. I did not run an untouched baseline, so "pre-existing" rests on w18's record; `test_vm_layer_program` does touch `kernel_opcodes` (which I edited): its remaining mismatches are `attn/mla/qsa/engram source-only:2` and `ffn_iq host-only:15,18`, none involving opcode 7.
New/changed tests that pass: `test_vm_ds41_dispatch` (router variant table, every kernarg image, shape refusals incl. 8-bit wo_a weight, hc math vs double reference: max |diff| 1.55e-7, column-sum residual 1.1e-6, row-sum residual 0.012 after 20 iterations; swiglu clamp identical to `vj_swiglu_apply`), `test_vm_lower_ds41`, `test_hsaco_manifest.py` (ds41_step0 lane 17 -> 20).

`bash tools/privacy_audit.sh`: `PRIVACY AUDIT: PASS`, **rc=0** (`reports/privacy_audit.log`). The git-history scan is skipped (baseline commit not in this clone, same as w16/w18). `src/` has a private `git init` snapshot commit only so the script has a HEAD.

## 5. HSACO gates (TheRock 7.12, `build-gpu/hsaco`, 89 objects)

### 5.1 Project gate on every object
`vj_hsaco_gate` and `vj_isa_scan` run on all 89 `.hsaco`: 89/89 `hsaco gate PASS`, 89/89 `lds_dword=0`, 0 non-zero exits (`reports/hsaco/gate_scan_all.txt`).

### 5.2 Objects added or changed (strict audit, `scripts/ds41_hsaco_audit.py`)
Hard gate: VGPR <= 64, 0 spills, 0 scratch, lds_dword 0, s_bfe_i64 0, buffer_wbinvl1 0, .text <= 24,576. "per-kernel" uses the symbol size; "object" is the whole `.text`.

| object | kernels | max VGPR | spills V/S | scratch | max per-kernel .text B | object .text B | lds_dword | s_bfe_i64 | wbinvl1 | gate | per-kernel |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vj_ds41_cand | 2 | 24 | 0/0 | 0 | 3176 | 3476 | 0 | 0 | 0 | PASS | PASS |
| vj_ds41_hc | 4 | 30 | 0/0 | 0 | 7996 | 9400 | 0 | 0 | 0 | PASS | PASS |
| vj_mla_kv_ring | 3 | 47 | 0/0 | 0 | 4464 | 6692 | 0 | 0 | 0 | PASS | PASS |
| vj_mla_olora_mt1 / mt2 / mt4 / mt8 | 1 each | 55 / 57 / 61 / 63 | 0/0 | 0 | 10856 / 11316 / 12092 / 13644 | same | 0 | 0 | 0 | PASS | PASS |
| vj_router_r1k3 | 1 | 20 | 0/0 | 0 | 6524 | 6524 | 0 | 0 | 0 | PASS | PASS |
| vj_router_r1k6 | 1 | 28 | 0/0 | 0 | 12884 | 12884 | 0 | 0 | 0 | PASS | PASS |
| vj_router_r2k3 | 1 | 23 | 0/0 | 0 | 7948 | 7948 | 0 | 0 | 0 | PASS | PASS |
| vj_router_r2k6 | 1 | 29 | 0/0 | 0 | 14852 | 14852 | 0 | 0 | 0 | PASS | PASS |
| vj_router_r3k3 | 1 | 26 | 0/0 | 0 | 9232 | 9232 | 0 | 0 | 0 | PASS | PASS |
| vj_router_r3k6 | 1 | 31 | 0/0 | 0 | 16484 | 16484 | 0 | 0 | 0 | PASS | PASS |
| vj_router_r4k3 | 1 | 28 | 0/0 | 0 | 10520 | 10520 | 0 | 0 | 0 | PASS | PASS |
| vj_router_r4k6 | 1 | 33 | 0/0 | 0 | 18100 | 18100 | 0 | 0 | 0 | PASS | PASS |
| vj_router_r5k3 | 1 | 31 | 0/0 | 0 | 11772 | 11772 | 0 | 0 | 0 | PASS | PASS |
| vj_router_r5k6 | 1 | 36 | 0/0 | 0 | 19724 | 19724 | 0 | 0 | 0 | PASS | PASS |
| vj_router_r6k3 | 1 | 34 | 0/0 | 0 | 12960 | 12960 | 0 | 0 | 0 | PASS | PASS |
| vj_router_r6k6 | 1 | 39 | 0/0 | 0 | 21224 | 21224 | 0 | 0 | 0 | PASS | PASS |
| vj_moe_dot8_swl10 (new) | 8 | 48 | 0/0 | 0 | 6696 | 36904 | 0 | 0 | 0 | PASS | PASS |
| vj_moe_dot8 (unchanged, byte-identical) | 8 | 48 | 0/0 | 0 | 6656 | 36864 | 0 | 0 | 0 | PASS | PASS |
| vj_universal_vm / _nolicm (changed) | 9 | 62 | 0/0 | 0 | 24516 (qsa), mla 24120, index 20316 | 219220 | 0 | 0 | **16** | PASS | PASS except wbinvl1 |

Full machine-readable table for all 89: `reports/hsaco/audit_all_therock.json`; the markdown above is `reports/hsaco/table_ds41.md`.

ABI: `scripts/ds41_abi_check.py` (`reports/abi_check.txt`) reads each kernel's amdhsa notes and checks the packers' sizes: 25/25 PASS (explicit args end exactly where the packer ends; where the kernel lists `hidden_block_count_x` it sits at align_up(size, 8)). The hc/cand/wo_a/gather kernels list no hidden args.

### 5.3 What does not meet your gate as literally worded
- `vj_universal_vm` / `_nolicm`: `buffer_wbinvl1` = 16 in the object. The pre-change object has the same count (verified on a baseline build), so this is pre-existing, not introduced here; the project gate allows it.
- 33 of 89 objects fail the strict *object-level* `.text <= 24,576` reading (multi-kernel objects, e.g. `vj_universal_vm` 219,220 B, `vj_moe_dot8` 36,864 B) and several also `wbinvl1` / `s_bfe_i64` / one VGPR 65 (`vj_ornith_attn`) / one spill (`vj_w75_vocab_q4a8`). All pass the project's per-kernel gate. 29 were not touched by me; the other 4 are `vj_moe_dot8` (byte-identical to before), its new `_swl10` twin, and `vj_universal_vm*` (changed as above). List: the `ok:false` rows of `reports/hsaco/audit_all_therock.json`.

## 6. Files

New: `ops/kernels/vj_ds41_hc.hip`, `vj_ds41_hc_math.hpp`, `vj_ds41_cand.hip`, `core/vm_ds41_dispatch.{hpp,cpp}`, `tests/test_vm_ds41_dispatch.cpp`, `scripts/ds41_abi_check.py`.
Changed: `core/vm_layer_program.{hpp,cpp}` (5 kernels, `Launch::tag/attrs`, `Dispatch::grid_z`), `core/vm_lower_ds41{.hpp,.cpp,_report.cpp}`, `core/vm_engine.{hpp,cpp}`, `core/vm_ling_dispatch.hpp`, `ops/kernels/vj_universal_vm.hip`, `vj_moe_dot8.hip`, `hsaco_gates.txt`, `cmake/hsaco_manifest.cmake`, `cmake/lanes/ds41_step0.cmake`, `CMakeLists.txt` (two header deps), `tests/test_vm_lower_ds41.cpp`, `tests/test_hsaco_manifest.py`.

## 7. Blockers before `Pass-DS41-1` can run (found, not fixed)

1. **wo_a weight format.** The kernel needs a bf16 `[groups][R][dg]` image; the loader provides the FP8->Q8 repack. The packer refuses with a message; the loader needs a bf16 (dequantised) image of `attn_o_a`.
2. **DS41 through the engine is unproven.** `blueprint::Dims` is GGUF-driven; the DS41 safetensors path has no engine numeric path at all (w18 section 6). I added value sizing and a `pack_standalone` branch, but `VmEngine::create` on a DS41 plan was never run.
3. **Ring buffers and the candidate mask are allocated by the engine per launch with zero init**; the hc `mixes` scaling assumption (section 3.1) and `$cand` / `isc` sizing are unvalidated.
4. `idx_build` / `kv_gather` not in the plan (3.3); LatentAttention V = K, attn_sink, inverse RoPE, KPoolGate, Engram, complex-YaRN RoPE and the FP8 repack are still the unverified opcode fits.
5. The `swl10` MoE object is built and gated but not selected by the engine.
6. Launch count 748/token (section 1) will dominate latency.
7. No kernel here has ever run: first live execution is also the first numeric check, so Pass-DS41-1 should be read as bring-up, not parity.

## 8. Ready-to-run `Pass-DS41-1` command (NOT executed; needs a human-authorised GPU slot)

Preflight (read-only snapshot): `/usr/local/bin/gpuq explain --cards 0,1,2` must return `preflight_passed`. Then:

```
/usr/local/bin/gpuq run --cards 0,1,2 --wait 30 --max-sec 300 --purpose ds41-pass1 -- \
  env VEGAJET_HSACO_DIR=/srv/dev-bulk/builds/vj-ds41-1214/w24-wire-ds41-gpu-ops/build-gpu/hsaco \
  /srv/dev-bulk/builds/vj-ds41-1214/w24-wire-ds41-gpu-ops/build-gpu/vegajet bench \
  $MNT/h/LocalAI/ds41-mini13/pack-b-w4 --tp 3 --tokens 128
```

Caveats on this command: the `bench` subcommand and flags are copied from w18's section 9; I have not confirmed `bench` loads a `pack-b-w4` directory (the pack has `pack.json` / `pack.idx` / `pack-0000.vjdata`, no `config.json`), and I did not find a `--trunk-w4` flag on `vegajet` (it exists only on `vj_fp8_pack`; the lowering's `b-trunk-w4` recipe is what the pack was built with). Given section 7, expect it to stop at engine creation with a "wo_a ... must be a bf16 ... image" style refusal rather than run.
