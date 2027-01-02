# w28 DS41 bring-up readiness report

Workspace: `/srv/dev-bulk/builds/vj-ds41-1214/w28-ds41-bringup-ready` (`src/` from w24). No GPU was touched; all work was CPU and compile-only with TheRock 7.12.

## Status: offline blockers closed, with one honest gap

`vegajet bench <pack> --tp 3 --dry-run` passes. A **non-dry-run still stops with VJ-E0019 ("no DS41 pack executor")**. `VmEngine` has no DS41 pack front-end, so Pass-DS41-1 cannot yet run decode from the pack. What is done is the loader, the format and ABI work, and the validation. The step that remains is the engine front-end that takes `lower_ds41`'s TokenPlan.

## Blockers

1. **Pack loading.** `core/vm_weight_upload.*` has pack mode (`pack.json`, `pack.idx`, `pack-0000.vjdata`). `core/ds41_bringup.*` builds `Dims` and the TokenPlan from the source `config.json` and validates the weight mapping. `TokenPlan::missing = 0`.
2. **wo_a bf16.** FP8 block-32 is dequantized to `[8][1024][4096]` bf16, 67,108,864 B per layer, via `core/fp8_block_bf16.*`. The Q8 repack and the FP8-sized image are refused.
3. **Activation quant.** `assign_activation_formats` flags `Sub4Activation` on quantise producers whose consumers are all Dot8. Mixed consumers are reported as a named gap. The engine and the CPU interpreter honour the flag. `vj_moe_dot8_swl10.hsaco` is selected when swiglu_limit > 0 (`core/moe_dot8_select.hpp`, swapped in `load_hsaco_dir`).
4. **Engram io_uring.** `core/vj_engram_iouring.*` and `core/vj_engram_prefill_cache.*` come from w19 and are two-region. Plain `IORING_OP_READ` + O_DIRECT only; all `READ_FIXED` code was removed.
5. **planar_repack and DSpark shortlist.** The planar->row-interleaved repack is applied at H2D time and is opt-in (`VEGAJET_SUBWAVE_PLANAR=1`). The shortlist loader/validator and `vj_dspark_shortlist_argmax.hsaco` loading are armed by `VEGAJET_DSPARK_SHORTLIST=<file>`.
6. **dump-hidden.** `core/ds41_dump_hidden.*` has the npz writer, the key contract and the marker. `ds41-dump-hidden/1` is in `strings build-gpu/vegajet`.

## Verification (exact results)

| Check | Result |
|---|---|
| `build-cpu` / `build-gpu` (gfx906, TheRock 7.12) | both build, rc=0, `vegajet` linked |
| `build-gpu/vegajet bench <pack> --tp 3 --dry-run` | rc=0, "dry-run: PASS" |
| Dry-run detail | 1212 tensors, 1165 expected / 1165 mapped / 0 missing, 249 launches per token, 0 fallbacks, wo_a bf16 accepted, swl10 selected |
| `strings build-gpu/vegajet \| grep ds41-dump-hidden/1` | present |
| `vj_hsaco_gate` over 180 objects | rc=0, no FAIL (see `gate.log`) |
| `vj_isa_scan` over 180 objects | rc=0, no FAIL, lds_dword=0 (see `isa.log`) |
| `ds41_abi_check.py` | 25 PASS, 0 FAIL |
| `private_segment_fixed_size` | 0 on every object; `vj_universal_vm` stays 0 B |
| New objects | `vj_dspark_shortlist_argmax` max 45 VGPR and 8,992 B; `vj_moe_dot8_swl10` max 48 VGPR and 6,696 B; both with 0 spills |
| `vj_universal_vm` | max 62 VGPR, 24,516 B (<= 24,576) |
| `bash tools/privacy_audit.sh` | PASS rc=0 (working tree only; history scan skipped, baseline commit unavailable) |
| New unit tests | `test_ds41_bringup_units`, `test_engram_two_region`, `test_subwave_planar_upload`, `test_dspark_shortlist`, `test_ds41_dump_hidden` and `test_ds41_pack_dryrun` all pass |
| Full CPU `ctest` (375 tests) | 7 failures, the same set as w24's baseline: test_model_blueprints, test_tools, test_cli_reference, test_interp_dense_qwen3, test_offline_ref_hy4_tp3, test_universal_e2e, test_vm_layer_program |
| `test_hsaco_manifest` | initially failed on the ds41_step0 lane count after I added `vj_dspark_shortlist_argmax`. I updated the expectation 20 -> 21 and it now passes. I did not rerun the full suite after that one-line change. |

Test details:
- The int4 Dot8 path has 6.5% max relative error against the reference. Int8 activations fed to Dot8 give about 100% error, which demonstrates the mismatch the fix addresses.
- The Engram test compared 603 rows with 0 mismatching bytes. It ran on the build dir, **not on the ntfs3 mount**.
- The numpy npz test skips under the system python. It passes with `VJ_NUMPY_PYTHON=/srv/dev/opt/venvs/ds41-ref/bin/python`.

## Real pack defects found (pack-b-w4)

1. 18 tensors (`layers.N.hc_attn_base` and `hc_ffn_base`, layers 0, 1, 3-9) are truncated to the first 10 of 24 floats. The pack bytes are a strict prefix of the checkpoint. The converter's expert-prune rule hit a non-expert tensor. The dry-run lists these as `source_overrides`, so the executor must read them from the checkpoint, or the pack needs a re-pack.
2. The three MTP/DSpark blocks store 10 of 128 experts while their routers select among 128, so a pick >= 10 reads past the bank. **DSpark is not runnable from this pack.** The backbone is unaffected.

## Not wired (needs follow-up)

- The DS41 pack executor front-end in `VmEngine`, which is the VJ-E0019 stop above.
- Per-layer hidden capture inside the engine step for `--dump-hidden`. Only the writer, the Sink, the key contract and the bench plumbing exist. The parity key naming was checked against the golden, not an engine numeric run.
- DSpark draft-head kernel dispatch. Only the loader, the validation and the object load exist.
- Sub-wave kernel dispatch. The repack is opt-in and the engine does not dispatch sub-wave kernels.

## Pass-DS41-1 command (once `gpuq` is clear and the executor is wired)

```
W=/srv/dev-bulk/builds/vj-ds41-1214/w28-ds41-bringup-ready
/usr/local/bin/gpuq run --cards 0,1,2 --wait 30 --max-sec 300 --purpose ds41-pass1 -- \
  env VEGAJET_HSACO_DIR=$W/build-gpu/hsaco \
  $W/build-gpu/vegajet bench $MNT/h/LocalAI/ds41-mini13/pack-b-w4 --tp 3 --tokens 128
```

Until the executor lands, this prints VJ-E0019 and exits 3 without running decode.
