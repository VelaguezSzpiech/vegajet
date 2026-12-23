---
name: vegajet-fast-debug-loop
description: VegaJet quick builds, HSACO manifests and strict gates, MI50 microbench, twin2, hot-socket parity and zero-sync MRI.
---

# Fast debug loop

Keep experiments offline. Only the coordinator admits hardware work under a monitored lease; follow [BAR0 and TP=3](../../vegajet-mi50-runtime/references/bar0-tp3.md) for cold loads and drain.

## Build and gate
- Compile experiments directly with `hipcc --genco --offload-arch=gfx906 -O3` or `fast_lab/fast_compile_gate.py`. No CMake registration until promotion.
- Use `tools/vj_fast_gate.sh` for CPU checks. Build in private worktrees under `$VJ_WORK_ROOT` with 4-slot `flock`, `nice -n 15`, `-j2` and ≥16 GiB free. Pause before cold uploads.
- Cross-worktree ccache: `$VJ_WORK_ROOT/cache/ccache`, 40 GiB, `base_dir=$VJ_WORK_ROOT`, `hash_dir=false`, `compiler_check=content`.
- Gate with `tools/vj_strict_gate.py --max-vgpr <N> --src <hip> <file.hsaco>` and matching host ABI maps. Run `--audit` separately for x4/wait and hazards; it is not fail-closed.
- Require zero spills and `s_bfe_i64`, check dequant `v_mul_lo_u32`, ELF hidden X offset vs `kernarg_bytes`, workitem divisibility, nonzero VA and ring capacity.
- Promotion: register new symbols in `ops/kernels/hsaco_gates.txt`, update the lane count in `tests/test_hsaco_manifest.py`, rebuild affected objects, generated tables and gate binary together. Relink with `nice -n 15 ninja -C build-gpu -j4 vegajet`.
- Every deployed bundle and `hsaco_dir` overlay needs three-column `SHA256SUMS`: `<sha256> <decimal bytes> <relative path>`. Plain two-column `sha256sum` output fails. Check exact size, digest and `_nolicm` precedence.
- A valid hash does not prove classification, ABI, ISA safety or dispatch. Stale gate binaries and orphaned pre-rename objects caused refusals. Rebuild a clean matching bundle; never bless stale files by rehashing them.

## Test cheapest first
1. Same-card A/B in `evald.py` or `resident_benchd.py` with rotating >32 MiB buffers. Use `rocprofv3` on survivors (waves, LDS conflicts, TCC hits/misses).
2. Test `packs/ds41-twin2`: verify lowering, BAR0, `reuse=1` and `--expected-launches` before the full pack.
3. One TP3 load per admission: `VJ_HOTSWAP_ALLOW_DYNAMIC_M=1`, `vegajet bench <pack> --serve-socket <sock> --idle-timeout 300`. Swap via `hsaco_dir` or `swap_one`.
4. Require nonempty `swapped`; `Device::reload_hsaco` must invalidate raw, verify and DSpark prebaked rings. Verify actual symbol use, launch count, SHA and `--sol-floor-ms`.
5. Pace heavy evals 3–4 s and verify clocks. Require >1% over both base → candidate → base flanks, exact `output_sha256` and clean drain. Stop on clock collapse.

## Measure and diagnose
- Pair instrumented and clean requests with identical inputs. Report clean tok/s only; match output hashes and separate Raw, MTP and prefill. Context allocation is not prompt length.
- Zero-sync MRI: `VJ_DS41_VERIFY_MRI=1`, `VJ_DSPARK_MRI=1`, `VJ_SUBPHASE_MRI=1`, `VJ_DS41_TAG_MRI=1`, socket `mri=True`. Avoid `VJ_SYNC_STEP`. Missing GPU stamps mean unknown, not zero.
- Track dispatches, `reuse`, template builds, submit, gather, uploads, `cost(M)`, `k_hist` and rank skew. Check `VJ_PLAN_AUDIT_JSON` for silent fallback. Isolate bandwidth loss by removing activation loads, then testing weights alone vs stream.
- First mismatch: one step with `VJ_DUMP_LAYER=0` / `VJ_PARITY_TRACE=1`, CPU oracle and negative control. Write `DIAGNOSIS.md` before a third attempt. Freeze the harness during sprints.
- Coordinator only: transient latch → `gpuq recover --dry-run --json` then `gpuq recover` if allowed. Refusal is final. Never remove HOLD.
