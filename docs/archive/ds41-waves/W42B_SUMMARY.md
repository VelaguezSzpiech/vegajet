# W42B — compact GU and routed Q2 (offline)

Both candidates are **default off**. No live device work or benchmark timings. The ≥2× GU, ≥1.4× Q2, 350+ verify tok/s and 150 raw tok/s goals are targets, not results. Q2 changes weights and can change generated tokens; exact parity below refers to arithmetic on the same weights, not to Q2 reproducing the Q3 model.

## Selection and implementation

- `VJ_DS41_VERIFY_GU_COMPACT=1` selects compact GU ahead of v6/v5. The prep packet uses the existing CoPrune/AcceptMoE selectors. Four waves ballot the surviving route IDs, collapse duplicates and stably sort the live experts by descending token count. Shared W4 runs first and fills inactive routed slots with zeros. The 192-byte ABI and v3 scratch are reused; the count and owner sets occupy the slot padding. A barrier precedes a fixed grid of 240 × 256 threads striding over `(expert, 32-output block)` tasks. Gate and up share activation staging and the same K loop. Singletons stage all 160 blocks once. Multi-owner tiles reuse each weight pair across owners, retaining the original lane reduction, SwiGLU clamp and Q8 layout.
- `VJ_DS41_Q2_MOE_LAYERS=0,2-3,39` is an example, not a recommended quality setting. For eligible TP=3 K7 layers, lower to fused GU with signed Q8 activations, transcode routed gate/up slabs from Q3 to Q2 at upload, and optionally include down with `VJ_DS41_Q2_DOWN=1`. Shared banks stay W4. The legacy hybrid Sub4 path is separate. Selected layers keep the adjacent GU/down launches rather than entering the Q3-only FFN boundary fusion. The raw kernels use the 512-thread K7 v2 packet layout, 5120 × 768 rank-local geometry, FP16-wire AR and optional HC post. The new mode also selects compact verify; optional Q2 down selects split v4 GEMV + AR. Selected layers use the batched paths, not one raw GU per token.
- Routed row storage drops from 14 to 10 bytes per 32 weights, including metadata. This gives a **1.4× routed-only byte ratio**, not a 1.4× throughput guarantee. Shared W4, activation traffic, overlapping vector reads, barriers, and peer communication all reduce the benefit. The raw path uses b64 loads, not x4; it is a separate performance risk. See `DIAGNOSIS.md` for discarded experiments.

## Offline evidence

TheRock gfx906, `-O3`, `-mllvm -disable-machine-licm`. All 11 symbols passed strict gate and required ISA audit. No private or SGPR spills, forbidden LDS-direct loads, `s_bfe_i64` or audit hazards. Explicit sizes were checked against the first hidden block-count offset. Raw Down disassembly shows the three peer stores, per-wave VMEM drain, barrier, leader drain/invalidate before publication, and coherent polling. This is not a hardware coherence test.

| Entry (M4 / M6 where paired) | VGPR | LDS bytes | Text bytes | Explicit bytes |
|---|---:|---:|---:|---:|
| Compact prep | 16 / 16 | 3880 / 3880 | 7648 / 7736 | 192 |
| Compact Q3 GU | 40 / 40 | 8704 / 10752 | 13488 / 16564 | 192 |
| Compact Q2 GU | 38 / 39 | 8704 / 10752 | 12484 / 15320 | 192 |
| Q2 verify down | 36 / 38 | 11784 / 15896 | 9308 / 9356 | 112 |
| Raw Q2 GU | 35 | 7808 | 4140 | 112 |
| Raw Q2 down | 31 | 10612 | 4680 | 256 |
| Raw Q2 local down | 31 | 10608 | 2860 | 256 |

Static x4/VMWAIT: Q3 GU 3.42, Q2 GU 3.15 / 3.42, Q2 verify down 2.67. Raw kernels have two MUL32 sites per symbol and no x4 loads. Offline artifacts: `build42/hsaco/`, `build42/SHA256SUMS`, `build42/gate-final.log`.

`build42/cpu/` contains the Release CLI and both benchmark executables. The five CMake gfx906 objects in `build42/gpu/hsaco/` match the standalone gated objects byte for byte; the GPU configuration also built `vegajet` and both benchmarks with their baseline objects (`build42/gpu-cli.log`, `build42/objects.log`, `build42/bench-build.log`). `build42/focused.log`: 15/15 focused tests passed. CPU tests cover duplicate/empty/pruned schedules, exactly-once placement, scalar vs striped Q8 blocks, Q3→Q2 image conversion and signed dots at both widths with deliberate corruption controls, mock dispatch/epoch patching and mixed-layer template replay. `build42/python2.log`: Python harness 268 tests, 1 skipped, no failures.

Full CPU CTest: 506 registered, **484 passed, 16 skipped, 6 failed after reruns**. The first run (`build42/ctest.log`) had ten failures. Four cleared: the strict negative suite with its hardcoded fixture directory mapped into the worktree, the prefill oracle with three offline prefill objects, upstream smoke with a matching LLVM reader, and the refreshed DS41 manifest count (124 existing + 5 new). See `build42/strict-neg.log`, `build42/prefill.log`, `build42/llvm-tests.log`.

The six remaining failures were reproduced with identical failure diagnostics in a separate Release build of parent `3be302a` (`build42/base-build-repro.log` vs `build42/cpu-repro.log`): `test_cli_reference` (existing help/doc drift), `test_interp_dense_qwen3` (Flint TP memory bounds), `test_vm_lower_bailingmoe3` (W4 fusion), `test_offline_ref_hy4_tp3` (shard expectations), `test_universal_e2e` (drafter/replica assertions) and `test_vm_layer_program` (opcode inventory). The new environment rows leave the CLI drift set unchanged. External-fixture skips include `test_ds41_engine_bind` and `test_vm_lower_ds41`; synthetic lowering and packet tests ran.

## Coordinator measurements still required

Use the rig queue on a leased card with a complete HSACO directory including baseline objects. `vj_bench_verify_gu HSACO_DIR` compares v5, v6 and compact Q3 at M=4/6, U=10/12/18/24, checking exact codes/scales/sums before timing prep + compute. `vj_bench_q2_moe HSACO_DIR` compares Q3 and Q2 GU + local down for M=1/4/6 against per-format scalar CPU oracles. Both rotate four non-aliasing weight images to exceed cache capacity; neither measures AR. Separately test TP=3 status, AR/HC, greedy token parity for compact Q3, and Q2 quality/acceptance versus Q3 for each layer list and down setting before considering promotion.
