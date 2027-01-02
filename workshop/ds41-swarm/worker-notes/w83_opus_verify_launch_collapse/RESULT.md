# W83 Opus #1 — DS41 verify launch collapse (offline, CPU-only lane)

**Bottom line:** M=2..6 verify drops by **126 dispatches/step** (mock M=6: 613 → **487**, M=4: 609 → **483**; live estimate M=6 ≈ 633 → **≈ 507**).
M=12 and Raw M=1 do not change. The **≤ 450 target is NOT reached.** Every packet that remains is either
a BAR0/SYSTEM collective (which the contract puts off-limits), or a kernel whose fusion breaks a hard gate
(see "Why not ≤ 450"). GPU numerics and wall-clock are **unverified**: this lane had no GPU access.
The feature is opt-in (`VJ_DS41_VERIFY_LAUNCH_COLLAPSE=1`). It is not promoted.

## What changed

One new device object, `vj_ds41_verify_dense_v5_fx.hsaco` (6 kernels: `vj_verify_dense_v5_m{4,6}_{w4a4,q8,w4a8}_fx`, kernarg 288 B).
Each kernel is the v5 trunk GEMV with optional phases chained **inside one dispatch**:

| fused shape (per layer unless noted) | replaces | removed |
|---|---|---|
| `[WoA v3][quant][W4A4 wo_b]` → `w4a4_fx` (flags Quant\|WoA) | 3 packets | −2 × 40 |
| `[W4A8 qkv][micro_rms]` → `w4a8_fx` (flags Rms) | 2 packets | −1 × 40 |
| `[quant][dense]` and `[q8/w4a8][micro_rms]` outside the layer loop (head/aux) | 2 packets | −6 |
| **total** | | **−126** |

* **Phase chaining** (`ops/kernels/vj_ds41_verify_phase.hpp`): each WG takes an atomic ticket at start, and the ticket
  fixes its role (`[WoA | quant | dense | RMS]` work-groups in execution order). A consumer only waits for
  producers that hold *lower* tickets, and those WGs already started, so the chain cannot deadlock whatever the
  dispatch order or co-residency. Arrive is an AGENT release fence plus a relaxed agent atomic add; wait is an
  agent-scope poll (`s_sleep` back-off) followed by an AGENT acquire (`buffer_wbinvl1_vol`). The 16 B sync block resets itself:
  the last WG to leave zeroes it, so warm template replay needs no host reset.
* **Exact replay of the original grids:** each phase calls the *same* device functions as the standalone kernels
  (`compute_woa_impl`, `quant`, `run_at`, `rms_quant_row`) with virtual block coordinates. `woa_coord` / `quant_coord` /
  `rms_coord` cover the original launch block-for-block (proved in `test_ds41_verify_collapse_cpu`). The RMS tail runs
  6 half-waves (192-thread WG) instead of 8. Each Wave64 computes the full-row sum itself, and each 32-column block is
  independent, so moving blocks between half-waves cannot change any output bit (the coverage test proves the
  6- and 8-half-wave loops visit the same set).
* **Host pass** (`core/ds41_verify_collapse.hpp`, called from `vm_engine.cpp` when a standalone run is expanded into
  its template). A group is fused only when:
  * every member has exactly the launch geometry its standalone kernel accepts;
  * no member is a SYSTEM/BAR0/tropical collective;
  * no template patch targets a non-dense member (the dense args stay at kernarg offset 0, so dense patches stay offset-stable).

  Patch packet indices (including Coprune `down_packet`) are remapped. The fused packet and the packet after it get
  the barrier bit, so the ordering matches the barriered sequence they replace. The template `Key` gains `collapse`, so templates built with
  and without the flag never alias.
* **Refactors are codegen-neutral:**
  * `vj_ds41_verify_dense_v5.hip`: `run_at`, `quant<Four, Virtual>`, `quant_block`, and `#ifndef VJ_DENSE_V5_BODY_ONLY` guards.
  * `vj_ds41_verify_woa_v3.hip`: `compute_woa_impl<Virtual>` and `compute_woa_at`.
  * `vj_ds41_rms_quant.hip`: `HalfWaves` template parameter (default 8).

  Every hsaco that includes one of these sources is **byte-identical** to the baseline (whole-file sha256):
  dense_v5, woa_v3, woa_v3_m12, micro_batch, rms_quant, rms_quant_fast, dual_qkv_rms, dual_qkv_rms_v2, tail_fused.
  See `logs/unchanged_kernels_identity.txt`.

## Dispatch histograms (MockBackend, 40 layers, TP=3, pack `w82…/work/meta40`, rank 0; all 3 ranks equal)

Before = live working tree (df41fc7 + uncommitted). After = this patch with `VJ_DS41_VERIFY_LAUNCH_COLLAPSE=1`.
With the flag off, the patched tree gives the same histogram as the baseline for every M (checked by diff).

| capture | M=2 | M=3 | M=4 | M=5 | M=6 | M=7..12 |
|---|---:|---:|---:|---:|---:|---:|
| before, pos 106 | 605 | 607 | 609 | 611 | 613 | 694..704 |
| after, pos 106 | 479 | 481 | 483 | 485 | **487** | 694..704 (unchanged) |
| before, pos 130 (crosses 128 cut) | 645 | 647 | 649 | 651 | 653 | 734..744 |
| after, pos 130 | 519 | 521 | 523 | 525 | 527 | 734..744 |
| warm pos 107/131 | mock_reuse=1, full_template_hit=1 for every M (template replay unchanged) | | | | | |

The live M=6 count (633) is the mock count + 20 (live-only packets), so after ≈ **507** live.

#### M=4 (pos=106, rank 0, cold capture)

| kernel | before | after | Δ |
|---|---:|---:|---:|
| `vj_ds41_engram` | 2 | 2 | |
| `vj_ds41_engram_gather` | 8 | 8 | |
| `vj_ds41_fp4_row_fast_m12` | 8 | 8 | |
| `vj_ds41_hc_pre` | 1 | 1 | |
| `vj_ds41_head_batch_m4` | 1 | 1 | |
| `vj_ds41_head_batch_prep` | 1 | 1 | |
| `vj_ds41_micro_aux` | 4 | 4 | |
| `vj_ds41_micro_rms` | 44 | 0 | -44 |
| `vj_ds41_pool_m12` | 4 | 4 | |
| `vj_ds41_verify_ar_post_v5` | 40 | 40 | |
| `vj_ds41_verify_combine_v5` | 40 | 40 | |
| `vj_ds41_verify_seed_bf16` | 1 | 1 | |
| `vj_verify_dense_v5_m4_q8` | 12 | 7 | -5 |
| `vj_verify_dense_v5_m4_q8_fx` | 0 | 5 | +5 |
| `vj_verify_dense_v5_m4_w4a4` | 40 | 0 | -40 |
| `vj_verify_dense_v5_m4_w4a4_fx` | 0 | 40 | +40 |
| `vj_verify_dense_v5_m4_w4a8` | 41 | 0 | -41 |
| `vj_verify_dense_v5_m4_w4a8_fx` | 0 | 41 | +41 |
| `vj_verify_dense_v5_quant` | 42 | 0 | -42 |
| `vj_verify_macro_attn` | 40 | 40 | |
| `vj_verify_macro_chain` | 40 | 40 | |
| `vj_verify_macro_router` | 40 | 40 | |
| `vj_verify_pmc_down4` | 40 | 40 | |
| `vj_verify_pmc_gu4` | 40 | 40 | |
| `vj_verify_pmc_hc6` | 40 | 40 | |
| `vj_verify_pmc_pre6` | 40 | 40 | |
| `vj_woa_w4_verify_v3` | 40 | 0 | -40 |
| **total** | **609** | **483** | **-126** |

#### M=6 (pos=106, rank 0, cold capture)

| kernel | before | after | Δ |
|---|---:|---:|---:|
| `vj_ds41_engram` | 2 | 2 | |
| `vj_ds41_engram_gather` | 12 | 12 | |
| `vj_ds41_fp4_row_fast_m12` | 8 | 8 | |
| `vj_ds41_hc_pre` | 1 | 1 | |
| `vj_ds41_head_batch_m6` | 1 | 1 | |
| `vj_ds41_head_batch_prep` | 1 | 1 | |
| `vj_ds41_micro_aux` | 4 | 4 | |
| `vj_ds41_micro_rms` | 44 | 0 | -44 |
| `vj_ds41_pool_m12` | 4 | 4 | |
| `vj_ds41_verify_ar_post_v5` | 40 | 40 | |
| `vj_ds41_verify_combine_v5` | 40 | 40 | |
| `vj_ds41_verify_seed_bf16` | 1 | 1 | |
| `vj_verify_dense_v5_m6_q8` | 12 | 7 | -5 |
| `vj_verify_dense_v5_m6_q8_fx` | 0 | 5 | +5 |
| `vj_verify_dense_v5_m6_w4a4` | 40 | 0 | -40 |
| `vj_verify_dense_v5_m6_w4a4_fx` | 0 | 40 | +40 |
| `vj_verify_dense_v5_m6_w4a8` | 41 | 0 | -41 |
| `vj_verify_dense_v5_m6_w4a8_fx` | 0 | 41 | +41 |
| `vj_verify_dense_v5_quant` | 42 | 0 | -42 |
| `vj_verify_macro_attn` | 40 | 40 | |
| `vj_verify_macro_chain` | 40 | 40 | |
| `vj_verify_macro_router` | 40 | 40 | |
| `vj_verify_pmc_down6` | 40 | 40 | |
| `vj_verify_pmc_gu6` | 40 | 40 | |
| `vj_verify_pmc_hc6` | 40 | 40 | |
| `vj_verify_pmc_pre6` | 40 | 40 | |
| `vj_woa_w4_verify_v3` | 40 | 0 | -40 |
| **total** | **613** | **487** | **-126** |

#### M=12 (pos=106, rank 0, cold capture)

| kernel | before | after | Δ |
|---|---:|---:|---:|
| `vj_ds41_engram` | 2 | 2 | |
| `vj_ds41_engram_gather` | 24 | 24 | |
| `vj_ds41_fp4_row_fast_m12` | 8 | 8 | |
| `vj_ds41_hc_pre` | 1 | 1 | |
| `vj_ds41_head_batch_m12` | 1 | 1 | |
| `vj_ds41_head_batch_prep` | 1 | 1 | |
| `vj_ds41_micro_aux` | 4 | 4 | |
| `vj_ds41_micro_rms` | 44 | 44 | |
| `vj_ds41_pool_m12` | 4 | 4 | |
| `vj_ds41_verify_ar_post_v5` | 80 | 80 | |
| `vj_ds41_verify_router_onepass_m12` | 40 | 40 | |
| `vj_verify_dense_v5_m12_q8` | 12 | 12 | |
| `vj_verify_dense_v5_m12_w4a4` | 40 | 40 | |
| `vj_verify_dense_v5_m12_w4a8` | 41 | 41 | |
| `vj_verify_dense_v5_quant` | 42 | 42 | |
| `vj_verify_down_v5_combine` | 40 | 40 | |
| `vj_verify_macro_attn` | 40 | 40 | |
| `vj_verify_macro_chain` | 40 | 40 | |
| `vj_verify_pmc_down12` | 40 | 40 | |
| `vj_verify_pmc_gu12` | 40 | 40 | |
| `vj_verify_pmc_hc12` | 40 | 40 | |
| `vj_verify_pmc_pre12` | 40 | 40 | |
| `vj_verify_pmc_prep12` | 40 | 40 | |
| `vj_woa_w4_verify_v3_m12` | 40 | 40 | |
| **total** | **704** | **704** | **+0** |


## Hard gates

| gate | result |
|---|---|
| ≤ 40 VGPR (6 waves/SIMD) | max 40 (m6_w4a8_fx). Baseline m6_w4a8 is also 40 |
| ≤ 12 KB LDS | max 12,100 B (m6_w4a8_fx) vs 12,096 B baseline m6_w4a8: the same 5 WG/CU class, no cliff crossed |
| ≤ 16 KB .text | max 9,244 B per kernel |
| 0 scratch / spills / flat | 0 / 0 / 0 (SGPR ≤ 71, 0 SGPR spills) |
| fences | fused packets: `system_collective=0`, `bar0_collective=0` (AGENT scope). The test asserts this on every rank and also asserts every BAR0 packet keeps its SYSTEM fence (count unchanged: 81 + 2M). Device code uses agent scope only: 36 `global_atomic_add`, 12 `buffer_wbinvl1_vol` (agent acquire), no system-scope atomics |
| warm AQL replay | reuse=1 / full_template_hit=1 at warm pos 107/131/109 for M=2..6 with collapse on (packets test, collapse variants) |
| Raw M=1 | untouched. Collapse is gated to `2 ≤ M ≤ 6` in the template key, in `vjfx::kernels()` and in `collapse_run()`. RawReplay code is not modified. `test_ds41_raw_sol_v2_cpu` passes |
| `vj_strict_gate.py` (live repo copy) | PASS, rc=0 (sol_v2 contract `--max-vgpr 40 --max-lds 12288 --kernarg-map`, default, and `--audit`). `vj_hsaco_gate` PASS |

hsaco: `hsaco/vj_ds41_verify_dense_v5_fx.hsaco` sha256 `cc6e2b1dfccddb378ce82fb30cb01388b366a6d4a279b1729d534e3ec969a33e`
(compiled with therock-7.12 hipcc `--offload-arch=gfx906 -O3 -fuse-cuid=none -mllvm -disable-machine-licm`, the same flags cmake uses).

| kernel | VGPR | SGPR | LDS B | scratch | .text B | spills |
|---|---:|---:|---:|---:|---:|---:|
| vj_verify_dense_v5_m4_w4a4_fx | 37 | 71 | 2580 | 0 | 8292 | 0 |
| vj_verify_dense_v5_m4_q8_fx | 36 | 56 | 2308 | 0 | 6972 | 0 |
| vj_verify_dense_v5_m4_w4a8_fx | 38 | 56 | 8068 | 0 | 8444 | 0 |
| vj_verify_dense_v5_m6_w4a4_fx | 39 | 71 | 3860 | 0 | 8748 | 0 |
| vj_verify_dense_v5_m6_q8_fx | 37 | 56 | 3460 | 0 | 7536 | 0 |
| vj_verify_dense_v5_m6_w4a8_fx | 40 | 56 | 12100 | 0 | 9244 | 0 |

Full gate output: `logs/isa_gate_dense_v5_fx.txt`. The compiler warns `m6_w4a8_fx: desired occupancy 6, final 4`.
The baseline `vj_verify_dense_v5_m6_w4a8` gets the identical warning, because LDS bounds both kernels to 5 WG/CU.

## CPU tests

* `test_ds41_verify_m12_packets_cpu` was **already failing on the untouched live tree** (`logs/BASELINE_…unmodified_test.log`).
  Its constants predate the promoted layout: ar_post_v5/combine_v5, pmc_*, skip-idx-short; the promoted defaults also
  arm macro-fuse on the second run, so the old wide branch never ran. I rebased its expectations on measured live values and added
  collapse checks:
  * totals for every (M, pos, selector, split);
  * fused kernarg/phase/grid consistency, a single shared sync block, and barriers on both sides of each fused packet;
  * SYSTEM fence kept on every BAR0 packet;
  * no `_fx` objects when collapse is off or M > 6.

  It now passes in all four configs (plain, macro, collapse, collapse+macro; 65 runs each) and in `--math`.
  The new ctest `test_ds41_verify_collapse_packets_cpu` runs it with `VJ_DS41_VERIFY_LAUNCH_COLLAPSE=1`.
* New `test_ds41_verify_collapse_cpu` covers:
  * phase coverage (WoA/quant/RMS);
  * `phases()` accept/reject rules;
  * `collapse_run` output, kernarg bytes, barriers, patch remap, and 13 refusal cases;
  * a threaded model of the ticket protocol (1/3/16 resident slots, random order, 3 back-to-back launches on one self-resetting sync block).
* `ctest -R ds41` (patched): 169 tests, 152 pass, 17 fail (`logs/ctest_patched.log`). There are **no regressions**. Full baseline sweep (`logs/ctest_base.log`): 167 tests, 19 fail. These are the same 17 plus `test_ds41_verify_m12_packets_cpu` and `test_ds41_verify_macro_packets_cpu`, which this patch fixes. No test fails only in the patched tree. The 19 non-passing tests fail, or are Not Run / Skipped,
  identically in the baseline tree (`logs/ctest_base_failset.log`). Causes: prefill hsacos not built, the `vegajet` binary
  not built, a sparse metadata pack, and stale prefill-safety expectations.
  Named tests: `test_ds41_verify_m12_packets_cpu` ✔, `test_ds41_verify_m12_rows_cpu` ✔, `test_ds41_raw_sol_v2_cpu` ✔,
  `test_ds41_defaults` ✔, `test_ds41_verify_collapse_cpu` ✔.

## Why not ≤ 450 (blockers, measured on this tree)

After collapse, M=6 = 487 = **11 packets/layer × 40 = 440** + 47 outside the loop (engram 14, fp4_row 8, pool 4, micro_aux 4, q8 12, head/hc_pre/seed 4, extra W4A8 1). The per-layer packets alone already come to 440, so ≤ 450 also needs the out-of-loop packets cut to ≤ 10. What is left per layer:
* **BAR0/SYSTEM collectives** `ar_post_v5`, `combine_v5`: 80. Off-limits by contract.
* **pmc_hc6 + macro_router**: the fused text would be 13.9 KB + 16.2 KB, over the 16 KB `.text` cap.
* **pmc_pre6 + macro_attn**: baseline attn is already at 41 VGPR / 11,380 B LDS, so any prologue breaks ≤ 40 VGPR or crosses the LDS cliff.
* **pmc_gu6 + pmc_down6**: the combined LDS is > 16 KB, and the kernarg would be 304 B, over the 288 B slot.
* **macro_chain**: its patches (Position/undo) target it directly, and it already uses the whole VGPR budget.

Reaching ≤ 450 needs ≥ 37 more removals. Small gate-safe extras are about −4 each:
* micro_aux onto a q8 head;
* paired q8 denses;
* paired fp4_row.

Even together they would not get close, so the remaining step is a rewrite of router/hc or attn under the caps. That is out of scope for this lane.

## Risks / what must be verified on GPU (live A/B)

1. Bit-exact verify logits with the flag on vs off at M=2..6 (pos below and across 128), plus selector runs.
2. Wall-clock: about 126 fewer launches/step. At about 5–10 µs per barriered launch, the expected saving is about 0.6–1.3 ms/step,
   **not** the 6–8 ms needed for 16 ms/step. Consumer WGs that start early spin (with `s_sleep`) while short head phases
   finish. This is no worse than the barrier it replaces, but it must be measured.
3. Run `vj_strict_gate.py --audit` on the cmake-built object (the cmake rule is registered in `CMakeLists.txt` and `hsaco_manifest.cmake`).

## Files

* `verify_launch_collapse.patch`: a `git apply`-able diff against `/srv/dev-bulk/vj-ds41-swarm/repo` working tree
  (df41fc7 + uncommitted). Checked by applying it to a fresh copy, which reproduced the working tree exactly.
  It has 18 files: 5 new (`core/ds41_verify_collapse.hpp`, `ops/kernels/vj_ds41_verify_{phase.hpp,dense_fx.hpp,dense_v5_fx.hip}`,
  `tests/test_ds41_verify_collapse_cpu.cpp`) and 13 modified (cmake ×3, `ds41_dispatch_hot.{hpp,cpp}`,
  `vm_engine.{hpp,cpp}`, `hsaco_gates.txt`, `sol_v2.abi`, dense_v5/woa_v3/rms_quant `.hip`, packets test).
* `hsaco/`: `vj_ds41_verify_dense_v5_fx.hsaco` plus `SHA256SUMS`.
* `logs/`: gate output, identity proof, ctest logs, packets-test logs per config.
