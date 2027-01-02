# W84 Lane D — AR/combine optimization + spin-free collapse fence + prebuilt per-M AQL specs

All changes are in `lane.patch` (applies cleanly to the current `/srv/dev-bulk/vj-ds41-swarm/repo`
working tree; verified with `patch -p1 --dry-run`). No `CMakeLists.txt` edits. No edits to
`ops/kernels/hsaco_gates.txt`; required integrator lines are listed below.

## What changed

1. **Keep all 80 BAR0 ARs; global `VJ_DS41_VERIFY_AR_OPT=1` (default OFF)**
   * Added two versioned kernels without changing the 40-tile / 256-thread / 128-B `ArArgs` ABI or
     the fixed TP=3 reduction order:
     * `vj_ds41_verify_ar_post_v5_opt` in `vj_ds41_verify_ar_post_v5.hsaco`
     * `vj_ds41_verify_combine_v5_opt` in `vj_ds41_verify_compact.hsaco` (fused 7-plane
       combine + FP16 wire push + AR reduce + HC/output epilogue still in one dispatch)
   * Both use the new quad-mapped push path (`v5::push_opt`): one 4-element quad per task
     (`M * quads` tasks) instead of one 8-element pair per task (`M * pushes`), doubling active
     push lanes at M=2..6 and halving per-lane 16-byte load chains. Combine order, FP16 rounding,
     wire bytes and epilogue arithmetic are bit-exact with V5.
   * Host selection is in `ds41_dispatch_hot.cpp`; the template `Key` gains `ar_opt` so AR_OPT and
     non-AR_OPT warm templates never alias. Old V5 kernels remain the fallback kill switch.
   * `vj_ds41_verify_ar_post_v5.hsaco` / `vj_ds41_verify_compact.hsaco` contain both old and new symbols.
2. **Atomic-ticket spin chain removed/fenced**
   * `ds41_verify_collapse_on()` is permanently false: `VJ_DS41_VERIFY_LAUNCH_COLLAPSE=1` can no
     longer arm the W83 dense-fx ticket/wait protocol.
   * `vjfx::collapse_run()` is now a strictly static, spin-free pass; any nonzero sync request or
     fused group is refused byte-identically (packets and patches untouched).
   * No ticketed collapse packet is emitted; old `_fx` objects are never loaded on the collapse path.
3. **Warm submit host glue: prebuilt per-M AQL spec list (armed by `VJ_DS41_VERIFY_AR_OPT=1` or
   `VJ_DS41_VERIFY_PREBUILT_PACKETS=1`)**
   * `KfdBackend::submit_batch_dispatches_impl` (verify branch) builds each rank/chunk's
     `std::vector<AqlPrebakedDispatch>` once per M/template and reuses it on warm submissions,
     refreshing only per-packet kernarg pointers. Metadata hash + source pointer + cache key guard
     hits; cache is cleared on kernel reload/hot swap.
   * This removes per-step 600-packet `kern_` map lookups and 56-B spec rebuilds from `submit_ms`.

## Integrator lines (add to `ops/kernels/hsaco_gates.txt`)

```
vj_ds41_verify_ar_post_v5_opt stream
vj_ds41_verify_combine_v5_opt stream
```

`ops/kernels/vj_ds41_verify_compact.kernargs` already carries `vj_ds41_verify_combine_v5_opt=128`
(inside `lane.patch`). No new CMake target is needed: both new symbols live in the existing
`vj_ds41_verify_ar_post_v5` and `vj_ds41_verify_compact` source files/objects.

## Hard gate table (strict gate, gfx906, offline)

| kernel | VGPR | SGPR | LDS B | scratch/spill | .text B | flat | atomics | gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `vj_ds41_verify_ar_post_v5` (fallback) | 36 | 35 | 1932 | 0 | 5376 | 0 | 0 | PASS |
| `vj_ds41_verify_ar_post_v5_opt` | **36** | 38 | **1932** | **0** | **5368** | 0 | 0 | **PASS** |
| `vj_ds41_verify_combine_v5` (fallback) | 35 | 32 | 968 | 0 | 2616 | 0 | 0 | PASS |
| `vj_ds41_verify_combine_v5_opt` | **32** | 40 | **968** | **0** | **2256** | 0 | 0 | **PASS** |
| `vj_ds41_verify_main_tap` | 14 | 20 | 0 | 0 | 328 | 0 | 0 | PASS |
| `vj_verify_macro_ar` (unchanged) | 22 | 48 | 136 | 0 | 2480 | 0 | 0 | PASS |

* Ceilings: <=40 VGPR, <=12 KB LDS, <=16 KB `.text`, 0 spills, `--no-atomics` gate PASS on both
  modified objects (`--max-vgpr 40 --max-lds 12288 --no-atomics` plus ABI/kernarg map).
* Fences: no SYSTEM dispatch fence added off BAR0; the two `buffer_wbinvl1_vol` instructions per
  V5 kernel instance are the existing BAR0 release/acquire collective protocol (release before
  source flag store, acquire after peer flags observed). Collapse emits no packet at all.
* Spin: 0 atomic-ticket spin loops. AR kernels contain only the BAR0 flag-poll required by the
  TP=3 AllReduce protocol (no atomics, `--no-atomics` PASS). Full log: `logs/strict_gate.log`.

## CPU test logs (all PASS, offline)

```
test_ds41_verify_collapse_cpu   rc=0  DS41 verify launch collapse: spin-free static pass, ticket fence and geometry OK
test_ds41_verify_ar_v5_cpu      rc=0  V5 + AR_OPT: 616 scalar/vector AR replays, both RX banks, abort/timeout and negative controls passed
test_ds41_verify_compact_cpu    rc=0  M2..6: V5 + AR_OPT combine wire parity, corruption control and compact seed guards passed
test_ds41_verify_m12_packets_cpu (pack=meta40, default)            rc=0
test_ds41_verify_m12_packets_cpu (VJ_DS41_VERIFY_AR_OPT=1)        rc=0
test_ds41_verify_m12_packets_cpu (AR_OPT=1 + MACRO_FUSE=1)        rc=0
test_ds41_verify_m12_packets_cpu (LAUNCH_COLLAPSE=1, fenced)      rc=0
test_ds41_verify_ar_post_split  rc=0  (M=2/M=6 boundary schedules unchanged)
test_ds41_defaults              rc=0  promoted toggles + zero-flag serve defaults PASS
test_ds41_raw_sol_v2_cpu        rc=0  SOL V2 offline parity OK (Raw M=1 untouched)
```

Warm template replay under AR_OPT: every warm capture reports `mock_reuse=1 full_hit=1`
(23/23 warm captures in the M=2..12 packet test; e.g. `current pos=107 M=6 total=613 ... mock_reuse=1 full_hit=1`).
Logs are in `logs/`.

## Dispatch delta

* AR_OPT preserves the required fixed 80 BAR0 ARs/step: M=6 total gates stay **613** packets
  (40 x `ar_post_v5_opt` + 40 x `combine_v5_opt`, exact same 40+40 BAR0/SYSTEM positions).
  Packet counts for M=2..12 are unchanged default vs AR_OPT.
* Collapse is fenced: `VJ_DS41_VERIFY_LAUNCH_COLLAPSE=1` now produces the same 613-packet M=6
  static schedule (the old -126 ticket-fusion packets are intentionally gone; the old protocol
  was banned for spin loops).

## Predicted ms/step (offline static estimate; live A/B by integrator)

* `combine_v5_opt`: instruction count 582 -> 470 (-19%), VLD 29 -> 22 (-24%), text
  2616 -> 2256 B (-14%), VGPR 35 -> 32; M=6 combine push lanes 96 -> 192, per-lane 16-B loads
  halved. Expected combine_v5 0.983 ms -> ~0.65-0.75 ms (-0.25 to -0.33 ms).
* `ar_post_v5_opt`: M=6 push lanes 96 -> 192; same 36 VGPR / ~5.37 KB text; body latency is
  lower but the BAR0 peer-wait floor dominates the 2.224 ms. Expected ~1.95-2.10 ms
  (-0.12 to -0.27 ms).
* Warm host spec list prebuild removes the per-step 600-packet map lookup/spec rebuild; expected
  `submit_ms` 0.60 -> ~0.35-0.42 ms (-0.18 to -0.25 ms).
* Total predicted **-0.55 to -0.85 ms/step** at M=6 (conservative vs the -1.0..-1.4 plan estimate;
  AR wait imbalance on the critical path limits body-only gains).
