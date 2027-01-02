# READY 12-26 23:00 (lane ffn / int8): DROP, no card run requested

## Decision
DROP: 8-bit `v_dot4_i32_i8` for the largest prefill product (`qa+gate+kv_a`, 128 rows)
is at parity with today's exact FP32 x Q8 kernel in the simulator and has relL2 5.34e-3.

| arm (SIMULATED, 3d90b9a1ce3b) | us / launch | us/token (41 layers) | relL2 vs exact FP32 |
|---|---|---|---|
| today `vj_hy41_pre_diag` (engine_v21) | 554.49 | 177.6 | reference (exact FP32) |
| new `vj_hy41_pre_quant_i8` + `vj_hy41_pre_diag_i8` | 4.55 + 549.52 = 554.07 | 177.5 | 5.336e-3 |

Speedup 1.0008x (noise/parity); per-matrix relL2 5.333e-3 / 5.336e-3 / 5.350e-3
(q_a 1024, gate 5632, kv_a 576 rows; cols 3072, chunks 512/512/128). Counters zero,
no NaN; sample outputs agree with today's exact FP32 and with double.

## Why
Today's diag is arithmetic-bound (91% arithm busy of 554 us, FP32 floor ~429 us).
`v_dot4_i32_i8` cuts arithm to 35% but has no DPP/SDWA form, so it is load-bound at
70% loads busy (~388 us) vs 36% today; LDS staging and other tilings were slower
(see NOTES.md table: totals 554.1 to 1045.1 us). At parity + 5.34e-3 relL2 there is
nothing to promote and no card run is worth the heat.

## What is in the tree
- Worktree `/srv/dev-bulk/builds/hy41/ffn/int8` (base 2cb43c1a engine_v21),
  branch `hy41/ffn-int8`, commits `1031561d`, `5142d1b1`.
- `ops/kernels/vj_hy41_prefill_i8.hip` (quantiser + v_dot4 diag kernel, 63 VGPR,
  2048 B LDS, 0 spills), `tools/hy41_int8_probe.cpp` (one-card / simulator probe).
- Artifacts outside worktree: `/srv/dev-bulk/builds/hy41/ffn/int8-out/`
  (`vj_hy41_prefill_i8.hsaco`, `hy41_int8_probe`, `full_sim_final.log`).
- Full log: `/srv/dev/projects/hy41-flash/ffn/work/int8/NOTES.md`,
  final simulator log `/srv/dev/projects/hy41-flash/ffn/work/int8/full_sim_final.log`.

## Exact simulator command (already run; no card command)
```
cd /srv/dev-bulk/builds/hy41/ffn/int8-out
/srv/dev/projects/hy41-flash/sim.sh timeout 600 /srv/dev/projects/irongate/sim/forecast \
  ./hy41_int8_probe /srv/dev-bulk/builds/hy41/prefill/engine_v21/mod/vj_hy41_prefill_dense.hsaco \
  ./vj_hy41_prefill_i8.hsaco --iters 0
```
If a card confirmation is ever wanted (not requested): same probe on card 0 via
card.sh, pass = `RESULT relL2 <= 1e-2`, `counters zero, nan 0`, both arms run and
`MEASURED ... new <= 0.85 * old` would be needed to be worth keeping. Forecast says
it will be ~1.00x, hence DROP.
