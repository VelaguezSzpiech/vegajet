# Diagnostic Proof: xdown v9 overhead decomposition (empty / noblock arms)

Purpose: explain the measured v9 IQ1_S Down time (m=1 slots=6 34.06 us,
m=6 slots=36 158.44 us) and decide whether 768-thread groups or prologue/grid
changes can recover enough to matter. No speed claim; these arms produce wrong
output (verify FAIL expected) and only print timings; probe prints timings after failure.

## Known measurements (xdown/work/cards/v9-c.log, noact-v9-c.log)
- v9: m=1/2/3/4/6 slots (6/12/18/24/36 tasks) Down = 34.06/59.44/84.13/108.66/158.44 us.
- Fit T(n_tasks) = F + 1280 waves * n_tasks * (3*C_b + C_t) / 103.5G:
  T(6)=34.06, T(36)=158.44 => 3*C_b+C_t = 335.2 cu-cycles; F = 9.19 us fixed.
- noact (x VMEM 2 dwordx4 removed): saves 2.10 us at 6 tasks, 8.24 us at 36 tasks
  => delta = 6.17 cy per wave-block (~3.08 cy per dwordx4); upper bound x staging.

## Diagnostic arms (same ABI, grid 640 WGs x 256 threads, probe_v8 M6_ONLY=iq1s)
1. empty: returns immediately after abi check -> probe launch/queue + 640-WG dispatch floor.
2. noblock: runs v9 prologue/task loop/sum32/tacc writes but replaces the block loop
   body with an empty asm on accumulators -> task-descriptor/sum32 overhead + fixed floor.
3. v9 baseline in same card run for same-card comparison.

## Decision rule
- If empty ~9 us, F is launch/dispatch and cannot be cut in-kernel.
- C_t from noblock: if large (>=50 cy), field-split 640-WG (8 rows/WG, one field) would
  double task overhead and likely lose; if small, consider it / 768-thread groups.
- If prologue is a large part of F, 768-thread groups (3x fewer WGs) can cut it.
