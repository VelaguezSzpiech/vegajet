# Rounds 4–5 — KEEP bd9631b4, VJ_Q4_MOE_TILE=1 over VJ_Q4_MOE8=1
DERIVED CPU GGUF routes over 40 layers, 64 consecutive English positions, not 118K card histories.
Card 1 FF=192, 842 GB/s. MB and us/step include shared Q8. T4/T8 are routed reads/layer; cap8 is current.
Rows  distinct (range)  T4 / T8       reads/expert 4 / 8    MB 4 -> 8 -> once     floor us 4 -> 8 -> once
16    45.25 (31-67)     56.48/47.78     1.248/1.056           2136 -> 1738 -> 1601   2537 -> 2064 -> 1902
30    64.80 (45-94)     93.62/73.90     1.445/1.140           3603 -> 2730 -> 2269   4279 -> 3242 -> 2694
64    88.90 (66-120)   194.50/151.20    2.188/1.701           7450 -> 5570 -> 3085   8849 -> 6615 -> 3664
64 = two 32 chunks vs global ideal once. Payload, not counters. See COUNT.md, layers*.tsv, counts and cap.log.

## MEASURED whole model short, 2480 tokens, TP3, scan split 47, no heat pauses counted
`START='VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=0' nice -n19 bash work/ab.sh moe VJ_Q4_MOE_TILE=1 'Does batching activation and quantizing once improve 30 and 16 chats with identical answers?'`
Local copy of lanes/ab.sh adds gpuq verify and writes work/SCORES.tsv (shared ledger absent/read-only).
work/ab_1226-013205.log: EXACT: 21000 tokens compared with an earlier run of the same prompt, 0 runs differ.
Warm pair 30: 27.34 -> 26.66 ms (-0.68); 16: 17.98 -> 17.69 (-0.29). First pair 28.34 -> 26.87 and
18.06 -> 17.79. Judge by warm pair only. No 118K claim. No lossy switches (job queued before AR_SPLIT promotion).
Test binary f3c02284 + tile4.patch (ab4.sha); ledger samples git at finish after advancing to 7dcdf689.
Rebuilt on that base: host PASS, kernel matches tested .co byte for byte. Commit bd9631b4 includes proof.

## Proof and forecasts, Iron Rule d6476e8ccf61, us/step (plan + up + hidden quant + down + reduce)
The tile kernel applies SiLU with one wave per 8x8 output tile, not one active lane per result. Quantize once
per hidden row in place, not once per down group. Only 9..32 eligible rows/window, TP3; off by default.
`cd work; bash tile.sh` -> PASS 10 cases; HOST-PASS (tile.log), 9/16/17/30/32 rows, widths 192/160.
`../../kbuild.sh moe vj_q4_moe_l` -> all PASS <=40 VGPR, 0 scratch/spills (gate5.log).
`python3 compare5.py` -> sim5.log. Full-grid BIT EXACT PASS old/new at 16/30, no TIME INVALID.
Real CPU routes layer 13, synthetic nonconstant planes, project by trace format counts. New version rerun:
16 cap4 3998.7 -> cap8 3817.4 -> tile 3472.4 (-345.0); 30 6656.9 -> 6295.7 -> 5681.4 (-614.3).
118K trace_launches.csv has only cap4. All four up/down kernels within 15% (2.0–10.8% low); no matching
cap8/tile trace. Largest absolute residual at 30: up Q5K 104.6 us low; at 16 down Q6K 113.9 us low.
Plan misses -15.6%/-16.2% (30/16); reduce -18.4%/-36.4%. Reduce stays ~5.4–5.7 us/layer MEASURED
at 16–30 despite more rows. Even removing it entirely saves only 222 us/step; do not pursue alone.

## Refuted and next
Second chance on new simulator: global weight-once (once.hip) passed 12 CPU cases including all-same and
all-distinct. At 30 old tile 5681.4 -> 5966.3 (+285), at 16 3472.4 -> 3579.1 (+107). No changed verdict:
extra chunk staging and planning cost more than saved reads. Parked. See work/DEAD_ENDS.md.
Next: work/stride.patch (applies to bd9631b4). Most of 248 launch slots are empty (78 tasks in probe).
Stride over overflow on card, no readback. Q6K down stays unchanged: forced 6 waves spilled 16 B.
`cd src; git apply ../work/stride.patch; cd ../work; RATIOS='2 3' bash stride-final.sh` -> PASS 12 cases;
HOST-PASS (stride-final.log), 39–40 VGPR, zero scratch. FORECAST tile -> 3M -> 2M grid: 30 5681.4 ->
4995.4 -> 4958.4 (-723 us); 16 3472.4 -> 3176.7 -> 3084.2 (-388). Unmeasured, not part of KEEP.
Next A/B: START='VJ_Q4_AR_SPLIT=1 VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=1 VJ_Q4_MOE_STRIDE=0' bash work/ab.sh moe VJ_Q4_MOE_STRIDE=2 'Does a smaller expert grid reduce idle work at 30 and 16 chats without changing answers?'

Balance DERIVED: keep 160/192/160. Pre-split trace 31.011 -> ~31.12 ms if rotating 192; regrouped sums
are not bit exact. BALANCE.md. Dense Q4 note only: optimistic -306 us bandwidth-only (DENSE.md).
LOSSY TOPK_TAIL stays off per coordinator quality. Routed reads saved by thresholds (.02 .05 .08 .09 .10):
16: 0 22 154 391 678; 30: 0 24 279 636 1127; 64: 0 45 507 1202 2212. Full table in tail.log (cap4/8).
