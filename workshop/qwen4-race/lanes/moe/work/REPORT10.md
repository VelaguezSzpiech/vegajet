# Rounds 9–10 — REVERT 118K bundle, keep MOE_STREAM, CONTINUE
DERIVED CPU GGUF routes over 40 layers, 64 consecutive English positions, not 118K card histories.
Card 1 FF=192, 842 GB/s. MB and us/step include shared Q8. T4/T8 are routed reads/layer; cap8 is current.
Rows  distinct (range)  T4 / T8       reads/expert 4 / 8    MB 4 -> 8 -> once     floor us 4 -> 8 -> once
16    45.25 (31-67)     56.48/47.78     1.248/1.056           2136 -> 1738 -> 1601   2537 -> 2064 -> 1902
30    64.80 (45-94)     93.62/73.90     1.445/1.140           3603 -> 2730 -> 2269   4279 -> 3242 -> 2694
64    88.90 (66-120)   194.50/151.20    2.188/1.701           7450 -> 5570 -> 3085   8849 -> 6615 -> 3664
64 = two 32 chunks vs global ideal once. Payload, not counters. See COUNT.md, layers*.tsv and cap.log.

## One 118K A/B, 7b4950f9 + work/bundle10.patch (reverted)
`START='VJ_Q4_MOE_WIDE=0 VJ_Q4_MOE_DELAY=0 VJ_Q4_MOE_SIX=0' nice -n19 bash work/ab.sh moe 'VJ_Q4_MOE_WIDE=1 VJ_Q4_MOE_DELAY=1 VJ_Q4_MOE_SIX=1' 'One 118000-token comparison: do wider grouped expert reads, later activation and six-lane reduction together speed up 30 and 16 chats with identical answers?' long`
Local ab.sh uses the same plan with gpuq verify, work/SCORES.tsv (shared absent/read-only). ab10.sha.
`cd work; python3 warm.py ab_1226-050643.log` -> EXACT: 15878 tokens compared with an earlier run of the same prompt, 0 runs differ.
MEASURED clean warm 30: 21.53 -> 21.63 ms (+0.10), p95 22.39 -> 22.36. 16: 14.94 -> 14.93 (-0.01).
Warm disk reads 0, unsplit exchanges 0. First 30 control 110750 reads; discard the run-average improvement.
No winner. Removed WIDE and DELAY; previously merged SIX remains opt-in only. No commit this round.
`bash bundle10.sh` with patch applied -> PASS 12 cases x 8 switch settings; HOST-PASS. 9/16/17/30/32 rows,
160 and 192 FF, common and disjoint picks. Wide rank 12 waves; other two 8; SiLU moved to hidden quantizer,
raw pairs in dead output scratch. bundle10.gate <=40 VGPR, no spills/scratch. Full simulated grids exact.
FORECAST d6476e8ccf61, planner + up + quant + down (unchanged reduction excluded), `python3 bundle10stats.py`:
30 4372.3 -> 3795.2 (-577.1 us), 16 2761.8 -> 2634.3 (-127.4). Individual gains share the planner;
ordering and cache hits in the CPU route proxy do not establish card gains. No TIME INVALID.

## Why not trust stream_up4 deltas? See TRAFFIC10.md, traffic10.result, up4isa.log, mri9.log and mri10.log.
MEASURED Table 3 stream_up4, 24 layers, rank 0/1/2: 1314/1545/1323 us; 54.77/64.36/55.12 us/launch.
Table 4 confirms 1308/1528/1302. Rank 1 has 20% more columns; not slower per column. Keep 160/192/160.
Finer splitting is not exact and at best ~0.34 ms before transfer costs (BALANCE8.md, DERIVED).
FORECAST FF192: 59.61 us, ALU 33.30/LDS 14.78/addr 11.38/HBM 38.68 busy us (overlap), 37.36 MB HBM.
FF160: 50.40 us, busy 27.75/12.31/9.48/31.99, 30.90 MB HBM. Trace has no hardware byte or busy counters.
DERIVED layer 13 CPU picks FF192: 39.715 MB weights requested, 32.293 unique. 37.36 MB costs 44.37 us at
842 GB/s vs 38.68 at the simulator's 966 GB/s; comparable to 4.75 us net timing error, not causal proof.
Time at 16 is underestimated more: Table 4 up4 -16.9%, up5 -22.5%, reduce -27.6%. At 30 all within 15%.
DELAY12 up4 requests the same weights, but the model credits 4.30 MB of HBM savings and predicts -8.01 us.
64 KiB L2 stress control leaves -5.11 us: cache sensitivity alone accounts for ~70 us/step, not the reversal.
No claim of a unique cause. See TRAFFIC10.md and native.bundle.30.192.jsonl for exact simulated counters.

## Next decision
No second GPU job: stopped local PAIR waiter before admission per coordinator request. work/pair10.patch
is a CPU candidate only, 2 adjacent pairs/wave, SiLU stays in up. pair10.log PASS 12 cases, 39 VGPR.
FORECAST 30 4372.3 -> 3589.0 us, 16 2761.8 -> 2558.6. But only 215 us up+quant saved without grouping,
and 16-row memory stall cycles/wave more than double. Do not select by headline forecast alone.
Next: capture actual routing and calibrated memory traffic, then test a change independent of simulated
cache reuse. Down prefetch/overlap only -97 us at 30 without grouping; park (packed10stats.py).

LOSSY TOPK_TAIL stays off per coordinator quality. Reads saved at (.02 .05 .08 .09 .10) for cap4:
16: 0 22 154 391 678; 30: 0 24 279 636 1127; 64: 0 45 507 1202 2212. Full cap4/8 table tail.log.
Dense Q4 note only: optimistic -306 us bandwidth-only (DENSE.md).
