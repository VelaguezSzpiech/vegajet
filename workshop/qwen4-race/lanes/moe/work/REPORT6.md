# Round 6 — KEEP 60c7b743, VJ_Q4_MOE_STRIDE=2 over MOE_TILE=1
DERIVED CPU GGUF routes over 40 layers, 64 consecutive English positions, not 118K card histories.
Card 1 FF=192, 842 GB/s. MB and us/step include shared Q8. T4/T8 are routed reads/layer; cap8 is current.
Rows  distinct (range)  T4 / T8       reads/expert 4 / 8    MB 4 -> 8 -> once     floor us 4 -> 8 -> once
16    45.25 (31-67)     56.48/47.78     1.248/1.056           2136 -> 1738 -> 1601   2537 -> 2064 -> 1902
30    64.80 (45-94)     93.62/73.90     1.445/1.140           3603 -> 2730 -> 2269   4279 -> 3242 -> 2694
64    88.90 (66-120)   194.50/151.20    2.188/1.701           7450 -> 5570 -> 3085   8849 -> 6615 -> 3664
64 = two 32 chunks vs global ideal once. Payload, not counters. See COUNT.md, layers*.tsv, counts and cap.log.

## MEASURED whole model short, TP3, scan split 47, ~2480 tokens, no heat pauses counted
`START='VJ_Q4_AR_SPLIT=1 VJ_Q4_RAW_INPUTS=1 VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=1 VJ_Q4_MOE_STRIDE=0' nice -n19 bash work/ab.sh moe VJ_Q4_MOE_STRIDE=2 'Does reducing empty expert workgroups speed up 30 and 16 chats with identical answers?'`
Local copy of lanes/ab.sh adds gpuq verify and writes work/SCORES.tsv (shared ledger absent/read-only).
work/ab_1226-022243.log: EXACT: 22630 tokens compared with an earlier run of the same prompt, 0 runs differ.
Warm 30: 25.23 -> 24.45 ms (-0.78); 16: 17.27 -> 17.19 (-0.08). First pair: 25.93 -> 24.87 and
17.22 -> 17.09. Use later pair only. No 118K claim. AR_SPLIT is lossy but held constant in both arms.
1fc1b03d + stride6.patch. Rebuilt and matched tested module (ab6.sha) byte-for-byte before committing.

## Proof and forecasts, Iron Rule d6476e8ccf61, us/step (plan + up + hidden quant + down + reduce)
Persistent grid.y = 2*M, versus 248 possible tasks at M=30 with only 78 active on probe layer 13.
Each block loops over any overflow with barrier before reuse; no host readback. Up Q4K/Q5K and down Q5K.
Q6K down remains on previous grid: forcing occupancy spilled 16 B. Off unless both TILE and STRIDE enabled.
`cd work; RATIOS='2 3' bash stride-final.sh` -> PASS 12 cases; HOST-PASS (stride-final.log), 9/16/17/30/32,
widths 160/192, all-same and all-distinct. `../../kbuild.sh moe vj_q4_moe_l` -> all PASS <=40 VGPR, 0 spills.
`python3 compare5.py` -> sim5.log. BIT EXACT PASS old/new full grids at 16/30, no TIME INVALID.
Real CPU routes layer 13, synthetic nonconstant planes, project by format counts.
FORECAST 30 tile 5681.4 -> 3M 4995.4 -> 2M 4958.4 (-723 us); 16 3472.4 -> 3176.7 -> 3084.2 (-388).
16 gain overstated vs warm cards; not enough to justify tuning 16 alone. At 30 forecast within 57 us of gain.
118K trace_launches.csv only covers cap4. All four up/down kernels within 15% (2–10.8% low). Largest
relative misses: reduce -18.4%/-36.4% and plan -15.6%/-16.2% (30/16); neither stage even totals 350 us.
Full weight-once rerun on d6476e8ccf61 still loses 285 us at 30, 107 us at 16 vs tile. See REPORT5.md.

## Next climb prepared: work/stream.patch, unmeasured, not part of KEEP
Overlap activation and weight reads; deinterleave LDS; fuse DPP adds; split Q6K dots into low/high halves
to fit two persistent output rows per lane. `cd src; git apply ../work/stream.patch; cd ../work; bash stream.sh`
-> PASS 12 cases; HOST-PASS. stream.gate: 38–40 VGPR, 0 scratch/spills. `python3 streamstats.py` FORECAST
30 4958.4 -> 4553.5 (-404.9); 16 3084.2 -> 2899.8 (-184.4). No partial bank masks. Sweep: fused6stats.py.
Without DPP fusion only -259.2 us at 30. One result/lane in Q6K lost vs two (51.89 vs 40.97 us/layer).
Consecutive expert descriptors: -175.1 us at 30, +104.2 at 16 (sortstats.py). Parked.
Next A/B: START='VJ_Q4_AR_SPLIT=1 VJ_Q4_RAW_INPUTS=1 VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=1 VJ_Q4_MOE_STRIDE=2 VJ_Q4_MOE_STREAM=0' bash work/ab.sh moe VJ_Q4_MOE_STREAM=1 'Does overlapping expert reads and doing fewer reductions speed up 30 chats with identical answers?'

Balance DERIVED: keep 160/192/160. Original trace 31.011 -> ~31.12 ms if rotating 192; regrouped sums
are not bit exact. BALANCE.md. Dense Q4 note only: optimistic -306 us bandwidth-only (DENSE.md).
LOSSY TOPK_TAIL stays off per coordinator quality. Routed reads saved by thresholds (.02 .05 .08 .09 .10):
16: 0 22 154 391 678; 30: 0 24 279 636 1127; 64: 0 45 507 1202 2212. Full table in tail.log (cap4/8).
