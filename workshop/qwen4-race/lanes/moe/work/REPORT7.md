# Round 7 — KEEP 0d281a53, VJ_Q4_MOE_STREAM=1 on top of MOE_STRIDE=2
DERIVED CPU GGUF routes over 40 layers, 64 consecutive English positions, not 118K card histories.
Card 1 FF=192, 842 GB/s. MB and us/step include shared Q8. T4/T8 are routed reads/layer; cap8 is current.
Rows  distinct (range)  T4 / T8       reads/expert 4 / 8    MB 4 -> 8 -> once     floor us 4 -> 8 -> once
16    45.25 (31-67)     56.48/47.78     1.248/1.056           2136 -> 1738 -> 1601   2537 -> 2064 -> 1902
30    64.80 (45-94)     93.62/73.90     1.445/1.140           3603 -> 2730 -> 2269   4279 -> 3242 -> 2694
64    88.90 (66-120)   194.50/151.20    2.188/1.701           7450 -> 5570 -> 3085   8849 -> 6615 -> 3664
64 = two 32 chunks vs global ideal once. Payload, not counters. See COUNT.md, layers*.tsv, counts and cap.log.

## MEASURED whole model short, TP3, ~2480 tokens, no heat pauses counted
`START='VJ_Q4_MOE_STREAM=0' nice -n19 bash work/ab.sh moe VJ_Q4_MOE_STREAM=1 'Does overlapping expert reads and combining lane additions speed up 30 and 16 chats with identical answers?'`
Local copy of lanes/ab.sh adds gpuq verify and work/SCORES.tsv (shared ledger absent/read-only).
Baseline at submission: MOE8, MOE_TILE, MOE_STRIDE=2, AR_SPLIT, AR_STRIPE, RAW_INPUTS, MIX_HEAD,
INDEX_PLANE, SCAN_SPLIT=47, VALUES_FIXED. No later MIX_UP/SCORES_FOUR. Lossy exchange fixed in both arms.
`cd work; python3 warm.py ab_1226-025649.log`: EXACT: 20576 tokens compared with an earlier run of the same prompt, 0 runs differ.
Clean warm pair 30: 23.48 -> 23.01 ms (-0.47), p95 24.15 -> 23.79; 16: 15.82 -> 15.75 (-0.07).
Zero disk reads in both warm arms. Reject first controls (110407/46 major faults); ignore ab.sh averages.
No 118K claim. c853ba87 + stream7b.patch, host refreshed with table readahead before gpuq admission
(ab7hot.sha). Rebuilt .co matches tested module byte-for-byte; gate verified7.gate.

## Proof and forecasts, Iron Rule d6476e8ccf61, us/step
Overlap weight and activation reads, deinterleave even/odd vectors in LDS and fuse DPP adds with full masks.
Compute Q6K low halves before loading high halves: enough free registers for persistent dual-row down.
Off by default; set MOE_TILE, MOE_STRIDE=2 and MOE_STREAM=1 at startup, or preload STREAM=0 and toggle.
`cd work; bash stream.sh` -> PASS 12 cases; HOST-PASS, 9/16/17/30/32, widths 160/192, all-same and distinct.
`../../kbuild.sh moe vj_q4_moe_l` -> all PASS <=40 VGPR, 0 scratch/spills. `python3 streamstats.py`:
FORECAST (plan + up + quant + down + reduce) 30 4958.4 -> 4553.5 (-404.9); 16 3084.2 -> 2899.8 (-184.4).
Real CPU routes layer 13, nonconstant synthetic planes, trace format counts. Full-grid BIT EXACT PASS,
no TIME INVALID. 16 gain overstated by 114 us. Trace comparison to cap4 in sim5.log (all products within 11%).
Without DPP fusion only -259 us. Q6K 512-thread single-row 51.89 vs dual-row 40.97 us/layer FORECAST.

## Next: work/front.patch (applies to 0d281a53), unmeasured, not part of KEEP
Process 32 consecutive FF columns in 8 waves, quantize the tile directly into hidden scratch. Compact full
activation sums to signed 16 bits (absolute sum <=4064). Plan adjacent tasks per expert, shared tasks first.
`cd src; git apply ../work/front.patch; cd ../work; bash front.sh` -> PASS 12 cases; HOST-PASS; 38–40 VGPR.
`python3 frontstats.py` FORECAST excluding unchanged reduce, down time held constant: 30 4364.2 -> 3722.2
(-642 us), 16 2829.2 -> 2559.4 (-269.8 us). Distinct down symbols in g7stats.py gave -716/-260 us.
Placing shared last lost 129 us at 16; 32-column fusion alone saved 257 us at 30, 2M persistent only 144 us.
Next: refresh ab.sh baseline. START='VJ_Q4_MOE_STREAM=1 VJ_Q4_MOE_FRONT=0' bash work/ab.sh moe VJ_Q4_MOE_FRONT=1 'Does quantizing directly in the expert tile and scheduling repeated reads together speed up 30 chats with identical answers?'

Balance DERIVED: keep 160/192/160. Original trace 31.011 -> ~31.12 ms if rotating 192; regrouped sums
are not bit exact. BALANCE.md. Dense Q4 note only: optimistic -306 us bandwidth-only (DENSE.md).
LOSSY TOPK_TAIL stays off per coordinator quality. Routed reads saved by thresholds (.02 .05 .08 .09 .10):
16: 0 22 154 391 678; 30: 0 24 279 636 1127; 64: 0 45 507 1202 2212. Full table in tail.log (cap4/8).
